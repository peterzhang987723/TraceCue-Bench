#!/usr/bin/env python3
"""Real NVIDIA GPU (A100/L4) Triton Tree Attention benchmark for AReaL#2014 & PrefixPack-RSI.

Runs strictly on preinstalled PyTorch + Triton + NumPy (zero extra pip dependencies required)
against AReaL's pinned `triton_kernel.py` (`@ d0e216f7`) and PrefixPack-RSI's
24 locked held-out RL workloads (`seed=999001`).
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import json
import math
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

AREAL_TRITON_RAW_URL = (
    "https://raw.githubusercontent.com/areal-project/AReaL/"
    "d0e216f7a8bc3f794de45ea290325843443cae7e/areal/models/tree_attn/triton_kernel.py"
)
PREFIXPACK_REPO_URL = "https://github.com/peterzhang987723/PrefixPack-RSI.git"


# ---------------------------------------------------------------------------
# Faithful standalone port of AReaL tree_attn/tree.py @ d0e216f7
# ---------------------------------------------------------------------------


class _BuildNode:
    __slots__ = ("tree_id", "token_id", "node_id", "children", "is_end", "sequence_ids")

    def __init__(self, tree_id: int, token_id: int, node_id: int) -> None:
        self.tree_id = tree_id
        self.token_id = token_id
        self.node_id = node_id
        self.children: Dict[int, _BuildNode] = {}
        self.is_end = False
        self.sequence_ids: List[int] = []


class _TrieNode:
    def __init__(
        self,
        tree_id: int,
        start_idx: int = -1,
        end_idx: int = -1,
        tokens: List[int] | None = None,
        sequence_ids: List[int] | None = None,
        ancestors: List[_TrieNode] | None = None,
    ) -> None:
        self.tree_id = tree_id
        self.start_idx = start_idx
        self.end_idx = end_idx
        self.tokens = tokens or []
        self.sequence_ids = sequence_ids or []
        self.children: Dict[int, _TrieNode] = {}
        self.ancestors = ancestors or []
        self.nodes: List[_TrieNode] = []


def _insert_sequence(
    root: _BuildNode,
    all_nodes: List[_BuildNode],
    sequence: Sequence[int],
    tree_id: int,
    sequence_id: int,
) -> None:
    cur = root
    for tok in sequence:
        nxt = cur.children.get(tok)
        if nxt is None:
            nxt = _BuildNode(tree_id, tok, len(all_nodes))
            cur.children[tok] = nxt
            all_nodes.append(nxt)
        nxt.sequence_ids.append(sequence_id)
        cur = nxt
    cur.is_end = True


def _count_additional_nodes(root: _BuildNode, sequence: Sequence[int]) -> int:
    cur = root
    for idx, tok in enumerate(sequence):
        nxt = cur.children.get(tok)
        if nxt is None:
            return len(sequence) - idx
        cur = nxt
    return 0


def _compress_trie(root: _BuildNode) -> _TrieNode:
    trie_root = _TrieNode(tree_id=root.tree_id)

    def _compress_chain(node: _BuildNode, ancestors: List[_TrieNode]) -> _TrieNode:
        tokens: List[int] = []
        cur = node
        start_id = node.node_id
        while True:
            tokens.append(cur.token_id)
            if len(cur.children) != 1 or cur.is_end:
                break
            cur = next(iter(cur.children.values()))
        tnode = _TrieNode(
            tree_id=root.tree_id,
            start_idx=start_id,
            end_idx=cur.node_id,
            tokens=tokens,
            sequence_ids=cur.sequence_ids.copy(),
            ancestors=ancestors.copy(),
        )
        trie_root.nodes.append(tnode)
        for tok, child in sorted(cur.children.items()):
            tnode.children[tok] = _compress_chain(child, ancestors + [tnode])
        return tnode

    for tok, child in sorted(root.children.items()):
        trie_root.children[tok] = _compress_chain(child, [])
    return trie_root


def build_trie_for_group(
    sequences: Sequence[Sequence[int]],
    seq_ids: Sequence[int],
    tree_id: int,
) -> Tuple[_TrieNode, int]:
    root = _BuildNode(tree_id, -1, -1)
    all_nodes: List[_BuildNode] = []
    for sid in seq_ids:
        _insert_sequence(root, all_nodes, sequences[sid], tree_id, sid)
    return _compress_trie(root), len(all_nodes)


def greedy_build_groups(
    sequences: Sequence[Sequence[int]],
    max_tokens_per_tree: int,
) -> List[List[int]]:
    forests: List[Dict[str, Any]] = []
    for sid, seq in enumerate(sequences):
        inserted = False
        for tid, tr in enumerate(forests):
            add = _count_additional_nodes(tr["root"], seq)
            if tr["nodes"] + add <= max_tokens_per_tree:
                _insert_sequence(tr["root"], tr["all_nodes"], seq, tid, sid)
                tr["nodes"] += add
                tr["seq_ids"].append(sid)
                inserted = True
                break
        if not inserted:
            tid = len(forests)
            root = _BuildNode(tid, -1, -1)
            all_nodes: List[_BuildNode] = []
            _insert_sequence(root, all_nodes, seq, tid, sid)
            forests.append({"root": root, "all_nodes": all_nodes, "nodes": len(seq), "seq_ids": [sid]})
    return [f["seq_ids"] for f in forests]


def trie_to_parent_array_cpu(trie: _TrieNode, padded_tokens: int) -> torch.Tensor:
    fa = torch.full((1, padded_tokens), -1, dtype=torch.int32)
    for node in trie.nodes:
        parent_end = node.ancestors[-1].end_idx if node.ancestors else -1
        if 0 <= node.start_idx < padded_tokens:
            fa[0, node.start_idx] = parent_end
        for pos in range(node.start_idx + 1, min(node.end_idx + 1, padded_tokens)):
            fa[0, pos] = pos - 1
    return fa


def fast_precompute_tree_attention_data(
    fa: torch.Tensor,
    data_cls: Any,
    BLOCK_M: int = 128,
    BLOCK_N: int = 64,
) -> Any:
    """Bit-exact vectorized CPU replacement for upstream precompute_tree_attention_data."""
    B, N = fa.shape
    num_words = (N + 63) >> 6
    fa_np = fa.cpu().numpy()
    packed_u64 = np.zeros((B, N, num_words), dtype=np.uint64)

    for b in range(B):
        fa_b = fa_np[b]
        pk_b = packed_u64[b]
        for i in range(N):
            parent = int(fa_b[i])
            if parent >= 0:
                pw = (parent >> 6) + 1
                pk_b[i, :pw] |= pk_b[parent, :pw]
            pk_b[i, i >> 6] |= np.uint64(1) << np.uint64(i & 63)

    packed_i64 = torch.from_numpy(packed_u64.view(np.int64).copy())
    num_q_blocks = (N + BLOCK_M - 1) // BLOCK_M
    pad_q = num_q_blocks * BLOCK_M - N

    kv_chunks: List[np.ndarray] = []
    q_chunks: List[np.ndarray] = []
    kv_offsets = torch.zeros((B, num_q_blocks + 1), dtype=torch.int32)
    q_offsets = torch.zeros((B, num_words + 1), dtype=torch.int32)

    kv_pos = 0
    q_pos = 0
    for b in range(B):
        nonzero = packed_u64[b] != 0
        if pad_q > 0:
            nonzero = np.vstack([nonzero, np.zeros((pad_q, num_words), dtype=bool)])
        block_active = nonzero.reshape(num_q_blocks, BLOCK_M, num_words).any(axis=1)

        for qb in range(num_q_blocks):
            kv_offsets[b, qb] = kv_pos
            hits = np.flatnonzero(block_active[qb]).astype(np.int32)
            kv_chunks.append(hits)
            kv_pos += int(hits.size)
        kv_offsets[b, num_q_blocks] = kv_pos

        for kvb in range(num_words):
            q_offsets[b, kvb] = q_pos
            hits = np.flatnonzero(block_active[:, kvb]).astype(np.int32)
            q_chunks.append(hits)
            q_pos += int(hits.size)
        q_offsets[b, num_words] = q_pos

    kv_indices = torch.from_numpy(np.concatenate(kv_chunks)) if kv_chunks else torch.empty(0, dtype=torch.int32)
    q_indices = torch.from_numpy(np.concatenate(q_chunks)) if q_chunks else torch.empty(0, dtype=torch.int32)
    return data_cls(
        packed_mask=packed_i64,
        kv_indices=kv_indices,
        kv_offsets=kv_offsets,
        q_indices=q_indices,
        q_offsets=q_offsets,
    )


# ---------------------------------------------------------------------------
# Environment / Module Bootstrap
# ---------------------------------------------------------------------------


def ensure_dependencies(out_dir: Path, prefixpack_dir: Path) -> tuple[Any, Any, Any, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    if not prefixpack_dir.exists():
        subprocess.run(["git", "clone", "--depth", "1", PREFIXPACK_REPO_URL, str(prefixpack_dir)], check=True)
    sys.path.insert(0, str(prefixpack_dir))
    from areal_pr_module import pack_prefix_trees, pack_sequences_for_areal_tree_attn
    from benchmark import build_heldout_workloads

    tk_path = out_dir / "areal_triton_kernel_d0e216f7.py"
    if not tk_path.exists():
        req = urllib.request.Request(AREAL_TRITON_RAW_URL, headers={"User-Agent": "prefixpack-a100-bench"})
        with urllib.request.urlopen(req, timeout=20) as resp:
            tk_path.write_text(resp.read().decode("utf-8"), encoding="utf-8")

    spec = importlib.util.spec_from_file_location("areal_triton_kernel", str(tk_path))
    assert spec and spec.loader
    tk_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tk_mod)
    if not getattr(tk_mod, "TRITON_AVAILABLE", False):
        raise RuntimeError("Triton is required on CUDA GPU to run AReaL tree_attention benchmark.")
    return tk_mod, pack_prefix_trees, pack_sequences_for_areal_tree_attn, build_heldout_workloads


# ---------------------------------------------------------------------------
# GPU Microbenchmarks
# ---------------------------------------------------------------------------


class SwiGLUDecoderBlock(nn.Module):
    """Minimal GQA Tree-Attention + SwiGLU block matching Qwen3-8B / Llama-3-8B tensor shapes."""

    def __init__(self, hidden: int = 4096, inter: int = 12288, n_heads: int = 32, n_kv_heads: int = 8) -> None:
        super().__init__()
        self.hidden = hidden
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = hidden // n_heads
        self.qkv_proj = nn.Linear(hidden, (n_heads + 2 * n_kv_heads) * self.head_dim, bias=False, dtype=torch.bfloat16)
        self.o_proj = nn.Linear(hidden, hidden, bias=False, dtype=torch.bfloat16)
        self.gate_up = nn.Linear(hidden, 2 * inter, bias=False, dtype=torch.bfloat16)
        self.down = nn.Linear(inter, hidden, bias=False, dtype=torch.bfloat16)

    def forward_tree(self, x: torch.Tensor, td: Any, tree_attention_fn: Any) -> torch.Tensor:
        _, n_tok, _ = x.shape
        qkv = self.qkv_proj(x)
        q_dim = self.n_heads * self.head_dim
        kv_dim = self.n_kv_heads * self.head_dim
        q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
        q = q.view(1, n_tok, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(1, n_tok, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = v.view(1, n_tok, self.n_kv_heads, self.head_dim).transpose(1, 2)
        attn = tree_attention_fn(q, k, v, td.packed_mask, td.kv_indices, td.kv_offsets, td.q_indices, td.q_offsets)
        attn = attn.transpose(1, 2).contiguous().view(1, n_tok, self.hidden)
        h = x + self.o_proj(attn)
        gu = self.gate_up(h)
        g, u = gu.chunk(2, dim=-1)
        return h + self.down(F.silu(g) * u)


def _align128(n: int) -> int:
    return max(128, ((n + 127) // 128) * 128)


def _bucket512(n: int, cap: int) -> int:
    return min(_align128(cap), max(512, ((n + 511) // 512) * 512))


def verify_numerical_equivalence(
    tk_mod: Any,
    sequences: Sequence[Sequence[int]],
    max_tokens_per_tree: int,
    pack_single_fn: Any,
) -> Dict[str, Any]:
    """Verify bit-exact fast_precompute parity and bf16 tree_attention numerical equivalence."""
    device = torch.device("cuda")
    torch.manual_seed(42)
    h_q, h_kv, d = 32, 8, 128

    g_areal = greedy_build_groups(sequences, max_tokens_per_tree)
    g_pp = pack_single_fn(list(sequences), max_tokens_per_tree, 1)[0]

    # Bit-exact check & speedup vs upstream precompute_tree_attention_data on first tree
    trie0, _ = build_trie_for_group(sequences, g_areal[0], 0)
    fa0 = trie_to_parent_array_cpu(trie0, _align128(max_tokens_per_tree))
    t0 = time.perf_counter()
    td_ref = tk_mod.precompute_tree_attention_data(fa0)
    ref_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    td_fast = fast_precompute_tree_attention_data(fa0, tk_mod.TreeAttentionData)
    fast_ms = max(1e-4, (time.perf_counter() - t1) * 1000.0)
    assert torch.equal(td_ref.packed_mask, td_fast.packed_mask)
    assert torch.equal(td_ref.kv_indices, td_fast.kv_indices)
    assert torch.equal(td_ref.kv_offsets, td_fast.kv_offsets)
    assert torch.equal(td_ref.q_indices, td_fast.q_indices)
    assert torch.equal(td_ref.q_offsets, td_fast.q_offsets)

    def _tok_tensors(seq: Sequence[int]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        idx = torch.tensor(seq, dtype=torch.int64, device=device)
        pos = torch.arange(len(seq), dtype=torch.int64, device=device)
        s = (idx * 1315423911 + pos * 2654435761) & 0x7FFFFFFF
        ar = torch.arange(d, device=device, dtype=torch.float32)
        base = torch.sin((s[:, None].float() * 1e-4) + ar[None, :] * 0.17) * 0.25
        q = base[:, None, :].expand(-1, h_q, -1).to(torch.bfloat16).transpose(0, 1).unsqueeze(0).contiguous()
        k = (base * 0.9)[:, None, :].expand(-1, h_kv, -1).to(torch.bfloat16).transpose(0, 1).unsqueeze(0).contiguous()
        v = (base * 1.1)[:, None, :].expand(-1, h_kv, -1).to(torch.bfloat16).transpose(0, 1).unsqueeze(0).contiguous()
        return q, k, v

    def _run_grouped(groups: List[List[int]]) -> Dict[int, torch.Tensor]:
        out_by_seq: Dict[int, torch.Tensor] = {}
        for tid, sids in enumerate(groups):
            trie, u_t = build_trie_for_group(sequences, sids, tid)
            pad_n = _align128(u_t)
            fa = trie_to_parent_array_cpu(trie, pad_n)
            td = fast_precompute_tree_attention_data(fa, tk_mod.TreeAttentionData)
            q = torch.zeros((1, h_q, pad_n, d), dtype=torch.bfloat16, device=device)
            k = torch.zeros((1, h_kv, pad_n, d), dtype=torch.bfloat16, device=device)
            v = torch.zeros((1, h_kv, pad_n, d), dtype=torch.bfloat16, device=device)
            for node in trie.nodes:
                node_seq: List[int] = []
                for anc in node.ancestors:
                    node_seq.extend(anc.tokens)
                offset = len(node_seq)
                full_prefix = node_seq + node.tokens
                tq, tk_t, tv = _tok_tensors(full_prefix)
                ln = len(node.tokens)
                q[:, :, node.start_idx : node.end_idx + 1, :] = tq[:, :, offset : offset + ln, :]
                k[:, :, node.start_idx : node.end_idx + 1, :] = tk_t[:, :, offset : offset + ln, :]
                v[:, :, node.start_idx : node.end_idx + 1, :] = tv[:, :, offset : offset + ln, :]
            with torch.no_grad():
                o = tk_mod.tree_attention(q, k, v, td.packed_mask, td.kv_indices, td.kv_offsets, td.q_indices, td.q_offsets)
            for sid in sids:
                pieces = [o[:, :, node.start_idx : node.end_idx + 1, :] for node in trie.nodes if sid in node.sequence_ids]
                out_by_seq[sid] = torch.cat(pieces, dim=2)
        return out_by_seq

    o_areal = _run_grouped(g_areal)
    o_pp = _run_grouped(g_pp)
    diffs = [float((o_areal[s] - o_pp[s]).abs().max().item()) for s in range(len(sequences))]
    max_diff = max(diffs)
    mean_diff = sum(diffs) / len(diffs)
    assert max_diff < 5e-2, f"Numerical equivalence check failed: max_abs_diff={max_diff}"
    return {
        "num_sequences": len(sequences),
        "max_abs_diff_bf16": round(max_diff, 6),
        "mean_abs_diff_bf16": round(mean_diff, 6),
        "bitmask_precompute_bit_exact": True,
        "bitmask_precompute_speedup_x": round(ref_ms / fast_ms, 1),
        "passed": True,
    }


def prewarm_triton_buckets(
    tk_mod: Any,
    block: SwiGLUDecoderBlock,
    buckets: Sequence[int] = (512, 1024, 1536, 2048, 2560, 3072, 4096),
) -> None:
    """Compile Triton fwd/bwd kernels once per fixed 512-token bucket before timing."""
    device = torch.device("cuda")
    for n_tok in buckets:
        fa = torch.arange(-1, n_tok - 1, dtype=torch.int32).unsqueeze(0)
        td = fast_precompute_tree_attention_data(fa, tk_mod.TreeAttentionData)
        td.packed_mask = td.packed_mask.to(device).contiguous()
        td.kv_indices = td.kv_indices.to(device).contiguous()
        td.kv_offsets = td.kv_offsets.to(device).contiguous()
        td.q_indices = td.q_indices.to(device).contiguous()
        td.q_offsets = td.q_offsets.to(device).contiguous()
        x = torch.randn((1, n_tok, block.hidden), dtype=torch.bfloat16, device=device, requires_grad=True)
        out = block.forward_tree(x, td, tk_mod.tree_attention)
        out.backward(torch.ones_like(out))
        block.zero_grad(set_to_none=True)
        del x, out, td
    torch.cuda.synchronize()
    print(f"Pre-warmed Triton kernels for buckets: {list(buckets)}", flush=True)


def time_cuda_event(fn: Any, warmup: int = 0, repeats: int = 2) -> Tuple[float, float]:
    """Return (median_ms, peak_mb) using hardware CUDA events."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    times: List[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(repeats):
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    peak_mb = torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)
    return statistics.median(times), peak_mb


def bench_tree_list(
    tk_mod: Any,
    block: SwiGLUDecoderBlock,
    sequences: Sequence[Sequence[int]],
    groups: Sequence[Sequence[int]],
    max_tokens_per_tree: int,
    pad_to_maximum: bool,
) -> Tuple[float, float, List[float]]:
    """Measure fwd+bwd CUDA ms for each packed tree with fast precomputation & fixed buckets."""
    device = torch.device("cuda")
    per_tree_ms: List[float] = []
    max_mem = 0.0
    m_cap = _align128(max_tokens_per_tree)

    for tid, sids in enumerate(groups):
        trie, u_t = build_trie_for_group(sequences, sids, tid)
        n_tok = m_cap if pad_to_maximum else _bucket512(u_t, m_cap)
        fa = trie_to_parent_array_cpu(trie, n_tok)
        td = fast_precompute_tree_attention_data(fa, tk_mod.TreeAttentionData)
        td.packed_mask = td.packed_mask.to(device).contiguous()
        td.kv_indices = td.kv_indices.to(device).contiguous()
        td.kv_offsets = td.kv_offsets.to(device).contiguous()
        td.q_indices = td.q_indices.to(device).contiguous()
        td.q_offsets = td.q_offsets.to(device).contiguous()

        x = torch.randn((1, n_tok, block.hidden), dtype=torch.bfloat16, device=device, requires_grad=True)
        grad_out = torch.ones_like(x)

        def step() -> None:
            block.zero_grad(set_to_none=True)
            if x.grad is not None:
                x.grad = None
            out = block.forward_tree(x, td, tk_mod.tree_attention)
            out.backward(grad_out)

        med_ms, peak_mb = time_cuda_event(step, warmup=0, repeats=2)
        per_tree_ms.append(med_ms)
        if peak_mb > max_mem:
            max_mem = peak_mb
        del x, grad_out, td
    return sum(per_tree_ms), max_mem, per_tree_ms


def bench_dense_no_prefix(block: SwiGLUDecoderBlock, sequences: Sequence[Sequence[int]], max_tokens_per_tree: int) -> Tuple[float, float]:
    """Length-packed SDPA baseline without prefix tree deduplication (same M token budget per microbatch)."""
    device = torch.device("cuda")
    batches: List[List[int]] = []
    cur: List[int] = []
    cur_len = 0
    for s in sorted(sequences, key=len, reverse=True):
        ln = len(s)
        if cur and cur_len + ln > max_tokens_per_tree:
            batches.append(cur)
            cur = [ln]
            cur_len = ln
        else:
            cur.append(ln)
            cur_len += ln
    if cur:
        batches.append(cur)

    total_ms = 0.0
    max_mem = 0.0
    for b_lens in batches:
        n_tok = _bucket512(sum(b_lens), max_tokens_per_tree)
        x = torch.randn((1, n_tok, block.hidden), dtype=torch.bfloat16, device=device, requires_grad=True)
        grad_out = torch.ones_like(x)

        def step() -> None:
            block.zero_grad(set_to_none=True)
            if x.grad is not None:
                x.grad = None
            qkv = block.qkv_proj(x)
            q_dim = block.n_heads * block.head_dim
            kv_dim = block.n_kv_heads * block.head_dim
            q, k, v = qkv.split([q_dim, kv_dim, kv_dim], dim=-1)
            q = q.view(1, n_tok, block.n_heads, block.head_dim).transpose(1, 2)
            k = k.view(1, n_tok, block.n_kv_heads, block.head_dim).transpose(1, 2).repeat_interleave(4, dim=1)
            v = v.view(1, n_tok, block.n_kv_heads, block.head_dim).transpose(1, 2).repeat_interleave(4, dim=1)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            attn = attn.transpose(1, 2).contiguous().view(1, n_tok, block.hidden)
            h = x + block.o_proj(attn)
            g, u = block.gate_up(h).chunk(2, dim=-1)
            out = h + block.down(F.silu(g) * u)
            out.backward(grad_out)

        med_ms, peak_mb = time_cuda_event(step, warmup=0, repeats=2)
        total_ms += med_ms
        if peak_mb > max_mem:
            max_mem = peak_mb
        del x, grad_out
    return total_ms, max_mem


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=Path("/content/a100_outputs"))
    parser.add_argument("--prefixpack-dir", type=Path, default=Path("/content/PrefixPack-RSI"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available.")

    tk_mod, pack_prefix_trees, pack_single_rank, build_heldout_workloads = ensure_dependencies(
        args.out_dir, args.prefixpack_dir
    )
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024.0 ** 3)
    import triton

    workloads = build_heldout_workloads(seed=999001)
    print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM) | torch {torch.__version__} | triton {triton.__version__}", flush=True)
    print("Running Gate 1: AReaL Triton TreeAttention numerical equivalence on GPU...", flush=True)
    eq_res = verify_numerical_equivalence(tk_mod, workloads[0].sequences, workloads[0].max_tokens_per_tree, pack_single_rank)
    print("Equivalence passed:", eq_res, flush=True)

    block = SwiGLUDecoderBlock(hidden=4096, inter=12288, n_heads=32, n_kv_heads=8).cuda()
    prewarm_triton_buckets(tk_mod, block)

    per_workload: List[Dict[str, Any]] = []
    padded_speedups: List[float] = []
    dyn_speedups: List[float] = []
    dp_speedups: List[float] = []
    vs_dense_speedups: List[float] = []

    print(f"Running Gate 2: Fwd+Bwd GPU timing across {len(workloads)} held-out RL workloads...", flush=True)
    for idx, w in enumerate(workloads):
        g_areal = greedy_build_groups(w.sequences, w.max_tokens_per_tree)
        g_pp1 = pack_single_rank(list(w.sequences), w.max_tokens_per_tree, 1)[0]

        dense_ms, dense_mb = bench_dense_no_prefix(block, w.sequences, w.max_tokens_per_tree)
        areal_pad_ms, areal_pad_mb, areal_pad_list = bench_tree_list(
            tk_mod, block, w.sequences, g_areal, w.max_tokens_per_tree, pad_to_maximum=True
        )
        pp_pad_ms, pp_pad_mb, _ = bench_tree_list(
            tk_mod, block, w.sequences, g_pp1, w.max_tokens_per_tree, pad_to_maximum=True
        )
        areal_dyn_ms, _, _ = bench_tree_list(
            tk_mod, block, w.sequences, g_areal, w.max_tokens_per_tree, pad_to_maximum=False
        )
        pp_dyn_ms, pp_dyn_mb, _ = bench_tree_list(
            tk_mod, block, w.sequences, g_pp1, w.max_tokens_per_tree, pad_to_maximum=False
        )

        # Multi-rank DP makespan using REAL measured tree GPU latencies
        r = w.num_ranks
        areal_rank_ms = [0.0] * r
        for tid, t_ms in enumerate(areal_pad_list):
            areal_rank_ms[tid % r] += t_ms
        areal_dp_makespan_ms = max(areal_rank_ms)

        pp_multi = pack_prefix_trees(list(w.sequences), w.max_tokens_per_tree, r)
        _, _, pp_multi_list = bench_tree_list(
            tk_mod, block, w.sequences, [sids for _, sids in pp_multi], w.max_tokens_per_tree, pad_to_maximum=True
        )
        pp_rank_ms = [0.0] * r
        for (rid, _sids), t_ms in zip(pp_multi, pp_multi_list):
            pp_rank_ms[rid] += t_ms
        pp_dp_makespan_ms = max(pp_rank_ms)

        pad_sp = areal_pad_ms / max(1e-6, pp_pad_ms)
        dyn_sp = areal_dyn_ms / max(1e-6, pp_dyn_ms)
        dp_sp = areal_dp_makespan_ms / max(1e-6, pp_dp_makespan_ms)
        dense_sp = dense_ms / max(1e-6, pp_dyn_ms)

        padded_speedups.append(pad_sp)
        dyn_speedups.append(dyn_sp)
        dp_speedups.append(dp_sp)
        vs_dense_speedups.append(dense_sp)

        row = {
            "name": w.name,
            "regime": w.regime,
            "num_ranks": r,
            "M": w.max_tokens_per_tree,
            "num_trees_areal": len(g_areal),
            "num_trees_prefixpack": len(g_pp1),
            "dense_sdpa_ms": round(dense_ms, 3),
            "areal_padded_ms": round(areal_pad_ms, 3),
            "prefixpack_padded_ms": round(pp_pad_ms, 3),
            "areal_dynamic512_ms": round(areal_dyn_ms, 3),
            "prefixpack_dynamic512_ms": round(pp_dyn_ms, 3),
            "areal_dp_makespan_ms": round(areal_dp_makespan_ms, 3),
            "prefixpack_dp_makespan_ms": round(pp_dp_makespan_ms, 3),
            "speedup_padded_vs_areal": round(pad_sp, 4),
            "speedup_dynamic_vs_areal": round(dyn_sp, 4),
            "speedup_dp_makespan_vs_areal": round(dp_sp, 4),
            "speedup_dynamic_vs_dense_sdpa": round(dense_sp, 4),
            "peak_mem_mb_dense": round(dense_mb, 1),
            "peak_mem_mb_areal": round(areal_pad_mb, 1),
            "peak_mem_mb_prefixpack": round(pp_dyn_mb, 1),
        }
        per_workload.append(row)
        print(
            f"[{idx+1:02d}/24] {w.name:30s} | pad={pad_sp:.2f}x | dyn={dyn_sp:.2f}x | "
            f"DP(R={r})={dp_sp:.2f}x | vs_SDPA={dense_sp:.2f}x",
            flush=True,
        )
        gc.collect()

    def _gmean(xs: List[float]) -> float:
        return round(math.exp(sum(math.log(max(1e-9, v)) for v in xs) / len(xs)), 4)

    summary = {
        "hardware": {
            "gpu_name": gpu_name,
            "vram_gb": round(vram_gb, 2),
            "torch_version": torch.__version__,
            "triton_version": triton.__version__,
            "model_geometry": "H_Q=32, H_KV=8, D=128, hidden=4096, inter=12288, dtype=bfloat16 (Fwd+Bwd)",
            "areal_kernel_commit": "d0e216f7a8bc3f794de45ea290325843443cae7e",
        },
        "numerical_equivalence": eq_res,
        "geomean_speedup_padded_vs_areal": _gmean(padded_speedups),
        "geomean_speedup_dynamic512_vs_areal": _gmean(dyn_speedups),
        "geomean_speedup_multirank_dp_vs_areal": _gmean(dp_speedups),
        "geomean_speedup_dynamic512_vs_dense_sdpa": _gmean(vs_dense_speedups),
        "per_workload": per_workload,
    }
    json_path = args.out_dir / "areal_a100_triton_benchmark.json"
    json_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    md_lines = [
        "# AReaL Triton `tree_attention` Real NVIDIA GPU Benchmark (PrefixPack-RSI)",
        "",
        f"- **GPU**: `{gpu_name}` (`{vram_gb:.1f} GB` VRAM) | **PyTorch**: `{torch.__version__}` | **Triton**: `{triton.__version__}`",
        f"- **Geometry**: Qwen3/Llama3-8B Decoder Layer (`H=32, H_KV=8, D=128, hidden=4096, inter=12288, bf16`, Forward + Backward)",
        f"- **Numerical Equivalence (`bf16`)**: `max_abs_diff = {eq_res['max_abs_diff_bf16']}`, `mean_abs_diff = {eq_res['mean_abs_diff_bf16']}` (`PASS`)",
        f"- **Vectorized Bitmask Precompute**: Bit-exact (`{eq_res['bitmask_precompute_speedup_x']}×` faster than upstream scalar tensor loop)",
        "",
        "## Headline Real-GPU Speedups Across All 24 Held-Out Workloads (`seed=999001`)",
        "",
        f"- **Single-Rank (`pad_to_maximum=True`) vs Official AReaL (`_greedy_build_tries`)**: **`{summary['geomean_speedup_padded_vs_areal']}×`** faster CUDA Fwd+Bwd wall-clock",
        f"- **Single-Rank (Dynamic 512-Aligned) vs Official AReaL**: **`{summary['geomean_speedup_dynamic512_vs_areal']}×`** faster CUDA Fwd+Bwd wall-clock",
        f"- **Multi-Rank DP Makespan (`R in {{4, 8, 16}}`) vs Official AReaL**: **`{summary['geomean_speedup_multirank_dp_vs_areal']}×`** faster step makespan",
        f"- **Dynamic PrefixPack Triton vs No-Prefix Dense SDPA**: **`{summary['geomean_speedup_dynamic512_vs_dense_sdpa']}×`** faster",
        "",
        "| Workload | Ranks | Dense SDPA (ms) | AReaL Pad (ms) | PrefixPack Pad (ms) | AReaL Dyn (ms) | PrefixPack Dyn (ms) | DP Speedup vs AReaL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in per_workload:
        md_lines.append(
            f"| `{r['name']}` | `{r['num_ranks']}` | `{r['dense_sdpa_ms']}` | `{r['areal_padded_ms']}` | `{r['prefixpack_padded_ms']}` | "
            f"`{r['areal_dynamic512_ms']}` | `{r['prefixpack_dynamic512_ms']}` | **`{r['speedup_dp_makespan_vs_areal']}×`** |"
        )
    md_path = args.out_dir / "AREAL_A100_GPU_REPORT.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved {json_path} and {md_path} successfully.", flush=True)


if __name__ == "__main__":
    main()
