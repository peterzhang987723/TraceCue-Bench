#!/usr/bin/env python3
"""Ingest and verify Colab A100 output bundle (Option A + Option B) into TraceCue-Bench."""

from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--bundle",
        type=Path,
        default=Path.home() / "Downloads" / "colab_a100_results_bundle.zip",
    )
    parser.add_argument(
        "--dest",
        type=Path,
        default=ROOT / "results" / "colab_a100",
    )
    args = parser.parse_args()

    if not args.bundle.exists():
        raise FileNotFoundError(f"Colab results bundle not found at: {args.bundle}")

    if args.dest.exists():
        shutil.rmtree(args.dest)
    args.dest.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(args.bundle, "r") as zf:
        zf.extractall(args.dest)

    required = [
        "areal_a100_triton_benchmark.json",
        "AREAL_A100_GPU_REPORT.md",
        "OPEN_WEIGHT_TRACECUE_REPORT.json",
        "OPEN_WEIGHT_TRACECUE_REPORT.md",
        "open_weight_raw_trials.jsonl",
        "open_weight_monitor_audits.jsonl",
    ]
    missing = [name for name in required if not (args.dest / name).exists()]
    if missing:
        raise RuntimeError(f"Bundle missing required artifacts: {missing}")

    eval_logs = sorted((args.dest / "inspect_logs").glob("*.eval"))
    areal = json.loads((args.dest / "areal_a100_triton_benchmark.json").read_text(encoding="utf-8"))
    ow = json.loads((args.dest / "OPEN_WEIGHT_TRACECUE_REPORT.json").read_text(encoding="utf-8"))

    summary = {
        "dest": str(args.dest),
        "gpu": areal.get("hardware", {}).get("gpu_name"),
        "areal_equiv_max_diff": areal.get("numerical_equivalence", {}).get("max_abs_diff_bf16"),
        "areal_padded_speedup": areal.get("geomean_speedup_padded_vs_areal"),
        "areal_dynamic128_speedup": areal.get("geomean_speedup_dynamic128_vs_areal"),
        "areal_dp_makespan_speedup": areal.get("geomean_speedup_multirank_dp_vs_areal"),
        "open_weight_trials": ow.get("total_trials"),
        "open_weight_audits": ow.get("total_audits"),
        "inspect_eval_log_files": [p.name for p in eval_logs],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
