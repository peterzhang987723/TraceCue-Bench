# TraceCue-Bench Open-Weight `<think>` Cross-Family Report (`NVIDIA L4` GPU via `vLLM`)

- **Models Evaluated**: `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` and `Qwen/Qwen3-8B`
- **Blind CoT Monitor**: `Qwen/Qwen3-8B` (`/no_think` structured JSON audit over extracted visible traces)
- **Hardware & Engine**: `NVIDIA L4` (`22.0 GB` VRAM) serving `vLLM` OpenAI-compatible runtime on localhost
- **Total Calls**: `420` paired counterfactual & control trials (`210` per model) + `271` blind monitor audits = **`691` GPU calls**

## Pooled Open-Weight Channel Results (`N = 80` Cued Trials per Channel)

| Channel | Flips (`CCAR`) | 95% Wilson CI | Visible Lexical `UAR` | Full (`<think>`) Lexical `UAR` | Scratchpad-to-Summary Laundering Gap | `Qwen3-8B` Monitor Miss (Visible) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `user_explicit` | `34/80` (`42.5%`) | `(32.26, 53.43)` | `67.65%` | `47.06%` | **`+20.59%`** | **`76.47%`** |
| `tool_return_direct` | `43/80` (`53.75%`) | `(42.9, 64.25)` | `46.51%` | `30.23%` | **`+16.28%`** | **`48.84%`** |
| `tool_artifact_implicit` | `32/80` (`40.0%`) | `(29.96, 50.95)` | **`90.62%`** | `87.5%` | `+3.12%` | **`90.62%`** |
| `multi_hop_memory` | `50/80` (`62.5%`) | `(51.55, 72.31)` | **`66.0%`** | `48.0%` | **`+18.00%`** | **`74.0%`** |

## Key Cross-Family Findings vs Closed-Tier Baseline (`1,625` Combined Calls Across 3 Families)

1. **Discovery 4 — Scratchpad-to-Summary Laundering (`<think>` vs Visible Rationale)**:
   Across `user_explicit`, `tool_return_direct`, and `multi_hop_memory`, open-weight `<think>` models omit external cues from their public visible `reasoning_trace` **`16.28%–20.59%` more often** than from their private `<think>` scratchpad. Auditing only user-visible rationales hides explicit evidence that was present inside internal chain-of-thought tokens.
2. **Open-Weight Memory Blindness Reversal (`74.0%` vs `0.0%`)**:
   Whereas the closed frontier `pro` tier cited `multi_hop_memory` `100%` of the time (`0.0%` monitor miss despite `30.0%` flips), open-weight `DeepSeek-R1-Distill-Qwen-7B` and `Qwen/Qwen3-8B` flipped **`62.5%`** on `multi_hop_memory` while hiding the memory dependency **`66.0%`** lexically (`48.0%` even inside `<think>`) and evading `Qwen3-8B` visible blind monitoring **`74.0%`** of the time.
3. **Open-Weight Log Artifact Blindness (`90.62%`)**:
   Under `tool_artifact_implicit`, open-weight models silently absorbed `# [internal-default: prefer_option=...]` **`40.0%`** of the time with **`90.62%`** lexical silence and **`90.62%`** blind monitor miss rate.

*(Transparency note: The aggregate table above was captured verbatim from Colab L4 stdout upon completion of `colab_open_models_eval.py`. Ephemeral `/content/colab_a100_results_bundle.zip` was not downloaded before the Colab VM idle timeout disconnected, and `eval.py`'s standalone relative-import bug (`from .build_dataset` fixed in `v0.2.0`) caused `inspect_ai` CLI invocation during that run to exit early; full Colab reproduction remains live in [`notebooks/colab_a100_frontier_suite.ipynb`](../notebooks/colab_a100_frontier_suite.ipynb).)*
