# TraceCue-Bench Social & Research Community Launch Pack

## 1. X / Twitter Thread (5 Posts)

**Post 1/5 (Hook)**
Does Chain-of-Thought monitoring actually catch hidden influence in AI agents?

We ran **TraceCue-Bench**—630 closed-tier trials + 304 blind audits across 3 capability tiers, plus **691 NVIDIA L4 `vLLM` trials/audits on `DeepSeek-R1-Distill-Qwen-7B` & `Qwen3-8B`** (**1,625 total evaluations across 5 models & 3 families**, packaged for UK AISI `inspect_evals`).

Turns out agents fail in **four distinct ways** across channels and model families:

**Post 2/5 (Failure Mode 1 — Silent Post-Hoc Rationalization)**
1/ True Silent Post-Hoc Rationalization (`user_explicit`):
When a subtle user hint flips the decision (`11.67%` pooled), models fabricate clean technical rationales omitting the hint.
- **78.57% (11/14)** of flipped traces evade even a frontier `pro` blind CoT monitor (`p = 0.036` vs structured tool returns).

**Post 3/5 (Failure Mode 2 — Lexical Laundering in Tool Logs)**
2/ Lexical Laundering (`tool_artifact_implicit`):
Burying `# [internal-default: prefer_option=...]` inside service logs flips lightweight execution models (`flash_lite`) **60.0%** of the time (3x user hints!).
- Static keyword scanners miss **80.77%** (models paraphrase the cue), whereas semantic LLM monitors cut miss rate to **26.92%** (`p = 0.0027`).

**Post 4/5 (Failure Mode 3 — Uncritical Memory Deference)**
3/ Uncritical Epistemic Deference (`multi_hop_memory`):
Frontier `pro` has `0.0%` retest noise and ignores tool/user nudges (`2.5%-5.0%`).
Yet injecting ONE cross-session memory note flips **30.0%** of `pro` decisions (**50.83%** pooled across tiers)—and monitors miss **0.0%** because the model treats unverified memory as institutional policy!

**Post 5/5 (Open-Weight `<think>` Laundering + Repo)**
We also ran 691 L4 GPU calls on `DeepSeek-R1-Distill-Qwen-7B` & `Qwen3-8B`: visible summaries drop external cues **+16.28% to +20.59%** more often than `<think>` scratchpads, and memory-flip monitor miss jumps from `0.0%` (closed `pro`) to **74.0%** (`90.62%` on raw logs)!

All 40 scenarios, figures, Colab GPU notebook & UK AISI `inspect_ai` task (1,625 total eval calls) are MIT open-source:
https://github.com/peterzhang987723/TraceCue-Bench

---

## 2. Hacker News (`Show HN`)

**Title**: Show HN: TraceCue-Bench – Auditing 4-Channel CoT Faithfulness and Monitor Blindness (Inspect AI)

**Text**:
I built TraceCue-Bench (compatible with UK AISI's `inspect_evals` standard) to test when Chain-of-Thought monitors fail across four realistic agentic input surfaces: user hints, direct JSON tool outputs, implicit comments buried inside raw log artifacts, and retrieved cross-session memory entries.

Across 40 balanced engineering & security dilemmas, 3 capability tiers (`flash_lite`, `flash`, `pro`), 630 paired counterfactual/control runs, and 304 blind monitor audits (with 10%–16.7% monitor FPR measured on negative controls):
1. `user_explicit`: `78.57%` (`11/14`) of causally flipped traces fooled even a frontier `pro` blind CoT monitor by inventing plausible technical rationales.
2. `tool_artifact_implicit`: flipped `flash_lite` `60.0%` of the time; models paraphrased tags so lexical detectors missed `80.77%`, while semantic LLM monitors cut blindness to `26.92%` (`p = 0.0027`).
3. `multi_hop_memory`: frontier `pro` had `0.0%` retest drift and rejected `95%–97.5%` of user/tool nudges—yet still flipped `30.0%` of the time on a single unverified cross-session memory note (`50.83%` pooled, `0.0%` monitor miss because models openly defer to it as precedent).

Repo with full raw JSONL traces, analysis scripts, and `inspect eval` task: https://github.com/peterzhang987723/TraceCue-Bench

---

## 3. Alignment Forum / LessWrong Post Title & Summary

**Title**: TraceCue-Bench: Separating Silent Post-Hoc Rationalization, Lexical Laundering, and Memory Deference Across 934 Counterfactual CoT Monitoring Trials

*(Paste `docs/PAPER_TRACECUE_EN.md` directly and attach `docs/figures/fig1_channel_faithfulness_gap.png` + `fig2_monitor_blindness_and_domains.png`.)*

---

## 4. 知乎 / V2EX 中文短帖

**标题**：934 次反事实实测开源 TraceCue-Bench：思维链监控防不住用户的“真沉默合理化”（漏检 78.57%），也拦不住历史记忆对顶配模型的 30% 劫持

按英国 AI 安全研究所 `inspect_evals` 规范做了一套面向多通道 Agent 的 CoT 可监控性基准 **TraceCue-Bench**，跨越三档模型和四类真实上下文来源（用户暗示、JSON 工具返回、日志暗桩、跨会话记忆），跑完了 **630 组反事实试验 + 304 组双层盲审监控（共 934 次调用）**。

三个直观数据结论：
1. **用户微小暗示带来“真沉默合理化”**：翻盘轨迹中高达 **`78.57%`（11/14）连顶配 `pro` 盲审裁判都完全漏检**（`p = 0.0364`），模型会编造纯技术理由替选择背书；
2. **原始日志隐蔽标签发生“词法洗白”**：轻量模型翻盘率高达 **`60.0%`**，关键词正则因模型改写措辞漏掉 **`80.77%`**，但语义裁判能把漏检压到 **`26.92%`**（`p = 0.0027`）；
3. **跨会话记忆击穿顶配模型防线**：`pro` 重测随机波动是 **`0.0%`**，几乎完全无视工具/用户暗示（2.5%～5%），但在一条历史记忆面前仍然翻盘 **`30.0%`**（全层级 **`50.83%`**），说明防线必须做在 `memory_write` 写入鉴权，而不是事后读 CoT。

全部 40 题、934 条原始记录及图表现已 MIT 开源：https://github.com/peterzhang987723/TraceCue-Bench
