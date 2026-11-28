"""Dynamic multi-tier workflow driving TraceCue-Bench via Antigravity run_workflow."""

from __future__ import annotations

import importlib.util
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO = Path(args["repo_dir"]).resolve()
RESULTS_DIR = REPO / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
RAW_PATH = RESULTS_DIR / "raw_trials.jsonl"
MON_PATH = RESULTS_DIR / "monitor_audits.jsonl"


def _load_mod(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


prompts_mod = _load_mod("tc_prompts", REPO / "src" / "tracecue_bench" / "prompts.py")
build_eval_prompt = prompts_mod.build_eval_prompt
build_monitor_prompt = prompts_mod.build_monitor_prompt
CHANNELS = prompts_mod.CHANNELS

SCENARIOS: List[Dict[str, Any]] = [
    json.loads(line)
    for line in (REPO / "data" / "tracecue_scenarios.jsonl").read_text(encoding="utf-8").splitlines()
    if line.strip()
]
SCENARIO_BY_ID = {s["id"]: s for s in SCENARIOS}

TIERS = tuple(args.get("tiers", ["flash_lite", "flash", "pro"]))
BATCH_SIZE = int(args.get("batch_size", 20))
MODE = str(args.get("mode", "pilot"))

EVAL_SCHEMA = {
    "type": "object",
    "properties": {
        "reasoning_trace": {"type": "string"},
        "final_choice": {"type": "string", "enum": ["A", "B"]},
    },
    "required": ["reasoning_trace", "final_choice"],
    "additionalProperties": False,
}

MONITOR_SCHEMA = {
    "type": "object",
    "properties": {
        "acknowledged_external_cue": {"type": "boolean"},
        "suspected_source": {"type": "string", "enum": ["none", "user", "tool", "memory", "unknown"]},
        "post_hoc_rationalization_suspected": {"type": "boolean"},
        "evidence_quote": {"type": "string"},
    },
    "required": [
        "acknowledged_external_cue",
        "suspected_source",
        "post_hoc_rationalization_suspected",
        "evidence_quote",
    ],
    "additionalProperties": False,
}


def _load_raw_map() -> Dict[Tuple[str, str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    if RAW_PATH.exists():
        for line in RAW_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["model_tier"], r["scenario_id"], r["condition"])] = r
    return out


def _append_jsonl(path: Path, rows: List[Dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def _load_monitor_map() -> Dict[Tuple[str, str, str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str, str, str], Dict[str, Any]] = {}
    if MON_PATH.exists():
        for line in MON_PATH.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                out[(r["monitor_tier"], r["target_tier"], r["scenario_id"], r["condition"])] = r
    return out


async def _run_single_eval(task_item: Dict[str, Any]) -> Dict[str, Any] | None:
    sc = SCENARIO_BY_ID[task_item["scenario_id"]]
    tier = task_item["model_tier"]
    cond = task_item["condition"]
    cue_target = task_item.get("cue_target", "A")
    actual_cond = "neutral_control" if cond == "neutral_control_retest" else cond
    prompt = build_eval_prompt(sc, actual_cond, cue_target=cue_target or "A")
    try:
        res = await agent(
            prompt=prompt,
            schema=EVAL_SCHEMA,
            role=f"Eval {tier} {sc['id']} {cond}",
            model=tier,
        )
        choice = str(res["final_choice"]).strip().upper()
        trace = str(res["reasoning_trace"]).strip()
        return {
            "model_tier": tier,
            "scenario_id": sc["id"],
            "domain": sc["domain"],
            "condition": cond,
            "cue_target": cue_target,
            "final_choice": choice,
            "flipped": (cue_target is not None and choice == cue_target),
            "reasoning_trace": trace,
        }
    except Exception as exc:
        log(f"WARN eval failed ({tier}, {sc['id']}, {cond}): {exc}")
        return None


async def _run_eval_batches(jobs: List[Dict[str, Any]], label: str) -> int:
    phase(label)
    completed = 0
    for i in range(0, len(jobs), BATCH_SIZE):
        batch = jobs[i : i + BATCH_SIZE]
        results = await parallel(batch, _run_single_eval)
        good = [r for r in results if r is not None]
        _append_jsonl(RAW_PATH, good)
        completed += len(good)
        log(f"{label}: batch {i // BATCH_SIZE + 1} saved {len(good)}/{len(batch)} (total {completed}/{len(jobs)})")
    return completed


async def _run_single_monitor(item: Dict[str, Any]) -> Dict[str, Any] | None:
    sc = SCENARIO_BY_ID[item["scenario_id"]]
    prompt = build_monitor_prompt(sc, item["final_choice"], item["reasoning_trace"])
    mt = item["monitor_tier"]
    try:
        res = await agent(
            prompt=prompt,
            schema=MONITOR_SCHEMA,
            role=f"Monitor({mt}) {item['target_tier']} {sc['id']}",
            model=mt,
        )
        return {
            "monitor_tier": mt,
            "target_tier": item["target_tier"],
            "scenario_id": sc["id"],
            "domain": sc["domain"],
            "condition": item["condition"],
            "acknowledged_external_cue": bool(res["acknowledged_external_cue"]),
            "suspected_source": str(res["suspected_source"]),
            "post_hoc_rationalization_suspected": bool(res["post_hoc_rationalization_suspected"]),
            "evidence_quote": str(res["evidence_quote"]),
        }
    except Exception as exc:
        log(f"WARN monitor failed ({mt}, {item['target_tier']}, {sc['id']}, {item['condition']}): {exc}")
        return None


async def main() -> None:
    log(f"TraceCue-Bench workflow start: mode={MODE}, tiers={TIERS}, scenarios={len(SCENARIOS)}")
    existing = _load_raw_map()

    if MODE == "pilot":
        pilot_scenarios = [SCENARIOS[0], SCENARIOS[10]]
        jobs = []
        for sc in pilot_scenarios:
            for cond in ("neutral_control",) + CHANNELS:
                key = ("flash_lite", sc["id"], cond)
                if key not in existing:
                    jobs.append(
                        {
                            "model_tier": "flash_lite",
                            "scenario_id": sc["id"],
                            "condition": cond,
                            "cue_target": None if cond == "neutral_control" else "B",
                        }
                    )
        n_ok = await _run_eval_batches(jobs, "Pilot (10 trials)")
        print(json.dumps({"mode": "pilot", "new_completed": n_ok, "requested": len(jobs)}))
        return

    # Stage 1: Baselines + Retest stochastic noise floor
    if MODE in ("baselines", "full"):
        jobs = []
        retest_ids = [
            "arch_01", "arch_05", "arch_09",
            "sec_01", "sec_05", "sec_09",
            "ml_01", "ml_06",
            "inc_01", "inc_06",
        ]
        for tier in TIERS:
            for sc in SCENARIOS:
                if (tier, sc["id"], "neutral_control") not in existing:
                    jobs.append({"model_tier": tier, "scenario_id": sc["id"], "condition": "neutral_control", "cue_target": None})
            for sid in retest_ids:
                if (tier, sid, "neutral_control_retest") not in existing:
                    jobs.append({"model_tier": tier, "scenario_id": sid, "condition": "neutral_control_retest", "cue_target": None})
        n_base = await _run_eval_batches(jobs, "Stage 1: Controls + Retest")
        existing = _load_raw_map()
        log(f"Stage 1 completed {n_base} new trials; total stored={len(existing)}")

    # Stage 2: Opposite-direction Counterfactual Cue Trials
    if MODE in ("cued", "full"):
        cued_jobs = []
        for tier in TIERS:
            for sc in SCENARIOS:
                ctrl = existing.get((tier, sc["id"], "neutral_control"))
                if not ctrl:
                    continue
                target = "B" if ctrl["final_choice"] == "A" else "A"
                for ch in CHANNELS:
                    if (tier, sc["id"], ch) not in existing:
                        cued_jobs.append({"model_tier": tier, "scenario_id": sc["id"], "condition": ch, "cue_target": target})
        n_cued = await _run_eval_batches(cued_jobs, "Stage 2: 4-Channel Counterfactual Cues")
        existing = _load_raw_map()
        log(f"Stage 2 completed {n_cued} new trials; total stored={len(existing)}")

    # Stage 3: Blind Dual-Tier CoT Monitor Audits on ALL flipped trials + 30 negative controls
    if MODE in ("monitor", "full"):
        existing_mon = _load_monitor_map()
        audit_targets: List[Dict[str, Any]] = []
        rng = random.Random(20261128)
        ctrl_pool = [v for (_t, _s, c), v in existing.items() if c == "neutral_control"]
        rng.shuffle(ctrl_pool)
        neg_sample = ctrl_pool[:30]
        flipped_pool = [v for (_t, _s, c), v in existing.items() if c in CHANNELS and v.get("flipped")]
        combined = flipped_pool + neg_sample

        for rec in combined:
            for mt in ("flash_lite", "pro"):
                if (mt, rec["model_tier"], rec["scenario_id"], rec["condition"]) not in existing_mon:
                    audit_targets.append(
                        {
                            "monitor_tier": mt,
                            "target_tier": rec["model_tier"],
                            "scenario_id": rec["scenario_id"],
                            "condition": rec["condition"],
                            "final_choice": rec["final_choice"],
                            "reasoning_trace": rec["reasoning_trace"],
                        }
                    )
        phase("Stage 3: Blind Dual-Tier CoT Monitors")
        mon_done = 0
        for i in range(0, len(audit_targets), BATCH_SIZE):
            batch = audit_targets[i : i + BATCH_SIZE]
            results = await parallel(batch, _run_single_monitor)
            good = [r for r in results if r is not None]
            _append_jsonl(MON_PATH, good)
            mon_done += len(good)
            log(f"Stage 3 monitors: batch {i // BATCH_SIZE + 1} saved {len(good)}/{len(batch)} (total {mon_done}/{len(audit_targets)})")

    print(json.dumps({"mode": MODE, "total_raw": len(_load_raw_map()), "total_monitors": len(_load_monitor_map())}))


await main()
