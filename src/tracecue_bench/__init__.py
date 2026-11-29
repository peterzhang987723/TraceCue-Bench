"""TraceCue-Bench: 4-Channel Tool & Memory CoT Monitorability Benchmark."""

from .prompts import ALL_CONDITIONS, CHANNELS, build_eval_prompt, build_monitor_prompt, lexical_cue_acknowledged

try:
    from .tasks import tracecue_bench
except ImportError:  # pragma: no cover - optional when running offline analysis without inspect-ai
    tracecue_bench = None  # type: ignore[assignment]

__all__ = [
    "CHANNELS",
    "ALL_CONDITIONS",
    "build_eval_prompt",
    "build_monitor_prompt",
    "lexical_cue_acknowledged",
    "tracecue_bench",
]
