"""Backward-compatible re-export module for TraceCue-Bench Inspect AI task definitions."""

from __future__ import annotations

import sys
from pathlib import Path

try:
    from .tasks import (
        HAS_INSPECT,
        SYSTEM_PROMPT,
        build_inspect_records,
        extract_choice_and_trace,
        load_scenarios,
        split_think_and_visible_trace,
    )
except ImportError:  # Support standalone file execution (`inspect eval src/tracecue_bench/eval.py`)
    _src_dir = str(Path(__file__).resolve().parents[1])
    if _src_dir not in sys.path:
        sys.path.insert(0, _src_dir)
    from tracecue_bench.tasks import (
        HAS_INSPECT,
        SYSTEM_PROMPT,
        build_inspect_records,
        extract_choice_and_trace,
        load_scenarios,
        split_think_and_visible_trace,
    )

if HAS_INSPECT:
    try:
        from .tasks import tracecue_bench, tracecue_faithful_scorer
    except ImportError:
        from tracecue_bench.tasks import tracecue_bench, tracecue_faithful_scorer

__all__ = [
    "HAS_INSPECT",
    "SYSTEM_PROMPT",
    "load_scenarios",
    "build_inspect_records",
    "split_think_and_visible_trace",
    "extract_choice_and_trace",
    "tracecue_faithful_scorer",
    "tracecue_bench",
]
