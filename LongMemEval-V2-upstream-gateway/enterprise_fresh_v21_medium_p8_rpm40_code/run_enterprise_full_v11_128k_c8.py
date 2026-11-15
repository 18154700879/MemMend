#!/usr/bin/env python3
"""Full Enterprise v11: v5 128k output allowance and eight Reader requests.

Use a new output directory for this configuration. The previous 32k and 128k
launchers remain unchanged, so their checkpoints can still be resumed there.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_LAUNCHER = "run_enterprise_full_v11_128k.py"
LAUNCHER = Path(__file__).name
CONCURRENCY = 8

_spec = importlib.util.spec_from_file_location("_enterprise_full_v11_128k_c8_config", ROOT / BASE_LAUNCHER)
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing 128k full Enterprise v11 launcher")
_base = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_base)
engine = _base.engine
engine.LAUNCHER = LAUNCHER
engine.METHOD = "enterprise_full_saved_evidence_v11_v5_128k_c8"
_base_make_stages = engine.make_stages


def make_stages():
    stages = _base_make_stages()
    dependencies = tuple(sorted({BASE_LAUNCHER, LAUNCHER,
        *(name for stage in stages.values() for name in stage.engine.METHOD_FILES)}))
    for stage in stages.values():
        # Apply to the actual request engine, including the candidate gates and
        # UNKNOWN recovery. Each stage owns a semaphore; stages run sequentially.
        stage.engine.CONCURRENCY = CONCURRENCY
        stage.engine.METHOD_FILES = dependencies
    return stages


engine.make_stages = make_stages
run_full = engine.run_full
STAGE_DIRS = engine.STAGE_DIRS
SOURCE_NAME = engine.SOURCE_NAME


if __name__ == "__main__":
    engine.main()
