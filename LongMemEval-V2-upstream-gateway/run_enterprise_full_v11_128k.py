#!/usr/bin/env python3
"""Full Enterprise v11 with a 128k output allowance for the v5 Reader.

Use a NEW output directory. The original full-v11 launcher and its in-progress
32k checkpoints remain unchanged. Later Reader stages retain their 16k budget.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE_LAUNCHER = "run_enterprise_full_v11.py"
LAUNCHER = Path(__file__).name
V5_MAX_TOKENS = 131072
V5_MAX_RESPONSE_BYTES = 128 * 1024 * 1024

_spec = importlib.util.spec_from_file_location("_enterprise_full_v11_128k_engine", ROOT / BASE_LAUNCHER)
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing original full Enterprise v11 launcher")
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)
engine.LAUNCHER = LAUNCHER
engine.METHOD = "enterprise_full_saved_evidence_v11_v5_128k"
_base_make_stages = engine.make_stages


def make_stages():
    stages = _base_make_stages()
    dependencies = tuple(sorted({BASE_LAUNCHER, LAUNCHER,
        *(name for stage in stages.values() for name in stage.engine.METHOD_FILES)}))
    for stage in stages.values():
        stage.engine.METHOD_FILES = dependencies
    stages["v5"].engine.MAX_TOKENS = V5_MAX_TOKENS
    # SSE bytes include framing/metadata as well as generated text. Keep the
    # same bytes/token allowance as the original 32k / 32MiB configuration.
    stages["v5"].engine.MAX_RESPONSE_BYTES = V5_MAX_RESPONSE_BYTES
    return stages


engine.make_stages = make_stages
run_full = engine.run_full
STAGE_DIRS = engine.STAGE_DIRS
SOURCE_NAME = engine.SOURCE_NAME


if __name__ == "__main__":
    engine.main()
