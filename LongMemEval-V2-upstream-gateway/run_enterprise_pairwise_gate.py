#!/usr/bin/env python3
"""Run v9 anonymous pairwise selection on frozen v6 dev24 candidates.

The private v8 engine retains generation integrity checks, locks, paired scoring
and separate generation/gate costs. Existing drivers are never reconfigured.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_modules import enterprise_pairwise_gate_v9 as protocol

CONCURRENCY = 4
MAX_TOKENS = 16384
REQUEST_TIMEOUT_SECONDS = 450
READER_SCOPE = "blinded_pairwise_gate"
DRY_RUN = False

_spec = importlib.util.spec_from_file_location(
    "_enterprise_pairwise_gate_dev_engine", ROOT / "run_enterprise_candidate_gate.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing frozen candidate gate driver")
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)
engine.__file__ = str(Path(__file__).resolve())
engine.protocol = protocol
engine.METHOD = protocol.METHOD
engine.READER_SCOPE = READER_SCOPE
engine.OUTPUT_NAME = engine.SOURCE_NAME + "_pairwise_gate_v9_dev24_20260918"
engine.GENERATION_NAME = engine.SOURCE_NAME + "_facts_reader_v6_dev24_20260918"
engine.CONCURRENCY = CONCURRENCY
engine.MAX_TOKENS = MAX_TOKENS
engine.REQUEST_TIMEOUT_SECONDS = REQUEST_TIMEOUT_SECONDS
engine.METHOD_FILES = tuple(dict.fromkeys((*engine.METHOD_FILES,
    "run_enterprise_candidate_gate.py", "run_enterprise_pairwise_gate.py",
    "memory_modules/enterprise_pairwise_gate_v9.py")))

SOURCE_NAME = engine.SOURCE_NAME
OUTPUT_NAME = engine.OUTPUT_NAME
GENERATION_NAME = engine.GENERATION_NAME
METHOD = engine.METHOD


def run_pilot(*, run_dir=None, generation_dir=None, output_dir=None,
              dry_run=False, selection=None):
    return engine.run_pilot(run_dir=run_dir, generation_dir=generation_dir,
        output_dir=output_dir, dry_run=dry_run, selection=selection)


if __name__ == "__main__":
    if DRY_RUN:
        run_pilot(dry_run=True)
    elif sys.argv[1:] == ["--bootstrapped"]:
        run_pilot()
    else:
        engine.require(len(sys.argv) == 1, "Run this launcher without arguments")
        engine.bootstrap()
