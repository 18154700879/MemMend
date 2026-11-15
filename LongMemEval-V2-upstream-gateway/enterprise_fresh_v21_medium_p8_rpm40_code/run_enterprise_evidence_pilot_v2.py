#!/usr/bin/env python3
"""Run the second Enterprise pilot with unchanged evidence and transport policy.

The original driver is loaded into an independent namespace. Both the frozen
driver and this configuration participate in the new run's identity.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_modules import enterprise_evidence_pilot_v2 as protocol

CONCURRENCY = 4
MAX_TOKENS = 20000
REQUEST_TIMEOUT_SECONDS = 450
DRY_RUN = False

_spec = importlib.util.spec_from_file_location(
    "_enterprise_evidence_pilot_v2_engine", ROOT / "run_enterprise_evidence_pilot.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing original Enterprise pilot driver")
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)
# The driver resolves its bootstrap target and launcher hash at call time.
engine.__file__ = str(Path(__file__).resolve())
engine.protocol = protocol
engine.METHOD = protocol.METHOD
engine.OUTPUT_NAME = engine.SOURCE_NAME + "_evidence_pilot_v2_dev24_20260917"
engine.CONCURRENCY = CONCURRENCY
engine.MAX_TOKENS = MAX_TOKENS
engine.REQUEST_TIMEOUT_SECONDS = REQUEST_TIMEOUT_SECONDS
engine.METHOD_FILES = tuple(dict.fromkeys((*engine.METHOD_FILES,
    "run_enterprise_evidence_pilot.py", "run_enterprise_evidence_pilot_v2.py",
    "memory_modules/enterprise_evidence_pilot_v2.py")))
SOURCE_NAME = engine.SOURCE_NAME
OUTPUT_NAME = engine.OUTPUT_NAME
run_pilot = engine.run_pilot


if __name__ == "__main__":
    if DRY_RUN:
        run_pilot(dry_run=True)
    elif sys.argv[1:] == ["--bootstrapped"]:
        run_pilot()
    else:
        engine.require(len(sys.argv) == 1, "Run this launcher without arguments")
        engine.bootstrap()
