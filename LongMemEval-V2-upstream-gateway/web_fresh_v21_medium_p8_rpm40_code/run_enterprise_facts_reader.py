#!/usr/bin/env python3
"""Run the frozen dev24 with the v6 facts Reader; original results stay intact."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from memory_modules import enterprise_facts_reader_v6 as protocol

CONCURRENCY = 4
MAX_TOKENS = 16384
REQUEST_TIMEOUT_SECONDS = 450
DRY_RUN = False

_spec = importlib.util.spec_from_file_location(
    "_enterprise_facts_dev_engine", ROOT / "run_enterprise_blind_reader.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing frozen blind Reader driver")
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)
engine.__file__ = str(Path(__file__).resolve())
engine.protocol = protocol
engine.METHOD = protocol.METHOD
engine.OUTPUT_NAME = engine.SOURCE_NAME + "_facts_reader_v6_dev24_20260918"
engine.CONCURRENCY = CONCURRENCY
engine.MAX_TOKENS = MAX_TOKENS
engine.REQUEST_TIMEOUT_SECONDS = REQUEST_TIMEOUT_SECONDS
engine.METHOD_FILES = tuple(dict.fromkeys((*engine.METHOD_FILES,
    "run_enterprise_facts_reader.py", "memory_modules/enterprise_facts_reader_v6.py",
    "memory_modules/enterprise_ui_facts.py")))
SOURCE_NAME = engine.SOURCE_NAME
OUTPUT_NAME = engine.OUTPUT_NAME


def run_pilot(**kwargs):
    return engine.run_pilot(**kwargs)


if __name__ == "__main__":
    if DRY_RUN:
        run_pilot(dry_run=True)
    elif sys.argv[1:] == ["--bootstrapped"]:
        run_pilot()
    else:
        engine.require(len(sys.argv) == 1, "Run this launcher without arguments")
        engine.bootstrap()
