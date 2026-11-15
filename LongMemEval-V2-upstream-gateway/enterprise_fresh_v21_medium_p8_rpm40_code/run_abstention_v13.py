#!/usr/bin/env python3
"""Optional saved-state comparisons over frozen v11 answers, using the v12 runner.

The private engine keeps the compatibility filename ``v12_manifest.json`` in a
new output directory; its method and dependency identity belong to v13.
Default cohort/runtime flags are inherited. For the full Enterprise cohort use
``--domains enterprise --controls-per-domain 155``; the v13 protocol skips jobs
without reliable state pairs. Ordinary-question results remain diagnostic.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
BASE_LAUNCHER = "run_abstention_v12.py"
LAUNCHER = Path(__file__).name
EXTENSION_METHOD_FILES = (BASE_LAUNCHER, LAUNCHER,
    "memory_modules/abstention_evidence_v13.py", "memory_modules/abstention_state_index.py")

_spec = importlib.util.spec_from_file_location("_abstention_v13_private_runner", ROOT / BASE_LAUNCHER)
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing frozen v12 runner")
engine = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = engine
_spec.loader.exec_module(engine)

from memory_modules import abstention_evidence_v13 as protocol

METHOD = protocol.METHOD
engine.protocol = protocol
engine.METHOD = METHOD
engine.LAUNCHER = LAUNCHER
_BaseFrozenInput = engine.FrozenInput
_base_run_phase = engine.run_phase


class FrozenInput(_BaseFrozenInput):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        additional = {name: engine.file_sha256(ROOT / name) for name in EXTENSION_METHOD_FILES}
        self.method_hashes.update(additional)
        self.identity["extension_method_sha256"] = additional


async def run_phase(phase, inputs, jobs, destination, fingerprint):
    results = await _base_run_phase(phase, inputs, jobs, destination, fingerprint)
    if phase == "generation":
        engine.require(set(results) == set(jobs), "v13 generation results do not match the jobs")
        for key, job in jobs.items():
            result = results[key]
            # This executes equally for fresh calls and completed checkpoints.
            # Neither scores nor parser side effects determine selector input.
            job["v13_generation_result"] = {"status": result["status"], "answer": result.get("answer")}
    return results


engine.FrozenInput = FrozenInput
engine.run_phase = run_phase
run = engine.run
main = engine.main
bootstrap = engine.bootstrap


if __name__ == "__main__":
    main()
