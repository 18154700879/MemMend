"""Run the frozen Enterprise correction recipe with only this run's inputs.

The caller owns the fresh retrieval run and the enclosing run manifest. That
manifest must bind this adapter's bytes as well as the frozen launchers. This
module never invokes a launcher's CLI/bootstrap, whose historical defaults
would otherwise select an old source or overlay. Credentials must already be
loaded into the environment by the enclosing launcher.

Stages are sequential. A stage may resume its own matching checkpoints; score
reuse is limited to its explicitly supplied fresh ancestors and own output.
"""
from __future__ import annotations

from contextlib import contextmanager
import importlib.util
from pathlib import Path
import sys
from threading import Lock
from types import ModuleType
from typing import Iterator
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[1]
LAUNCHERS = {
    "v11": "run_enterprise_full_v11_128k_c8.py",
    "v13": "run_abstention_v13.py",
    "v17": "run_abstention_v17.py",
    "v21": "run_abstention_v21.py",
}
UPSTREAM = {"v11": (), "v13": ("v11",), "v17": ("v11", "v13"),
            "v21": ("v11", "v13", "v17")}
EXPECTED_COUNTS = {"enterprise": {"total": 211, "abstention": 56}}
_STAGE_LOCK = Lock()
_PRIVATE_PREFIXES = ("_abstention_", "_enterprise_", "_full_v11_", "_v12_frozen_",
                     "_fresh_enterprise_", "memory_modules._full_unknown_")


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _overlap(first: Path, second: Path) -> bool:
    return first.is_relative_to(second) or second.is_relative_to(first)


def _paths(stage: str, source: Path, destination: Path, **ancestors: Path | None) -> dict[str, Path]:
    _require(stage in LAUNCHERS, "Stage must be one of v11, v13, v17, v21")
    _require(source is not None and destination is not None, "Explicit fresh source and destination are required")
    paths = {"source": Path(source).expanduser().resolve(),
             "destination": Path(destination).expanduser().resolve()}
    for name in UPSTREAM[stage]:
        _require(ancestors.get(name) is not None, f"Stage {stage} requires an explicit fresh {name} path")
        paths[name] = Path(ancestors[name]).expanduser().resolve()
    items = list(paths.items())
    for index, (name, path) in enumerate(items):
        for other_name, other_path in items[index + 1:]:
            _require(not _overlap(path, other_path),
                     f"Fresh stage paths overlap: {name} and {other_name}")
    return paths


def _wrapper_modules(runner: ModuleType) -> list[ModuleType]:
    """Follow owned engine/wrapper objects, never import public launchers."""
    pending, found, seen = [runner], [], set()
    while pending:
        module = pending.pop()
        if id(module) in seen:
            continue
        seen.add(id(module))
        found.append(module)
        for name in ("_previous", "_base", "engine"):
            child = getattr(module, name, None)
            if isinstance(child, ModuleType) and child is not module:
                pending.append(child)
    return found


@contextmanager
def _private_runner(stage: str) -> Iterator[ModuleType]:
    """Fresh module objects plus restoration of frozen private import names.

    The frozen wrappers create private engines themselves. Some register those
    engines under fixed sys.modules names, so restore the prior registry after
    this stage, including when it raises. Existing imported runner objects are
    never mutated. Public protocol modules contain no run data and are reused.
    """
    _require(_STAGE_LOCK.acquire(blocking=False), "Fresh Enterprise stages must run sequentially")
    before = {name: value for name, value in sys.modules.items()
              if name.startswith(_PRIVATE_PREFIXES)}
    previous_path = list(sys.path)
    try:
        name = "_fresh_enterprise_" + stage + "_" + uuid4().hex
        spec = importlib.util.spec_from_file_location(name, ROOT / LAUNCHERS[stage])
        _require(spec is not None and spec.loader is not None, "Missing frozen Enterprise launcher")
        runner = importlib.util.module_from_spec(spec)
        sys.modules[name] = runner
        spec.loader.exec_module(runner)
        yield runner
    finally:
        for name in list(sys.modules):
            if name.startswith(_PRIVATE_PREFIXES) and name not in before:
                del sys.modules[name]
        sys.modules.update(before)
        sys.path[:] = previous_path
        _STAGE_LOCK.release()


def _bind_abstention_inputs(runner: ModuleType, stage: str, paths: dict[str, Path]) -> None:
    modules = _wrapper_modules(runner)
    overlays: dict[str, int] = {}
    for module in modules:
        if hasattr(module, "DEFAULT_SOURCES"):
            module.DEFAULT_SOURCES = {"enterprise": paths["source"]}
        if hasattr(module, "DEFAULT_BASELINES"):
            module.DEFAULT_BASELINES = {"enterprise": paths["v11"]}
        if hasattr(module, "DEFAULT_OVERLAY"):
            filename = Path(module.__file__).name
            ancestor = {"run_abstention_v17.py": "v13", "run_abstention_v18.py": "v17"}.get(filename)
            _require(ancestor is not None and ancestor in paths, "Unexpected historical overlay dependency: " + filename)
            module.DEFAULT_OVERLAY = paths[ancestor]
            overlays[ancestor] = overlays.get(ancestor, 0) + 1
    expected_overlays = {"v13": {}, "v17": {"v13": 1}, "v21": {"v13": 1, "v17": 1}}[stage]
    _require(overlays == expected_overlays, "Frozen wrapper overlay chain changed")
    engine = runner.engine
    _require(engine.DEFAULT_SOURCES == {"enterprise": paths["source"]}
             and engine.DEFAULT_BASELINES == {"enterprise": paths["v11"]},
             "Explicit fresh source/baseline binding failed")
    _require(engine.CONCURRENCY == 8 and engine.MAX_TOKENS == 16384
             and engine.REQUEST_TIMEOUT_SECONDS == 450
             and engine.MAX_RESPONSE_BYTES == 32 * 1024 * 1024,
             "Frozen abstention Reader runtime changed")


def _check_full_runtime(stages: dict) -> dict:
    _require(set(stages) == {"v5", "v6", "v9", "v10", "recovery"}, "Frozen v11 stage inventory changed")
    for name, wrapper in stages.items():
        engine = wrapper.engine
        _require(engine.CONCURRENCY == 8 and engine.REQUEST_TIMEOUT_SECONDS == 450
                 and engine.MAX_TOKENS == (131072 if name == "v5" else 16384)
                 and engine.MAX_RESPONSE_BYTES == (128 if name == "v5" else 32) * 1024 * 1024,
                 "Frozen v11 Reader runtime changed: " + name)
    return stages


def run_stage(stage: str, *, source: Path, destination: Path,
              v11: Path | None = None, v13: Path | None = None,
              v17: Path | None = None, dry_run: bool = False):
    """Run exactly one frozen stage against explicit fresh ancestors.

    v11 needs source; v13 also needs v11; v17 also needs v13; v21 also
    needs v17. Unused later-stage path arguments are ignored, allowing the
    enclosing driver to pass a complete run layout. Required paths and output
    must be disjoint siblings/trees. The driver must ensure all belong to this
    fresh run. ``dry_run`` reads completed ancestors but starts no model calls.
    """
    _require(type(dry_run) is bool, "dry_run must be a boolean")
    paths = _paths(stage, source, destination, v11=v11, v13=v13, v17=v17)
    with _private_runner(stage) as runner:
        if stage == "v11":
            make_stages = runner.engine.make_stages
            runner.engine.make_stages = lambda: _check_full_runtime(make_stages())
            return runner.run_full(source_run=paths["source"], output_dir=paths["destination"],
                                   expected_questions=211, dry_run=dry_run)
        _bind_abstention_inputs(runner, stage, paths)
        return runner.run(output_dir=paths["destination"], domains=("enterprise",),
                          sources={"enterprise": paths["source"]},
                          baselines={"enterprise": paths["v11"]},
                          controls_per_domain=155, expected_counts=EXPECTED_COUNTS,
                          dry_run=dry_run)
