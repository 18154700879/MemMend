#!/usr/bin/env python3
"""Fresh Enterprise v21 with 32 retrieval workers and parallel embedding batches.

Install in a separate code directory if the original run is still active: that
run binds the entire implementation inventory, including newly added scripts.
Reader concurrency, budgets, evidence and the stratified correction recipe are
unchanged. This entry starts a new run and has no resume mode.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
PROMPT_WORKERS = 32

_spec = importlib.util.spec_from_file_location("_fresh_enterprise_p32_e4_base", ROOT / "run_enterprise_fresh_v21.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing frozen fresh Enterprise entry")
engine = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(engine)
engine.METHOD += "_p32_e4"
_source_argv = engine.source_argv
_run_source = engine.run_source


def source_argv(data_root, output_dir):
    argv = _source_argv(data_root, output_dir)
    option = "--prompt-build-max-workers"
    engine.require(argv.count(option) == 1, "Unexpected retrieval worker argument inventory")
    position = argv.index(option) + 1
    engine.require(argv[position] == "8", "Frozen retrieval worker default changed")
    engine.require(argv[argv.index("--c-v2-prefilter-batch-size") + 1] == "8",
                   "Frozen embedding batch size changed")
    argv[position] = str(PROMPT_WORKERS)
    return argv


def retrieval_policy():
    from evaluation import fresh_embedding_parallel
    return {"retrieval_model": "gpt-5.4-mini", "prompt_build_max_workers": PROMPT_WORKERS,
            "previous_prompt_build_max_workers": 8,
            "embedding": fresh_embedding_parallel.runtime_policy(),
            "reader_max_concurrent_requests": 8,
            "client_rpm_limiter": None, "gateway_rpm_quota": "not_known_by_client"}


def run_source(argv):
    from evaluation import fresh_embedding_parallel
    source = Path(argv[argv.index("--output-dir") + 1])
    # This receipt is bound by the source stage's artifact hashes. It is not an
    # input to the model or to any frozen downstream correction stage.
    engine.write_json(source / "retrieval_runtime_policy.json", retrieval_policy())
    restore = fresh_embedding_parallel.install()
    try:
        return _run_source(argv)
    finally:
        restore()


def bootstrap(argv):
    keys = Path(os.environ.get("KEYS_FILE", ROOT / "keys_pool/set_keys.sh")).expanduser().resolve()
    engine.require(keys.is_file(), "Set KEYS_FILE to the existing credential script")
    command = r'''
set +x
set -eo pipefail
source "$1" >/dev/null 2>&1
set +x
set +u
for role in READER RETRIEVAL_AGENT EVALUATOR EMBEDDING; do
  plural="${role}_API_KEYS"; singular="${role}_API_KEY"
  export "$plural=${!plural:-${OPENAI_API_KEYS:-}}"
  export "$singular=${!singular:-${OPENAI_API_KEY:-}}"
done
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export LME_EMBEDDING_MODEL=userprofile_gotchas
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy LME_EMBEDDING_TOKENIZER
exec "$2" -u "$3" --bootstrapped "${@:4}"
'''
    raise SystemExit(subprocess.run(["bash", "-c", command, "fresh-enterprise-p32-e4", str(keys),
        sys.executable, str(Path(__file__).resolve()), *argv], cwd=ROOT).returncode)


engine.source_argv = source_argv
engine.run_source = run_source
engine.bootstrap = bootstrap
run = engine.run


def main():
    print(json.dumps({"retrieval_parallelism": retrieval_policy()}, indent=2), flush=True)
    engine.main()


if __name__ == "__main__":
    main()
