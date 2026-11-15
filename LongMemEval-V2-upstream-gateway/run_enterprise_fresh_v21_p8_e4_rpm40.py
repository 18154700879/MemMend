#!/usr/bin/env python3
"""Fresh Enterprise with eight retrieval workers and paced per-key requests.

The five configured independent app keys each have a reported 50 RPM quota.
Use 40 RPM per key (200 aggregate), smooth dispatch and shared 429 cooldown.
Keep the existing four-batch embedding adapter and eight-request Reader.
"""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
EXPECTED_KEYS = 5
PER_KEY_RPM = 40
INITIAL_COOLDOWN_SECONDS = 60

_spec = importlib.util.spec_from_file_location("_fresh_enterprise_p8_rate_base", ROOT / "run_enterprise_fresh_v21_p32_e4.py")
if _spec is None or _spec.loader is None:
    raise RuntimeError("Missing frozen parallel-embedding Enterprise entry")
_previous = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_previous)
_previous.PROMPT_WORKERS = 8
engine = _previous.engine
engine.METHOD = engine.METHOD.removesuffix("_p32_e4") + "_p8_e4_rpm40"
_base_retrieval_policy = _previous.retrieval_policy
_base_run_source = _previous.run_source


def retrieval_policy():
    return {**_base_retrieval_policy(),
        "gateway_rpm_quota": "user_reported_50_per_independent_app_key",
        "client_rpm_limiter": "smooth_per_key_and_aggregate_http_attempts",
        "rate_limit": {"model": "gpt-5.4-mini", "expected_distinct_keys": EXPECTED_KEYS,
            "reported_gateway_rpm_per_key": 50, "configured_rpm_per_key": PER_KEY_RPM,
            "configured_aggregate_rpm": EXPECTED_KEYS * PER_KEY_RPM,
            "initial_cooldown_seconds": INITIAL_COOLDOWN_SECONDS,
            "sdk_retries_use_same_limiter": True,
            "on_429": "shared_minimum_60_second_cooldown_and_longer_retry_after",
            "exhausted_service_failure": "stop_before_prompt_checkpoint_and_reader"}}


def run_source(argv):
    from evaluation import fresh_retrieval_failure_gate, fresh_retrieval_rate_limit
    source = Path(argv[argv.index("--output-dir") + 1])
    guard = fresh_retrieval_rate_limit.install(
        log_path=source / "retrieval_rate_limit.jsonl",
        keys_env="RETRIEVAL_AGENT_API_KEYS", single_env="RETRIEVAL_AGENT_API_KEY",
        per_key_rpm=PER_KEY_RPM, expected_key_count=EXPECTED_KEYS,
        initial_cooldown_seconds=INITIAL_COOLDOWN_SECONDS)
    restore_gate = None
    try:
        restore_gate = fresh_retrieval_failure_gate.install(on_failure=guard.stop_event.set)
        engine.write_json(source / "retrieval_rate_policy.json", guard.policy())
        print("[retrieval-rate] 8 question workers; 5 keys x 40 RPM = 200 RPM; "
              "initial cooldown 60s; exhausted service failures stop this run", flush=True)
        return _base_run_source(argv)
    finally:
        try:
            if restore_gate is not None:
                restore_gate()
        finally:
            guard.restore()
            engine.write_json(source / "retrieval_rate_summary.json", guard.summary())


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
    raise SystemExit(subprocess.run(["bash", "-c", command, "fresh-enterprise-p8-rpm40", str(keys),
        sys.executable, str(Path(__file__).resolve()), *argv], cwd=ROOT).returncode)


_previous.retrieval_policy = retrieval_policy
engine.run_source = run_source
engine.bootstrap = bootstrap
source_argv = engine.source_argv
run = engine.run


def main():
    print(json.dumps({"retrieval_parallelism": retrieval_policy()}, indent=2), flush=True)
    engine.main()


if __name__ == "__main__":
    main()
