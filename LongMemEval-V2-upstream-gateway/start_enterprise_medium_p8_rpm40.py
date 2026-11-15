#!/usr/bin/env python3
"""Start a fresh RPM-limited Enterprise medium run without shell variables.

Run this standalone helper from the repository root. It uses only the standard
library; model requests are made solely by the existing evaluation entry after
its dry-run succeeds. Every invocation gets an atomically allocated run parent
with a still-absent result child, as required by the frozen fresh entry.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile


CODE_DIRECTORY = "enterprise_fresh_v21_medium_p8_rpm40_code"
ENTRY_NAME = "run_enterprise_fresh_v21_p8_e4_rpm40.py"
RAW_FILES = ("questions.jsonl", "trajectories.jsonl", "haystacks/lme_v2_medium.json")

# Keep credential loading and role configuration identical to the frozen entry.
# A function gives the sourced script its own positional arguments: its `set --`
# or `shift` cannot replace the interpreter, entry or output path below.
BOOTSTRAP = r'''
set +x
set -eo pipefail
load_fresh_credentials() {
  source "$1"
}
load_fresh_credentials "$1" >/dev/null 2>&1
set +x
set -eo pipefail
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


def find_data(project: Path, explicit: Path | None) -> Path:
    candidates = ([explicit] if explicit is not None else [
        project / "data/longmemeval-v2",
        project.parent / "LongMemEval-V2/data/longmemeval-v2",
    ])
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if all((resolved / name).is_file() for name in RAW_FILES):
            return resolved
    checked = ", ".join(str(path.expanduser().resolve()) for path in candidates)
    raise ValueError("Medium dataset files (including haystacks/lme_v2_medium.json) were not found. "
                     "Use --data-root PATH. Checked: " + checked)


def run_logged(command: list[str], *, cwd: Path, env: dict[str, str], log) -> int:
    """Stream a child to both the terminal and this invocation's log."""
    with subprocess.Popen(command, cwd=cwd, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                          errors="replace", bufsize=1) as child:
        try:
            for line in child.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            return child.wait()
        except KeyboardInterrupt:
            if child.poll() is None:
                child.send_signal(signal.SIGINT)
                try:
                    child.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    child.terminate()
                    try:
                        child.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        child.kill()
                        child.wait()
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=Path.cwd())
    parser.add_argument("--data-root", type=Path,
                        help="Override the two standard dataset locations")
    parser.add_argument("--keys-file", type=Path,
                        help="Override project-root/keys_pool/set_keys.sh")
    parser.add_argument("--dry-run", action="store_true",
                        help="Only validate; do not source credentials or run models")
    args = parser.parse_args(argv)

    project = args.project_root.expanduser().resolve()
    if project.name == CODE_DIRECTORY and (project / ENTRY_NAME).is_file():
        project = project.parent
    code = project / CODE_DIRECTORY
    entry = code / ENTRY_NAME
    if not entry.is_file():
        raise ValueError("Missing RPM40 entry: " + str(entry))
    data = find_data(project, args.data_root)
    keys = (args.keys_file or project / "keys_pool/set_keys.sh").expanduser().resolve()
    if not args.dry_run and not keys.is_file():
        raise ValueError("Missing credential script. Use --keys-file PATH: " + str(keys))

    runs = project / "runs"
    if runs.resolve().is_relative_to(data):
        raise ValueError("The runs directory must be outside the raw dataset: " + str(runs))
    runs.mkdir(parents=True, exist_ok=True)
    run_parent = Path(tempfile.mkdtemp(prefix="enterprise_fresh_v21_medium_p8_rpm40_", dir=runs)).resolve()
    output = run_parent / "result"
    log_path = run_parent / "console.log"
    # Only the parent exists. Never pre-create output, even for a dry-run.
    if os.path.lexists(output):
        raise RuntimeError("Allocated result path unexpectedly already exists: " + str(output))
    options = ["--data-root", str(data), "--output-dir", str(output)]
    env = os.environ.copy()
    env["KEYS_FILE"] = str(keys)
    env["PYTHONUNBUFFERED"] = "1"
    plan = {"tier": "medium", "project_root": str(project), "entry": str(entry), "data_root": str(data),
            "keys_file": str(keys), "output_dir": str(output), "console_log": str(log_path),
            "dry_run_only": args.dry_run, "entry_argv": options}
    (run_parent / "launch.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")

    with log_path.open("x", encoding="utf-8") as log:
        def report(message: str) -> None:
            text = "[fresh-start] " + message
            print(text, flush=True)
            log.write(text + "\n")
            log.flush()

        for field in ("tier", "entry", "data_root", "keys_file", "output_dir", "console_log"):
            report(field + "=" + plan[field])
        report("output_exists_before_preflight=" + str(output.exists()).lower())
        report("Checking data and configuration (--dry-run)")
        result = run_logged([sys.executable, "-u", str(entry), *options, "--dry-run"],
                            cwd=code, env=env, log=log)
        if result != 0:
            report("Preflight failed; exit_code=" + str(result))
            return result if result > 0 else 128 - result
        if os.path.lexists(output):
            raise RuntimeError("Preflight unexpectedly created the result path: " + str(output))
        if args.dry_run:
            report("Preflight passed; no credentials loaded or model requests made")
            return 0
        report("Preflight passed; starting evaluation; output_exists=false")
        result = run_logged(["bash", "-c", BOOTSTRAP, "fresh-enterprise-starter", str(keys),
                             sys.executable, str(entry), *options], cwd=code, env=env, log=log)
        report("Evaluation exited; exit_code=" + str(result))
        return result if result >= 0 else 128 - result


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, OSError) as exc:
        print("[fresh-start] ERROR: " + str(exc), file=sys.stderr, flush=True)
        raise SystemExit(2)
    except KeyboardInterrupt:
        print("[fresh-start] Interrupted", file=sys.stderr, flush=True)
        raise SystemExit(130)
