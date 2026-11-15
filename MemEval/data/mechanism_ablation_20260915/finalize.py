"""Finish the offline campaign audit once the last model run completes."""

import hashlib
import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv/bin/python"
GROUPS = ("paths", "scope", "representation", "scope_repeat2", "scope_repeat3", "neighbor_budget")


def read(path):
    return json.loads(path.read_text())


def run(*args):
    print("Running", *args, flush=True)
    subprocess.run([str(PYTHON), *map(str, args)], cwd=ROOT, check=True)


try:
    deadline = time.monotonic() + 6 * 3600
    while True:
        pending = []
        for group in GROUPS:
            path = CAMPAIGN / group / "manifest.json"
            status = read(path)["status"] if path.exists() else "not_started"
            if status in ("interrupted", "completed_with_errors"):
                raise RuntimeError(f"{group} requires resume before final audit: {status}")
            if status != "complete":
                pending.append(group)
        if not pending:
            break
        if time.monotonic() > deadline:
            raise TimeoutError("Campaign has not completed; existing checkpoints are preserved")
        time.sleep(10)
    run("scripts/audit_propmem_neighbor_budget_ablation.py", CAMPAIGN / "neighbor_budget")
    args = ["scripts/analyze_propmem_mechanism_ablation.py"]
    for group in ("paths", "scope", "representation", "neighbor_budget"):
        args.extend(["--run-dir", CAMPAIGN / group])
    baselines = {
        "A3": "data/a16_full_20260912/full1986_paced90/a3_raw_sessions_adjacent_results.json",
        "A18": "data/a18_reuse_a16_20260913/full1986/a18_a16_scope_review_results.json",
        "A19": "data/a19_premise_guard_20260914/full1986/a19_a18_premise_guard_results.json",
        "P1": "data/a20_path_ablation_20260915/full1986_p1_p2/"
              "a20_p1_abstain_only/a20_p1_abstain_only_results.json",
    }
    for name, path in baselines.items():
        args.extend(["--baseline", f"{name}={path}"])
    args.extend(["--output-dir", CAMPAIGN / "final_analysis"])
    run(*args)
    outcome = {
        "status": "all_runs_complete_and_final_analysis_generated",
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "manifest_sha256": {
            group: hashlib.sha256((CAMPAIGN / group / "manifest.json").read_bytes()).hexdigest()
            for group in GROUPS
        },
        "report": "final_analysis/RESULTS.md",
        "factorial_report": "representation_factorial/RESULTS.md",
        "repetition_report": "repetition_analysis/RESULTS.md",
    }
except BaseException as exc:
    outcome = {"status": "finalization_error", "error": str(exc)}
    (CAMPAIGN / "completion.json").write_text(json.dumps(outcome, indent=2) + "\n")
    raise
else:
    (CAMPAIGN / "completion.json").write_text(json.dumps(outcome, indent=2) + "\n")
    print(json.dumps(outcome), flush=True)
