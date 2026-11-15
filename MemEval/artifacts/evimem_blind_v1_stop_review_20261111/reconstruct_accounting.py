"""Read only V1 physical/accounting metadata; never inspect answer judgments."""

import fcntl
import hashlib
import json
from collections import Counter
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "artifacts/evimem_edit_blind_audit_20261111"
OUTPUT = Path(__file__).resolve().parent
COUNTS = ("input_tokens", "output_tokens", "reasoning_tokens")
files = {}


def digest(value):
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode()).hexdigest()


def read(path, record=True):
    payload = path.read_bytes()
    files[str(path.relative_to(SOURCE))] = hashlib.sha256(payload).hexdigest()
    row = json.loads(payload)
    if record:
        assert row["record_sha256"] == digest({
            k: v for k, v in row.items() if k != "record_sha256"
        })
    assert not ({"judgment", "assessments", "response", "choices"} & set(row))
    return row


def usage(rows):
    known = all(row["usage"]["usage_complete"] for row in rows)
    observed = {key: sum(row["usage"][key] for row in rows) for key in COUNTS}
    return {"calls": len(rows), "usage_complete": known,
            **{key: value if known else None for key, value in observed.items()},
            "observed_partial_token_sums": observed,
            "requests_without_complete_usage": sum(
                not row["usage"]["usage_complete"] for row in rows),
            "physical_statuses": dict(Counter(row["status"] for row in rows))}


with ExitStack() as stack:
    for name in (".audit.lock", ".blind_schema_recovery.lock"):
        lock = stack.enter_context((SOURCE / name).open("r"))
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
    attachment = read(SOURCE / "attachment.json", record=False)
    identity = attachment["identity_sha256"]
    physical = {}
    for path in sorted((SOURCE / "physical_traces").rglob("*.json")):
        row = read(path)
        aid = row["attempt_id"]
        assert aid not in physical and row["identity_sha256"] == identity
        assert row["model"] == "gpt-5.2" and row["reasoning_effort"] == "none"
        assert row["max_output_tokens"] == 4096
        assert row["metadata"]["stage"] in {"BLIND_AUDIT/attempt_1", "BLIND_AUDIT/attempt_2"}
        assert path.stem == aid
        physical[aid] = row
    added, events = set(), []
    first_declaration = None
    for path in sorted((SOURCE / "blind_schema_recovery_v1").glob("*/plan.json")):
        plan, status = read(path), read(path.parent / "status.json")
        plan_sha = files[str(path.relative_to(SOURCE))]
        first_declaration = min(first_declaration or plan["created_at"], plan["created_at"])
        key = plan["identity"]["cache_key_sha256"]
        initial = set(plan["initial_physical_attempt_ids"])
        current = {aid for aid, row in physical.items() if row["cache_key_sha256"] == key}
        delta = current - initial
        assert initial <= current and 0 < len(delta) <= 5
        assert status["plan_sha256"] == plan_sha
        assert status["status"] in {"recovered", "exhausted"}
        assert set(status["current_physical_attempt_ids"]) == current
        assert status["additional_physical_attempts"] == len(delta)
        assert not (added & delta)
        observed = set(initial)
        result_ids = set()
        paths = sorted((path.parent / "attempts").glob("*.intent.json"))
        for ordinal, intent_path in enumerate(paths, 1):
            intent = read(intent_path)
            result = read(intent_path.with_name(intent_path.name.replace(".intent.", ".result.")))
            assert intent["ordinal"] == result["ordinal"] == ordinal
            assert intent["plan_sha256"] == result["plan_sha256"] == plan_sha
            assert set(intent["before_physical_attempt_ids"]) == observed
            step = set(result["physical_attempt_ids"])
            assert len(step) == 1 and not (step & observed)
            observed |= step
            result_ids |= step
        assert observed == current and result_ids == delta
        for relative, sha in plan["initial_physical_sha256"].items():
            assert files[relative] == sha
        events.append({"cache_key_sha256": key, "status": status["status"],
                       "additional_calls": len(delta), "physical_attempt_ids": sorted(delta)})
        added |= delta
    old = set(physical) - added
    assert len(physical) == 560 and len(added) == 37 and len(old) == 523
    assert all(physical[aid]["recorded_at"] < first_declaration for aid in old)
    assert all(physical[aid]["recorded_at"] >= first_declaration for aid in added)
    for relative, sha in files.items():
        assert hashlib.sha256((SOURCE / relative).read_bytes()).hexdigest() == sha
    report = {
        "status": "verified_accounting_only", "created_at": datetime.now(timezone.utc).isoformat(),
        "source": str(SOURCE), "scope": "Physical metadata and recovery ledgers only; no raw responses, checkpoints, scores or outcome aggregates inspected.",
        "safe_stop": {"mechanism": "Read-only existing .audit.lock opened; exclusive nonblocking acquisition at next packet boundary; no process signal and no file or lock bytes written.",
                      "acquired_at": "2026-11-11T11:25:25.211277+00:00",
                      "released_at": "2026-11-11T11:25:50.220196+00:00",
                      "wait_seconds": 31.168, "hold_seconds": 25,
                      "auxiliary_process_exit_code": 0,
                      "timestamp_evidence": "Direct tool output from safe-stop process, recorded contemporaneously in coverage_review agent turn; timestamps are not inferred from metadata."},
        "first_recovery_declaration": first_declaration,
        "last_physical_recorded_at": max(row["recorded_at"] for row in physical.values()),
        "before_bounded_recovery": usage([physical[aid] for aid in sorted(old)]),
        "bounded_recovery_additional": usage([physical[aid] for aid in sorted(added)]),
        "all_old_physical": usage(list(physical.values())),
        "recovery_final_statuses": dict(Counter(row["status"] for row in events)),
        "events": events, "files_sha256": files,
        "limitations": ["This accounts for recorded physical calls only; it is not a completed V1 judgment or outcome audit.", "Transport errors with missing usage remain unknown and are not assigned zero total cost."]}
    (OUTPUT / "accounting.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({key: report[key] for key in ("status", "before_bounded_recovery", "bounded_recovery_additional", "all_old_physical", "recovery_final_statuses")}))
