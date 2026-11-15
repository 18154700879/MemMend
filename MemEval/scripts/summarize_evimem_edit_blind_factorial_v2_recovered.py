#!/usr/bin/env python3
"""Versioned recovery-proof adapter; all frozen V2 statistics stay unchanged."""

from __future__ import annotations

import argparse
import fcntl
import importlib.util
import json
import sys
from contextlib import ExitStack
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import audit_evimem_blind_v2_schema_recovery as recovery_audit  # noqa: E402

blind = recovery_audit.blind
STUDY = "source_edit_blind_factorial_analysis_v2_recovered"
BASE = ROOT / "scripts/summarize_evimem_edit_blind_factorial_v2.py"
BASE_SHA = "0433f001ec55a52b9e864feb6e5060f6c9e322763bd708d5e21a7030f8f71234"
AUDITOR_SHA = "ffea9f4183503259871393d2ae4ea36b1e7fb03382f670c259c68cce164f7f8e"
BINDING = ROOT / "experiments/evimem_edit_blind_factorial_v2_recovery_binding_20261111.json"
BINDING_SHA = "66da692f291d10429938ea682b67b3133d8c38d29f2718ba923820ad178ba3f4"


def private_base():
    if blind.file_sha(BASE) != BASE_SHA:
        raise ValueError("Frozen V2 analysis implementation changed")
    spec = importlib.util.spec_from_file_location("_v2_analysis_with_recovery_proof", BASE)
    assert spec and spec.loader
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def authorize_archived_ids(directory, proof):
    """Account for exactly the independently proved nonlive complete responses."""
    archive_ids = [aid for event in proof["events"]
                   for aid in event["archived_invalid_physical_attempt_ids"]]
    if len(archive_ids) != len(set(archive_ids)):
        raise ValueError("Duplicate independently archived physical ID")
    complete, origins, snapshots = set(), set(), {}
    for kind in ("physical_traces", "logical_traces"):
        for path in sorted((directory / kind).rglob("*.json")):
            snapshots[str(path.resolve())] = blind.file_sha(path)
            row = json.loads(path.read_text())
            if kind == "physical_traces" and row["status"] == "complete":
                complete.add(row["attempt_id"])
            elif kind == "logical_traces":
                origins.add(row["source_physical_attempt_id"])
    if not origins <= complete or complete - origins != set(archive_ids):
        raise ValueError("Nonlive complete responses differ from proved invalid archives")
    return set(archive_ids), snapshots


def analyze(directory, protocol_path=blind.DEFAULT_PROTOCOL):
    directory = Path(directory).resolve()
    pins = {BASE: BASE_SHA, Path(recovery_audit.__file__): AUDITOR_SHA, BINDING: BINDING_SHA,
            Path(__file__): blind.file_sha(Path(__file__))}
    for path, sha in pins.items():
        if blind.file_sha(path) != sha:
            raise ValueError("Frozen recovery-analysis dependency changed")
    binding = json.loads(BINDING.read_text())
    if (binding["study"] != STUDY or binding["v2_analysis_script_sha256"] != BASE_SHA
            or binding["independent_recovery_auditor_sha256"] != AUDITOR_SHA
            or binding["recovery_policy_sha256"] != recovery_audit.POLICY_SHA):
        raise ValueError("Recovery-analysis declaration identity differs")
    base = private_base()
    with ExitStack() as stack:
        for name in (".audit.lock", ".blind_v2_schema_recovery.lock"):
            path = directory / name
            if path.exists():
                handle = stack.enter_context(path.open("r"))
                fcntl.flock(handle, fcntl.LOCK_SH | fcntl.LOCK_NB)
        proof = recovery_audit.analyze(directory, protocol_path)
        if proof["status"] != "complete":
            raise ValueError("Bounded recovery lacks a completed independent proof")
        archive_ids, snapshots = authorize_archived_ids(directory, proof)

        class RecoveryInspector(base.Inspector):
            def check(self, condition, label):
                if label == "no_discarded_complete_v2_responses":
                    # This sole allowance was independently established before
                    # any statistical calculation; preserve every other check.
                    super().check(condition == (not archive_ids),
                                  "recovery_archive_set_matches_live_origins")
                    super().check(True, "independently_proved_bounded_invalid_archives")
                    return
                super().check(condition, label)

        base.engine.Inspector = RecoveryInspector
        report = base.analyze(directory, protocol_path=protocol_path)
        for path, sha in {**proof["file_sha256"], **snapshots}.items():
            if blind.file_sha(Path(path)) != sha:
                raise ValueError("Recovery or trace evidence changed during analysis")
        for path, sha in pins.items():
            if blind.file_sha(path) != sha:
                raise ValueError("Recovery-analysis dependency changed during analysis")
    if report["status"] == "complete":
        physical = report["usage"]["physical_all_attempts"]
        independently_counted = proof["all_observed_physical_usage"]
        for field in ("calls", "usage_complete", *recovery_audit.COUNTS,
                      "observed_partial_token_sums", "requests_without_complete_usage"):
            if physical[field] != independently_counted[field]:
                raise ValueError("Independent recovery and factorial physical costs disagree")
        if (report["usage"]["physical_successes"]["calls"]
                != report["usage"]["logical_successful_requests"]["calls"] + len(archive_ids)):
            raise ValueError("Complete physical response count differs from archived allowance")
        report["integrity"]["file_sha256"].update(proof["file_sha256"])
        report["integrity"]["file_sha256"].update({
            str(p.resolve()): sha for p, sha in pins.items()})
    report.update(
        study=STUDY, base_analysis_study=base.STUDY,
        recovery_analysis_binding_sha256=BINDING_SHA,
        recovery_analysis_script_sha256=blind.file_sha(Path(__file__)),
        recovery_policy_sha256=recovery_audit.POLICY_SHA,
        independent_recovery_audit=proof,
        authorized_archived_invalid_physical_responses=len(archive_ids),
    )
    return report


def output_path_checked(output, source):
    output, source = Path(output).resolve(), Path(source).resolve()
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise ValueError("Output must be separate from the audit inputs")
    if output.is_relative_to(ROOT / "data") or any(
        path.name == "runtime" or (path / "campaign.json").exists()
        for path in (output, *output.parents)
    ):
        raise ValueError("Output cannot be inside data, a frozen campaign, or runtime")
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        try:
            old = json.loads((output / "summary.json").read_text())
        except (OSError, ValueError):
            raise ValueError("Nonempty output lacks a recovered-V2 analysis identity") from None
        if (old.get("study") != STUDY or old.get("audit_input") != str(source)
                or old.get("recovery_analysis_binding_sha256") != BINDING_SHA):
            raise ValueError("Output contains a different artifact or analysis")
    return output


def markdown(report):
    return ("Uniform V2 blind audit with independently verified bounded physical recovery.\n\n"
            + private_base().markdown(report)
            + "\nAll recovery calls are included in the V2 physical totals. "
            "Recovery-only usage is a reported subset and is not added twice.\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("audit_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, default=blind.DEFAULT_PROTOCOL)
    args = parser.parse_args(argv)
    output = output_path_checked(args.output_dir, args.audit_dir)
    result = analyze(args.audit_dir, args.protocol)
    output.mkdir(parents=True, exist_ok=True)
    blind.atomic_write_json(output / "summary.json", result)
    (output / "SUMMARY.md").write_text(markdown(result), encoding="utf-8")
    print(json.dumps({"status": result["status"], "output": str(output),
                      "recovery_analysis_binding_sha256": BINDING_SHA}))
    return 0 if result["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
