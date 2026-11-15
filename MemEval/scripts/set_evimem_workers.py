#!/usr/bin/env python3
"""Record one workers 4-to-12 override after a factorial campaign stops.

RPM remains 100. Inspect is read-only. Apply acquires both existing locks,
refuses active processes, preserves exact campaign bytes, and never launches
processes, imports credentials, or invokes a model.
"""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
STUDY = "evimem_operational_workers_override_v1"
POLICY = ROOT / "experiments/evimem_workers_override_amendment_20261111.json"
POLICY_SHA256 = "e2eb8bf9e53f1ff4b1c71c1e521a3ed44ec6cdd099c7e5e17dc47446eca60cc3"
SIDECAR = "operational_overrides/workers_4_to_12_20261111"
OVERRIDE = {"workers_before": 4, "workers_after": 12, "rpm_before": 100, "rpm_after": 100}


class OverrideError(ValueError):
    pass


def require(condition, label):
    if not condition:
        raise OverrideError(label)


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def bytes_sha(value):
    return hashlib.sha256(value).hexdigest()


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def now():
    return datetime.now(timezone.utc).isoformat()


def record(**fields):
    value = {"schema_version": 1, "study": STUDY, **fields, "created_at": now()}
    return {**value, "record_sha256": digest(value)}


def checked_record(path):
    value = read(path)
    require(
        value.get("schema_version") == 1
        and value.get("study") == STUDY
        and value.get("record_sha256")
        == digest({key: item for key, item in value.items() if key != "record_sha256"}),
        "override_record_changed",
    )
    return value


def fsync_directory(path):
    descriptor = os.open(path, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def write_bytes_once(path, value):
    if path.exists():
        require(path.read_bytes() == value, "immutable_override_bytes_changed")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(value)
        stream.flush()
        os.fsync(stream.fileno())
    fsync_directory(path.parent)


def write_once(path, value):
    write_bytes_once(path, json.dumps(value, sort_keys=True, indent=2).encode() + b"\n")


def file_stat(path):
    value = path.stat()
    return {
        "mtime_ns": value.st_mtime_ns,
        "ctime_ns": value.st_ctime_ns,
        "size": value.st_size,
        "mode": stat.S_IMODE(value.st_mode),
    }


def validate_change(before_bytes, after_bytes):
    before, after = json.loads(before_bytes), json.loads(after_bytes)
    require(len(before["jobs"]) == len(after["jobs"]) == 1, "not_single_evaluation_job")
    old, new = before["jobs"][0], after["jobs"][0]
    require(old["name"] == new["name"] == "evaluation", "evaluation_job_changed")
    require(type(old["workers"]) is int and old["workers"] == 4, "workers_before_not_four")
    require(type(new["workers"]) is int and new["workers"] == 12, "workers_after_not_twelve")
    require(old["rpm"] == new["rpm"] == 100, "rpm_must_remain_100")
    restored = copy.deepcopy(after)
    restored["jobs"][0]["workers"] = 4
    require(restored == before, "override_changed_another_field")
    # Preserve every byte, including whitespace, outside the one numeric token.
    expected, count = re.subn(rb'("workers"\s*:\s*)4(?=\s*[,}])', rb"\g<1>12", before_bytes)
    require(count == 1 and expected == after_bytes, "override_changed_other_campaign_bytes")


def context(campaign):
    campaign = Path(campaign).resolve()
    require(file_sha(POLICY) == POLICY_SHA256, "override_policy_changed")
    config = read(campaign / "campaign.json")
    require(
        config["study"] == "source_edit_factorial_v1" and len(config["jobs"]) == 1,
        "not_single_factorial_campaign",
    )
    job = config["jobs"][0]
    require(job["name"] == "evaluation", "not_evaluation_job")
    require(type(job["workers"]) is int and job["workers"] in {4, 12}, "unexpected_workers")
    require(job["rpm"] == 100, "rpm_must_remain_100")
    output, runtime, data = (
        Path(job["output"]).resolve(),
        Path(config["runtime"]).resolve(),
        Path(job["data"]).resolve(),
    )
    require(
        output == campaign / "evaluation" and runtime == campaign / "runtime",
        "campaign_layout_changed",
    )
    manifest = read(output / "manifest.json")
    require(manifest["identity_sha256"] == digest(manifest["identity"]), "run_identity_changed")
    protocol = read(runtime / "protocol.json")
    require(protocol == manifest["identity"]["protocol"], "run_protocol_changed")
    frozen = {str(runtime / "protocol.json"): config["protocol_sha256"]}
    frozen[str(runtime / "source_hashes.json")] = file_sha(runtime / "source_hashes.json")
    for name, expected in read(runtime / "source_hashes.json").items():
        path = (runtime / name).resolve()
        require(path.is_relative_to(runtime), "runtime_source_escapes_snapshot")
        frozen[str(path)] = expected
    for name in ("manifest.json", "inputs.jsonl", "targets.jsonl"):
        require(str(data / name) in config["source_hashes"], "missing_frozen_data_hash")
    for name, expected in config["source_hashes"].items():
        require(Path(name).is_absolute(), "frozen_data_path_not_absolute")
        frozen[name] = expected
    bundle = read(data / "manifest.json")
    require(
        bundle["inputs_sha256"]
        == manifest["identity"]["inputs_sha256"]
        == config["source_hashes"][str(data / "inputs.jsonl")],
        "inference_input_identity_changed",
    )
    provenance = Path(config["provenance_path"]).resolve()
    require(provenance == campaign / "study_provenance.json", "study_design_path_changed")
    require(
        config["selection_sha256"] == protocol["source_edit_factorial"]["design_record_sha256"],
        "study_design_identity_changed",
    )
    frozen[str(provenance)] = config["selection_sha256"]
    for name, expected in frozen.items():
        require(file_sha(name) == expected, "frozen_file_changed")
    return {
        "campaign": campaign,
        "output": output,
        "runtime": runtime,
        "config": config,
        "run_sha": manifest["identity_sha256"],
        "frozen": frozen,
        "sidecar": campaign / SIDECAR,
    }


def process_snapshot():
    result = subprocess.run(
        ["ps", "-axo", "pid=,ppid=,command="], capture_output=True, text=True, check=True
    )
    rows = []
    for line in result.stdout.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
            rows.append({"pid": int(parts[0]), "ppid": int(parts[1]), "command": parts[2]})
    return rows


def active_processes(ctx, snapshot):
    scripts = (
        "evimem_validation_campaign.py",
        "evimem_selected_campaign.py",
        "run_evimem_validation.py",
        "analyze_evimem_validation.py",
    )
    active = []
    for row in snapshot:
        command = row["command"]
        frozen_script = any(str(ctx["runtime"] / "scripts" / name) in command for name in scripts)
        campaign_dispatch = (
            str(ctx["campaign"]) in command
            and (any(name in command for name in scripts) or "evimem_gateway_runtime.py" in command)
            and re.search(r"\b(?:supervise|launch|resume|run|score|analyze)\b", command) is not None
        )
        if row["pid"] != os.getpid() and (frozen_script or campaign_dispatch):
            active.append({"pid": row["pid"], "ppid": row["ppid"]})
    return active


def validate_prepared(ctx):
    root = ctx["sidecar"]
    prepared = checked_record(root / "prepared.json")
    require(prepared["status"] == "prepared", "prepared_status_changed")
    require(prepared["policy_sha256"] == POLICY_SHA256, "prepared_policy_changed")
    require(prepared["tool_sha256"] == file_sha(__file__), "override_tool_changed")
    require(prepared["run_identity_sha256"] == ctx["run_sha"], "prepared_run_identity_changed")
    require(prepared["frozen_files_sha256"] == ctx["frozen"], "prepared_frozen_set_changed")
    require(all(prepared[key] == val for key, val in OVERRIDE.items()), "override_scope_changed")
    before = (root / "campaign.before.json").read_bytes()
    after = (root / "campaign.after.json").read_bytes()
    validate_change(before, after)
    require(
        bytes_sha(before) == prepared["campaign_before_sha256"]
        and bytes_sha(after) == prepared["campaign_after_sha256"],
        "prepared_campaign_bytes_changed",
    )
    require(prepared["before_file_stat"]["size"] == len(before), "before_stat_size_changed")
    return prepared, before, after


def validate_applied(ctx):
    prepared, _, after = validate_prepared(ctx)
    result = checked_record(ctx["sidecar"] / "manifest.json")
    require(result["status"] == "applied", "manifest_status_changed")
    require(
        result["prepared_sha256"] == file_sha(ctx["sidecar"] / "prepared.json"),
        "manifest_prepared_binding_changed",
    )
    for key in (
        "policy_sha256",
        "run_identity_sha256",
        "campaign_before_sha256",
        "campaign_after_sha256",
        "frozen_files_sha256",
        *OVERRIDE,
    ):
        require(result[key] == prepared[key], "manifest_prepared_field_changed")
    require(result["prepared_at"] == prepared["created_at"], "prepared_timestamp_changed")
    require(
        datetime.fromisoformat(result["prepared_at"])
        <= datetime.fromisoformat(result["applied_at"])
        <= datetime.fromisoformat(result["created_at"]),
        "override_timestamp_order_changed",
    )
    require((ctx["campaign"] / "campaign.json").read_bytes() == after, "applied_campaign_changed")
    require(result["after_file_stat"]["size"] == len(after), "after_stat_size_changed")
    require(
        result["after_file_stat"]["mode"] == prepared["before_file_stat"]["mode"],
        "campaign_permissions_changed",
    )
    return result


def inspect(campaign, *, snapshot_factory=process_snapshot):
    ctx = context(campaign)
    applied = (ctx["sidecar"] / "manifest.json").exists()
    if applied:
        validate_applied(ctx)
    elif (ctx["sidecar"] / "prepared.json").exists():
        _, before, after = validate_prepared(ctx)
        require(
            (ctx["campaign"] / "campaign.json").read_bytes() in {before, after},
            "prepared_campaign_changed",
        )
    else:
        require(ctx["config"]["jobs"][0]["workers"] == 4, "twelve_workers_without_override")
    return {
        "status": "already_applied" if applied else "inspect",
        "workers": ctx["config"]["jobs"][0]["workers"],
        "rpm": 100,
        "run_identity_sha256": ctx["run_sha"],
        "frozen_file_count": len(ctx["frozen"]),
        "active_processes": active_processes(ctx, snapshot_factory()),
        "prepared": (ctx["sidecar"] / "prepared.json").exists(),
        "policy_sha256": POLICY_SHA256,
    }


def replace_campaign(path, value, mode):
    temporary = path.with_name("campaign.workers_override.tmp")
    write_bytes_once(temporary, value)
    os.chmod(temporary, mode)
    os.replace(temporary, path)
    fsync_directory(path.parent)


def apply(campaign, *, snapshot_factory=process_snapshot):
    campaign = Path(campaign).resolve()
    config = read(campaign / "campaign.json")
    output = Path(config["jobs"][0]["output"]).resolve()
    require(output == campaign / "evaluation", "campaign_layout_changed")
    with ExitStack() as stack:
        for path in (campaign / ".supervisor.lock", output / ".run.lock"):
            lock = stack.enter_context(path.open("r+"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise OverrideError("campaign_is_active_no_override_performed") from None
        ctx = context(campaign)
        require(not active_processes(ctx, snapshot_factory()), "active_supervisor_or_child")
        root, path = ctx["sidecar"], campaign / "campaign.json"
        if (root / "manifest.json").exists():
            return {**validate_applied(ctx), "status": "already_applied"}
        if not (root / "prepared.json").exists():
            before = path.read_bytes()
            after, _ = re.subn(rb'("workers"\s*:\s*)4(?=\s*[,}])', rb"\g<1>12", before)
            validate_change(before, after)
            before_stat = file_stat(path)
            write_bytes_once(root / "campaign.before.json", before)
            write_bytes_once(root / "campaign.after.json", after)
            write_once(
                root / "prepared.json",
                record(
                    status="prepared",
                    policy_sha256=POLICY_SHA256,
                    tool_sha256=file_sha(__file__),
                    run_identity_sha256=ctx["run_sha"],
                    frozen_files_sha256=ctx["frozen"],
                    campaign_before_sha256=bytes_sha(before),
                    campaign_after_sha256=bytes_sha(after),
                    before_file_stat=before_stat,
                    **OVERRIDE,
                ),
            )
        prepared, before, after = validate_prepared(ctx)
        current = path.read_bytes()
        require(current in {before, after}, "campaign_changed_after_preparation")
        if current == before:
            require(file_stat(path) == prepared["before_file_stat"], "campaign_stat_changed")
            # Repeat process and immutable-file checks immediately before replacement.
            require(not active_processes(ctx, snapshot_factory()), "active_supervisor_or_child")
            require(context(campaign)["frozen"] == ctx["frozen"], "frozen_set_changed_before_apply")
            replace_campaign(path, after, prepared["before_file_stat"]["mode"])
        require(path.read_bytes() == after, "campaign_override_readback_failed")
        applied_at = now()
        require(context(campaign)["frozen"] == ctx["frozen"], "frozen_set_changed_after_apply")
        write_once(
            root / "manifest.json",
            record(
                status="applied",
                prepared_sha256=file_sha(root / "prepared.json"),
                policy_sha256=POLICY_SHA256,
                run_identity_sha256=ctx["run_sha"],
                campaign_before_sha256=bytes_sha(before),
                campaign_after_sha256=bytes_sha(after),
                frozen_files_sha256=ctx["frozen"],
                prepared_at=prepared["created_at"],
                applied_at=applied_at,
                after_file_stat=file_stat(path),
                **OVERRIDE,
            ),
        )
        return validate_applied(ctx)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "apply"))
    parser.add_argument("--campaign", type=Path, required=True)
    args = parser.parse_args(argv)
    result = inspect(args.campaign) if args.command == "inspect" else apply(args.campaign)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(json.dumps({"status": "error", "error_type": type(exc).__name__}), file=sys.stderr)
        raise SystemExit(1) from None
