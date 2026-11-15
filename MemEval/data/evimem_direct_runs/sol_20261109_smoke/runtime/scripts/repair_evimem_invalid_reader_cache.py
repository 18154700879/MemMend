#!/usr/bin/env python3
"""Archive one schema-invalid Reader cache before an unchanged campaign retry.

No model calls, labels, prompts, frozen sources, or successful answers are
changed. Physical traces remain intact, including the unusable paid response.
"""

from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

CASE_ID = "case_1c6159e594d1a554ac2fa87e"
CACHE_KEY = "66815a9a366900102da96785e722cbc7e13d0ac90336dbe6b9baba93472e4f4c"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    campaign = args.directory.resolve()
    config = json.loads((campaign / "campaign.json").read_text())
    runtime = Path(config["runtime"])
    for name, expected in json.loads((runtime / "source_hashes.json").read_text()).items():
        if digest(runtime / name) != expected:
            raise ValueError("Frozen source changed")
    import sys

    sys.path.insert(0, str(runtime / "src"))
    from agents_memory.checkpoint import atomic_write_json, content_hash

    job = next(j for j in config["jobs"] if j["name"] == "locomo_development")
    output = Path(job["output"])
    cache = output / "request_traces" / f"{CACHE_KEY}.json.gz"
    stage = "UPSTREAM_RSR/call_1"
    logical = (output / "logical_traces" / content_hash(CASE_ID)
               / content_hash(stage) / f"{CACHE_KEY}.json")
    archive = campaign / "operational_repairs" / "invalid_reader_cache_v1" / CASE_ID

    with (campaign / ".supervisor.lock").open("a") as supervisor_lock:
        fcntl.flock(supervisor_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (output / ".run.lock").open("a") as run_lock:
            fcntl.flock(run_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            status = json.loads((campaign / "status.json").read_text())
            if status.get("status") != "failed":
                raise ValueError("Only a stopped failed campaign can be repaired")
            manifest = json.loads((output / "manifest.json").read_text())
            if manifest.get("errors") != [{"case_id": CASE_ID, "error_type": "RuntimeError"}]:
                raise ValueError("Failure set differs from the diagnosed case")
            run_sha = manifest["identity_sha256"]
            if content_hash(manifest["identity"]) != run_sha:
                raise ValueError("Run identity changed")
            results_sha = digest(output / "results.jsonl")
            if results_sha != manifest["results_sha256"]:
                raise ValueError("Existing generated results changed")
            if any(json.loads(line)["case_id"] == CASE_ID
                   for line in (output / "results.jsonl").open()):
                raise ValueError("Diagnosed case unexpectedly has generated answers")
            if (output / "upstream" / f"{CASE_ID}.json").exists():
                raise ValueError("Diagnosed case unexpectedly has an upstream result")
            for name in ("RSR", "LR", "SC", "PG"):
                key = content_hash([CASE_ID, "UPSTREAM_" + name])
                if (output / "upstream_stages" / f"{key}.json").exists():
                    raise ValueError("Diagnosed case unexpectedly has a completed stage")
            with gzip.open(cache, "rt") as handle:
                saved = json.load(handle)
            if (saved.get("identity_sha256") != run_sha
                    or saved.get("cache_key_sha256") != CACHE_KEY
                    or saved.get("status") != "complete"
                    or saved.get("metadata", {}).get("case_id") != CASE_ID
                    or saved["metadata"].get("stage") != stage
                    or saved.get("response_sha256") != content_hash(saved.get("response"))
                    or saved.get("request_sha256") != content_hash([run_sha, saved["request"]])
                    or CACHE_KEY != content_hash([saved["request_sha256"], saved["metadata"]])):
                raise ValueError("Cached response identity or content changed")
            choice = saved["response"]["choices"][0]
            payload = json.loads(choice["message"]["content"])
            if (choice["finish_reason"] != "stop" or "answer" not in payload
                    or payload["answer"] is not None):
                raise ValueError("Cached answer is not the diagnosed schema-invalid null")
            physical = output / "physical_traces" / content_hash(CASE_ID)
            physical_hashes = {str(p.relative_to(output)): digest(p)
                               for p in physical.rglob("*.json")}
            if len(physical_hashes) != 1:
                raise ValueError("Unexpected physical attempt count; re-audit before repair")
            trace = json.loads((output / next(iter(physical_hashes))).read_text())
            if (trace.get("cache_key_sha256") != CACHE_KEY
                    or trace.get("response_sha256") != saved["response_sha256"]
                    or trace.get("status") != "complete"):
                raise ValueError("Physical trace does not match the diagnosed response")
            record = {
                "kind": "schema_invalid_reader_cache_quarantine",
                "started_at": datetime.now(timezone.utc).isoformat(),
                "case_id": CASE_ID,
                "run_identity_sha256": run_sha,
                "request_sha256": saved["request_sha256"],
                "cache_key_sha256": CACHE_KEY,
                "response_sha256": saved["response_sha256"],
                "reason": "JSON answer:null violates the frozen nonempty-string Reader contract",
                "retry_policy": (
                    "Replay exact original request with unchanged model, prompt and caps"
                ),
                "physical_cost_note": (
                    "Original schema-invalid response remains physically complete and counted "
                    "in physical totals. It is not included in failed_attempt_usage. "
                    "Any new attempt is an additional recorded physical call."
                ),
                "existing_results_sha256": results_sha,
                "frozen_sources_verified": True,
                "physical_traces_sha256": physical_hashes,
                "archived_files": {str(p.relative_to(output)): digest(p) for p in (cache, logical)},
                "adapter_sha256": digest(Path(__file__)),
                "status": "validated",
            }
            if not args.apply:
                print(json.dumps({"status": "validated", "case_id": CASE_ID,
                                  "files_to_archive": 2, "model_calls": 0}))
                return 0
            archive.mkdir(parents=True, exist_ok=False)
            shutil.copyfile(__file__, archive / Path(__file__).name)
            atomic_write_json(archive / "manifest.json", record)
            for source in (cache, logical):
                target = archive / "original" / source.relative_to(output)
                target.parent.mkdir(parents=True, exist_ok=True)
                source.rename(target)
                if digest(target) != record["archived_files"][str(source.relative_to(output))]:
                    raise ValueError("Archived bytes changed")
            if digest(output / "results.jsonl") != results_sha:
                raise ValueError("Generated results changed during repair")
            for name, expected in physical_hashes.items():
                if digest(output / name) != expected:
                    raise ValueError("Physical trace changed during repair")
            record.update(status="quarantined", finished_at=datetime.now(timezone.utc).isoformat())
            atomic_write_json(archive / "manifest.json", record)
            print(json.dumps({"status": "quarantined", "case_id": CASE_ID,
                              "archive": str(archive), "model_calls": 0}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
