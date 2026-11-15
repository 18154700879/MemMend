#!/usr/bin/env python3
"""DeepSeek Reader replication using the unchanged frozen LoCoMo pipeline.

The base Campaign owns generation and scoring semantics. This adapter changes
only Reader transport, provenance names and physical HTTP pacing. Sol source
files remain immutable while its existing experiment is running.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import run_propmem_cross_model as frozen
from run_propmem_cross_model import (
    A16_NAME,
    ARMS,
    ROOT,
    audit_historical_evidence,
    checkpoints,
    paired,
    prepare_sources,
    route_for_variant,
    scoring,
    sha,
    sha_bytes,
    utc_now,
)

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.cross_model_parallel_pacer import SharedRunPacer
from agents_memory.cross_model_transport import bind_request_client as bind_judge_client
from agents_memory.deepseek_cross_model_transport import bind_request_client as bind_reader_client
from agents_memory.gateway import RoleConfig, create_openai_client, redact_credentials

EXPECTED_APPID = "2037136333164175449"
REQUESTED_MODEL = "deepseek-v4-flash"
DECLARED_ROUTED_MODEL = "deepseek-v4.1-flash"
OBSERVED_RESPONSE_MODEL = "deepseek-flash"
NO_VERIFIER_ORIGIN = "fixed_proposal_counterfactual_from_same_deepseek_run"
DEPENDENCIES = (
    "scripts/run_propmem_deepseek.py",
    "src/agents_memory/deepseek_cross_model_transport.py",
    "src/agents_memory/cross_model_parallel_pacer.py",
    *frozen.DEPENDENCIES,
)


def load_authorized_key(path: Path, appid: str, key_index: int):
    """Select exactly the user's first credential without exposing its contents."""
    if appid != EXPECTED_APPID or key_index != 0:
        raise ValueError("Only the explicitly authorized first appid/credential is allowed")
    if not path.is_file():
        raise ValueError(f"Missing credential bootstrap: {path}")
    result = subprocess.run(
        [
            "bash",
            "-c",
            'set +x; source "$1" >/dev/null 2>&1 || exit 9; env -0',
            "load-memeval-deepseek-credential",
            str(path),
        ],
        capture_output=True,
    )
    if result.returncode:
        raise ValueError("Credential bootstrap failed; secret-bearing output suppressed")
    env = dict(item.decode().split("=", 1) for item in result.stdout.split(b"\0") if b"=" in item)
    keys = [
        item.strip()
        for item in env.get("OPENAI_API_KEYS", "").replace("\n", ",").split(",")
        if item.strip()
    ]
    if not keys:
        keys = [env.get("OPENAI_API_KEY", "")]
    pattern = re.compile(r"(?<!\d)" + re.escape(appid) + r"(?!\d)")
    matches = [index for index, key in enumerate(keys) if pattern.search(key)]
    if matches != [key_index]:
        raise ValueError("Requested appid must identify exactly the first stored credential")
    key = keys[key_index]
    os.environ["DEEPSEEK_RUN_API_KEYS"] = os.environ["DEEPSEEK_RUN_API_KEY"] = key
    return env.get("OPENAI_BASE_URL", "https://aigc.sankuai.com/v1/openai/native"), sha_bytes(key)


def _correct_origin(output, identity_sha, qid, row):
    """Adapt the base runner's Sol-specific label after identical DeepSeek work."""
    if row.get("experiment_origin") != NO_VERIFIER_ORIGIN:
        row["experiment_origin"] = NO_VERIFIER_ORIGIN
        path = output / "VAR_NoVerifier/result_checkpoints" / f"{sha_bytes(qid)}.json"
        checkpoints.checkpoint(path, identity_sha, qid, row)
    return row


class Campaign(frozen.Campaign):
    def bound(self, qid, stage, judge=False):
        kwargs = {
            "directory": self.output / ("judge_traces" if judge else "reader_traces"),
            "metadata": {
                "question_id": qid,
                "stage": stage,
                "sample_id": self.expected[qid]["sample_id"],
            },
            "identity_sha": self.identity_sha,
        }
        if judge:
            return bind_judge_client(
                self.client,
                **kwargs,
                model=self.args.judge_model,
                reasoning_effort=None,
                max_output_tokens=None,
            )
        return bind_reader_client(
            self.client,
            **kwargs,
            model=self.args.model,
            routed_model=self.args.routed_model,
            observed_response_model=self.args.observed_response_model,
            max_output_tokens=self.args.max_output_tokens,
        )

    def run_question(self, qid):
        rows = super().run_question(qid)
        _correct_origin(self.output, self.identity_sha, qid, rows["VAR_NoVerifier"])
        return rows


def load_records(output, identity_sha, expected):
    records = frozen.load_records(output, identity_sha, expected)
    # Also repairs provenance if interrupted immediately after the base checkpoint.
    for qid, row in records["VAR_NoVerifier"].items():
        _correct_origin(output, identity_sha, qid, row)
    return records


def persist_results(output, identity, records, expected, status, errors, started):
    complete_ids = set.intersection(*(set(records[a]) for a in ARMS))
    for arm in ARMS:
        rows = sorted(records[arm].values(), key=lambda row: row["question_id"])
        atomic_write_json(
            output / arm / f"{arm}_results.json",
            {
                "variant": arm,
                "gateway_configuration": identity,
                "experiment_metadata": {
                    "experiment_type": (
                        NO_VERIFIER_ORIGIN
                        if arm == "VAR_NoVerifier"
                        else "fresh_reader_pipeline_with_frozen_retrieval"
                    )
                },
                "results": rows,
                "summary": paired.summarize(rows, list(expected.values())),
            },
        )
    progress = {
        "status": status,
        "updated_at": utc_now(),
        "n_expected": len(expected),
        "n_complete_all_arms": len(complete_ids),
        "n_by_arm": {a: len(records[a]) for a in ARMS},
        "n_failed_this_execution": len(errors),
        "errors": errors,
        "seconds_this_execution": round(time.monotonic() - started, 1),
        "pid": os.getpid(),
        "run_id": identity["run_id"],
    }
    atomic_write_json(output / "progress.json", progress)
    atomic_write_json(
        output / "manifest.json",
        {
            "status": "complete" if status == "answers_complete" else status,
            "identity": identity,
            "identity_sha256": content_hash(identity),
            "run_judge": True,
            "progress": progress,
        },
    )
    return progress


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    p.add_argument(
        "--navigation",
        type=Path,
        default=ROOT / "data/a3_improvement_20260910/verified_navigation_replay.json",
    )
    p.add_argument(
        "--keys-file",
        type=Path,
        default=Path("/Users/ss/projects_0915/LongMemEval-V2_old/keys_pool/set_keys.sh"),
    )
    p.add_argument("--appid", default=EXPECTED_APPID)
    p.add_argument(
        "--key-index", type=int, default=0, help="Zero-based stored key index; fixed to 0"
    )
    p.add_argument("--model", default=REQUESTED_MODEL)
    p.add_argument("--routed-model", default=DECLARED_ROUTED_MODEL)
    p.add_argument("--observed-response-model", default=OBSERVED_RESPONSE_MODEL)
    p.add_argument("--judge-model", default="gpt-5.2")
    p.add_argument("--max-output-tokens", type=int, default=16384)
    p.add_argument("--request-rpm", type=float, default=28)
    p.add_argument("--overlap-request-rpm", type=float, default=1)
    p.add_argument(
        "--competing-run-progress",
        type=Path,
        default=ROOT / "data/cross_model_sol_20260917/sol_low_r1/progress.json",
        help="Slow aggregate pacing until this frozen competitor finishes generation",
    )
    p.add_argument(
        "--fixed-rate",
        action="store_true",
        help="Use the explicit --request-rpm without competitor-dependent pacing",
    )
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-new-questions", type=int)
    p.add_argument("--seed", type=int, default=20260917)
    p.add_argument("--run-id", default="deepseek_nothinking_r1_20260917")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--analyze", action="store_true")
    return p.parse_args(argv)


def make_pacer(args):
    kwargs = {
        "requests_per_minute": args.request_rpm,
        "overlap_requests_per_minute": args.overlap_request_rpm,
    }
    if not args.fixed_rate:
        path = args.competing_run_progress.resolve()
        manifest = json.loads(path.with_name("manifest.json").read_text())
        progress = json.loads(path.read_text())
        identity = manifest["identity"]
        identity_sha = content_hash(identity)
        if (
            manifest.get("identity_sha256") != identity_sha
            or progress.get("run_id") != identity["run_id"]
            or identity.get("appid") != args.appid
        ):
            raise ValueError("Competing run identity/appid differs from the pacing policy")
        kwargs.update(
            competing_progress_path=path,
            expected_competing_run_id=identity["run_id"],
            expected_competing_identity_sha256=identity_sha,
            expected_competing_questions=1986,
        )
    return SharedRunPacer(**kwargs)


def main(argv=None):
    args = parse_args(argv)
    if (
        args.appid != EXPECTED_APPID
        or args.key_index != 0
        or args.model != REQUESTED_MODEL
        or args.routed_model != DECLARED_ROUTED_MODEL
        or args.observed_response_model != OBSERVED_RESPONSE_MODEL
        or args.judge_model != "gpt-5.2"
    ):
        raise ValueError(
            "This campaign requires the authorized first appid and frozen model aliases"
        )
    if (
        not math.isfinite(args.request_rpm)
        or not 0 < args.request_rpm <= 30
        or not math.isfinite(args.overlap_request_rpm)
        or not 0 < args.overlap_request_rpm <= args.request_rpm
        or not 1 <= args.workers <= 12
    ):
        raise ValueError("Invalid workers or pacing configuration")
    if not 0 < args.max_output_tokens <= 16384:
        raise ValueError("Output budget exceeds the planned 16,384 tokens")
    if args.max_new_questions is not None and args.max_new_questions < 1:
        raise ValueError("Question limit must be positive")
    pacer = make_pacer(args)
    args.output_dir = args.output_dir.resolve()
    dataset, navigation, expected, systems, behavior = prepare_sources(
        args.data_file, args.navigation
    )
    evidence_audit = audit_historical_evidence(navigation, systems)
    ordered = sorted(expected, key=lambda q: content_hash([args.seed, q]))
    # Lead with one list-route question for an interface canary; no labels/scores used.
    list_qid = next(
        (q for q in ordered if route_for_variant(expected[q]["question"], A16_NAME) == "list"), None
    )
    if list_qid:
        ordered.remove(list_qid)
        ordered.insert(0, list_qid)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "questions": len(expected),
                    "conversations": len(systems),
                    "model": args.model,
                    "thinking": {"type": "disabled"},
                    "max_output_tokens": args.max_output_tokens,
                    "request_pacing": pacer.public_dict(),
                    "candidate_arms": ARMS,
                    "historical_answers_used": False,
                    "first_question_ids": ordered[:3],
                },
                indent=2,
            )
        )
        return
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        base_url, credential_fingerprint = load_authorized_key(
            args.keys_file, args.appid, args.key_index
        )
        # One shared client means Reader, Judge and all SDK retries share this pacer.
        config = RoleConfig(
            "reader",
            args.model,
            base_url,
            "DEEPSEEK_RUN_API_KEYS",
            "DEEPSEEK_RUN_API_KEY",
            240,
            2,
            1,
            0,  # The external shared physical-request gate owns pacing.
        )
        dependencies = sorted(set(DEPENDENCIES))
        identity = {
            "schema_version": 1,
            "run_id": args.run_id,
            "dataset_sha256": content_hash(dataset),
            "navigation_file_sha256": sha(args.navigation),
            "frozen_evidence_audit": evidence_audit,
            "model": args.model,
            "thinking": {"type": "disabled"},
            "max_tokens": args.max_output_tokens,
            "declared_routed_model": args.routed_model,
            "observed_response_model": args.observed_response_model,
            "routing_evidence": (
                "User-declared V4.1 backend; response alias alone does not verify version"
            ),
            "judge_model": args.judge_model,
            "judge_max_completion_tokens": scoring.JUDGE_TOKENS,
            "run_judge": True,
            "appid": args.appid,
            "credential_pool_size": 1,
            "credential_key_index": args.key_index,
            "credential_sha256": credential_fingerprint,
            "gateway": config.public_dict(),
            "sampling": "Preserve stage temperature; explicitly disable DeepSeek thinking",
            "request_pacing": pacer.public_dict(),
            "execution_order_sha256": content_hash(ordered),
            "arms": ARMS,
            "scope": (
                "fresh Reader and all review stages; "
                "frozen source retrieval, no new extraction/embedding"
            ),
            "independent_test_set": False,
            "code_sha256": {p: sha(ROOT / p) for p in dependencies},
        }
        # JSON normalization ensures stable comparison after disk serialization.
        identity = json.loads(json.dumps(identity))
        manifest_path = args.output_dir / "manifest.json"
        if manifest_path.exists():
            previous = json.loads(manifest_path.read_text())
            if not args.resume or previous["identity"] != identity:
                raise ValueError(
                    "Existing campaign needs --resume and an identical frozen identity"
                )
        for relative in dependencies:
            destination = args.output_dir / "runtime_code" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / relative).read_bytes())
        records = load_records(args.output_dir, content_hash(identity), expected)
        finished = set.intersection(*(set(records[a]) for a in ARMS))
        pending = [q for q in ordered if q not in finished]
        if args.max_new_questions is not None:
            pending = pending[: args.max_new_questions]
        started, errors = time.monotonic(), {}
        persist_results(args.output_dir, identity, records, expected, "running", errors, started)
        client = create_openai_client(config)
        # The hook runs on every physical HTTP attempt, including SDK retries.
        client._client.event_hooks["request"].insert(0, lambda request: pacer.wait())
        campaign = Campaign(args, identity, expected, systems, navigation, behavior, client)

        def work(qid):
            # Retry transport failures only; accepted/invalid semantic decisions stay cached.
            for attempt in range(3):
                try:
                    return campaign.run_question(qid)
                except Exception as exc:
                    if attempt == 2:
                        raise
                    print(
                        f"Retrying question {qid.split(':')[:2]} after {type(exc).__name__}",
                        flush=True,
                    )
                    time.sleep(10 * (attempt + 1))
            raise AssertionError("Unreachable retry state")

        try:
            print(
                f"Starting {args.run_id}: {len(pending)} pending questions, "
                "single appid, frozen shared pacing "
                + json.dumps(pacer.public_dict(), sort_keys=True),
                flush=True,
            )
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                # A bounded queue avoids thousands of requests continuing after a stop.
                active, iterator = {}, iter(pending)
                for _ in range(args.workers):
                    qid = next(iterator, None)
                    if qid is not None:
                        active[pool.submit(work, qid)] = qid
                while active:
                    future = next(as_completed(active))
                    qid = active.pop(future)
                    try:
                        rows = future.result()
                        for arm, row in rows.items():
                            records[arm][qid] = row
                        errors.pop(qid, None)
                    except Exception as exc:
                        errors[qid] = {
                            "type": type(exc).__name__,
                            "message": redact_credentials(str(exc)),
                        }
                    progress = persist_results(
                        args.output_dir, identity, records, expected, "running", errors, started
                    )
                    print(
                        f"Progress {progress['n_complete_all_arms']}/{len(expected)}; "
                        f"errors={len(errors)}; elapsed={progress['seconds_this_execution']}s",
                        flush=True,
                    )
                    if len(errors) < 5:
                        next_qid = next(iterator, None)
                        if next_qid is not None:
                            active[pool.submit(work, next_qid)] = next_qid
            records = load_records(args.output_dir, content_hash(identity), expected)
            count = len(set.intersection(*(set(records[a]) for a in ARMS)))
            status = (
                "answers_complete"
                if count == len(expected)
                else ("interrupted" if errors else "canary_complete")
            )
            persist_results(args.output_dir, identity, records, expected, status, errors, started)
            if count == len(expected) and args.analyze:
                command = [
                    sys.executable,
                    str(ROOT / "scripts/analyze_propmem_mechanism_ablation.py"),
                    "--baseline",
                    f"PG={args.output_dir / 'PG/PG_results.json'}",
                    "--run",
                    "VAR_NoVerifier="
                    + str(args.output_dir / "VAR_NoVerifier/VAR_NoVerifier_results.json"),
                    "--run",
                    f"Full_VAR={args.output_dir / 'Full_VAR/Full_VAR_results.json'}",
                    "--output-dir",
                    str(args.output_dir / "analysis"),
                    "--data-file",
                    str(args.data_file),
                    "--bootstrap-samples",
                    "50000",
                    "--seed",
                    str(args.seed),
                ]
                result = subprocess.run(command, cwd=ROOT)
                if result.returncode:
                    raise RuntimeError("All answers saved, but final analysis failed")
                status = "complete"
                # Keep analyzed input manifests/results immutable after hashing.
                progress = json.loads((args.output_dir / "progress.json").read_text())
                progress.update(
                    status=status,
                    analysis_completed_at=utc_now(),
                    analysis_dir=str(args.output_dir / "analysis"),
                )
                atomic_write_json(args.output_dir / "progress.json", progress)
            print(
                json.dumps(
                    {
                        "status": status,
                        "complete_questions": count,
                        "output_dir": str(args.output_dir),
                    },
                    indent=2,
                ),
                flush=True,
            )
            if errors:
                raise SystemExit(1)
        except BaseException as exc:
            if not isinstance(exc, SystemExit):
                records = load_records(args.output_dir, content_hash(identity), expected)
                persist_results(
                    args.output_dir, identity, records, expected, "interrupted", errors, started
                )
            raise
        finally:
            client.close()


if __name__ == "__main__":
    main()
