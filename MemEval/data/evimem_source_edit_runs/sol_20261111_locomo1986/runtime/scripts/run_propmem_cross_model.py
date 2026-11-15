#!/usr/bin/env python3
"""Fresh PG/VAR Reader experiment over frozen, answer-free LoCoMo retrieval."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import run_propmem_a19_reuse as checkpoints
import run_propmem_a20_reuse as scoring
import run_propmem_mechanism_ablation as mechanism
import run_propmem_paired_benchmark as paired

from agents_memory import evaluation
from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.cross_model_transport import bind_request_client
from agents_memory.gateway import RoleConfig, create_openai_client, redact_credentials
from agents_memory.propmem import PropMemSystem
from agents_memory.propmem_premise import review_answer
from agents_memory.propmem_premise_paths import P1, POLICIES, review_path
from agents_memory.propmem_profiles import CompletionBehavior
from agents_memory.propmem_retrieval import A3_RAW_SESSIONS_ADJACENT_RETRIEVAL
from agents_memory.propmem_targeted import (
    A16_NAME,
    compact_anchored_answer,
    effective_route,
    route_for_variant,
    scope_review_answer,
    supplement_list_sessions,
)

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("PG", "Full_VAR", "VAR_NoVerifier")
EXPECTED_APPID = "2037136333164175449"
DEPENDENCIES = (
    "scripts/run_propmem_cross_model.py",
    "src/agents_memory/cross_model_transport.py",
    "src/agents_memory/propmem_premise_paths.py",
    "scripts/run_propmem_mechanism_ablation.py",
    *scoring.DEPENDENCIES,
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_authorized_key(path: Path, appid: str):
    """Load the existing bootstrap privately; select only the authorized app."""
    if not path.is_file():
        raise ValueError(f"Missing credential bootstrap: {path}")
    result = subprocess.run(
        [
            "bash",
            "-c",
            'set +x; source "$1" >/dev/null 2>&1 || exit 9; env -0',
            "load-memeval-credentials",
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
    matching = [key for key in keys if appid in key]
    if len(matching) != 1 or matching[0] != keys[0]:
        raise ValueError("Requested appid must identify exactly the first stored credential")
    key = matching[0]
    os.environ["SOL_RUN_API_KEYS"] = os.environ["SOL_RUN_API_KEY"] = key
    return env.get("OPENAI_BASE_URL", "https://aigc.sankuai.com/v1/openai/native"), sha_bytes(key)


def sha_bytes(value):
    return hashlib.sha256(value.encode()).hexdigest()


def strip_answer_prefix(value):
    for prefix in ("Answer:", "A:", "answer:"):
        if value.startswith(prefix):
            value = value[len(prefix) :].strip()
    return value


def audit_historical_evidence(navigation, systems):
    """Read historical evidence metadata only for validation, never for generation."""
    path = ROOT / "data/a16_full_20260912/full1986_paced90/a3_raw_sessions_adjacent_results.json"
    expected_sha = "620a2d02eb56862819d1b2a87b91d6f98e3d77b493e71388f44c3a0915ba1ad1"
    if sha(path) != expected_sha:
        raise ValueError("Historical evidence audit artifact changed")
    evidence = {
        row["question_id"]: row["answer_diagnostics"]
        for row in json.loads(path.read_text())["results"]
    }
    for qid, entry in navigation["questions"].items():
        system = systems[entry["sample_id"]]
        ids = entry["selected_session_ids"]
        text = system._serialize_raw_sessions([system.raw_sessions[s] for s in ids])
        if (
            ids != evidence[qid]["raw_session_ids"]
            or sha_bytes(text) != evidence[qid]["reader_evidence_sha256"]
        ):
            raise ValueError("Raw Reader evidence differs from the frozen baseline")
    return {"source_sha256": expected_sha, "matched_questions": len(evidence)}


def prepare_sources(data_file, navigation_file):
    dataset = json.loads(data_file.read_text())
    navigation = json.loads(navigation_file.read_text())
    if navigation["dataset_sha256"] != content_hash(dataset):
        raise ValueError("Frozen navigation dataset differs")
    for key, value in A3_RAW_SESSIONS_ADJACENT_RETRIEVAL.public_dict().items():
        if navigation["navigation"].get(key) != value:
            raise ValueError(f"Frozen navigation policy differs: {key}")
    conversations = paired.select_questions(dataset, dataset)
    expected, systems = {}, {}
    behavior = CompletionBehavior(500, True, None, retry_delays=(0,), require_json_answer=True)
    for conversation in conversations:
        sid = conversation["sample_id"]
        system = PropMemSystem(
            embedding_client=object(),
            use_propositions=False,
            use_clustering=False,
            answer_behavior=behavior,
            retrieval_config=A3_RAW_SESSIONS_ADJACENT_RETRIEVAL,
        )
        system.ingest_conversation(
            {"conversation": conversation["conversation"]}, object(), "frozen-no-extraction"
        )
        systems[sid] = system
        for question in conversation["qa"]:
            qid = question["question_id"]
            entry = navigation["questions"][qid]
            if entry["question"] != question["question"] or entry["sample_id"] != sid:
                raise ValueError("Frozen navigation question mismatch")
            # Replay is explicitly answer-free; generated answers never enter here.
            if set(entry) - {
                "sample_id",
                "question",
                "selected_session_ids",
                "seed_session_ids",
                "historical_evidence_sha256",
            }:
                raise ValueError("Unexpected fields in answer-free navigation")
            ids = entry["selected_session_ids"]
            if len(ids) != len(set(ids)) or any(i not in system.raw_sessions for i in ids):
                raise ValueError("Invalid frozen session identifiers")
            expected[qid] = {"sample_id": sid, **question}
    if set(expected) != set(navigation["questions"]) or len(expected) != 1986:
        raise ValueError("Expected all 1,986 source questions")
    return dataset, navigation, expected, systems, behavior


def checked_stage(path, identity_sha, qid, work):
    saved = checkpoints.checked_checkpoint(path, identity_sha, qid)
    if saved is not None:
        return saved
    value = work()
    if not isinstance(value.get("answer"), str) or not value["answer"].strip():
        raise ValueError("Stage returned no final answer")
    diag = value.get("diagnostics", {})
    if (
        diag.get("anchored_status") == "reader_error_fallback"
        or diag.get("review_status") == "request_error"
        or diag.get("status") == "request_error"
    ):
        raise RuntimeError("Stage reported a request error; not accepting fallback as completion")
    checkpoints.checkpoint(path, identity_sha, qid, value)
    return value


class Campaign:
    def __init__(self, args, identity, expected, systems, navigation, behavior, client):
        self.args, self.identity = args, identity
        self.identity_sha = content_hash(identity)
        self.expected, self.systems, self.navigation = expected, systems, navigation
        self.behavior, self.client = behavior, client
        self.output = args.output_dir
        self.grades = scoring.GradeCache(self.output, self.identity_sha, self.grade)

    def bound(self, qid, stage, judge=False):
        return bind_request_client(
            self.client,
            directory=self.output / ("judge_traces" if judge else "reader_traces"),
            metadata={
                "question_id": qid,
                "stage": stage,
                "sample_id": self.expected[qid]["sample_id"],
            },
            identity_sha=self.identity_sha,
            model=self.args.judge_model if judge else self.args.model,
            reasoning_effort=None if judge else self.args.reasoning_effort,
            max_output_tokens=None if judge else self.args.max_output_tokens,
        )

    def grade(self, qid, question, reference, answer):
        return scoring.fixed_judge(
            question, reference, answer, self.bound(qid, "Judge", True), self.args.judge_model
        )

    def run_question(self, qid):
        question = self.expected[qid]
        sid, text = question["sample_id"], question["question"]
        system = self.systems[sid]
        stem = sha_bytes(qid)

        def path(stage):
            return self.output / "stage_checkpoints" / stage / f"{stem}.json"

        ids = self.navigation["questions"][qid]["selected_session_ids"]
        base_sessions = [system.raw_sessions[i] for i in ids]
        base_hash = sha_bytes(system._serialize_raw_sessions(base_sessions))

        def rsr_work():
            answer = system._generate_answer_from_raw_sessions(
                text,
                base_sessions,
                system._identify_entity(text),
                self.bound(qid, "RSR"),
                self.args.model,
                is_inferential=system._is_inferential(text),
                behavior=self.behavior,
            )
            answer = strip_answer_prefix(answer)
            return {
                "answer": strip_answer_prefix(answer),
                "session_ids": ids,
                "diagnostics": {"evidence_sha256": base_hash},
            }

        rsr = checked_stage(path("RSR"), self.identity_sha, qid, rsr_work)
        route = effective_route(text, A16_NAME, rsr["answer"])
        selected, recall = base_sessions, {}
        if route is not None:
            if route != "list":
                raise ValueError("Unexpected LR route")
            selected, recall = supplement_list_sessions(system, text, base_sessions)
        selected_ids = [s.session_id for s in selected]
        evidence_hash = sha_bytes(system._serialize_raw_sessions(selected))

        def lr_work():
            if route is None:
                return {
                    "answer": rsr["answer"],
                    "session_ids": selected_ids,
                    "diagnostics": {"status": "unrouted", "shared_new_rsr": True},
                }
            answer, diag = compact_anchored_answer(
                system,
                text,
                rsr["answer"],
                ids,
                selected,
                self.bound(qid, "LR"),
                self.args.model,
                self.behavior,
                route,
                require_new_evidence=False,
            )
            return {
                "answer": strip_answer_prefix(answer),
                "session_ids": selected_ids,
                "diagnostics": {
                    **diag,
                    "recall": recall,
                    "upstream_answer_sha256": content_hash(rsr["answer"]),
                },
            }

        lr = checked_stage(path("LR"), self.identity_sha, qid, lr_work)

        def sc_work():
            if route is None:
                return {
                    "answer": lr["answer"],
                    "session_ids": selected_ids,
                    "diagnostics": {"status": "unrouted", "shared_new_lr": True},
                }
            answer, diag = scope_review_answer(
                system,
                text,
                rsr["answer"],
                lr["answer"],
                selected,
                self.bound(qid, "SC"),
                self.args.model,
                self.behavior,
            )
            return {
                "answer": strip_answer_prefix(answer),
                "session_ids": selected_ids,
                "diagnostics": {**diag, "upstream_answer_sha256": content_hash(lr["answer"])},
            }

        sc = checked_stage(path("SC"), self.identity_sha, qid, sc_work)

        def pg_work():
            answer, diag = review_answer(
                system,
                text,
                sc["answer"],
                selected,
                self.bound(qid, "PG"),
                self.args.model,
                self.behavior,
            )
            return {
                "answer": answer,
                "session_ids": selected_ids,
                "diagnostics": {**diag, "upstream_answer_sha256": content_hash(sc["answer"])},
            }

        pg = checked_stage(path("PG"), self.identity_sha, qid, pg_work)

        def var_work():
            answer, diag = review_path(
                system,
                text,
                pg["answer"],
                sc["answer"],
                self.bound(qid, "Full_VAR"),
                self.args.model,
                self.behavior,
                POLICIES[P1],
            )
            return {
                "answer": answer,
                "session_ids": selected_ids,
                "diagnostics": {
                    **diag,
                    "upstream_answer_sha256": content_hash(pg["answer"]),
                    "previous_answer_sha256": content_hash(sc["answer"]),
                },
            }

        var = checked_stage(path("Full_VAR"), self.identity_sha, qid, var_work)

        def no_verifier_work():
            answer, diag = mechanism.frozen_no_verifier(
                {"predicted": pg["answer"]}, (var["answer"], var["diagnostics"])
            )
            return {"answer": answer, "session_ids": selected_ids, "diagnostics": diag}

        no_verifier = checked_stage(
            path("VAR_NoVerifier"), self.identity_sha, qid, no_verifier_work
        )
        generated = {"PG": pg, "Full_VAR": var, "VAR_NoVerifier": no_verifier}
        rows = {}
        for arm, value in generated.items():
            row_path = self.output / arm / "result_checkpoints" / f"{stem}.json"
            saved = checkpoints.checked_checkpoint(row_path, self.identity_sha, qid)
            if saved is not None and saved.get("judge_status") == "ok":
                rows[arm] = saved
                continue
            answer = value["answer"]
            grade, origin = self.grades.get(qid, text, question.get("answer", ""), answer)
            if grade.get("judge_status") != "ok":
                raise RuntimeError("Judge request failed; generated stages are checkpointed")
            row = {
                "question_id": qid,
                "sample_id": sid,
                "question": text,
                "category": question["category"],
                "ground_truth": question.get("answer", ""),
                "predicted": answer,
                "answer_status": "ok",
                "f1": evaluation.compute_f1(answer, question.get("answer", "")),
                **grade,
                "judge_reuse_source": origin,
                "experiment_origin": (
                    "fixed_proposal_counterfactual_from_same_sol_run"
                    if arm == "VAR_NoVerifier"
                    else "fresh_target_model_answers_frozen_retrieval"
                ),
                "reader_model": self.args.model,
                "answer_diagnostics": {
                    "raw_session_ids": selected_ids,
                    "base_a3_session_ids": ids,
                    "reader_evidence_sha256": evidence_hash,
                    "full_a3_evidence_sha256": base_hash,
                    "fresh_upstream_answers": {
                        "RSR": rsr["answer"],
                        "LR": lr["answer"],
                        "SC": sc["answer"],
                        "PG": pg["answer"],
                    },
                    "premise_guard": pg["diagnostics"],
                    "quality_review": value["diagnostics"] if arm != "PG" else {},
                    "targeted_route": route,
                },
            }
            checkpoints.checkpoint(row_path, self.identity_sha, qid, row)
            rows[arm] = row
        return rows


def load_records(output, identity_sha, expected):
    records = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for path in (output / arm / "result_checkpoints").glob("*.json"):
            envelope = json.loads(path.read_text())
            qid = envelope["question_id"]
            if qid not in expected:
                raise ValueError("Unexpected checkpoint question")
            row = checkpoints.checked_checkpoint(path, identity_sha, qid)
            if row.get("judge_status") == row.get("answer_status") == "ok":
                records[arm][qid] = row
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
                        "fixed_proposal_counterfactual_from_same_sol_run"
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
    p.add_argument("--model", default="gpt-5.6-sol")
    p.add_argument("--judge-model", default="gpt-5.2")
    p.add_argument(
        "--reasoning-effort",
        choices=("none", "low", "medium", "high", "xhigh", "max"),
        default="low",
    )
    p.add_argument("--max-output-tokens", type=int, default=16384)
    p.add_argument("--request-rpm", type=float, default=28)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--max-new-questions", type=int)
    p.add_argument("--seed", type=int, default=20260917)
    p.add_argument("--run-id", default="sol_low_r1_20260917")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--analyze", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.appid != EXPECTED_APPID or args.model != "gpt-5.6-sol" or args.judge_model != "gpt-5.2":
        raise ValueError(
            "This campaign uses the specified appid, Sol Reader and frozen GPT-5.2 Judge"
        )
    if not 0 < args.request_rpm <= 30 or not 1 <= args.workers <= 12:
        raise ValueError("Invalid workers or RPM; authorized ceiling is 30")
    if not 0 < args.max_output_tokens <= 16384:
        raise ValueError("Output budget exceeds the planned 16,384 tokens")
    if args.max_new_questions is not None and args.max_new_questions < 1:
        raise ValueError("Question limit must be positive")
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
                    "reasoning_effort": args.reasoning_effort,
                    "max_output_tokens": args.max_output_tokens,
                    "request_rpm_all_http_attempts": args.request_rpm,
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
        base_url, credential_fingerprint = load_authorized_key(args.keys_file, args.appid)
        # One shared client means Reader, Judge and all SDK retries share this pacer.
        config = RoleConfig(
            "reader",
            args.model,
            base_url,
            "SOL_RUN_API_KEYS",
            "SOL_RUN_API_KEY",
            240,
            2,
            1,
            args.request_rpm,
        )
        dependencies = sorted(set(DEPENDENCIES))
        identity = {
            "schema_version": 1,
            "run_id": args.run_id,
            "dataset_sha256": content_hash(dataset),
            "navigation_file_sha256": sha(args.navigation),
            "frozen_evidence_audit": evidence_audit,
            "model": args.model,
            "reasoning_effort": args.reasoning_effort,
            "max_completion_tokens": args.max_output_tokens,
            "judge_model": args.judge_model,
            "judge_max_completion_tokens": scoring.JUDGE_TOKENS,
            "run_judge": True,
            "appid": args.appid,
            "credential_pool_size": 1,
            "credential_sha256": credential_fingerprint,
            "gateway": config.public_dict(),
            "sampling": "provider default temperature; explicit low reasoning unless overridden",
            "request_pacing": (
                "all Reader/Judge physical HTTP attempts share one pacer, including SDK retries"
            ),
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
                f"single appid, {args.request_rpm} RPM total",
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
