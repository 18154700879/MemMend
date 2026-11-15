#!/usr/bin/env python3
"""Run a bounded false-premise review on frozen A18 answers and raw sources."""

from __future__ import annotations

import argparse
import copy
import fcntl
import hashlib
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import run_propmem_paired_benchmark as paired
from dotenv import load_dotenv

from agents_memory import evaluation
from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.gateway import create_openai_client, resolve_role_config
from agents_memory.propmem import PropMemSystem
from agents_memory.propmem_premise import (
    A19_NAME,
    DEFAULT_POLICY,
    policy_manifest,
    review_answer,
    review_route,
)
from agents_memory.propmem_profiles import (
    resolve_propmem_profile,
    validate_profile_model_environment,
)

ROOT = Path(__file__).resolve().parents[1]
ANCHOR = "a18_a16_scope_review"
DEFAULT_SOURCE = ROOT / "data/a18_reuse_a16_20260913/full1986"
DEPENDENCIES = (
    "scripts/run_propmem_a19_reuse.py",
    "scripts/run_propmem_paired_benchmark.py",
    "scripts/probe_propmem_gateway.py",
    "src/agents_memory/propmem_premise.py",
    "src/agents_memory/propmem.py",
    "src/agents_memory/propmem_targeted.py",
    "src/agents_memory/propmem_profiles.py",
    "src/agents_memory/propmem_retrieval.py",
    "src/agents_memory/propmem_reader_experiments.py",
    "src/agents_memory/evaluation.py",
    "src/agents_memory/gateway.py",
    "src/agents_memory/checkpoint.py",
    "src/agents_memory/systems/_helpers.py",
    "src/agents_memory/token_tracker.py",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path: Path):
    return json.loads(path.read_text())


def select_ids(rows: list[dict], ids_file: Path | None, sample_size: int | None, seed: int):
    """Selection is fixed before reviewing; scores/labels never select a route."""
    selected = list(rows)
    if ids_file:
        requested = read(ids_file)
        if not isinstance(requested, list) or not all(isinstance(q, str) for q in requested):
            raise ValueError("Question IDs file must be a JSON list of full or short IDs")
        aliases = {
            alias: row["question_id"]
            for row in rows
            for alias in (row["question_id"], ":".join(row["question_id"].split(":")[:2]))
        }
        if any(q not in aliases for q in requested):
            raise ValueError("Selection contains an unknown question ID")
        full_ids = [aliases[q] for q in requested]
        if len(full_ids) != len(set(full_ids)):
            raise ValueError("Selection contains duplicate questions")
        selected = [r for r in rows if r["question_id"] in set(full_ids)]
    if sample_size is not None:
        if sample_size < 1:
            raise ValueError("Sample size must be positive")
        ordered = sorted(selected, key=lambda r: content_hash([seed, r["question"]]))
        ids = {r["question_id"] for r in ordered[:sample_size]}
        selected = [r for r in selected if r["question_id"] in ids]
    if not selected:
        raise ValueError("Question selection is empty")
    return selected


def prepare(args):
    source = args.source_dir.resolve()
    manifest = read(source / "manifest.json")
    identity = manifest["identity"]
    if manifest["status"] != "complete" or not identity["run_judge"]:
        raise ValueError("A19 requires complete, judged A18 anchors")
    payload = read(source / f"{ANCHOR}_results.json")
    if payload["gateway_configuration"] != identity:
        raise ValueError("A18 results do not match the source manifest")
    profile = resolve_propmem_profile(identity["profile"]["profile"])
    if json.loads(json.dumps(profile.public_dict())) != identity["profile"]:
        raise ValueError("Anchor model or sampling profile has changed")
    for relative, expected_sha in identity["code_sha256"].items():
        if sha(source / "runtime_code" / relative) != expected_sha:
            raise ValueError(f"Frozen source code was modified: {relative}")
    for relative in ("src/agents_memory/propmem.py", "src/agents_memory/evaluation.py"):
        if sha(ROOT / relative) != identity["code_sha256"][relative]:
            raise ValueError(f"Source serialization or scoring differs from A18: {relative}")
    dataset = read(args.data_file)
    if content_hash(dataset) != identity["dataset_sha256"]:
        raise ValueError("Dataset differs from A18")
    conversations = paired.select_questions(dataset, dataset)
    expected = {
        qa["question_id"]: {"sample_id": conv["sample_id"], **qa}
        for conv in conversations
        for qa in conv["qa"]
    }
    rows = payload["results"]
    if len(rows) != len({r["question_id"] for r in rows}) or {
        r["question_id"] for r in rows
    } != set(expected):
        raise ValueError("A18 question inventory is missing or duplicated")
    for row in rows:
        question = expected[row["question_id"]]
        for key in ("question", "sample_id", "category"):
            if row[key] != question[key]:
                raise ValueError(f"Anchor question mismatch: {key}")
        if row["ground_truth"] != question.get("answer", ""):
            raise ValueError("Anchor reference differs from the dataset")
        if row.get("answer_status") != "ok" or row.get("judge_status") != "ok":
            raise ValueError("A18 contains an unsuccessful answer or grade")
        if not isinstance(row.get("predicted"), str) or not row["predicted"].strip():
            raise ValueError("A18 contains a missing answer")
    selected = select_ids(rows, args.question_ids_file, args.sample_size, args.sample_seed)
    systems = {}
    for conv in conversations:
        if conv["sample_id"] not in {r["sample_id"] for r in selected}:
            continue
        system = PropMemSystem(
            embedding_model=profile.embedding_model,
            extraction_behavior=profile.extraction,
            answer_behavior=profile.answer,
            retrieval_config=paired.resolve_propmem_retrieval(paired.BASELINE),
        )
        system.use_propositions = system.use_clustering = False
        # The legacy ingester creates a default API client when passed None,
        # even with extraction disabled. A sentinel keeps preparation offline.
        system.ingest_conversation(
            {"conversation": conv["conversation"]}, object(), profile.extraction_model
        )
        systems[conv["sample_id"]] = system
    for row in selected:
        system = systems[row["sample_id"]]
        diagnostic = row["answer_diagnostics"]
        sessions = [system.raw_sessions[sid] for sid in diagnostic["raw_session_ids"]]
        evidence = system._serialize_raw_sessions(sessions)
        if hashlib.sha256(evidence.encode()).hexdigest() != diagnostic["reader_evidence_sha256"]:
            raise ValueError(f"A18 exact source evidence differs: {row['question_id']}")
    provenance = {
        "source_dir": str(source),
        "manifest_sha256": sha(source / "manifest.json"),
        "results_sha256": sha(source / f"{ANCHOR}_results.json"),
        "dataset_sha256": identity["dataset_sha256"],
    }
    return selected, expected, systems, profile, provenance


def checked_checkpoint(path: Path, identity_sha: str, question_id: str):
    if not path.exists():
        return None
    saved = read(path)
    if saved.get("identity_sha256") != identity_sha or saved.get("question_id") != question_id:
        raise ValueError("Checkpoint identity mismatch")
    if content_hash(saved["value"]) != saved.get("value_sha256"):
        raise ValueError("Checkpoint content was modified")
    return saved["value"]


def checkpoint(path: Path, identity_sha: str, question_id: str, value):
    atomic_write_json(
        path,
        {
            "identity_sha256": identity_sha,
            "question_id": question_id,
            "value": value,
            "value_sha256": content_hash(value),
        },
    )


def score_result(anchor: dict, answer: str, diagnostics: dict) -> dict:
    """Unchanged answers share their exact original score, including wrong ones."""
    row = copy.deepcopy(anchor)
    row["predicted"] = answer
    row["historical_anchor_reused"] = True
    row["shared_anchor_result"] = answer == anchor["predicted"]
    row["answer_diagnostics"]["premise_guard"] = diagnostics
    row["answer_diagnostics"]["premise_anchor_sha256"] = content_hash(anchor["predicted"])
    row["judge_reused"] = row["shared_anchor_result"]
    if not row["judge_reused"]:
        row["f1"] = evaluation.compute_f1(answer, row["ground_truth"])
        row.update(evaluation.evaluate_with_judge(row["question"], row["ground_truth"], answer))
    return row


def needs_retry(row: dict) -> bool:
    return (
        row.get("judge_status") != "ok"
        or row.get("answer_diagnostics", {}).get("premise_guard", {}).get("review_status")
        == "request_error"
    )


def configure_review_roles(profile) -> dict:
    """Resolve only the two roles used here, with explicit shared-key fallback."""
    roles = {}
    for role, model in (("reader", profile.reader_model), ("evaluator", profile.judge_model)):
        prefix = role.upper()
        if not any(os.environ.get(f"{prefix}_{suffix}") for suffix in ("API_KEYS", "API_KEY")):
            for suffix in ("API_KEYS", "API_KEY"):
                if os.environ.get(f"OPENAI_{suffix}"):
                    os.environ[f"{prefix}_{suffix}"] = os.environ[f"OPENAI_{suffix}"]
        roles[role] = resolve_role_config(
            role,
            model=model,
            base_url_env=f"{prefix}_BASE_URL",
            keys_env=f"{prefix}_API_KEYS",
            single_env=f"{prefix}_API_KEY",
            default_base_url=os.environ.get("GATEWAY_BASE_URL")
            or os.environ.get("OPENAI_BASE_URL"),
        )
    return roles


def run_question(anchor, system, client, profile, output, identity_sha):
    qid = anchor["question_id"]
    stem = hashlib.sha256(qid.encode()).hexdigest()
    rounds_path = output / "review_rounds" / f"{stem}.json"
    answer_path = output / "answer_checkpoints" / f"{stem}.json"
    row_path = output / "result_checkpoints" / f"{stem}.json"
    result = checked_checkpoint(answer_path, identity_sha, qid)
    if result is None:
        rounds = checked_checkpoint(rounds_path, identity_sha, qid) or []

        def save_round(record):
            if record["round"] != len(rounds) + 1:
                raise ValueError("Review round sequence changed")
            rounds.append(record)
            checkpoint(rounds_path, identity_sha, qid, rounds)

        captured = paired.capture_reader_client(
            client,
            output / "reader_traces",
            {
                "variant": A19_NAME,
                "sample_id": anchor["sample_id"],
                "question_id": qid,
                "phase": "premise_review",
            },
        )
        start = time.monotonic()
        answer, diagnostics = review_answer(
            system,
            anchor["question"],
            anchor["predicted"],
            [system.raw_sessions[sid] for sid in anchor["answer_diagnostics"]["raw_session_ids"]],
            captured,
            profile.reader_model,
            profile.answer,
            prior_rounds=tuple(rounds),
            on_round=save_round,
        )
        diagnostics["elapsed_seconds_this_attempt"] = time.monotonic() - start
        result = {"answer": answer, "diagnostics": diagnostics}
        if diagnostics["review_status"] != "request_error":
            checkpoint(answer_path, identity_sha, qid, result)
    row = score_result(anchor, result["answer"], result["diagnostics"])
    checkpoint(row_path, identity_sha, qid, row)
    return row


def summarize(anchors: list[dict], rows: list[dict], expected: dict) -> dict:
    selected = [expected[r["question_id"]] for r in anchors]
    baseline = {r["question_id"]: r for r in anchors}
    scored = [r for r in rows if r.get("judge_status") == "ok"]
    diffs = [sum(r[k] - baseline[r["question_id"]][k] for k in paired.JUDGE_KEYS) for r in scored]
    return {
        "n_selected": len(anchors),
        "n_recorded": len(rows),
        "baseline": paired.summarize(anchors, selected),
        "candidate": paired.summarize(rows, selected),
        "changed_answers": sum(
            r["predicted"] != baseline[r["question_id"]]["predicted"] for r in rows
        ),
        "review_status": dict(
            Counter(r["answer_diagnostics"]["premise_guard"]["review_status"] for r in rows)
        ),
        "routes": dict(Counter(r["answer_diagnostics"]["premise_guard"]["route"] for r in rows)),
        "judge_reused": sum(r["judge_reused"] for r in rows),
        "judge_scored_pairs": len(scored),
        "judge_improved": sum(d > 0 for d in diffs),
        "judge_regressed": sum(d < 0 for d in diffs),
        "net_judge_dimension_passes": sum(diffs),
        "review_rounds": sum(len(r["answer_diagnostics"]["premise_guard"]["rounds"]) for r in rows),
        "review_usage": {
            k: sum(
                (round_.get("usage") or {}).get(k, 0) or 0
                for row in rows
                for round_ in row["answer_diagnostics"]["premise_guard"]["rounds"]
            )
            for k in ("prompt_tokens", "completion_tokens", "total_tokens")
        },
        "retryable_rows": sum(needs_retry(r) for r in rows),
        "note": (
            "Frozen A18 reused; only accepted changes are rescored. "
            "Known cases are diagnostic, not held-out evidence."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--question-ids-file", type=Path)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--sample-seed", type=int, default=20260914)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--request-rpm", type=float, default=90)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.concurrency < 1 or args.request_rpm <= 0:
        raise ValueError("Concurrency and request rate must be positive")
    output, source = args.output_dir.resolve(), args.source_dir.resolve()
    if output == source or source in output.parents or output in source.parents:
        raise ValueError("Output must be separate from the frozen source run")
    anchors, expected, systems, profile, provenance = prepare(args)
    routes = Counter(review_route(row["question"], row["predicted"]) for row in anchors)
    print(
        json.dumps(
            {
                "status": "A18_anchors_and_exact_sources_verified",
                "n_selected": len(anchors),
                "routes": routes,
                "max_review_calls": routes["review"] * DEFAULT_POLICY.max_rounds,
                "reader_model": profile.reader_model,
                "judge_model": profile.judge_model,
                "new_a3_a16_a18_calls": 0,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    if args.dry_run:
        return
    load_dotenv(ROOT / ".env")
    validate_profile_model_environment(profile)
    for role in ("READER", "EVALUATOR"):
        os.environ[f"OPENAI_{role}_REQUESTS_PER_MINUTE"] = str(args.request_rpm)
    roles = configure_review_roles(profile)
    os.environ.setdefault("EVALUATOR_BASE_URL", roles["evaluator"].base_url)
    identity = {
        "variant": A19_NAME,
        "source": provenance,
        "profile": profile.public_dict(),
        "roles": {k: v.public_dict() for k, v in roles.items()},
        "selection": [r["question_id"] for r in anchors],
        "policy": policy_manifest(),
        "code_sha256": {p: sha(ROOT / p) for p in DEPENDENCIES},
    }
    identity = json.loads(json.dumps(identity))
    identity_sha = content_hash(identity)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            if not args.resume or read(manifest_path)["identity"] != identity:
                raise ValueError(
                    "Existing output requires --resume with an identical frozen identity"
                )
        elif args.resume:
            raise ValueError("Cannot resume without a manifest")
        atomic_write_json(
            manifest_path,
            {
                "status": "running",
                "identity": identity,
                "started_at": datetime.now(timezone.utc).isoformat(),
            },
        )
        for relative in DEPENDENCIES:
            destination = output / "runtime_code" / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes((ROOT / relative).read_bytes())
        rows, pending = {}, []
        for anchor in anchors:
            qid = anchor["question_id"]
            path = (
                output / "result_checkpoints" / (hashlib.sha256(qid.encode()).hexdigest() + ".json")
            )
            saved = checked_checkpoint(path, identity_sha, qid)
            if saved is not None and not needs_retry(saved):
                rows[qid] = saved
            else:
                pending.append(anchor)
        client = create_openai_client(roles["reader"])
        judge_client, _ = evaluation.configure_evaluator(model=profile.judge_model)
        evaluation._EVALUATOR_CLIENT = paired.capture_reader_client(
            judge_client, output / "judge_traces", {"phase": "a19_judge"}
        )

        def persist():
            ordered = [rows[r["question_id"]] for r in anchors if r["question_id"] in rows]
            report = summarize(anchors, ordered, expected)
            atomic_write_json(
                output / f"{A19_NAME}_results.json",
                {
                    "system": "PropMem",
                    "variant": A19_NAME,
                    "gateway_configuration": identity,
                    "summary": report["candidate"],
                    "results": ordered,
                },
            )
            atomic_write_json(output / "comparison_summary.json", report)
            return report

        try:
            with ThreadPoolExecutor(max_workers=args.concurrency) as executor:
                futures = {
                    executor.submit(
                        run_question,
                        r,
                        systems[r["sample_id"]],
                        client,
                        profile,
                        output,
                        identity_sha,
                    ): r["question_id"]
                    for r in pending
                }
                for future in as_completed(futures):
                    row = future.result()
                    rows[row["question_id"]] = row
                    persist()
                    diag = row["answer_diagnostics"]["premise_guard"]
                    print(
                        f"{len(rows)}/{len(anchors)} {':'.join(row['question_id'].split(':')[:2])} "
                        f"{diag['review_status']} {diag['decision']}",
                        flush=True,
                    )
            report = persist()
            status = "complete" if not report["retryable_rows"] else "completed_with_review_errors"
            atomic_write_json(
                manifest_path,
                {
                    "status": status,
                    "identity": identity,
                    "finished_at": datetime.now(timezone.utc).isoformat(),
                },
            )
            print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
        finally:
            client.close()
            judge_client.close()


if __name__ == "__main__":
    main()
