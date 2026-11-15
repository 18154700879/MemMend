#!/usr/bin/env python3
"""Run A18 against complete, immutable A3/A16 anchors; never regenerate them."""
from __future__ import annotations

import argparse
import ast
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
from datetime import datetime, timezone

import run_propmem_paired_benchmark as paired


ROOT = Path(__file__).resolve().parents[1]
A3, A16, A18 = paired.BASELINE, paired.A16_NAME, paired.A18_NAME
NAMES = (A3, A16, A18)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def transient_review(row: dict) -> bool:
    diagnostic = row.get("answer_diagnostics", {})
    error = str(diagnostic.get("anchored_error", "")).lower()
    return diagnostic.get("anchored_status") == "reader_error_fallback" and any(
        marker in error for marker in (
            "connection error", "timeout", "timed out", "rate limit",
            "status code: 429", "status code: 500", "status code: 502",
            "status code: 503", "status code: 504",
        )
    )


def needs_retry(row: dict | None) -> bool:
    return row is None or row.get("answer_status") != "ok" or row.get("judge_status") != "ok" or transient_review(row)


def review_question(question, question_id, *, anchor, baseline, system, session_ids,
                    client, profile, output, identity_sha, sample_id, attempt):
    checkpoint = output / "answer_checkpoints" / (hashlib.sha256(question_id.encode()).hexdigest() + ".json")
    if checkpoint.exists():
        saved = json.loads(checkpoint.read_text())
        if saved["identity_sha256"] != identity_sha or saved["question_id"] != question_id or saved["question"] != question:
            raise ValueError("Reader checkpoint identity mismatch")
        if paired.content_hash(saved["result"]) != saved["result_sha256"]:
            raise ValueError("Reader checkpoint was modified")
        return saved["result"]
    begun = time.monotonic()
    sessions = [system.raw_sessions[sid] for sid in session_ids]
    captured = paired.capture_reader_client(client, output / "reader_traces", {
        "variant": A18, "sample_id": sample_id, "question_id": question_id,
        "question_sha256": hashlib.sha256(question.encode()).hexdigest(), "attempt": attempt,
    })
    value, details = paired.scope_review_answer(system, question, baseline["predicted"], anchor["predicted"], sessions, captured, profile.reader_model, profile.answer)
    for prefix in ("Answer:", "A:", "answer:"):
        if value.startswith(prefix):
            value = value[len(prefix):].strip()
    source_fields = {"navigation_replayed", "targeted_route", "added_session_ids", "added_evidence_chars",
                     "recall_query_tokens", "raw_session_ids", "base_a3_session_ids", "shared_memory_sha256",
                     "full_a3_evidence_sha256", "full_a3_evidence_chars", "reader_evidence_sha256", "reader_evidence_chars"}
    diagnostic = {**{k: v for k, v in anchor["answer_diagnostics"].items() if k in source_fields}, **details,
                  "anchor_answer_sha256": hashlib.sha256(anchor["predicted"].encode()).hexdigest(),
                  "anchor_variant": A16, "upstream_reader_fallbacks": 0,
                  "historical_anchor_reused": True, "baseline_response_reused": False,
                  "answer_elapsed_seconds": time.monotonic() - begun}
    result = {"answer": value, "answer_diagnostics": diagnostic}
    if not transient_review({"answer_diagnostics": diagnostic}):
        paired.atomic_write_json(checkpoint, {"identity_sha256": identity_sha,
            "question_id": question_id, "question": question, "result": result,
            "result_sha256": paired.content_hash(result)})
    return result


def verify_policy(source: Path, identity: dict) -> None:
    """Allow the added A18 definitions, while checking all existing behavior."""
    for relative, digest in identity["code_sha256"].items():
        snapshot = source / "runtime_code" / relative
        if sha(snapshot) != digest:
            raise ValueError(f"Source runtime snapshot changed: {relative}")
        if relative not in ("scripts/run_propmem_paired_benchmark.py", "src/agents_memory/propmem_targeted.py"):
            if sha(ROOT / relative) != digest:
                raise ValueError(f"Anchor implementation differs: {relative}")
    relative = "src/agents_memory/propmem_targeted.py"
    old = ast.parse((source / "runtime_code" / relative).read_text())
    current = ast.parse((ROOT / relative).read_text())

    def definitions(tree):
        result = {}
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                result[node.name] = ast.dump(node, include_attributes=False)
            elif isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        result[target.id] = ast.dump(node, include_attributes=False)
        return result

    allowed = {"route_for_variant", "policy_manifest", "TARGETED_VARIANTS", "ANCHORED_VARIANTS"}
    now = definitions(current)
    for name, value in definitions(old).items():
        if name not in allowed and now.get(name) != value:
            raise ValueError(f"Anchor policy changed: {name}")
    policy = paired.policy_manifest()
    for key, value in identity["targeted_policy"].items():
        if policy.get(key) != value:
            raise ValueError(f"Anchor policy metadata changed: {key}")


def load_anchors(source: Path, expected: list[dict], profile, navigation_sha: str):
    manifest = json.loads((source / "manifest.json").read_text())
    identity = manifest["identity"]
    if manifest["status"] != "complete" or not identity["run_judge"]:
        raise ValueError("Anchors must be a complete, judged run")
    if identity["profile"] != json.loads(json.dumps(profile.public_dict())):
        raise ValueError("Anchor model or sampling profile differs")
    if identity["replay_navigation_sha256"] != navigation_sha:
        raise ValueError("Anchor navigation differs")
    if identity["selection_sha256"] != paired.content_hash([q["question_id"] for q in expected]):
        raise ValueError("Anchor question selection differs")
    verify_policy(source, identity)
    expected_by_id = {q["question_id"]: q for q in expected}
    indexed = {}
    for name in (A3, A16):
        payload = json.loads((source / f"{name}_results.json").read_text())
        if payload["gateway_configuration"] != identity:
            raise ValueError(f"Mixed anchor identity: {name}")
        rows = payload["results"]
        indexed[name] = {r["question_id"]: r for r in rows}
        if len(rows) != len(indexed[name]) or indexed[name].keys() != expected_by_id.keys():
            raise ValueError(f"Missing or duplicate anchor questions: {name}")
        for qid, row in indexed[name].items():
            q = expected_by_id[qid]
            for field, expected_field in (("question", "question"), ("sample_id", "sample_id"), ("category", "category"), ("ground_truth", "answer")):
                value = q.get("answer", "") if expected_field == "answer" else q[expected_field]
                if row[field] != value:
                    raise ValueError(f"Anchor question mismatch: {qid} / {field}")
            if row.get("answer_status") != "ok" or row.get("judge_status") != "ok":
                raise ValueError(f"Unsuccessful anchor: {qid}")
            if not isinstance(row.get("predicted"), str) or not row["predicted"].strip():
                raise ValueError(f"Missing anchor answer: {qid}")
            if row["answer_diagnostics"].get("anchored_status") == "reader_error_fallback":
                raise ValueError(f"Failed anchor review: {qid}")
    return identity, indexed


def prepare(args):
    source_data = json.loads(args.data_file.read_text())
    conversations = paired.select_questions(source_data, source_data)
    expected = [{"sample_id": c["sample_id"], **q} for c in conversations for q in c["qa"]]
    profile = paired.resolve_propmem_profile("published_concurrent")
    replay = json.loads(args.navigation.read_text())
    if replay["dataset_sha256"] != paired.content_hash(source_data):
        raise ValueError("Navigation dataset differs")
    source_identity, anchors = load_anchors(args.source_dir, expected, profile, sha(args.navigation))
    if source_identity["dataset_sha256"] != paired.content_hash(source_data):
        raise ValueError("Anchor dataset differs")
    systems, routes = {}, {}
    for conv in conversations:
        system = paired.ReaderExperimentSystem(
            embedding_model=profile.embedding_model, extraction_behavior=profile.extraction,
            answer_behavior=profile.answer, retrieval_config=paired.resolve_propmem_retrieval(A3),
        )
        system.use_propositions = system.use_clustering = False
        system.ingest_conversation({"conversation": conv["conversation"]}, None, profile.extraction_model)
        memory_sha = paired.content_hash(paired.export_memory(system))
        systems[conv["sample_id"]] = system
        for q in conv["qa"]:
            qid = q["question_id"]
            baseline, anchor = anchors[A3][qid], anchors[A16][qid]
            nav = replay["questions"][qid]
            if nav["question"] != q["question"] or nav["sample_id"] != conv["sample_id"]:
                raise ValueError(f"Navigation question mismatch: {qid}")
            ids = nav["selected_session_ids"]
            sessions = [system.raw_sessions[sid] for sid in ids]
            evidence = system._serialize_raw_sessions(sessions)
            evidence_sha = hashlib.sha256(evidence.encode()).hexdigest()
            route = paired.effective_route(q["question"], A18, baseline["predicted"])
            if route != paired.effective_route(q["question"], A16, baseline["predicted"]):
                raise ValueError(f"A18/A16 route differs: {qid}")
            if anchor["answer_diagnostics"]["targeted_route"] != (route or "a3"):
                raise ValueError(f"Historical route differs: {qid}")
            if route is not None:
                if route != "list":
                    raise ValueError("Only the frozen A18 list route is supported")
                sessions, _ = paired.supplement_list_sessions(system, q["question"], sessions)
                routes[qid] = [s.session_id for s in sessions]
            elif anchor["predicted"] != baseline["predicted"]:
                raise ValueError(f"Unrouted anchor differs from A3: {qid}")
            for name, row in ((A3, baseline), (A16, anchor)):
                diagnostic = row["answer_diagnostics"]
                expected_ids = ids if name == A3 else [s.session_id for s in sessions]
                selected = [system.raw_sessions[sid] for sid in expected_ids]
                reader_sha = hashlib.sha256(system._serialize_raw_sessions(selected).encode()).hexdigest()
                if diagnostic["raw_session_ids"] != expected_ids or diagnostic["base_a3_session_ids"] != ids:
                    raise ValueError(f"Anchor source coordinates differ: {name} / {qid}")
                for field, value in (("full_a3_evidence_sha256", evidence_sha), ("reader_evidence_sha256", reader_sha), ("shared_memory_sha256", memory_sha)):
                    if diagnostic[field] != value:
                        raise ValueError(f"Anchor evidence differs: {name} / {qid} / {field}")
    return conversations, expected, profile, source_identity, anchors, systems, routes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--navigation", type=Path, default=ROOT / "data/a3_improvement_20260910/verified_navigation_replay.json")
    parser.add_argument("--protocol-template", type=Path, default=ROOT / "data/a18_rerun_20260913/protocol.json")
    parser.add_argument("--request-rpm", type=float, default=90)
    parser.add_argument("--max-phase-attempts", type=int, default=3)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if args.max_phase_attempts < 1 or args.request_rpm <= 0:
        raise ValueError("Attempts and request rate must be positive")
    if args.output_dir.resolve() == args.source_dir.resolve():
        raise ValueError("Output must be separate from the historical anchors")
    conversations, expected, profile, source_identity, anchors, systems, routes = prepare(args)
    readiness = {"status": "anchors_and_exact_sources_verified", "questions": len(expected),
                 "a18_reader_questions": len(routes), "unchanged_reused_questions": len(expected) - len(routes),
                 "new_a3_calls": 0, "new_a16_calls": 0, "python": sys.executable}
    print(json.dumps(readiness, indent=2), flush=True)
    if args.dry_run:
        return
    paired.validate_profile_model_environment(profile)
    for role in ("READER", "EVALUATOR"):
        os.environ[f"OPENAI_{role}_REQUESTS_PER_MINUTE"] = str(args.request_rpm)
    roles = {c.role: c for c in paired._role_configs(profile, include_judge=True)}
    if {k: v.public_dict() for k, v in roles.items()} != source_identity["roles"]:
        raise ValueError("Gateway role configuration differs from the anchors")
    code_files = list(source_identity["code_sha256"])
    code_files.append(str(Path(__file__).resolve().relative_to(ROOT)))
    provenance = {"directory": str(args.source_dir.resolve()), "manifest_sha256": sha(args.source_dir / "manifest.json"),
                  "result_sha256": {name: sha(args.source_dir / f"{name}_results.json") for name in (A3, A16)},
                  "source_identity": source_identity}
    identity = {**source_identity, "variants": {name: (paired.resolve_propmem_retrieval(A3) if name == A3 else paired.TARGETED_CONFIGS[name]).public_dict() for name in NAMES},
                "code_sha256": {relative: sha(ROOT / relative) for relative in code_files},
                "targeted_policy": paired.policy_manifest(), "run_mode": "a18_replay_with_historical_a3_a16_anchors",
                "reused_anchors": provenance, "request_rpm": args.request_rpm,
                "recovery": {"max_phase_attempts": args.max_phase_attempts, "cache_successful_reader_answers": True,
                             "retry_selection": "answer failure, Judge failure, or transport review fallback only; never F1 or correctness"}}
    identity = json.loads(json.dumps(identity))
    output = args.output_dir
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        if not args.resume or json.loads(manifest_path.read_text())["identity"] != identity:
            raise ValueError("Existing output requires --resume and an identical frozen identity")
    elif args.resume:
        raise ValueError("Cannot resume an output without its manifest")
    output.mkdir(parents=True, exist_ok=True)
    paired.atomic_write_json(manifest_path, {"status": "running", "identity": identity, "python": sys.executable})
    for relative in code_files:
        destination = output / "runtime_code" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, destination)
    if not args.resume:
        historical = output / "anchor_artifacts"
        historical.mkdir()
        for filename in ("manifest.json", f"{A3}_results.json", f"{A16}_results.json"):
            shutil.copy2(args.source_dir / filename, historical / filename)
        (output / "reader_traces").mkdir()
        for path in (args.source_dir / "reader_traces").glob("*.json.gz"):
            shutil.copy2(path, output / "reader_traces" / ("historical_" + path.name))
        protocol = json.loads(args.protocol_template.read_text())
        protocol.update({"created_at_utc": datetime.now(timezone.utc).isoformat(), "run_directory": str(output),
                         "code_sha256": identity["code_sha256"], "reused_anchors": provenance,
                         "new_reader_question_count": len(routes), "new_required_execution_stages": [A18],
                         "comparison_design": "Fixed complete historical A3 and A16 answers, judgments and exact source sessions. Only A18 runs now. Untargeted answers and judgments are reused unchanged.",
                         "stopping_policy": "Run every frozen A18 route. Cache successful Reader answers; retry execution failures only, at most three phase attempts per invocation. Never select by score.",
                         "execution_recovery": identity["recovery"]})
        protocol.pop("rerun_provenance", None)
        protocol.pop("estimated_runtime_minutes_after_connectivity", None)
        paired.atomic_write_json(output / "protocol.json", protocol)
    records = {A3: copy.deepcopy(anchors[A3]), A16: copy.deepcopy(anchors[A16]), A18: {}}
    candidate_path = output / f"{A18}_results.json"
    if args.resume and candidate_path.exists():
        records[A18] = {r["question_id"]: r for r in json.loads(candidate_path.read_text())["results"]}
    for qid, anchor in anchors[A16].items():
        if qid not in routes and qid not in records[A18]:
            row = copy.deepcopy(anchor)
            row["shared_baseline_result"] = True
            row["historical_anchor_reused"] = True
            row["answer_diagnostics"]["answer_elapsed_seconds"] = 0.0
            records[A18][qid] = row

    def persist(name):
        rows = sorted(records[name].values(), key=lambda r: r["question_id"])
        paired.atomic_write_json(output / f"{name}_results.json", {
            "system": "propmem", "variant": name, "gateway_configuration": identity,
            "execution_origin": "historical anchor" if name != A18 else "new A18 reviews plus explicitly reused unrouted anchors",
            "summary": paired.summarize(rows, expected), "results": rows,
        })

    for name in NAMES:
        persist(name)
    identity_sha = paired.content_hash(identity)
    checkpoint_dir = output / "answer_checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    client = paired.create_openai_client(roles["reader"])
    paired.start()
    paired.reset()
    phases = []
    usage_path = output / f"execution_usage_{time.time_ns()}.json"
    try:
        for ordinal, conv in enumerate(conversations, 1):
            system = systems[conv["sample_id"]]
            questions = [q for q in conv["qa"] if q["question_id"] in routes]
            for attempt in range(1, args.max_phase_attempts + 1):
                pending = [q for q in questions if needs_retry(records[A18].get(q["question_id"]))]
                if not pending:
                    break
                print(f"Conversation {ordinal}/{len(conversations)}: {conv['sample_id']} | A18 {len(pending)} reviews | attempt {attempt}", flush=True)
                started, before = time.monotonic(), paired.snapshot()

                def answer(question, *, question_id):
                    return review_question(question, question_id, anchor=anchors[A16][question_id],
                        baseline=anchors[A3][question_id], system=system, session_ids=routes[question_id],
                        client=client, profile=profile, output=output, identity_sha=identity_sha,
                        sample_id=conv["sample_id"], attempt=attempt)

                def on_result(row):
                    records[A18][row["question_id"]] = row
                    persist(A18)

                paired._qa_results({**conv, "qa": pending}, answer, True,
                    answer_concurrency=profile.answer_concurrency, judge_concurrency=profile.judge_concurrency,
                    on_result=on_result, answer_with_question_id=True)
                phases.append({"phase": "answer_and_judge", "variant": A18, "sample_id": conv["sample_id"],
                               "attempt": attempt, "seconds": time.monotonic() - started,
                               "usage": paired.usage_delta(before, paired.snapshot())})
                paired.atomic_write_json(usage_path, {"phases": phases, "total": paired.snapshot(),
                    "note": "New A18 execution only. Historical A3/A16 traces are included separately for standalone cost allocation; no historical requests were made again."})
                failures = [q for q in questions if needs_retry(records[A18].get(q["question_id"]))]
                if failures:
                    print(f"  {len(failures)} execution failures remain; successful Reader checkpoints will be reused.", flush=True)
                    if attempt == args.max_phase_attempts:
                        raise RuntimeError("Execution recovery limit reached; preserve artifacts and resume after connectivity recovers")
                    time.sleep(10)
            print(f"  A18 completed: {sum(qid in records[A18] and not needs_retry(records[A18][qid]) for qid in routes)}/{len(routes)} reviews", flush=True)
    except BaseException:
        paired.atomic_write_json(manifest_path, {"status": "interrupted_or_execution_error", "identity": identity, "python": sys.executable})
        raise
    finally:
        client.close()
    for name in NAMES:
        persist(name)
    paired.atomic_write_json(manifest_path, {"status": "complete", "identity": identity, "python": sys.executable})
    from analyze_propmem_targeted import analyze as analyze_targeted
    from analyze_propmem_paired import analyze as analyze_paired
    paired.atomic_write_json(output / "targeted_audit.json", analyze_targeted(output, output / "protocol.json"))
    paired.atomic_write_json(output / f"paired_audit_vs_{A16}.json", analyze_paired(output, A18, A16))
    health = {"status": "completed_without_execution_errors", "n_expected": len(expected), "new_a18_reviews": len(routes), "variants": {}}
    for name in NAMES:
        rows = list(records[name].values())
        errors = {"answer_failures": sum(r.get("answer_status") != "ok" for r in rows),
                  "judge_failures": sum(r.get("judge_status") != "ok" for r in rows),
                  "review_fallbacks": sum(r.get("answer_diagnostics", {}).get("anchored_status") == "reader_error_fallback" for r in rows)}
        health["variants"][name] = {**errors, "n_recorded": len(rows), "f1": paired.summarize(rows, expected)["failure_zero_conversation_macro_f1"]}
        if len(rows) != len(expected) or any(errors.values()):
            health["status"] = "completed_with_errors"
    paired.atomic_write_json(output / "execution_health.json", health)
    print(json.dumps(health, indent=2), flush=True)
    if health["status"] != "completed_without_execution_errors":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
