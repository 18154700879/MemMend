#!/usr/bin/env python3
"""Compare A3 reader variants using one frozen ingestion per conversation."""
from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import inspect
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

import numpy as np

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.gateway import create_openai_client
from agents_memory.openclaw import embed_texts
from agents_memory.propmem import EXTRACT_PROMPT, PropMemSystem, Proposition, RawSession, RawTurn
from agents_memory.propmem_profiles import resolve_propmem_profile, validate_profile_model_environment
from agents_memory.propmem_reader_experiments import (
    A7_NAME, FULL_DRAFT_VARIANTS, READER_EXPERIMENTS, ReaderExperimentSystem,
    CONCISE_COMPLETE_RULE, capture_reader_client, concise_reader_client,
)
from agents_memory.propmem_retrieval import resolve_propmem_retrieval
from agents_memory.propmem_targeted import (
    A12_NAME, A16_NAME, A17_NAME, A18_NAME, ANCHORED_VARIANTS, TARGETED_CONFIGS, TARGETED_VARIANTS, policy_manifest, effective_route,
    routed_reader_client, supplement_list_sessions,
    anchored_list_answer, compact_anchored_answer, scope_review_answer,
)
from agents_memory.systems._helpers import _qa_results
from agents_memory.token_tracker import reset, snapshot, start
from probe_propmem_gateway import _role_configs

ROOT = Path(__file__).resolve().parents[1]
BASELINE = "a3_raw_sessions_adjacent"
JUDGE_KEYS = ("judge_relevant", "judge_complete", "judge_accurate")


def experiment_names(compare_with: str) -> list[str]:
    names = list(dict.fromkeys([BASELINE, *compare_with.split(",")]))
    if A18_NAME in names and A16_NAME not in names:
        names.insert(names.index(A18_NAME), A16_NAME)
    return names


def experiment_order(names: list[str], seed: int, has_targeted: bool) -> list[str]:
    order = list(names)
    random.Random(seed).shuffle(order)
    if has_targeted:
        order = [BASELINE, *[name for name in order if name != BASELINE]]
    if A18_NAME in order:
        order.remove(A16_NAME)
        order.insert(1, A16_NAME)
    return order


def select_questions(source: list[dict], selected: list[dict]) -> list[dict]:
    """Preserve full-dataset IDs when a selection contains only some QAs."""
    source_by_id = {str(c["sample_id"]): c for c in source}
    output = copy.deepcopy(selected)
    seen = set()
    for conversation in output:
        sample_id = str(conversation["sample_id"])
        original = source_by_id[sample_id]
        if content_hash(conversation["conversation"]) != content_hash(original["conversation"]):
            raise ValueError(f"Source conversation changed: {sample_id}")
        lookup = defaultdict(list)
        for ordinal, qa in enumerate(original["qa"]):
            lookup[content_hash(qa)].append(ordinal)
        full_selection = conversation["qa"] == original["qa"]
        for ordinal, qa in enumerate(conversation["qa"]):
            explicit_id = qa.pop("question_id", None)
            digest = content_hash(qa)
            if digest not in lookup:
                raise ValueError(f"Question not in source: {sample_id}")
            candidates = [f"{sample_id}:{i}:{digest}" for i in lookup[digest]]
            if explicit_id is not None:
                if explicit_id not in candidates:
                    raise ValueError(f"Question ID does not match source: {explicit_id}")
                qid = explicit_id
            elif full_selection:
                qid = f"{sample_id}:{ordinal}:{digest}"
            elif len(candidates) == 1:
                qid = candidates[0]
            else:
                raise ValueError(f"Ambiguous duplicate source question; supply question_id: {sample_id}")
            if qid in seen:
                raise ValueError(f"Duplicate question: {qid}")
            seen.add(qid)
            qa["question_id"] = qid
    return output


def export_memory(system: PropMemSystem) -> dict:
    """JSON-only snapshot: no credentials, clients, questions, or answers."""
    if system.chunks or system.chunk_embeddings:
        raise ValueError("This comparison requires the raw-session A3 ingestion")
    return {
        "schema_version": 1,
        "entity_names": system.entity_names,
        "propositions": [asdict(p) for p in system.propositions],
        "proposition_embeddings": system.proposition_embeddings,
        "raw_sessions": [asdict(s) for s in system.raw_sessions.values()],
        "cluster_centroids": (
            system._cluster_centroids.tolist()
            if system._cluster_centroids is not None else None
        ),
        "cluster_to_indices": {str(k): v for k, v in system._cluster_to_indices.items()},
    }


def import_memory(system: PropMemSystem, state: dict) -> None:
    if state.get("schema_version") != 1:
        raise ValueError("Unsupported memory snapshot")
    if len(state["propositions"]) != len(state["proposition_embeddings"]):
        raise ValueError("Proposition/embedding count mismatch")
    system.entity_names = list(state["entity_names"])
    system.propositions = [Proposition(**p) for p in state["propositions"]]
    system.proposition_embeddings = state["proposition_embeddings"]
    system.raw_sessions = {}
    for item in state["raw_sessions"]:
        turns = tuple(RawTurn(**{**t, "img_url": tuple(t.get("img_url", []))}) for t in item["turns"])
        session = RawSession(**{**item, "turns": turns})
        if session.session_id in system.raw_sessions:
            raise ValueError("Duplicate session in memory snapshot")
        system.raw_sessions[session.session_id] = session
    centroids = state["cluster_centroids"]
    system._cluster_centroids = np.asarray(centroids) if centroids is not None else None
    system._cluster_to_indices = {int(k): v for k, v in state["cluster_to_indices"].items()}


def write_gzip(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False)
    os.replace(temporary, path)


def read_gzip(path: Path) -> dict:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def usage_delta(before: dict, after: dict) -> dict:
    def subtract(left, right):
        return {key: right.get(key, 0) - left.get(key, 0) for key in right}
    return {
        "aggregate": subtract(before["aggregate"], after["aggregate"]),
        "by_model": {
            model: subtract(before["by_model"].get(model, {}), values)
            for model, values in after["by_model"].items()
        },
    }


def summarize(rows: list[dict], expected: list[dict]) -> dict:
    indexed = {r["question_id"]: r for r in rows}
    conv_scores, category_scores = defaultdict(list), defaultdict(list)
    judge_sums = {key: 0 for key in JUDGE_KEYS}
    for item in expected:
        row = indexed.get(item["question_id"], {})
        score = row.get("f1") if row.get("answer_status") == "ok" else None
        value = float(score) if score is not None else 0.0
        conv_scores[item["sample_id"]].append(value)
        category_scores[str(item["category"])].append(value)
        if row.get("judge_status") == "ok":
            for key in JUDGE_KEYS:
                judge_sums[key] += row.get(key) or 0
    n = len(expected)
    return {
        "n_questions": n, "n_recorded": len(rows),
        "n_answered": sum(r.get("answer_status") == "ok" for r in rows),
        "n_judged": sum(r.get("judge_status") == "ok" for r in rows),
        "failure_zero_conversation_macro_f1": mean(mean(v) for v in conv_scores.values()),
        "failure_zero_question_micro_f1": sum(sum(v) for v in conv_scores.values()) / n,
        "failure_zero_judge": {key: value / n for key, value in judge_sums.items()},
        "failure_zero_judge_mean": mean(judge_sums.values()) / n,
        "by_conversation": {key: {"n": len(v), "f1": mean(v)} for key, v in conv_scores.items()},
        "by_category": {key: {"n": len(v), "f1": mean(v)} for key, v in category_scores.items()},
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", choices=["locomo"], default="locomo")
    parser.add_argument("--systems", choices=["propmem"], default="propmem")
    parser.add_argument("--propmem-retrieval", default=BASELINE)
    parser.add_argument("--compare-with", default="a6_a3_draft_verify")
    parser.add_argument("--data-file", type=Path, required=True)
    parser.add_argument("--source-data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--memory-cache", type=Path, required=True)
    parser.add_argument("--replay-navigation", type=Path)
    parser.add_argument("--num-samples", type=int, default=10)
    parser.add_argument("--max-questions", type=int)
    parser.add_argument("--run-label", default="paired")
    parser.add_argument("--seed", type=int, default=20260910)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-judge", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--request-rpm", type=float, default=0,
                        help="Smooth Reader and Judge HTTP attempt rate per model; 0 disables pacing")
    return parser.parse_args()


def main():
    args = parse_args()
    for role in ("READER", "EVALUATOR"):
        os.environ[f"OPENAI_{role}_REQUESTS_PER_MINUTE"] = str(args.request_rpm)
    if args.propmem_retrieval != BASELINE:
        raise ValueError("Paired runner requires A3 as its baseline")
    names = experiment_names(args.compare_with)
    experiments = {**READER_EXPERIMENTS, **TARGETED_CONFIGS}
    modes = {name: experiments[name] if name in experiments else resolve_propmem_retrieval(name) for name in names}
    has_targeted = any(name in TARGETED_VARIANTS for name in names)
    if has_targeted and not args.replay_navigation:
        raise ValueError("Targeted experiment runner currently requires frozen navigation replay")
    reference = modes[BASELINE].public_dict()
    for config in modes.values():
        public = config.public_dict()
        for key, value in reference.items():
            if key != "name" and public.get(key) != value:
                raise ValueError(f"{config.name} does not share A3 navigation: {key}")
        if config.source_schema not in (None, "text_v1"):
            raise ValueError("Paired comparison requires A3 text-v1 source schema")
    source = json.loads(args.source_data_file.read_text())
    selected = json.loads(args.data_file.read_text())[:args.num_samples]
    conversations = select_questions(source, selected)
    if args.max_questions is not None:
        remaining = args.max_questions
        for conv in conversations:
            conv["qa"] = conv["qa"][:max(0, remaining)]
            remaining -= len(conv["qa"])
    conversations = [c for c in conversations if c["qa"]]
    expected = [{"sample_id": c["sample_id"], **qa} for c in conversations for qa in c["qa"]]
    if not expected:
        raise ValueError("Empty question selection")
    replay = None
    if args.replay_navigation:
        replay = json.loads(args.replay_navigation.read_text())
        if replay["dataset_sha256"] != content_hash(source):
            raise ValueError("Replay dataset hash mismatch")
        if any(name not in (BASELINE, *experiments) for name in names):
            raise ValueError("Reader replay supports A3 and registered Reader experiments only")
        for qa in expected:
            prior = replay["questions"][qa["question_id"]]
            if prior["question"] != qa["question"] or prior["sample_id"] != qa["sample_id"]:
                raise ValueError("Replay question identity mismatch")
    profile = resolve_propmem_profile(os.environ.get("PROPMEM_PROFILE", "published_concurrent"))
    if profile is None or profile.name != "published_concurrent":
        raise ValueError("Use the frozen published_concurrent profile")
    if args.dry_run:
        print(json.dumps({"python": sys.executable, "questions": len(expected), "conversations": len(conversations),
                          "category_counts": dict(Counter(q["category"] for q in expected)),
                          "modes": names, "selection_sha256": content_hash([q["question_id"] for q in expected])}, indent=2))
        return
    validate_profile_model_environment(profile)
    roles = {c.role: c for c in _role_configs(profile, include_judge=not args.skip_judge)}
    code_files = [Path(__file__), ROOT / "src/agents_memory/propmem.py", ROOT / "src/agents_memory/propmem_retrieval.py",
                  ROOT / "src/agents_memory/evaluation.py", ROOT / "src/agents_memory/systems/_helpers.py",
                  ROOT / "src/agents_memory/propmem_reader_experiments.py",
                  ROOT / "src/agents_memory/propmem_targeted.py",
                  ROOT / "src/agents_memory/gateway.py"]
    identity = {
        "dataset_sha256": content_hash(source),
        "selection_sha256": content_hash([q["question_id"] for q in expected]),
        "profile": profile.public_dict(), "variants": {n: c.public_dict() for n, c in modes.items()},
        "roles": {r: c.public_dict() for r, c in roles.items()}, "execution_order_seed": args.seed,
        "code_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
        "run_judge": not args.skip_judge,
        "reader_prompt_overrides": {A7_NAME: CONCISE_COMPLETE_RULE} if A7_NAME in names else {},
        "run_mode": "reader_replay" if replay else "shared_ingestion",
        "replay_navigation_sha256": hashlib.sha256(args.replay_navigation.read_bytes()).hexdigest() if replay else None,
        "targeted_policy": policy_manifest() if has_targeted else None,
    }
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        prior = json.loads(manifest_path.read_text())
        if not args.resume or prior["identity"] != identity:
            raise ValueError("Existing run requires --resume and identical configuration")
    else:
        atomic_write_json(manifest_path, {"status": "running", "identity": identity, "python": sys.executable})
    for path in code_files:
        copy_path = args.output_dir / "runtime_code" / path.relative_to(ROOT)
        copy_path.parent.mkdir(parents=True, exist_ok=True)
        copy_path.write_bytes(path.read_bytes())
    records = {}
    for name in names:
        path = args.output_dir / f"{name}_results.json"
        records[name] = json.loads(path.read_text())["results"] if path.exists() else []
    def persist(name):
        rows = sorted(records[name], key=lambda r: r["question_id"])
        atomic_write_json(args.output_dir / f"{name}_results.json", {
            "system": "propmem", "variant": name, "gateway_configuration": identity,
            "summary": summarize(rows, expected), "results": rows,
        })
    recipe = content_hash({
        "prompt": EXTRACT_PROMPT, "profile": asdict(profile.extraction),
        "models": [profile.extraction_model, profile.embedding_model],
        "endpoints": [roles["extraction"].base_url, roles["embedding"].base_url],
        "implementation": [inspect.getsource(getattr(PropMemSystem, n)) for n in
                           ("ingest_conversation", "_extract_propositions", "_recover_partial_json", "_cluster_propositions")],
    })
    start(); reset()
    execution_usage_path = args.output_dir / f"execution_usage_{time.time_ns()}.json"
    clients = {role: create_openai_client(config) for role, config in roles.items() if role != "evaluator"}
    phases = []
    try:
        for ordinal, conv in enumerate(conversations):
            ids = {qa["question_id"] for qa in conv["qa"]}
            if all(ids <= {r["question_id"] for r in records[n]} for n in names):
                continue
            print(f"Conversation {ordinal+1}/{len(conversations)}: {conv['sample_id']} ({len(ids)} questions)", flush=True)
            system = ReaderExperimentSystem(embedding_model=profile.embedding_model, embedding_client=clients["embedding"],
                                  extraction_behavior=profile.extraction, answer_behavior=profile.answer,
                                  retrieval_config=modes[BASELINE])
            memory_identity = {"recipe": recipe, "source": content_hash(conv["conversation"])}
            cache_path = args.memory_cache / f"{content_hash(memory_identity)}.json.gz"
            before, started = snapshot(), time.monotonic()
            if replay is not None:
                system.use_propositions = False
                system.use_clustering = False
                system.ingest_conversation({"conversation": conv["conversation"]}, clients["extraction"], profile.extraction_model)
                cache = {"memory_sha256": content_hash(export_memory(system))}
                print("  Replaying verified A3-style source sessions; no extraction/embedding calls", flush=True)
            elif cache_path.exists():
                cache = read_gzip(cache_path)
                if cache["identity"] != memory_identity or content_hash(cache["memory"]) != cache["memory_sha256"]:
                    raise ValueError("Memory cache identity/hash mismatch")
                import_memory(system, cache["memory"])
                print("  Loaded shared memory snapshot", flush=True)
            else:
                info = system.ingest_conversation({"conversation": conv["conversation"]}, clients["extraction"], profile.extraction_model)
                state = export_memory(system)
                cache = {"identity": memory_identity, "memory": state, "memory_sha256": content_hash(state), "ingestion": info}
                write_gzip(cache_path, cache)
                print(f"  Shared ingestion: {info['num_propositions']} propositions, {info['num_raw_sessions']} sessions", flush=True)
            phases.append({"phase": "shared_ingestion", "sample_id": conv["sample_id"],
                           "seconds": time.monotonic()-started, "usage": usage_delta(before, snapshot()),
                           "memory_sha256": cache["memory_sha256"]})
            if replay is None:
                system.prime_query_embeddings([qa["question"] for qa in conv["qa"]])
            order = experiment_order(names, args.seed + ordinal, has_targeted)
            for name in order:
                pending = [qa for qa in conv["qa"] if qa["question_id"] not in {r["question_id"] for r in records[name]}]
                if name in TARGETED_VARIANTS:
                    current_baseline = {row["question_id"]: row for row in records[BASELINE]}
                    for qa in pending:
                        if effective_route(qa["question"], name, current_baseline[qa["question_id"]].get("predicted")) is None:
                            row = copy.deepcopy(current_baseline[qa["question_id"]])
                            row["shared_baseline_result"] = True
                            row["answer_diagnostics"] = {**row.get("answer_diagnostics", {}),
                                "targeted_route": "a3", "baseline_response_reused": True,
                                "answer_elapsed_seconds": 0.0}
                            records[name].append(row)
                    persist(name)
                    pending = [qa for qa in pending if effective_route(qa["question"], name, current_baseline[qa["question_id"]].get("predicted")) is not None]
                if not pending:
                    continue
                system.retrieval_config = modes[name]
                if modes[name].reader_policy == "complete_draft_v1" and name not in FULL_DRAFT_VARIANTS and not system._raw_turn_embeddings:
                    turns = [(s.session_id, t) for s in system.raw_sessions.values() for t in s.turns]
                    vectors = embed_texts([t.text for _, t in turns], model=profile.embedding_model, client=clients["embedding"])
                    system._raw_turn_embeddings = {(sid, t.turn_index): v for (sid, t), v in zip(turns, vectors, strict=True)}
                print(f"  {name}: {len(pending)} questions", flush=True)
                before, started = snapshot(), time.monotonic()
                def answer(question, *, question_id):
                    begun = time.monotonic()
                    reader_client = capture_reader_client(clients["reader"], args.output_dir / "reader_traces", {
                        "variant": name, "sample_id": conv["sample_id"],
                        "question_id": question_id,
                        "question_sha256": hashlib.sha256(question.encode()).hexdigest(),
                    })
                    if name == A7_NAME:
                        reader_client = concise_reader_client(reader_client)
                    if replay is None:
                        result = system.answer_question(question, reader_client, profile.reader_model)
                    else:
                        selected_ids = replay["questions"][question_id]["selected_session_ids"]
                        raw_sessions = [system.raw_sessions[sid] for sid in selected_ids]
                        diagnostics = {"navigation_replayed": True}
                        if name in TARGETED_VARIANTS:
                            route = effective_route(question, name, current_baseline[question_id].get("predicted"))
                            if route is None:
                                raise ValueError("Unrouted questions must use their shared A3 result")
                            diagnostics.update({"targeted_route": route, "baseline_response_reused": False})
                            if route == "list":
                                raw_sessions, recall = supplement_list_sessions(system, question, raw_sessions)
                                diagnostics.update(recall)
                            if name not in ANCHORED_VARIANTS:
                                reader_client = routed_reader_client(reader_client, route, question, system.entity_names)
                        if name == A12_NAME:
                            value, details = anchored_list_answer(
                                system, question, current_baseline[question_id]["predicted"],
                                selected_ids, raw_sessions, reader_client, profile.reader_model, profile.answer,
                            )
                            diagnostics.update(details)
                        elif name == A18_NAME:
                            anchor = next(row for row in records[A16_NAME] if row["question_id"] == question_id)
                            if anchor.get("answer_status") != "ok":
                                raise ValueError("A18 prerequisite A16 answer failed")
                            if anchor["answer_diagnostics"]["raw_session_ids"] != [s.session_id for s in raw_sessions]:
                                raise ValueError("A18 review sources differ from its A16 anchor")
                            value, details = scope_review_answer(
                                system, question, current_baseline[question_id]["predicted"], anchor["predicted"],
                                raw_sessions, reader_client, profile.reader_model, profile.answer,
                            )
                            diagnostics.update(details)
                            diagnostics["anchor_answer_sha256"] = hashlib.sha256(anchor["predicted"].encode()).hexdigest()
                            diagnostics["upstream_reader_fallbacks"] = int(
                                anchor["answer_diagnostics"].get("anchored_status") == "reader_error_fallback")
                        elif name in ANCHORED_VARIANTS:
                            value, details = compact_anchored_answer(
                                system, question, current_baseline[question_id]["predicted"],
                                selected_ids, raw_sessions, reader_client, profile.reader_model,
                                profile.answer, route, require_new_evidence=name not in (A16_NAME, A17_NAME),
                            )
                            diagnostics.update(details)
                        elif name in FULL_DRAFT_VARIANTS:
                            value, details = system._generate_answer_a6(
                                question, raw_sessions, system._identify_entity(question),
                                reader_client, profile.reader_model, behavior=profile.answer,
                            )
                            diagnostics.update(details)
                        else:
                            value = system._generate_answer_from_raw_sessions(
                                question, raw_sessions, system._identify_entity(question), reader_client, profile.reader_model,
                                is_inferential=system._is_inferential(question), behavior=profile.answer,
                            )
                        for prefix in ("Answer:", "A:", "answer:"):
                            if value.startswith(prefix):
                                value = value[len(prefix):].strip()
                        result = {"answer": value, "raw_session_ids": [s.session_id for s in raw_sessions],
                                  "base_a3_session_ids": selected_ids, "answer_diagnostics": diagnostics}
                    session_ids = result.get("raw_session_ids", [])
                    evidence = system._serialize_raw_sessions([system.raw_sessions[s] for s in session_ids])
                    base_ids = result.get("base_a3_session_ids", session_ids)
                    base_evidence = system._serialize_raw_sessions([system.raw_sessions[s] for s in base_ids])
                    result["answer_diagnostics"] = {
                        **(result.get("answer_diagnostics") or {}), "raw_session_ids": session_ids,
                        "base_a3_session_ids": base_ids,
                        "shared_memory_sha256": cache["memory_sha256"],
                        "full_a3_evidence_sha256": hashlib.sha256(base_evidence.encode()).hexdigest(),
                        "full_a3_evidence_chars": len(base_evidence),
                        "reader_evidence_sha256": hashlib.sha256(evidence.encode()).hexdigest(),
                        "reader_evidence_chars": len(evidence), "answer_elapsed_seconds": time.monotonic()-begun,
                    }
                    return result
                def on_result(row):
                    records[name].append(row)
                    persist(name)
                _qa_results({**conv, "qa": pending}, answer, not args.skip_judge,
                            answer_concurrency=profile.answer_concurrency, judge_concurrency=profile.judge_concurrency,
                            on_result=on_result, answer_with_question_id=True)
                phases.append({"phase": "answer_and_judge", "variant": name, "sample_id": conv["sample_id"],
                               "seconds": time.monotonic()-started, "usage": usage_delta(before, snapshot())})
                report = summarize(records[name], expected)
                print(f"  Completed {name}: {report['n_recorded']}/{len(expected)} recorded", flush=True)
                atomic_write_json(execution_usage_path, {"phases": phases, "total": snapshot(),
                    "note": "Chat/Responses tokens only; embeddings excluded. Shared ingestion is counted once. Resumed executions have separate accounting."})
        baseline = {r["question_id"]: r for r in records[BASELINE]}
        for name in names[1:]:
            for row in records[name]:
                left = baseline[row["question_id"]]
                if row.get("answer_status") == left.get("answer_status") == "ok":
                    for field in ("shared_memory_sha256", "full_a3_evidence_sha256"):
                        if row["answer_diagnostics"][field] != left["answer_diagnostics"][field]:
                            raise ValueError(f"Unmatched {field}: {row['question_id']}")
        for name in names:
            persist(name)
        report = {name: summarize(records[name], expected) for name in names}
        atomic_write_json(args.output_dir / "comparison_summary.json", report)
        atomic_write_json(manifest_path, {"status": "complete", "identity": identity, "python": sys.executable})
        print(json.dumps(report, indent=2), flush=True)
    finally:
        for client in clients.values():
            client.close()


if __name__ == "__main__":
    main()
