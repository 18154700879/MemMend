#!/usr/bin/env python3
"""Audit the frozen proposition/raw x seed/adjacent experiment without API access."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import run_propmem_representation_ablation as runner
from openai.types.chat import ChatCompletion

from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.propmem import _complete_answer_payload
from agents_memory.propmem_representation_ablation import (
    ARMS,
    clean_answer,
    evidence_for_arm,
    prepare_reader,
    proposition_records,
    propositions_from_records,
)

A19, A20 = runner.a19, runner.a20
READER_DEPLOYMENT = "gpt-4.1-mini-2025-04-14"


def require(condition, message):
    if not condition:
        raise ValueError(message)


class ReplayClient:
    """Return one saved response only when the actual reconstructed request matches."""

    def __init__(self, request, response):
        self.request = request
        self.response = ChatCompletion.model_validate(response)
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        require(request == self.request, "Reconstructed request differs from captured request")
        require(self.calls == 0, "Offline replay attempted another request")
        self.calls += 1
        return self.response

    def complete(self):
        require(self.calls == 1, "Offline replay did not consume exactly one captured response")


def decoded_reader(trace, profile):
    require(trace["response"]["model"] == READER_DEPLOYMENT, "Unexpected Reader response model")
    client = ReplayClient(trace["request"], trace["response"])
    result = _complete_answer_payload(
        client, profile.reader_model, trace["request"]["messages"][0]["content"], profile.answer
    )
    client.complete()
    return clean_answer(result["answer"])


def decoded_extraction(trace, system, turns, session, profile):
    require(trace["response"]["model"] == READER_DEPLOYMENT, "Unexpected extraction response model")
    client = ReplayClient(trace["request"], trace["response"])
    propositions = system._extract_propositions(
        turns,
        session.timestamp,
        session.session_id,
        *system.entity_names,
        client,
        profile.extraction_model,
    )
    client.complete()
    return proposition_records(propositions)


def index_stage_traces(output, identity_sha):
    successful, all_attempts = {}, defaultdict(list)
    stage_counts, request_models, response_models, finish_reasons = (
        Counter(),
        Counter(),
        Counter(),
        Counter(),
    )
    inventory = []
    for path in sorted((output / "call_traces").glob("*.json")):
        trace = A19.read(path)
        stage, qid = trace["metadata"]["stage"], trace["metadata"]["question_id"]
        require(stage in {*ARMS, "judge", "shared_extraction"}, "Unexpected model stage")
        request = trace["request"]
        require(content_hash(request) == trace["request_sha256"], "Trace request hash mismatch")
        key = content_hash([stage, qid, request])
        all_attempts[(stage, qid)].append(trace)
        stage_counts[f"{stage}:{trace['status']}"] += 1
        request_models[(stage, request["model"])] += 1
        if "response" in trace:
            response_models[(stage, trace["response"]["model"])] += 1
            for choice in trace["response"].get("choices", []):
                finish_reasons[(stage, choice.get("finish_reason"))] += 1
        require(trace["status"] in ("ok", "error"), "Unexpected stage status")
        if trace["status"] == "ok":
            require("response" in trace, "Successful stage has no response")
            require((stage, qid) not in successful, "Duplicate successful generation for one stage")
            checkpoint = A19.checked_checkpoint(
                output / "call_checkpoints" / f"{key}.json", identity_sha, key
            )
            require(checkpoint == trace, "Successful trace differs from durable call checkpoint")
            successful[(stage, qid)] = trace
        inventory.append({"path": str(path.relative_to(output)), "sha256": A19.sha(path)})
    return (
        successful,
        all_attempts,
        {
            "stage_status_counts": dict(stage_counts),
            "request_models": [
                {"stage": stage, "model": model, "calls": n}
                for (stage, model), n in sorted(request_models.items())
            ],
            "response_models": [
                {"stage": stage, "model": model, "calls": n}
                for (stage, model), n in sorted(response_models.items())
            ],
            "finish_reasons": [
                {"stage": stage, "finish_reason": finish, "calls": n}
                for (stage, finish), n in sorted(finish_reasons.items())
            ],
            "trace_inventory_sha256": content_hash(inventory),
        },
    )


def load_and_verify_propositions(
    output, identity_sha, systems, conversations, profile, legacy, provenance, traces
):
    shared, report, expected_extractions = {}, {}, set()
    total_new = 0
    empty_new, empty_legacy = [], []
    extraction_details = []
    for sid, system in systems.items():
        stored = A19.checked_checkpoint(
            output / "shared_propositions" / f"{sid}.json", identity_sha, sid
        )
        require(stored is not None, f"Missing shared propositions for {sid}")
        records = stored["propositions"]
        propositions = propositions_from_records(system, records)
        if sid in legacy:
            require(stored["origin"] == "historical_cache", "Legacy facts mislabeled")
            require(records == proposition_records(legacy[sid]), "Legacy shared facts changed")
            origin = provenance["legacy_caches"][sid]
            require(A19.sha(Path(origin["path"])) == origin["file_sha256"], "Legacy cache changed")
        else:
            require(stored["origin"] == "new_shared_extraction", "New facts mislabeled")
            rebuilt_records = []
            for session in system.raw_sessions.values():
                qid = f"{sid}:{session.session_id}"
                expected_extractions.add(("shared_extraction", qid))
                require(("shared_extraction", qid) in traces, f"Missing extraction call: {qid}")
                trace = traces[("shared_extraction", qid)]
                decoded = decoded_extraction(
                    trace, system, conversations[sid][session.session_id], session, profile
                )
                checkpoint = A19.checked_checkpoint(
                    output / "extraction_checkpoints" / f"{content_hash(qid)}.json",
                    identity_sha,
                    qid,
                )
                require(checkpoint is not None, f"Missing per-session extraction: {qid}")
                require(
                    checkpoint["source_sha256"] == content_hash(asdict(session)),
                    "Extraction source record hash mismatch",
                )
                require(checkpoint["records"] == decoded, "Extraction response decoding mismatch")
                rebuilt_records.extend(decoded)
                if not decoded:
                    empty_new.append(qid)
                extraction_details.append(
                    {
                        "question_id": qid,
                        "source_sha256": checkpoint["source_sha256"],
                        "request_sha256": content_hash(trace["request"]),
                        "response_model": trace["response"]["model"],
                        "n_propositions": len(decoded),
                        "finish_reason": trace["response"]["choices"][0]["finish_reason"],
                    }
                )
                total_new += len(decoded)
            require(
                records == rebuilt_records, "Shared propositions do not match ordered extraction"
            )
        require(bool(propositions), f"Conversation {sid} has no extracted facts")
        counts = Counter(p.session_id for p in propositions)
        missing = [session for session in system.raw_sessions if not counts[session]]
        if sid in legacy:
            empty_legacy.extend(f"{sid}:{session}" for session in missing)
        shared[sid] = propositions
        report[sid] = {
            "origin": stored["origin"],
            "propositions": len(propositions),
            "sessions": len(system.raw_sessions),
            "sessions_without_propositions": missing,
            "propositions_sha256": content_hash(records),
        }
    actual_extractions = {key for key in traces if key[0] == "shared_extraction"}
    require(
        actual_extractions == expected_extractions, "Extra or missing successful extraction session"
    )
    files = list((output / "extraction_checkpoints").glob("*.json"))
    require(
        len(files) == len(expected_extractions), "Unexpected per-session extraction checkpoints"
    )
    require(
        len(list((output / "shared_propositions").glob("*.json"))) == len(systems),
        "Unexpected shared proposition inventories",
    )
    return shared, {
        "by_conversation": report,
        "total_propositions": sum(len(props) for props in shared.values()),
        "new_propositions": total_new,
        "new_extraction_sessions": len(expected_extractions),
        "empty_new_extraction_sessions": empty_new,
        "empty_historical_cache_sessions": empty_legacy,
        "each_missing_session_extracted_once_and_shared_across_arms": True,
        "historical_cache_response_models_not_independently_recoverable": True,
        "per_session": extraction_details,
    }


def verify_grade(row, anchor, previous, reused, output, identity_sha, traces, profile):
    qid, answer = row["question_id"], row["predicted"]
    origin = row["judge_reuse_source"]
    fields = [field for field in A20.SCORE_FIELDS if field != "f1"]
    a3 = reused.get(qid)
    if a3 and a3["answer"] == answer and "frozen_score" in a3:
        require(origin == "a3", "Exact A3 score priority changed")
        require(all(row[key] == a3["frozen_score"][key] for key in fields), "A3 grade changed")
        return None
    for name, source in (("a19", anchor), ("a18", previous)):
        if source["predicted"] == answer:
            require(origin == name, "Historical score priority changed")
            require(
                all(row[key] == source[key] for key in fields), "Historical answer grade changed"
            )
            return None
    require(origin in ("new_judge", "a20_shared", "automatic_refusal"), "Unknown new grade origin")
    key = content_hash([qid, row["question"], row["ground_truth"], answer])
    score = A19.checked_checkpoint(output / "judge_cache" / f"{key}.json", identity_sha, key)
    require(
        score is not None and all(row[key] == value for key, value in score.items()),
        "Output grade does not match its exact-answer cache",
    )
    if not str(row["ground_truth"]).strip() and A20.evaluation._is_refusal(answer):

        class Forbidden:
            def __getattr__(self, name):
                raise ValueError("Automatic refusal scoring attempted a request")

        expected = A20.fixed_judge(
            row["question"], row["ground_truth"], answer, Forbidden(), profile.judge_model
        )
        require(score == expected, "Automatic refusal rubric changed")
        return None
    judge_qid = content_hash([qid, answer])
    require(("judge", judge_qid) in traces, "New Judge cache lacks a saved successful call")
    trace = traces[("judge", judge_qid)]
    require(trace["response"]["model"] == "gpt-5.2-2025-12-11", "Unexpected Judge deployment")
    client = ReplayClient(trace["request"], trace["response"])
    expected = A20.fixed_judge(
        row["question"], row["ground_truth"], answer, client, profile.judge_model
    )
    client.complete()
    require(expected == score, "Judge response decoding differs from the saved grade")
    require("temperature" not in trace["request"], "GPT-5.2 Judge received temperature")
    return ("judge", judge_qid)


def audit(output, *, data_file=None, cache_origin_manifest=None):
    output = Path(output).resolve()
    manifest = A19.read(output / "manifest.json")
    identity = manifest["identity"]
    require(
        manifest["status"] == "complete" and manifest.get("pending_rows") == 0,
        "Representation experiment has unfinished rows",
    )
    require(identity["experiment"] == "representation_ablation", "Wrong experiment identity")
    for relative, digest in identity["code_sha256"].items():
        require(
            A19.sha(output / "runtime_code" / relative) == digest,
            f"Frozen runtime changed: {relative}",
        )
        require(A19.sha(runner.ROOT / relative) == digest, f"Current runtime changed: {relative}")
    source = identity["source"]
    legacy_paths = [Path(value["path"]) for value in source["legacy_caches"].values()]
    require(bool(legacy_paths), "Cannot locate historical cache directory")
    args = SimpleNamespace(
        source_dir=Path(source["source_dir"]),
        a3_source_dir=Path(source["a3_reuse"]["source_dir"]),
        memory_cache=legacy_paths[0].parent,
        cache_origin_manifest=Path(
            cache_origin_manifest
            or runner.ROOT / "data/a3_improvement_20260910/smoke25/manifest.json"
        ),
        replay_navigation=Path(source["navigation_file"]),
        data_file=Path(data_file or runner.ROOT / "data/locomo10.json"),
        output_dir=output,
        arms=identity["plan"]["arms"],
        question_ids_file=None,
        sample_size=None,
        sample_seed=20260915,
        fresh_raw_adjacent=source["a3_reuse"].get("reuse_disabled", False),
    )
    (
        anchors,
        previous,
        expected,
        systems,
        profile,
        provenance,
        navigation,
        legacy,
        reused,
        plan,
    ) = runner.prepare(args)
    require(provenance == source, "Frozen source/proposition/navigation provenance differs")
    require(plan == identity["plan"], "Prepared experiment plan differs")
    require(
        [row["question_id"] for row in anchors] == identity["selection"],
        "Selected questions/order differ",
    )
    require(
        json.loads(json.dumps(profile.public_dict())) == identity["profile"],
        "Model or sampling profile changed",
    )
    require(
        A19.sha(args.replay_navigation) == source["navigation_sha256"], "Frozen navigation changed"
    )
    identity_sha = content_hash(identity)
    traces, attempts, trace_report = index_stage_traces(output, identity_sha)
    require(
        trace_report["stage_status_counts"] == manifest["physical_stage_calls"],
        "Manifest model-call inventory mismatch",
    )
    conversations = {conv["sample_id"]: conv["conversation"] for conv in A19.read(args.data_file)}
    propositions, extraction_report = load_and_verify_propositions(
        output, identity_sha, systems, conversations, profile, legacy, provenance, traces
    )
    require(
        extraction_report["new_extraction_sessions"] == plan["new_extraction_sessions"],
        "New extraction session count differs from predeclared plan",
    )
    by_anchor = {row["question_id"]: row for row in anchors}
    by_previous = {row["question_id"]: row for row in previous}
    selected = set(identity["selection"])
    expected_rows = [expected[row["question_id"]] for row in anchors]
    outputs = A19.read(output / "ablation_summary.json")
    consumed = {key for key in traces if key[0] == "shared_extraction"}
    source_pools = defaultdict(dict)
    outer_requests = defaultdict(dict)
    historical_reused = 0
    new_reader = 0
    grade_origins, answer_origins = Counter(), Counter()
    verified_rows = 0
    historical_models, historical_finish = Counter(), Counter()
    arm_reports = {}
    for arm in identity["plan"]["arms"]:
        payload = A19.read(output / arm / f"{arm}_results.json")
        require(payload["gateway_configuration"] == identity, "Arm output identity mismatch")
        rows = payload["results"]
        require(
            len(rows) == len(selected) and {r["question_id"] for r in rows} == selected,
            "Arm has missing or duplicate output rows",
        )
        summary = A19.paired.summarize(rows, expected_rows)
        summary["answer_origins"] = dict(
            Counter(r.get("answer_diagnostics", {}).get("answer_origin", "error") for r in rows)
        )
        summary["judge_origins"] = dict(Counter(r.get("judge_reuse_source", "error") for r in rows))
        require(summary == payload["summary"] == outputs[arm], "Arm metrics/summary mismatch")
        for row in rows:
            qid = row["question_id"]
            anchor, previous_row = by_anchor[qid], by_previous[qid]
            require(row["answer_status"] == row["judge_status"] == "ok", "Failed output")
            for key in ("question", "sample_id", "ground_truth", "category", "category_name"):
                require(row[key] == anchor[key], "Output question identity mismatch")
            require(
                abs(row["f1"] - A20.evaluation.compute_f1(row["predicted"], row["ground_truth"]))
                < 1e-12,
                "Output F1 mismatch",
            )
            require(
                all(type(row[k]) is int and row[k] in (0, 1) for k in A19.paired.JUDGE_KEYS),
                "Invalid Judge score",
            )
            system = systems[row["sample_id"]]
            props = propositions[row["sample_id"]]
            request, diagnostics = prepare_reader(
                system, row["question"], navigation[qid], arm, props, profile
            )
            diagnostics["shared_propositions_sha256"] = content_hash(proposition_records(props))
            evidence, _ = evidence_for_arm(system, navigation[qid], arm, props)
            prompt = request["messages"][0]["content"]
            require(prompt.count(evidence) == 1, "Evidence absent or duplicated in Reader prompt")
            outer = {
                **request,
                "messages": [
                    {
                        **request["messages"][0],
                        "content": prompt.replace(evidence, "<AUDIT_EVIDENCE>"),
                    }
                ],
            }
            outer_requests[qid][arm] = outer
            source_pools[qid][arm] = diagnostics["source_session_ids"]
            stem = content_hash([arm, qid])
            require(
                A19.checked_checkpoint(
                    output / arm / "result_checkpoints" / f"{stem}.json", identity_sha, qid
                )
                == row,
                "Output result differs from checkpoint",
            )
            answer = A19.checked_checkpoint(
                output / arm / "answer_checkpoints" / f"{stem}.json", identity_sha, qid
            )
            require(
                answer is not None and answer["answer"] == row["predicted"],
                "Output answer differs from answer checkpoint",
            )
            require(
                answer["request_sha256"] == content_hash(request),
                "Answer checkpoint does not match the reconstructed effective request",
            )
            diag = row["answer_diagnostics"]
            rebuilt_diag = {
                **diagnostics,
                **{k: value for k, value in answer.items() if k not in ("answer", "diagnostics")},
            }
            require(diag == rebuilt_diag, "Evidence or provenance diagnostics changed")
            if answer["answer_origin"] == "historical_a3_exact_request":
                require(arm == "raw_adjacent" and qid in reused, "Unsupported historical reuse")
                require(answer == reused[qid], "Historical answer/checkpoint metadata changed")
                source_trace = Path(answer["source_trace"])
                require(A19.sha(source_trace) == answer["trace_sha256"], "A3 source trace changed")
                # runner.prepare already reconstructed and decoded each exact historical trace.
                import gzip

                with gzip.open(source_trace, "rt") as handle:
                    trace = json.load(handle)
                require(trace["request"] == request, "Historical A3 request differs")
                require(
                    decoded_reader(trace, profile) == row["predicted"],
                    "Historical A3 response decoding differs",
                )
                historical_models[trace["response"]["model"]] += 1
                historical_finish[trace["response"]["choices"][0]["finish_reason"]] += 1
                historical_reused += 1
            else:
                require(answer["answer_origin"] == "new_reader", "Unknown answer origin")
                require((arm, qid) in traces, "New answer lacks a captured successful response")
                trace = traces[(arm, qid)]
                require(trace["request"] == request, "Reader effective request differs")
                require(
                    decoded_reader(trace, profile) == row["predicted"], "Reader decode mismatch"
                )
                require(
                    answer["response_model"] == trace["response"]["model"],
                    "Reader deployment diagnostic differs",
                )
                require(answer["usage"] == trace["response"].get("usage"), "Reader usage differs")
                consumed.add((arm, qid))
                new_reader += 1
            judge_key = verify_grade(
                row, anchor, previous_row, reused, output, identity_sha, traces, profile
            )
            if judge_key:
                consumed.add(judge_key)
            grade_origins[row["judge_reuse_source"]] += 1
            answer_origins[answer["answer_origin"]] += 1
            verified_rows += 1
        arm_reports[arm] = {
            "verified_rows": len(rows),
            "answer_origins": summary["answer_origins"],
            "judge_origins": summary["judge_origins"],
            "f1_macro": summary["failure_zero_conversation_macro_f1"],
            "judge_mean": summary["failure_zero_judge_mean"],
        }
    for qid, pools in source_pools.items():
        for suffix in ("seed", "adjacent"):
            raw, prop = f"raw_{suffix}", f"proposition_{suffix}"
            if raw in pools and prop in pools:
                require(pools[raw] == pools[prop], "Representation changed the source session pool")
        if "raw_seed" in pools and "raw_adjacent" in pools:
            require(
                set(pools["raw_seed"]) <= set(pools["raw_adjacent"]), "Adjacent lost seed sources"
            )
        request_shapes = list(outer_requests[qid].values())
        require(
            all(value == request_shapes[0] for value in request_shapes),
            "Something beyond evidence changed between factorial Reader requests",
        )
    require(consumed == set(traces), "Successful model calls are extra or unaccounted")
    require(new_reader == plan["new_reader_calls"], "Fresh Reader call count differs from plan")
    require(
        historical_reused == plan["raw_adjacent_exact_request_reuses"],
        "Historical A3 reuse count differs from plan",
    )
    successful_judge = sum(key[0] == "judge" for key in traces)
    errors = sum(trace["status"] == "error" for values in attempts.values() for trace in values)
    result = {
        "status": "verified",
        "n_questions": len(selected),
        "n_arms": len(arm_reports),
        "verified_output_rows": verified_rows,
        "arms": arm_reports,
        "new_reader_calls": new_reader,
        "new_judge_calls": successful_judge,
        "new_extraction_calls": extraction_report["new_extraction_sessions"],
        "historical_a3_reader_calls_reused": historical_reused,
        "historical_a3_response_models": dict(historical_models),
        "historical_a3_finish_reasons": dict(historical_finish),
        "historical_a3_calls_counted_as_new": False,
        "captured_stage_error_attempts": errors,
        "trace_verification": trace_report,
        "extraction": extraction_report,
        "answer_origins": dict(answer_origins),
        "judge_origins": dict(grade_origins),
        "same_navigation_source_pools_verified": True,
        "reader_requests_differ_only_in_evidence": True,
        "every_successful_model_response_consumed_and_decoded": True,
        "new_embedding_or_navigation_calls": 0,
        "exact_a3_a19_a18_score_priority_verified": True,
        "frozen_sources_code_and_proposition_hashes_verified": True,
        "auditor_sha256": A19.sha(Path(__file__)),
    }
    atomic_write_json(output / "audit.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--data-file", type=Path)
    parser.add_argument("--cache-origin-manifest", type=Path)
    args = parser.parse_args()
    result = audit(
        args.output, data_file=args.data_file, cache_origin_manifest=args.cache_origin_manifest
    )
    concise = {
        key: value
        for key, value in result.items()
        if key not in ("extraction", "trace_verification")
    }
    concise["total_shared_propositions"] = result["extraction"]["total_propositions"]
    concise["empty_new_extraction_sessions"] = result["extraction"]["empty_new_extraction_sessions"]
    print(json.dumps(concise, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
