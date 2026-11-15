#!/usr/bin/env python3
"""Run frozen-source proposition/raw x seeds/adjacent A3 Reader ablations."""

from __future__ import annotations

import argparse
import copy
import fcntl
import gzip
import inspect
import json
import os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import run_propmem_a19_reuse as a19
import run_propmem_a20_reuse as a20
from dotenv import load_dotenv
from openai.types.chat import ChatCompletion

from agents_memory import evaluation
from agents_memory.checkpoint import atomic_write_json, content_hash
from agents_memory.gateway import create_openai_client, redact_credentials, resolve_role_config
from agents_memory.propmem import EXTRACT_PROMPT, PropMemSystem, _complete_answer_payload
from agents_memory.propmem_profiles import validate_profile_model_environment
from agents_memory.propmem_representation_ablation import (
    ARMS,
    clean_answer,
    prepare_reader,
    proposition_records,
    propositions_from_records,
    source_ids,
)

ROOT = a19.ROOT
DEPENDENCIES = tuple(
    dict.fromkeys(
        (
            *a20.DEPENDENCIES,
            "scripts/run_propmem_representation_ablation.py",
            "src/agents_memory/propmem_representation_ablation.py",
        )
    )
)


def legacy_recipe(profile, manifest):
    roles = manifest["identity"]["roles"]
    if roles["extraction"]["model"] != profile.extraction_model:
        raise ValueError("Historical extraction model differs")
    return content_hash(
        {
            "prompt": EXTRACT_PROMPT,
            "profile": asdict(profile.extraction),
            "models": [profile.extraction_model, profile.embedding_model],
            "endpoints": [roles["extraction"]["base_url"], roles["embedding"]["base_url"]],
            "implementation": [
                inspect.getsource(getattr(PropMemSystem, name))
                for name in (
                    "ingest_conversation",
                    "_extract_propositions",
                    "_recover_partial_json",
                    "_cluster_propositions",
                )
            ],
        }
    )


def load_legacy_caches(directory, conversations, systems, recipe):
    by_source = {content_hash(conv["conversation"]): conv["sample_id"] for conv in conversations}
    output, provenance = {}, {}
    for path in sorted(directory.glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            cache = json.load(handle)
        identity = cache["identity"]
        if identity["source"] not in by_source:
            continue
        sid = by_source[identity["source"]]
        if sid not in systems:
            continue
        if identity["recipe"] != recipe or content_hash(cache["memory"]) != cache["memory_sha256"]:
            raise ValueError(f"Historical cache recipe/integrity mismatch: {path}")
        memory = cache["memory"]
        system = systems[sid]
        current = json.loads(json.dumps([asdict(s) for s in system.raw_sessions.values()]))
        if memory["raw_sessions"] != current or memory["entity_names"] != system.entity_names:
            raise ValueError(f"Historical cache sources changed: {sid}")
        if len(memory["propositions"]) != len(memory["proposition_embeddings"]):
            raise ValueError("Historical extraction/embedding inventory is incomplete")
        if sid in output:
            raise ValueError(f"Ambiguous duplicate memory cache: {sid}")
        output[sid] = propositions_from_records(system, memory["propositions"])
        if not output[sid]:
            raise ValueError("Historical cache has no propositions")
        provenance[sid] = {
            "path": str(path.resolve()),
            "file_sha256": a19.sha(path),
            "recipe_sha256": recipe,
            "memory_sha256": cache["memory_sha256"],
            "proposition_count": len(output[sid]),
        }
    return output, provenance


def verify_a3_reuse(directory, anchors, systems, profile, navigation):
    """Reuse answers only after checking exact effective request and response decoding."""
    manifest = a19.read(directory / "manifest.json")
    identity = manifest["identity"]
    if manifest["status"] != "complete" or identity["profile"] != json.loads(
        json.dumps(profile.public_dict())
    ):
        raise ValueError("A3 reuse source is not a complete run with the fixed profile")
    payload_path = directory / f"{a19.paired.BASELINE}_results.json"
    payload = a19.read(payload_path)
    if payload["gateway_configuration"] != identity:
        raise ValueError("A3 source results/manifest identity mismatch")
    for relative in ("src/agents_memory/propmem.py", "src/agents_memory/evaluation.py"):
        if a19.sha(ROOT / relative) != identity["code_sha256"][relative]:
            raise ValueError("A3 source prompt/scoring implementation changed")
    indexed = {row["question_id"]: row for row in payload["results"]}
    if len(indexed) != len(payload["results"]):
        raise ValueError("Duplicate A3 source result")
    wanted = {row["question_id"] for row in anchors}
    traces = {}
    for path in sorted((directory / "reader_traces").glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            trace = json.load(handle)
        meta = trace["metadata"]
        if meta.get("variant") != a19.paired.BASELINE or meta.get("question_id") not in wanted:
            continue
        qid = meta["question_id"]
        if qid in traces:
            raise ValueError("Multiple historical A3 responses require explicit selection")
        traces[qid] = (path, trace)
    reusable = {}
    for anchor in anchors:
        qid = anchor["question_id"]
        row = indexed.get(qid)
        if not row or row.get("answer_status") != "ok" or qid not in traces:
            continue
        if any(row[key] != anchor[key] for key in ("question", "sample_id", "ground_truth")):
            raise ValueError("A3 reuse question/reference identity changed")
        system = systems[anchor["sample_id"]]
        request, diagnostics = prepare_reader(
            system, anchor["question"], navigation[qid], "raw_adjacent", [], profile
        )
        path, trace = traces[qid]
        if request != trace["request"]:
            continue
        response = ChatCompletion.model_validate(trace["response"])
        if response.model != "gpt-4.1-mini-2025-04-14":
            raise ValueError("Unexpected historical Reader deployment")
        decoded = decode_response(response, request, profile)
        if clean_answer(decoded["answer"]) != row["predicted"]:
            raise ValueError("Historical A3 answer differs from its actual response")
        reusable[qid] = {
            "answer": row["predicted"],
            "diagnostics": diagnostics,
            "source_trace": str(path.resolve()),
            "trace_sha256": a19.sha(path),
            "request_sha256": content_hash(request),
            "response_model": response.model,
            "usage": trace["response"].get("usage"),
            "answer_origin": "historical_a3_exact_request",
            "frozen_score": {key: row[key] for key in a20.SCORE_FIELDS if key != "f1"},
        }
    return reusable, {
        "source_dir": str(directory.resolve()),
        "manifest_sha256": a19.sha(directory / "manifest.json"),
        "results_sha256": a19.sha(payload_path),
        "verified_answers": len(reusable),
        "verified_trace_inventory_sha256": content_hash(
            {qid: value["trace_sha256"] for qid, value in reusable.items()}
        ),
    }


def decode_response(response, request, profile):
    if response.model != "gpt-4.1-mini-2025-04-14":
        raise ValueError("Reader response does not match the frozen gpt-4.1-mini deployment")
    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **kw: response))
    )
    return _complete_answer_payload(
        client, profile.reader_model, request["messages"][0]["content"], profile.answer
    )


class StageClient:
    """Durably preserve each completed API response before the caller parses it."""

    def __init__(self, client, output, identity_sha, stage, qid, validator=None):
        self.client, self.output, self.identity_sha = client, output, identity_sha
        self.stage, self.qid, self.validator = stage, qid, validator
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **request):
        key = content_hash([self.stage, self.qid, request])
        checkpoint_path = self.output / "call_checkpoints" / f"{key}.json"
        saved = a19.checked_checkpoint(checkpoint_path, self.identity_sha, key)
        if saved and saved["status"] == "ok":
            response = ChatCompletion.model_validate(saved["response"])
            if self.validator:
                self.validator(response, request)
            return response
        trace = {
            "metadata": {"stage": self.stage, "question_id": self.qid},
            "request": request,
            "request_sha256": content_hash(request),
            "started_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            response = self.client.chat.completions.create(**request)
            trace["response"] = response.model_dump(mode="json")
            if self.validator:
                self.validator(response, request)
            trace["status"] = "ok"
        except Exception as exc:
            trace.update(status="error", error=redact_credentials(str(exc)))
            atomic_write_json(self.output / "call_traces" / f"{uuid4().hex}.json", trace)
            a19.checkpoint(checkpoint_path, self.identity_sha, key, trace)
            raise
        atomic_write_json(self.output / "call_traces" / f"{uuid4().hex}.json", trace)
        a19.checkpoint(checkpoint_path, self.identity_sha, key, trace)
        return response


def prepare(args):
    anchors, previous, expected, systems, profile, provenance = a20.prepare(args)
    dataset = a19.read(args.data_file)
    replay = a19.read(args.replay_navigation)
    if replay["dataset_sha256"] != content_hash(dataset) or set(replay["questions"]) != set(
        expected
    ):
        raise ValueError("Frozen navigation does not match the full dataset")
    for row in anchors:
        nav = replay["questions"][row["question_id"]]
        if nav["question"] != row["question"] or nav["sample_id"] != row["sample_id"]:
            raise ValueError("Frozen navigation question changed")
        source_ids(systems[row["sample_id"]], nav, "raw_adjacent")
    origin_manifest = a19.read(args.cache_origin_manifest)
    recipe = legacy_recipe(profile, origin_manifest)
    propositions, cache_provenance = load_legacy_caches(args.memory_cache, dataset, systems, recipe)
    reused, reuse_provenance = verify_a3_reuse(
        args.a3_source_dir, anchors, systems, profile, replay["questions"]
    )
    if args.fresh_raw_adjacent:
        reused = {}
        reuse_provenance["reuse_disabled"] = True
    absent = [sid for sid in systems if sid not in propositions]
    plan = {
        "experiment_type": "fixed_navigation_evidence_factorial",
        "arms": list(args.arms),
        "n_questions": len(anchors),
        "existing_cache_conversations": list(propositions),
        "new_extraction_conversations": absent,
        "new_extraction_sessions": sum(len(systems[sid].raw_sessions) for sid in absent),
        "new_embedding_calls": 0,
        "raw_adjacent_exact_request_reuses": len(reused) if "raw_adjacent" in args.arms else 0,
        "new_reader_calls": len(anchors) * len(args.arms)
        - (len(reused) if "raw_adjacent" in args.arms else 0),
        "judge_request_upper_bound": len(anchors) * len(args.arms),
        "reader_model": profile.reader_model,
        "judge_model": profile.judge_model,
        "scope": "Existing two conversation caches plus one new extraction per missing session; "
        "all arms share those propositions; historical navigation never recomputed. "
        "Raw adjacent may reuse a historical answer only with identical request hash.",
    }
    provenance.update(
        navigation_file=str(args.replay_navigation.resolve()),
        navigation_sha256=a19.sha(args.replay_navigation),
        legacy_caches=cache_provenance,
        legacy_recipe=recipe,
        cache_origin_manifest_sha256=a19.sha(args.cache_origin_manifest),
        a3_reuse=reuse_provenance,
    )
    return (
        anchors,
        previous,
        expected,
        systems,
        profile,
        provenance,
        replay["questions"],
        propositions,
        reused,
        plan,
    )


def extract_shared(sid, system, conversation, profile, client, output, identity_sha):
    values = []
    for session in system.raw_sessions.values():
        qid = f"{sid}:{session.session_id}"
        path = output / "extraction_checkpoints" / f"{content_hash(qid)}.json"
        saved = a19.checked_checkpoint(path, identity_sha, qid)
        if saved is None:
            captured = StageClient(client, output, identity_sha, "shared_extraction", qid)
            extracted = system._extract_propositions(
                conversation[session.session_id],
                session.timestamp,
                session.session_id,
                *system.entity_names,
                captured,
                profile.extraction_model,
            )
            # Empty extraction is recorded, not silently replaced by raw facts.
            saved = {
                "records": proposition_records(extracted),
                "source_sha256": content_hash(asdict(session)),
            }
            a19.checkpoint(path, identity_sha, qid, saved)
        if saved["source_sha256"] != content_hash(asdict(session)):
            raise ValueError("Shared extraction source changed")
        values.extend(propositions_from_records(system, saved["records"]))
    if not values:
        raise ValueError(f"No propositions were extracted for {sid}")
    return values


def run_question(
    anchor,
    previous,
    system,
    navigation,
    propositions,
    arm,
    profile,
    client,
    output,
    identity_sha,
    grades,
    reused,
):
    qid = anchor["question_id"]
    stem = content_hash([arm, qid])
    result_path = output / arm / "result_checkpoints" / f"{stem}.json"
    answer_path = output / arm / "answer_checkpoints" / f"{stem}.json"
    saved_row = a19.checked_checkpoint(result_path, identity_sha, qid)
    if (
        saved_row
        and saved_row.get("answer_status") == "ok"
        and saved_row.get("judge_status") == "ok"
    ):
        return saved_row
    request, diagnostics = prepare_reader(
        system, anchor["question"], navigation, arm, propositions, profile
    )
    diagnostics["shared_propositions_sha256"] = content_hash(proposition_records(propositions))
    answer = a19.checked_checkpoint(answer_path, identity_sha, qid)
    row = {
        key: anchor[key]
        for key in (
            "sample_id",
            "question_id",
            "question",
            "ground_truth",
            "category",
            "category_name",
        )
    }
    row["experiment_metadata"] = {
        "type": "fixed_navigation_evidence_factorial",
        "arm": arm,
        "source": "verified_A3_compatible_navigation",
    }
    try:
        if answer is None:
            if arm == "raw_adjacent" and qid in reused:
                answer = copy.deepcopy(reused[qid])
                if answer["request_sha256"] != content_hash(request):
                    raise ValueError("Historical reuse prompt hash changed after preparation")
            else:
                captured = StageClient(
                    client,
                    output,
                    identity_sha,
                    arm,
                    qid,
                    validator=lambda response, req: decode_response(response, req, profile),
                )
                response = captured.chat.completions.create(**request)
                decoded = decode_response(response, request, profile)
                answer = {
                    "answer": clean_answer(decoded["answer"]),
                    "request_sha256": content_hash(request),
                    "response_model": response.model,
                    "usage": response.model_dump(mode="json").get("usage"),
                    "answer_origin": "new_reader",
                }
            a19.checkpoint(answer_path, identity_sha, qid, answer)
        if answer["request_sha256"] != content_hash(request):
            raise ValueError("Answer checkpoint request differs from current evidence")
        row.update(
            predicted=answer["answer"],
            answer_status="ok",
            f1=evaluation.compute_f1(answer["answer"], anchor["ground_truth"]),
        )
        row["answer_diagnostics"] = {
            **diagnostics,
            **{k: v for k, v in answer.items() if k not in ("answer", "diagnostics")},
        }
        # Follow A20's frozen same-answer scoring policy before using the shared grade cache.
        equal_source = next(
            (
                name
                for name, value in (("a19", anchor), ("a18", previous))
                if value["predicted"] == row["predicted"]
            ),
            None,
        )
        original_a3 = reused.get(qid)
        if (
            original_a3
            and original_a3["answer"] == row["predicted"]
            and "frozen_score" in original_a3
        ):
            row.update(original_a3["frozen_score"])
            row["judge_reuse_source"] = "a3"
        elif equal_source:
            source = anchor if equal_source == "a19" else previous
            row.update({key: source[key] for key in a20.SCORE_FIELDS if key != "f1"})
            row["judge_reuse_source"] = equal_source
        else:
            grade, origin = grades.get(qid, row["question"], row["ground_truth"], row["predicted"])
            row.update(grade, judge_reuse_source=origin)
    except Exception as exc:
        row.setdefault("answer_status", "error")
        row.setdefault("predicted", None)
        row.setdefault("f1", None)
        row.setdefault("answer_diagnostics", diagnostics)
        row.update(judge_status="error", error=redact_credentials(str(exc)))
    a19.checkpoint(result_path, identity_sha, qid, row)
    return row


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=a20.DEFAULT_SOURCE)
    parser.add_argument(
        "--a3-source-dir", type=Path, default=ROOT / "data/a16_full_20260912/full1986_paced90"
    )
    parser.add_argument(
        "--memory-cache", type=Path, default=ROOT / "data/a3_improvement_20260910/memory_cache"
    )
    parser.add_argument(
        "--cache-origin-manifest",
        type=Path,
        default=ROOT / "data/a3_improvement_20260910/smoke25/manifest.json",
    )
    parser.add_argument(
        "--replay-navigation",
        type=Path,
        default=ROOT / "data/a3_improvement_20260910/verified_navigation_replay.json",
    )
    parser.add_argument("--data-file", type=Path, default=ROOT / "data/locomo10.json")
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "data/mechanism_ablation_20260915/representation"
    )
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    parser.add_argument("--question-ids-file", type=Path)
    parser.add_argument("--sample-size", type=int)
    parser.add_argument("--sample-seed", type=int, default=20260915)
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument("--request-rpm", type=float, default=90)
    parser.add_argument("--checkpoint-every", type=int, default=25)
    parser.add_argument("--fresh-raw-adjacent", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if min(args.concurrency, args.request_rpm, args.checkpoint_every) <= 0 or len(
        set(args.arms)
    ) != len(args.arms):
        raise ValueError("Invalid concurrency/rate/checkpoint interval or duplicate arms")
    return args


def main():
    args = parse_args()
    (
        anchors,
        previous,
        expected,
        systems,
        profile,
        provenance,
        navigation,
        propositions,
        reused,
        plan,
    ) = prepare(args)
    print(
        json.dumps({"status": "dry_run_verified" if args.dry_run else "inputs_verified", **plan}),
        flush=True,
    )
    if args.dry_run:
        return
    output = args.output_dir.resolve()
    if any(
        source == output or source in output.parents or output in source.parents
        for source in (
            args.source_dir.resolve(),
            args.a3_source_dir.resolve(),
            args.memory_cache.resolve(),
        )
    ):
        raise ValueError("Output must be separate from historical sources")
    load_dotenv(ROOT / ".env")
    validate_profile_model_environment(profile)
    for role in ("READER", "EVALUATOR", "EXTRACTION"):
        os.environ[f"OPENAI_{role}_REQUESTS_PER_MINUTE"] = str(args.request_rpm)
    roles = a19.configure_review_roles(profile)
    for suffix in ("API_KEYS", "API_KEY"):
        if not os.environ.get(f"EXTRACTION_{suffix}"):
            os.environ[f"EXTRACTION_{suffix}"] = os.environ.get(
                f"READER_{suffix}"
            ) or os.environ.get(f"OPENAI_{suffix}", "")
    roles["extraction"] = resolve_role_config(
        "extraction",
        model=profile.extraction_model,
        base_url_env="EXTRACTION_BASE_URL",
        keys_env="EXTRACTION_API_KEYS",
        single_env="EXTRACTION_API_KEY",
        default_base_url=roles["reader"].base_url,
    )
    identity = json.loads(
        json.dumps(
            {
                "experiment": "representation_ablation",
                "plan": plan,
                "source": provenance,
                "profile": profile.public_dict(),
                "selection": [r["question_id"] for r in anchors],
                "roles": {key: value.public_dict() for key, value in roles.items()},
                "judge": {
                    "prompt_sha256": content_hash(evaluation.JUDGE_PROMPT),
                    "max_output_tokens": a20.JUDGE_TOKENS,
                    "reuse_policy": (
                        "exact A3 then A19 then A18 then shared successful same-answer grade cache"
                    ),
                },
                "code_sha256": {relative: a19.sha(ROOT / relative) for relative in DEPENDENCIES},
            }
        )
    )
    identity_sha = content_hash(identity)
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".run.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest_path = output / "manifest.json"
        if manifest_path.exists():
            if not args.resume or a19.read(manifest_path)["identity"] != identity:
                raise ValueError("Resume requires exactly the same identity and code")
        elif args.resume:
            raise ValueError("Cannot resume without an existing manifest")
        else:
            for relative in DEPENDENCIES:
                target = output / "runtime_code" / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes((ROOT / relative).read_bytes())

        started_at = (
            a19.read(manifest_path).get("started_at")
            if manifest_path.exists()
            else datetime.now(timezone.utc).isoformat()
        )

        def save_manifest(status, **extra):
            atomic_write_json(
                manifest_path,
                {
                    "status": status,
                    "identity": identity,
                    "started_at": started_at,
                    "updated_at": datetime.now(timezone.utc).isoformat(),
                    **extra,
                },
            )

        save_manifest("running")
        clients = {key: create_openai_client(value) for key, value in roles.items()}
        try:
            dataset = {c["sample_id"]: c["conversation"] for c in a19.read(args.data_file)}
            missing = [sid for sid in systems if sid not in propositions]
            with ThreadPoolExecutor(max_workers=args.concurrency) as extraction_pool:
                extraction_futures = {
                    extraction_pool.submit(
                        extract_shared,
                        sid,
                        systems[sid],
                        dataset[sid],
                        profile,
                        clients["extraction"],
                        output,
                        identity_sha,
                    ): sid
                    for sid in missing
                }
                for future in as_completed(extraction_futures):
                    sid = extraction_futures[future]
                    propositions[sid] = future.result()
                    print(
                        f"Shared extraction complete {sid}: {len(propositions[sid])} facts",
                        flush=True,
                    )
            for sid in systems:
                a19.checkpoint(
                    output / "shared_propositions" / f"{sid}.json",
                    identity_sha,
                    sid,
                    {
                        "propositions": proposition_records(propositions[sid]),
                        "origin": "historical_cache"
                        if sid in provenance["legacy_caches"]
                        else "new_shared_extraction",
                    },
                )

            def grade(qid, question, expected_answer, answer):
                def validate_judge(response, request):
                    replay = SimpleNamespace(
                        chat=SimpleNamespace(
                            completions=SimpleNamespace(create=lambda **kw: response)
                        )
                    )
                    checked = a20.fixed_judge(
                        question, expected_answer, answer, replay, profile.judge_model
                    )
                    if checked.get("judge_status") != "ok":
                        raise ValueError(checked.get("judge_explanation", "Invalid Judge response"))

                capture = StageClient(
                    clients["evaluator"],
                    output,
                    identity_sha,
                    "judge",
                    content_hash([qid, answer]),
                    validator=validate_judge,
                )
                return a20.fixed_judge(
                    question, expected_answer, answer, capture, profile.judge_model
                )

            grades = a20.GradeCache(output, identity_sha, grade)
            prior = {row["question_id"]: row for row in previous}
            rows = {arm: {} for arm in args.arms}

            def persist():
                summaries = {}
                for arm in args.arms:
                    ordered = [
                        rows[arm][row["question_id"]]
                        for row in anchors
                        if row["question_id"] in rows[arm]
                    ]
                    summary = a19.paired.summarize(
                        ordered, [expected[r["question_id"]] for r in anchors]
                    )
                    summary["answer_origins"] = dict(
                        Counter(
                            r.get("answer_diagnostics", {}).get("answer_origin", "error")
                            for r in ordered
                        )
                    )
                    summary["judge_origins"] = dict(
                        Counter(r.get("judge_reuse_source", "error") for r in ordered)
                    )
                    summaries[arm] = summary
                    atomic_write_json(
                        output / arm / f"{arm}_results.json",
                        {
                            "system": "PropMem",
                            "variant": arm,
                            "gateway_configuration": identity,
                            "experiment_metadata": {
                                "type": "fixed_navigation_evidence_factorial",
                                "source": provenance,
                                "arm": arm,
                            },
                            "summary": summary,
                            "results": ordered,
                        },
                    )
                atomic_write_json(output / "ablation_summary.json", summaries)
                return summaries

            # Interleave all arms deterministically; no gold- or outcome-dependent scheduling.
            jobs = [(arm, anchor) for anchor in anchors for arm in args.arms]
            with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
                futures = {
                    pool.submit(
                        run_question,
                        anchor,
                        prior[anchor["question_id"]],
                        systems[anchor["sample_id"]],
                        navigation[anchor["question_id"]],
                        propositions[anchor["sample_id"]],
                        arm,
                        profile,
                        clients["reader"],
                        output,
                        identity_sha,
                        grades,
                        reused,
                    ): arm
                    for arm, anchor in jobs
                }
                for count, future in enumerate(as_completed(futures), 1):
                    row = future.result()
                    rows[futures[future]][row["question_id"]] = row
                    if count % args.checkpoint_every == 0:
                        persist()
                        print(f"{count}/{len(jobs)} answer/grade stages recorded", flush=True)
            summary = persist()
            errors = sum(
                s["n_questions"] - min(s["n_answered"], s["n_judged"]) for s in summary.values()
            )
            trace_counts = Counter()
            for path in (output / "call_traces").glob("*.json"):
                trace = a19.read(path)
                trace_counts[f"{trace['metadata']['stage']}:{trace['status']}"] += 1
            save_manifest(
                "complete" if not errors else "completed_with_errors",
                pending_rows=errors,
                physical_stage_calls=dict(trace_counts),
            )
            print(json.dumps(summary), flush=True)
        except BaseException:
            save_manifest("interrupted")
            raise
        finally:
            for client in clients.values():
                client.close()


if __name__ == "__main__":
    main()
