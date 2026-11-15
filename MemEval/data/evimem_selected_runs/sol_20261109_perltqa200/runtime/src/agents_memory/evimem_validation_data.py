"""Offline, label-separated data preparation for EviMem validation.

No model or network calls. Public benchmarks are never described as training-
contamination-free. Exact question/session exclusion establishes only the
scope of the recorded local development audit, not undocumented prior use.
"""

from __future__ import annotations

import ast
import hashlib
import json
import re
import unicodedata
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SCHEMA_VERSION = 1


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_sha(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def normalize_text(value):
    return " ".join(unicodedata.normalize("NFKC", str(value)).split()).casefold()


def question_hash(question):
    return digest(normalize_text(question))


def native_hash(dataset, native_id):
    return digest([dataset, str(native_id)])


def session_hash(turns):
    """Ignore IDs, timestamps, has_answer and other annotations for overlap."""
    return digest(
        [
            [
                normalize_text(t.get("role", t.get("speaker", ""))),
                normalize_text(t.get("content", t.get("text", ""))),
            ]
            for t in turns
        ]
    )


def session_items(conversation):
    keys = sorted(
        (k for k in conversation if re.fullmatch(r"session_\d+", k)),
        key=lambda k: int(k.split("_")[-1]),
    )
    return [(k, conversation[k]) for k in keys]


def clean_conversation(conversation):
    """Allowlist inference fields, replacing native source IDs by ordinals."""
    cleaned = {}
    for field in ("speaker_a", "speaker_b"):
        if field in conversation:
            cleaned[field] = str(conversation[field])
    for index, (key, turns) in enumerate(session_items(conversation), 1):
        if not isinstance(turns, list) or not turns:
            raise ValueError("A source session must contain turns")
        output_turns = []
        for ordinal, turn in enumerate(turns, 1):
            role = turn.get("speaker", turn.get("role", ""))
            text = turn.get("text", turn.get("content", ""))
            if not isinstance(role, str) or not isinstance(text, str):
                raise ValueError("Only textual role/content sessions are supported")
            cleaned_turn = {"speaker": role, "text": text, "dia_id": f"D{index}:{ordinal}"}
            # These are recorded observations, not QA annotations. PropMem's
            # raw evidence serializer uses them, so retain the same evidence.
            for observation in ("blip_caption", "img_url", "query"):
                if observation in turn:
                    cleaned_turn[observation] = turn[observation]
            output_turns.append(cleaned_turn)
        cleaned[f"session_{index}"] = output_turns
        cleaned[f"session_{index}_date_time"] = str(conversation.get(f"{key}_date_time", ""))
    if not session_items(cleaned):
        raise ValueError("No source sessions")
    return cleaned


def raw_longmemeval_conversation(row):
    sessions = row.get("haystack_sessions")
    dates = row.get("haystack_dates")
    if not isinstance(sessions, list) or not sessions or not isinstance(dates, list):
        raise ValueError("Expected official LongMemEval full haystack schema")
    if len(sessions) != len(dates):
        raise ValueError("LongMemEval session/date alignment mismatch")
    conversation = {"speaker_a": "user", "speaker_b": "assistant"}
    for index, (turns, date) in enumerate(zip(sessions, dates), 1):
        conversation[f"session_{index}"] = turns
        conversation[f"session_{index}_date_time"] = date
    return clean_conversation(conversation)


def empty_ledger():
    return {
        "schema_version": SCHEMA_VERSION,
        "native_id_hashes": [],
        "question_hashes": [],
        "session_hashes": [],
        "sources": [],
        "benchmark_status": {},
        "scope": "Observed local development only",
        "audit_complete": False,
        "training_contamination": (
            "unknown; local first use does not establish model training exclusion"
        ),
    }


def build_exposure_ledger(locomo_path, mab_parquet=None, v2_root=None):
    ledger = empty_ledger()
    ids, questions, sessions = set(), set(), set()
    source = json.loads(Path(locomo_path).read_text())
    count = 0
    for conv in source:
        sessions.update(session_hash(turns) for _, turns in session_items(conv["conversation"]))
        for ordinal, qa in enumerate(conv["qa"]):
            count += 1
            questions.add(question_hash(qa["question"]))
            ids.add(native_hash("locomo", f"{conv['sample_id']}:{ordinal}"))
    ledger["sources"].append(
        {
            "kind": "locomo_development_dataset",
            "path": str(locomo_path),
            "sha256": file_sha(locomo_path),
            "questions": count,
        }
    )
    ledger["benchmark_status"]["locomo"] = "development; full dataset used in repeated tuning"
    if mab_parquet is not None:
        # Optional dependency used only for exporting an already cached audit.
        import pyarrow.parquet as pq

        selected = [
            r
            for r in pq.read_table(mab_parquet).to_pylist()
            if r["metadata"].get("source") == "longmemeval_s*"
        ]
        mab_ids, mab_sessions, mab_questions = set(), set(), set()
        for row in selected:
            meta = row["metadata"]
            if len(row["questions"]) != len(meta["question_ids"]):
                raise ValueError("Cached S* question identity mismatch")
            for question, qid in zip(row["questions"], meta["question_ids"]):
                mab_questions.add(question_hash(question))
                mab_ids.add(native_hash("longmemeval", qid))
            for haystack in meta["haystack_sessions"]:
                mab_sessions.update(session_hash(s) for s in haystack)
            # The actual evaluated contexts also count, including distractors.
            context = ast.literal_eval(row["context"])
            if not isinstance(context, list) or len(context) % 2:
                raise ValueError("Unexpected S* context serialization")
            for date, turns in zip(context[::2], context[1::2]):
                if not isinstance(date, str) or not isinstance(turns, list):
                    raise ValueError("Unexpected S* date/session pairing")
                mab_sessions.add(session_hash(turns))
        ids.update(mab_ids)
        questions.update(mab_questions)
        sessions.update(mab_sessions)
        ledger["sources"].append(
            {
                "kind": "memoryagentbench_longmemeval_s_star_prior_runs",
                "path": str(mab_parquet),
                "sha256": file_sha(mab_parquet),
                "questions": len(mab_ids),
                "sessions": len(mab_sessions),
                "context_sessions_included": True,
            }
        )
        ledger["benchmark_status"]["longmemeval"] = (
            "partially exposed through LongMemEval-S*; require question and session exclusion"
        )
    if v2_root is not None:
        v2_root = Path(v2_root)
        # Only known dataset/analysis paths; never inspect credentials or logs.
        candidates = list(v2_root.glob("run/*/runtime_inputs/questions.json"))
        candidates += list(v2_root.glob("analysis/*/runtime_inputs/questions.json"))
        v2_questions = set()
        for path in candidates:
            value = json.loads(path.read_text())
            rows = value if isinstance(value, list) else value.get("questions", [])
            for row in rows:
                if isinstance(row, dict) and isinstance(row.get("question"), str):
                    qhash = question_hash(row["question"])
                    questions.add(qhash)
                    v2_questions.add(qhash)
            ledger["sources"].append(
                {"kind": "longmemeval_v2_questions", "path": str(path), "sha256": file_sha(path)}
            )
        ledger["benchmark_status"]["longmemeval-v2"] = (
            "development; repeated Small/Medium trajectory tuning, not eligible as fresh"
        )
        ledger["v2_observed_question_hashes"] = len(v2_questions)
    ledger.update(
        native_id_hashes=sorted(ids),
        question_hashes=sorted(questions),
        session_hashes=sorted(sessions),
    )
    ledger["counts"] = {
        k: len(ledger[k]) for k in ("native_id_hashes", "question_hashes", "session_hashes")
    }
    ledger["created_utc"] = datetime.now(timezone.utc).isoformat()
    return ledger


def _frozen_locomo(dataset, run_dir):
    """Validate the common historical SC/PG roots, without importing transport."""
    run_dir = Path(run_dir)
    manifest = json.loads((run_dir / "manifest.json").read_text())
    identity = manifest.get("identity", {})
    if (
        manifest.get("status") != "complete"
        or manifest.get("identity_sha256") != digest(identity)
        or identity.get("dataset_sha256") != digest(dataset)
    ):
        raise ValueError("Frozen source manifest/dataset identity mismatch")
    arms = {}
    files = {"manifest.json": file_sha(run_dir / "manifest.json")}
    for arm in ("Full_VAR", "PG"):
        path = run_dir / arm / f"{arm}_results.json"
        payload = json.loads(path.read_text())
        if payload.get("gateway_configuration") != identity:
            raise ValueError("Frozen source arm identity mismatch")
        rows = payload["results"]
        mapping = {r["question_id"]: r for r in rows}
        if len(rows) != len(mapping):
            raise ValueError("Duplicate frozen source question")
        arms[arm] = mapping
        files[str(path.relative_to(run_dir))] = file_sha(path)
    expected = {}
    for conv in dataset:
        for ordinal, qa in enumerate(conv["qa"]):
            qid = f"{conv['sample_id']}:{ordinal}:{digest(qa)}"
            upstream = None
            for arm in ("Full_VAR", "PG"):
                row = arms[arm].get(qid)
                if (
                    row is None
                    or row.get("question") != qa["question"]
                    or row.get("sample_id") != conv["sample_id"]
                    or row.get("ground_truth") != qa.get("answer", "")
                    or row.get("category") != qa.get("category")
                    or row.get("answer_status") != "ok"
                    or row.get("reader_model") != identity.get("model")
                ):
                    raise ValueError("Frozen source question/status/model mismatch")
                answer_roots = row["answer_diagnostics"].get("fresh_upstream_answers", {})
                if not all(
                    isinstance(answer_roots.get(k), str) and answer_roots[k].strip()
                    for k in ("SC", "PG")
                ):
                    raise ValueError("Frozen SC and PG roots missing")
                if upstream is not None and upstream != answer_roots:
                    raise ValueError("Source arms do not share identical upstream answers")
                upstream = answer_roots
                if arm == "PG" and row["predicted"] != answer_roots["PG"]:
                    raise ValueError("PG output differs from frozen PG root")
            expected[qid] = {k: upstream[k] for k in ("SC", "PG")}
    if any(set(mapping) != set(expected) for mapping in arms.values()):
        raise ValueError("Frozen source question inventory mismatch")
    return expected, {
        "identity_sha256": digest(identity),
        "model": identity.get("model"),
        "reasoning_effort": identity.get("reasoning_effort"),
        "files_sha256": files,
        "questions_verified": len(expected),
        "scope": (
            "same historical SC/PG roots; "
            "subsequent evidence selection is fixed by the new protocol"
        ),
    }


def prepare_records(
    source_path,
    mode,
    *,
    ledger,
    protocol_sha256,
    run_dir=None,
    split=None,
    source_provenance=None,
    exclude_exposed=True,
    first_use_declaration=None,
):
    if not re.fullmatch(r"[0-9a-f]{64}", protocol_sha256):
        raise ValueError("A frozen protocol SHA256 is required")
    source_path = Path(source_path)
    if mode not in {"frozen-locomo", "raw-locomo", "longmemeval", "external-conversations"}:
        raise ValueError("Unsupported input format")
    if mode == "longmemeval" and (split not in {"s", "m"} or "oracle" in source_path.name.lower()):
        raise ValueError("Oracle data is not an external retrieval validation set")
    if mode == "external-conversations":
        source = [json.loads(line) for line in source_path.read_text().splitlines() if line.strip()]
    else:
        source = json.loads(source_path.read_text())
    if not isinstance(source, list) or not source:
        raise ValueError("Expected nonempty official dataset list")
    prior_ids = set(ledger.get("native_id_hashes", []))
    prior_questions = set(ledger.get("question_hashes", []))
    prior_sessions = set(ledger.get("session_hashes", []))
    inputs, targets, excluded = [], [], Counter()
    inventory = set()
    source_roots, root_manifest = {}, None
    if mode in {"frozen-locomo", "raw-locomo"}:
        if mode == "frozen-locomo" and run_dir is None:
            raise ValueError("Frozen LoCoMo requires the historical run directory")
        if mode == "frozen-locomo":
            source_roots, root_manifest = _frozen_locomo(source, run_dir)
    seen_native, seen_question = set(), set()
    iterable = []
    if mode in {"frozen-locomo", "raw-locomo"}:
        for conv in source:
            conversation = clean_conversation(conv["conversation"])
            for ordinal, qa in enumerate(conv["qa"]):
                qid = f"{conv['sample_id']}:{ordinal}:{digest(qa)}"
                iterable.append(
                    (
                        "locomo",
                        qid,
                        str(conv["sample_id"]),
                        qa["question"],
                        qa.get("answer", ""),
                        qa.get("category"),
                        conversation,
                        source_roots.get(qid, {}),
                        "",
                    )
                )
    elif mode == "longmemeval":
        for row in source:
            qid = str(row["question_id"])
            conversation = raw_longmemeval_conversation(row)
            iterable.append(
                (
                    "longmemeval",
                    qid,
                    digest([session_hash(s) for _, s in session_items(conversation)]),
                    row["question"],
                    row["answer"],
                    row["question_type"],
                    conversation,
                    {},
                    str(row.get("question_date", "")),
                )
            )
    else:
        for row in source:
            qid = str(row["native_id"])
            group = str(row["group_id"])
            conversation = clean_conversation(row["conversation"])
            iterable.append(
                (
                    "external-conversations",
                    qid,
                    group,
                    row["question"],
                    row["reference"],
                    row.get("category", "external"),
                    conversation,
                    {},
                    str(row.get("question_date", "")),
                )
            )
    overlap_counts = Counter()
    for (
        benchmark,
        native_id,
        group,
        question,
        reference,
        category,
        conversation,
        upstream,
        question_date,
    ) in iterable:
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Missing textual question")
        nhash, qhash = native_hash(benchmark, native_id), question_hash(question)
        if nhash in seen_native or (
            qhash in seen_question and mode not in {"frozen-locomo", "raw-locomo"}
        ):
            raise ValueError("Duplicate native ID or normalized question in input dataset")
        seen_native.add(nhash)
        seen_question.add(qhash)
        shashes = {session_hash(turns) for _, turns in session_items(conversation)}
        overlap = []
        if nhash in prior_ids:
            overlap.append("native_id")
        if qhash in prior_questions:
            overlap.append("question")
        if shashes & prior_sessions:
            overlap.append("session")
        overlap_counts.update(overlap)
        if mode not in {"frozen-locomo", "raw-locomo"} and exclude_exposed and overlap:
            excluded["any_exposure"] += 1
            continue
        cid = "case_" + digest([benchmark, native_id])[:24]
        gid = "group_" + digest([benchmark, group])[:24]
        if cid in inventory:
            raise ValueError("Opaque case ID collision")
        inventory.add(cid)
        entry = {
            "case_id": cid,
            "group_id": gid,
            "question": question,
            "conversation": conversation,
            "upstream": upstream,
        }
        if question_date:
            entry["question_date"] = question_date
        inputs.append(entry)
        targets.append(
            {"case_id": cid, "reference": reference, "category": category, "native_id": native_id}
        )
    # Group retained questions sharing any source session for paired bootstrap.
    # Different questions over one dialogue must not masquerade as independent.
    parents = list(range(len(inputs)))

    def find(index):
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    by_session, by_group = {}, {}
    for index, row in enumerate(inputs):
        keys = [session_hash(turns) for _, turns in session_items(row["conversation"])]
        for key, registry in [(row["group_id"], by_group), *((key, by_session) for key in keys)]:
            if key in registry:
                parents[find(index)] = find(registry[key])
            else:
                registry[key] = index
    members = {}
    for index, row in enumerate(inputs):
        members.setdefault(find(index), []).append(row["case_id"])
    for index, row in enumerate(inputs):
        row["group_id"] = "group_" + digest(sorted(members[find(index)]))[:24]
    development = mode in {"frozen-locomo", "raw-locomo"}
    freshness = "development" if development else "candidate"
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "mode": mode,
        "split": split,
        "protocol_sha256": protocol_sha256,
        "source_sha256": file_sha(source_path),
        "source_provenance": source_provenance or {"path": str(source_path)},
        "exposure_ledger_sha256": digest(ledger),
        "input_count": len(inputs),
        "source_question_count": len(iterable),
        "excluded_count": excluded["any_exposure"],
        "overlap_counts": dict(overlap_counts),
        "group_count": len({r["group_id"] for r in inputs}),
        "freshness": freshness,
        "freshness_gate_passed": False,
        "freshness_reason": (
            "Known development dataset"
            if development
            else (
                "Candidate only: exact local question/session audit cannot establish undocumented "
                "use or independence; confirm acquisition and freeze protocol before any tuning"
            )
        ),
        "training_contamination": (
            "unknown; first project use is not a model pretraining exclusion claim"
        ),
        "gold_fields_in_inference": False,
        "target_access": "Scorer only; runtime must open inputs.jsonl and never targets.jsonl",
        "frozen_upstream": root_manifest,
        "source_id_policy": (
            "Ordinal source IDs are generated under the new protocol; "
            "frozen upstream answers are plain text, not replayed citation bindings"
        ),
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    if not inputs and not development:
        manifest["freshness_reason"] = (
            "All questions excluded by prior question or source-session exposure; "
            "no fresh validation set created"
        )
    if first_use_declaration is not None:
        declaration = first_use_declaration
        required = (
            "no_prior_method_design_or_tuning",
            "all_known_project_exposures_declared",
            "protocol_frozen_before_evaluation",
            "selection_independent_of_outcomes",
        )
        if (
            declaration.get("protocol_sha256") != protocol_sha256
            or declaration.get("source_sha256") != manifest["source_sha256"]
            or declaration.get("exposure_ledger_sha256") != digest(ledger)
            or any(declaration.get(k) is not True for k in required)
            or not str(declaration.get("declared_by", "")).strip()
            or not str(declaration.get("declared_at_utc", "")).strip()
        ):
            raise ValueError(
                "First-use declaration must explicitly bind protocol, source, ledger "
                "and complete required assertions"
            )
        datetime.fromisoformat(declaration["declared_at_utc"].replace("Z", "+00:00"))
        if development or not inputs or not exclude_exposed:
            raise ValueError(
                "A declaration cannot convert development/empty/unfiltered data into a fresh set"
            )
        manifest["first_use_declaration_sha256"] = digest(declaration)
        manifest["first_use_declaration"] = declaration
        manifest["freshness"] = "prospectively_frozen_local_first_use"
        manifest["freshness_gate_passed"] = True
        manifest["freshness_reason"] = (
            "No retained question/source-session matches the recorded ledger; "
            "a named researcher attested project-first-use under the bound protocol. "
            "Model training contamination remains unknown."
        )
    return inputs, targets, manifest


def write_bundle(output_dir, inputs, targets, manifest):
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError("Refusing to replace an existing prepared dataset")
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename, rows in (("inputs.jsonl", inputs), ("targets.jsonl", targets)):
        path = output_dir / filename
        with path.open("x") as stream:
            for row in rows:
                stream.write(canonical(row) + "\n")
        manifest[filename.replace(".jsonl", "_sha256")] = file_sha(path)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n"
    )
    return manifest
