"""Read-only eligibility and provenance checks for pre-Reader p8 recovery.

This module lives outside the frozen entry's implementation inventory.  It
never loads credentials, starts an evaluation, rewrites a checkpoint, or treats
a missing checkpoint as a completed question.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
from typing import Any


METHOD = "enterprise_fresh_retrieval_stratified_v21_p8_e4_rpm40"
READER_OR_SCORE_ARTIFACTS = (
    "fresh_reader_transport.jsonl", "fresh_reader_outputs.jsonl",
    "per_question.jsonl", "aggregated_metrics.json", "predictions.jsonl",
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def _read(path: Path) -> Any:
    _require(path.is_file() and not path.is_symlink(), "Missing or linked recovery input: " + str(path))
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("Invalid recovery JSON: " + str(path)) from exc


@contextmanager
def _working_directory(path: Path):
    # The original entry runs in engine.ROOT. Absolute image paths are usual,
    # but preserving that cwd also verifies any originally relative paths.
    original = Path.cwd()
    try:
        os.chdir(path)
        yield
    finally:
        os.chdir(original)


def _prepared(harness, questions: list[dict[str, Any]], haystack: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Match harness.main's unshuffled prepared fields exactly."""
    prepared, ids = [], []
    for index, question in enumerate(questions):
        qid, qtype = question.get("id"), question.get("question_type")
        evaluator, answer = question.get("eval_function"), question.get("answer")
        _require(isinstance(qid, str) and bool(qid), "Invalid raw question id")
        _require(isinstance(qtype, str) and bool(qtype), "Invalid question_type for " + qid)
        _require(isinstance(evaluator, str) and bool(evaluator), "Invalid eval_function for " + qid)
        _require(isinstance(answer, str), "Invalid answer for " + qid)
        _require(qid not in ids and qid in haystack, "Duplicate question or missing haystack for " + qid)
        name = harness.eval_name(evaluator)
        _require(name != "llm_abstention_checker" or "-abs" in qtype,
                 "Abstention evaluator requires an -abs question_type for " + qid)
        text, image = harness.get_question_components(question.get("question"))
        prepared.append({
            "index": index, "question_item": question, "question_id": qid,
            "question_type": qtype, "category": harness.category_from_question_type(qtype),
            "eval_function": evaluator, "eval_name": name, "question_text": text,
            "question_image": image, "answer_gold": answer, "stream_index": index,
        })
        ids.append(qid)
    harness.validate_question_and_haystack_ids(ids, haystack)
    return prepared


def _checkpoint_hashes(engine, run_dir: Path, checkpoint_dir: Path) -> dict[str, str]:
    if not checkpoint_dir.exists():
        _require(not checkpoint_dir.is_symlink(), "Linked prompt checkpoint directory")
        return {}
    _require(checkpoint_dir.is_dir() and not checkpoint_dir.is_symlink(),
             "Missing or linked prompt checkpoint directory")
    hashes = {}
    for path in sorted(checkpoint_dir.iterdir()):
        if path.name.startswith(".") and path.name.endswith(".tmp"):
            continue
        _require(path.is_file() and not path.is_symlink() and path.suffix == ".json",
                 "Unexpected or linked prompt checkpoint: " + str(path))
        hashes[str(path.relative_to(run_dir))] = engine.file_hash(path)
    return hashes


def validate(engine, run_dir: Path) -> dict[str, Any]:
    """Validate one interrupted frozen p8 source without changing its files.

    ``checkpoint_hashes`` keys are relative to ``run_dir``. Existing prompt rows
    may be reused only after both their envelope hashes and rebuilt messages
    match. Runtime-only retry/timeout changes are excluded by the frozen prompt
    manifest policy; method, raw data, original argv and code remain bound.
    """
    from data.public_data import prepare_runtime_haystack, prepare_runtime_questions, read_jsonl
    from evaluation import harness, run_eval
    from evaluation.prompt_checkpoints import (
        CHECKPOINT_DIRNAME, MANIFEST_FILENAME, build_prompt_manifest, load_manifest,
        load_prompt_checkpoints, validate_manifest,
    )

    given = Path(run_dir).expanduser()
    _require(not given.is_symlink(), "Linked run directories are not supported")
    root = given.resolve()
    _require(root.is_dir(), "Missing interrupted run directory: " + str(root))
    _require(engine.METHOD == METHOD, "Recovery requires the frozen p8/e4/rpm40 engine")
    manifest = _read(root / "fresh_manifest.json")
    _require(isinstance(manifest, dict), "Fresh manifest must be an object")
    identity = manifest.get("identity")
    _require(isinstance(identity, dict) and identity.get("method") == METHOD,
             "Run is not the frozen p8/e4/rpm40 method")
    _require(manifest.get("outcome") == "interrupted" and manifest.get("active_stage") == "source"
             and manifest.get("stages") == {},
             "Recovery only accepts an interrupted source stage before Reader or later stages")
    _require(engine.digest(identity) == manifest.get("run_fingerprint"), "Fresh identity fingerprint mismatch")
    code_hashes = engine.code_hashes()
    _require(bool(code_hashes) and identity.get("code_sha256") == code_hashes,
             "Frozen implementation hashes changed; do not overwrite the original code directory")

    paths = {stage: root / name for stage, name in engine.STAGES.items()}
    _require(identity.get("stage_paths") == {name: str(path) for name, path in paths.items()},
             "Fresh stage paths differ from this interrupted run")
    source = paths["source"]
    _require(source.is_dir() and not source.is_symlink(), "Missing or linked source directory")
    for stage, path in paths.items():
        if stage != "source":
            _require(not os.path.lexists(path), "A later stage already exists: " + str(path))
    for directory in (root, source):
        for name in READER_OR_SCORE_ARTIFACTS:
            _require(not os.path.lexists(directory / name),
                     "Reader or scoring has already started: " + str(directory / name))

    recorded_data = identity.get("data_root")
    _require(isinstance(recorded_data, str) and bool(recorded_data), "Missing original raw dataset path")
    data = Path(recorded_data).expanduser().resolve()
    _require(str(data) == recorded_data, "Raw dataset path is not the original canonical path")
    _require(not data.is_relative_to(root) and not root.is_relative_to(data),
             "Dataset and output directories must not overlap")
    cohort = engine.preflight(data)
    _require(identity.get("cohort") == cohort, "Raw dataset or cohort differs from the interrupted run")
    argv = engine.source_argv(data, source)
    _require(identity.get("source_argv") == argv, "Original source argv differs from the frozen entry")
    config = engine.validate_source_options(argv)
    _require(identity.get("memory_config") == config, "Original retrieval configuration changed")
    old_argv = sys.argv
    try:
        sys.argv = ["evaluation.run_eval", *argv]
        args = run_eval.parse_args()
    finally:
        sys.argv = old_argv
    _require(args.shuffle_questions_seed is None, "Recovery currently requires the original unshuffled stream")

    questions = prepare_runtime_questions(data_root=data, domain="enterprise", question_ids=None, limit=None)
    haystack = prepare_runtime_haystack(data_root=data, tier="small", selected_questions=questions)
    runtime = source / "runtime_inputs"
    _require(runtime.is_dir() and not runtime.is_symlink(), "Missing or linked runtime input directory")
    _require(_read(runtime / "questions.json") == questions, "Saved runtime questions differ from raw data")
    _require(_read(runtime / "haystack.json") == haystack, "Saved runtime haystack differs from raw data")
    runtime_config = _read(runtime / "memory_config.json")
    _require(isinstance(runtime_config, dict), "Saved memory configuration must be an object")
    system_prompt = harness.get_system_prompt("enterprise")
    manifest_args = dict(domain="enterprise", questions=questions, haystack=haystack,
                         trajectories_path=data / "trajectories.jsonl", system_prompt=system_prompt,
                         shuffle_questions_seed=None, memory_context_max_tokens=args.memory_context_max_tokens)
    expected_prompt = build_prompt_manifest(memory_config=config, **manifest_args)
    saved_prompt = load_manifest(source / MANIFEST_FILENAME)
    validate_manifest(expected_prompt, saved_prompt)
    # A previous recovery may have recorded its larger whole-agent deadline.
    # The original manifest intentionally excludes those runtime-only fields.
    validate_manifest(expected_prompt, build_prompt_manifest(memory_config=runtime_config, **manifest_args))

    prepared = _prepared(harness, questions, haystack)
    checkpoints = source / CHECKPOINT_DIRNAME
    hashes_before = _checkpoint_hashes(engine, root, checkpoints)
    rows = load_prompt_checkpoints(checkpoints, run_fingerprint=saved_prompt["fingerprint"],
                                   prepared_questions=prepared, haystack=haystack)
    with _working_directory(Path(engine.ROOT)):
        for qid, row in rows.items():
            context = harness.validate_memory_context_items(row.get("memory_context"), question_id=qid)
            for item in context:
                if item["type"] == "image":
                    _require(Path(item["value"]).is_file(), "Missing checkpoint image for " + qid)
            messages, prompt_messages = harness.build_messages(
                system_prompt=system_prompt, question_text=row["question_text"],
                image_path=row["question_image"], memory_context=context)
            _require(row.get("messages") == messages and row.get("prompt_messages") == prompt_messages,
                     "Saved prompt or image bytes changed for " + qid)
            _require(row.get("is_abstention_problem") is (row["eval_name"] == "llm_abstention_checker"),
                     "Saved question group differs for " + qid)

    ordered = sorted(rows.values(), key=lambda row: row["stream_index"])
    rows_path, summary_path = source / "prompt_rows.jsonl", source / "prompt_build_summary.json"
    if os.path.lexists(rows_path):
        _require(rows_path.is_file() and not rows_path.is_symlink(), "Linked or invalid complete prompt rows")
        _require(len(rows) == 211 and read_jsonl(rows_path) == ordered,
                 "Complete prompt_rows do not match all verified checkpoints")
    if os.path.lexists(summary_path):
        summary = _read(summary_path)
        ids = [item["question_id"] for item in prepared]
        _require(isinstance(summary, dict) and len(rows) == 211
                 and summary.get("run_fingerprint") == saved_prompt["fingerprint"]
                 and summary.get("prompt_row_count") == 211
                 and summary.get("question_ids") == ids and summary.get("original_question_ids") == ids
                 and summary.get("shuffle_questions_seed") is None,
                 "Complete prompt summary does not match all verified checkpoints")

    _require(_checkpoint_hashes(engine, root, checkpoints) == hashes_before,
             "Prompt checkpoints changed while validation was reading them")
    _require({name: engine.file_hash(data / name) for name in engine.RAW_FILES} == cohort["metadata_sha256"],
             "Raw dataset changed during recovery validation")
    _require(engine.code_hashes() == code_hashes, "Frozen code changed during recovery validation")
    return {"manifest": manifest, "identity": identity, "cohort": cohort, "data_root": data,
            "source": source, "paths": paths, "rows": rows, "prepared_questions": prepared,
            "prompt_manifest": saved_prompt, "checkpoint_hashes": hashes_before}
