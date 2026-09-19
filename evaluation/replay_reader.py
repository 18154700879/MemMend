"""Repair empty Reader outputs or run an evidence ablation from saved prompts.

This command never calls retrieval or overwrites the source run. Selection is
based on missing output, or the entire set, never on correctness or gold text.
Each Reader result and Judge result is checkpointed independently for resume.
"""
from __future__ import annotations

import argparse
import asyncio
from collections import Counter
import copy
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace
from typing import Any

from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.harness import (LLM_EVAL_FUNCTIONS, aggregate_metrics, count_memory_context_tokens,
                                generate_all_reader_outputs, make_eval_config, require, score_prediction, utc_now_iso)
from evaluation.prompt_checkpoints import atomic_write_json, atomic_write_jsonl, file_sha256, payload_sha256
from evaluation.qa_eval_metrics import eval_name


ANALYSIS_HEADER = "## Retrieval analysis to check against the source observations\n"
TOP10_ANALYSIS_HEADER = "## Unverified Retrieval-Agent Analysis\n"
ANALYSIS_HEADERS = (ANALYSIS_HEADER, TOP10_ANALYSIS_HEADER)


def analysis_header(item: dict[str, Any]) -> str | None:
    """Recognize renderer-owned blocks, not mentions inside source observations."""
    value = item.get("value")
    if item.get("type") != "text" or not isinstance(value, str):
        return None
    return next((header for header in ANALYSIS_HEADERS if value.startswith(header)), None)


def load_rows(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    require(bool(rows), f"No rows in {path.name}")
    ids = [row.get("question_id") for row in rows]
    require(all(isinstance(qid, str) and re.fullmatch(r"[A-Za-z0-9_-]+", qid) for qid in ids),
            f"Invalid question ID in {path.name}")
    require(len(ids) == len(set(ids)), f"Duplicate question IDs in {path.name}")
    return rows


def has_answer(row: dict[str, Any]) -> bool:
    value = row.get("response_raw")
    return isinstance(value, str) and bool(value.strip())


def select_questions(records: list[dict[str, Any]], selection: str) -> list[str]:
    require(selection in {"empty", "all"}, "Unknown Reader selection")
    return [row["question_id"] for row in records if selection == "all" or not has_answer(row)]


def prepare_prompt(row: dict[str, Any], evidence_policy: str) -> dict[str, Any]:
    require(evidence_policy in {"original", "sources_only"}, "Unknown evidence policy")
    if evidence_policy == "original":
        return row
    context = row["memory_context"]
    removed = [item for item in context if analysis_header(item) is not None]
    if not removed:
        return row
    result = copy.deepcopy(row)
    removed_counts = Counter(item["value"] for item in removed)
    result["memory_context"] = [item for item in result["memory_context"] if analysis_header(item) is None]
    for key in ("messages", "prompt_messages"):
        require(isinstance(result.get(key), list), f"Missing {key} in saved prompt")
        remaining = removed_counts.copy()
        for message in result[key]:
            if message.get("role") != "user" or not isinstance(message.get("content"), list):
                continue
            kept = []
            for part in message["content"]:
                text = part.get("text") if part.get("type") == "text" else None
                if isinstance(text, str) and remaining[text] > 0:
                    remaining[text] -= 1
                else:
                    kept.append(part)
            message["content"] = kept
        require(not any(remaining.values()), f"Saved {key} does not match the memory analysis items")
    removed_tokens = count_memory_context_tokens(removed, [None] * len(removed))
    for key in ("memory_context_token_count", "memory_context_original_token_count"):
        if type(result.get(key)) is int:
            result[key] = max(0, result[key] - removed_tokens)
    result["reader_replay_transformation"] = {
        "evidence_policy": evidence_policy, "removed_analysis_items": len(removed),
        "removed_analysis_by_header": dict(Counter(analysis_header(item) for item in removed)),
        "removed_analysis_chars": sum(len(item["value"]) for item in removed),
        "removed_analysis_estimated_tokens": removed_tokens,
        "token_estimate_note": "Source memory estimate minus analysis tokens counted by the current local tokenizer/estimator.",
    }
    return result


def reader_args(saved: dict[str, Any], *, model: str | None = None,
                concurrency: int | None = None, max_completion_tokens: int | None = None) -> SimpleNamespace:
    aliases = {"model": "reader_model", "base_url": "reader_base_url", "api_keys_env": "reader_api_keys_env",
               "api_key_env": "reader_api_key_env", "timeout_seconds": "reader_timeout_seconds",
               "temperature": "reader_temperature", "top_p": "reader_top_p", "top_k": "reader_top_k",
               "max_completion_tokens": "reader_max_completion_tokens", "reasoning_effort": "reader_reasoning_effort",
               "presence_penalty": "reader_presence_penalty", "repetition_penalty": "reader_repetition_penalty"}
    defaults = {"model": None, "base_url": None, "api_keys_env": "READER_API_KEYS", "api_key_env": "READER_API_KEY",
                "api_key_file": None, "timeout_seconds": 43200.0, "max_completion_tokens": 20000,
                "temperature": None, "top_p": None, "top_k": None, "presence_penalty": None,
                "repetition_penalty": None, "reasoning_effort": None, "reader_enable_thinking": True,
                "reader_max_concurrent_requests": 4, "evaluator_model": None, "evaluator_base_url": None,
                "evaluator_api_keys_env": "EVALUATOR_API_KEYS", "evaluator_api_key_env": "EVALUATOR_API_KEY",
                "evaluator_reasoning_effort": "medium", "evaluator_max_completion_tokens": 4096,
                "evaluator_timeout_seconds": 43200.0}
    values = {key: saved.get(key, saved.get(aliases.get(key, ""), default)) for key, default in defaults.items()}
    for key, override in (("model", model), ("reader_max_concurrent_requests", concurrency),
                          ("max_completion_tokens", max_completion_tokens)):
        if override is not None:
            values[key] = override
    require(isinstance(values["model"], str) and bool(values["model"].strip()), "Saved Reader model is missing")
    require(bool(values["base_url"]), "Saved Reader base URL is missing")
    require(values["api_key_file"] is None, "Use the existing Reader credential environment, not a key file")
    require(type(values["reader_max_concurrent_requests"]) is int and values["reader_max_concurrent_requests"] > 0,
            "Reader concurrency must be positive")
    require(type(values["max_completion_tokens"]) is int and values["max_completion_tokens"] > 0,
            "Reader completion budget must be positive")
    return SimpleNamespace(**values)


def _check_saved_run(records: list[dict[str, Any]], prompts: list[dict[str, Any]]) -> None:
    require({row["question_id"] for row in records} == {row["question_id"] for row in prompts},
            "Results and prompts must cover the same question IDs")
    by_id = {row["question_id"]: row for row in records}
    for prompt in prompts:
        record = by_id[prompt["question_id"]]
        for key in ("question_text", "question_image", "question_type", "category", "is_abstention_problem",
                    "answer_gold", "eval_function", "haystack_ids", "memory_context"):
            require(key in prompt and key in record and prompt[key] == record[key],
                    f"Results and prompts differ in {key} for {prompt['question_id']}")
        require(isinstance(prompt.get("messages"), list) and prompt["messages"], "Saved prompt messages are missing")
        require(prompt.get("eval_name") == eval_name(prompt["eval_function"]), "Saved prompt evaluator name is inconsistent")
        if prompt["eval_name"] in LLM_EVAL_FUNCTIONS:
            require(isinstance(prompt.get("question_item"), dict), "Saved prompt is missing the original Judge question")


def replay(*, run_dir: Path, output_dir: Path, selection: str = "empty", evidence_policy: str = "original",
           resume: bool = False, model: str | None = None, concurrency: int | None = None,
           max_completion_tokens: int | None = None, dry_run: bool = False) -> dict[str, Any]:
    run_dir, output_dir = run_dir.expanduser().resolve(), output_dir.expanduser().resolve()
    require(run_dir != output_dir, "Replay output must be a separate directory from the source run")
    sources = {name: run_dir / name for name in ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json")}
    require(all(path.is_file() for path in sources.values()),
            "Source run must contain per_question.jsonl, prompt_rows.jsonl, and run_args.json")
    records, prompts = load_rows(sources["per_question.jsonl"]), load_rows(sources["prompt_rows.jsonl"])
    _check_saved_run(records, prompts)
    saved_args = json.loads(sources["run_args.json"].read_text())
    args = reader_args(saved_args, model=model, concurrency=concurrency, max_completion_tokens=max_completion_tokens)
    selected = select_questions(records, selection)
    selected_set = set(selected)
    prepared = {row["question_id"]: prepare_prompt(row, evidence_policy) for row in prompts if row["question_id"] in selected_set}
    if any(row["eval_name"] in LLM_EVAL_FUNCTIONS for row in prepared.values()):
        require(bool(args.evaluator_model) and bool(args.evaluator_base_url), "Saved Judge model/base URL is missing")
    settings = vars(args).copy()
    for key in ("base_url", "evaluator_base_url"):
        settings[key + "_sha256"] = payload_sha256(settings.pop(key))
    identity = {"schema_version": 1, "source_files": {name: file_sha256(path) for name, path in sources.items()},
                "selection": selection, "evidence_policy": evidence_policy, "selected_question_ids": selected,
                "settings": settings, "prompt_sha256": {qid: payload_sha256(row["messages"]) for qid, row in prepared.items()}}
    fingerprint = payload_sha256(identity)
    plan = {"source_questions": len(records), "selected_questions": len(selected), "selection": selection,
            "evidence_policy": evidence_policy, "reader_model": args.model,
            "max_completion_tokens": args.max_completion_tokens, "concurrency": args.reader_max_concurrent_requests,
            "changed_prompts": sum("reader_replay_transformation" in row for row in prepared.values()),
            "removed_analysis_items": sum(row.get("reader_replay_transformation", {}).get("removed_analysis_items", 0)
                                          for row in prepared.values())}
    print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
    if dry_run:
        return plan
    manifest_path = output_dir / "reader_replay_manifest.json"
    if resume:
        require(manifest_path.is_file(), "Missing Reader replay manifest for --resume")
        manifest = json.loads(manifest_path.read_text())
        require(manifest.get("fingerprint") == fingerprint, "Reader replay resume identity changed")
    else:
        require(not output_dir.exists() or not any(output_dir.iterdir()), "Replay output directory must be empty")
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = {"fingerprint": fingerprint, "identity": identity, "source_run_dir": str(run_dir),
                    "created_at_utc": utc_now_iso(), "invocations": []}
    manifest["invocations"].append({"timestamp": utc_now_iso(), "resume": resume,
        "implementation_sha256": {name: file_sha256(REPO_ROOT / name) for name in
                                  ("evaluation/replay_reader.py", "evaluation/harness.py", "evaluation/qa_eval_metrics.py",
                                   "evaluation/prompt_checkpoints.py")}})
    atomic_write_json(manifest_path, manifest)
    checkpoint_dir = output_dir / "reader_checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    outputs: dict[str, dict[str, Any]] = {}
    rounds: dict[str, int] = {}
    retry_empty = 0
    for qid in selected:
        paths = sorted((checkpoint_dir / qid).glob("attempt_*.json"))
        if paths:
            checkpoint = json.loads(paths[-1].read_text())
            require(checkpoint.get("run_fingerprint") == fingerprint and checkpoint.get("question_id") == qid,
                    "Reader checkpoint identity mismatch")
            rounds[qid] = checkpoint["attempt"]
            if has_answer(checkpoint["output"]):
                outputs[qid] = checkpoint["output"]
            else:
                retry_empty += 1
        else:
            rounds[qid] = 0
    pending = [prepared[qid] for qid in selected if qid not in outputs]
    print(f"[reader-replay] Reader checkpoints: reused={len(outputs)} retry_empty={retry_empty} "
          f"missing={len(pending) - retry_empty} pending={len(pending)}", flush=True)

    def checkpoint_output(qid: str, output: dict[str, Any]) -> None:
        number = rounds[qid] + 1
        path = checkpoint_dir / qid / f"attempt_{number:06d}.json"
        require(not path.exists(), "Refusing to overwrite an existing Reader attempt")
        atomic_write_json(path, {"run_fingerprint": fingerprint, "question_id": qid,
                                "attempt": number, "output": output, "timestamp": utc_now_iso()})
        rounds[qid] = number

    if pending:
        outputs.update(asyncio.run(generate_all_reader_outputs(args, pending, on_output=checkpoint_output)))
    # Make saved answers available even if scoring is later interrupted.
    atomic_write_jsonl(output_dir / "reader_outputs.jsonl", [{"question_id": qid, "output": outputs[qid]} for qid in selected])
    empty_outputs = sum(not has_answer(value) for value in outputs.values())
    print(f"[reader-replay] Reader complete: nonempty={len(outputs) - empty_outputs} empty={empty_outputs}. "
          "Starting scoring; matching score checkpoints will be reused.", flush=True)
    if empty_outputs:
        print("[reader-replay] Empty Reader outputs count as failed answers. "
              "The same command with --resume will retry only empty/missing Reader outputs.", flush=True)
    eval_config = make_eval_config(args)
    result_rows = []
    score_dir = output_dir / "score_checkpoints"
    reused_scores = new_scores = 0
    with tqdm(total=len(selected), desc="Scoring", unit="q") as progress:
        for record in records:
            qid = record["question_id"]
            if qid not in selected_set:
                result_rows.append(record)
                continue
            progress.set_postfix(question_id=qid, reused=reused_scores, new=new_scores)
            prompt = prepared[qid]
            output = outputs[qid]
            score_path = score_dir / f"{qid}.json"
            output_hash = payload_sha256(output)
            checkpoint = json.loads(score_path.read_text()) if score_path.is_file() else None
            if (isinstance(checkpoint, dict) and checkpoint.get("run_fingerprint") == fingerprint
                    and checkpoint.get("output_sha256") == output_hash):
                updated = checkpoint["record"]
                reused_scores += 1
            else:
                updated = {**record, **{key: prompt[key] for key in
                           ("memory_context", "memory_context_token_count", "memory_context_original_token_count",
                            "memory_context_was_truncated", "prompt_messages") if key in prompt}, **output}
                if "reader_replay_transformation" in prompt:
                    updated["reader_replay_transformation"] = prompt["reader_replay_transformation"]
                updated["reader_replay"] = {"run_fingerprint": fingerprint, "reader_model": args.model,
                                            "evidence_policy": evidence_policy, "selection": selection}
                if "reader_backend" in updated:
                    updated["reader_backend"] = args.model
                # The result export omits eval_name and question_item. The saved
                # prompt retains both, including the question used by LLM judges.
                score = score_prediction({**prompt, **updated}, eval_config)[0] if has_answer(output) else False
                updated.update(score_bool=score, score=float(score), timestamp_utc=utc_now_iso())
                atomic_write_json(score_path, {"run_fingerprint": fingerprint, "output_sha256": output_hash, "record": updated})
                new_scores += 1
            result_rows.append(updated)
            progress.update(1)
        progress.set_postfix(reused=reused_scores, new=new_scores)
    print(f"[reader-replay] Scoring complete: reused={reused_scores} new={new_scores}.", flush=True)
    require(all(file_sha256(path) == identity["source_files"][name] for name, path in sources.items()),
            "Source files changed during Reader replay")
    metrics = aggregate_metrics(result_rows)
    metrics["reader_replay"] = {**plan, "run_fingerprint": fingerprint, "source_run_dir": str(run_dir),
        "empty_after_replay": sum(not has_answer(row) for row in result_rows),
        "selected_correct_before": sum(bool(row["score_bool"]) for row in records if row["question_id"] in selected_set),
        "selected_correct_after": sum(bool(row["score_bool"]) for row in result_rows if row["question_id"] in selected_set),
        "original_correct": sum(bool(row["score_bool"]) for row in records),
        "note": "Retrieval is reused. Empty-only replay is a repair result, not an independent full benchmark run."}
    metrics["completed_at_utc"] = utc_now_iso()
    atomic_write_jsonl(output_dir / "per_question.jsonl", result_rows)
    atomic_write_json(output_dir / "aggregated_metrics.json", metrics)
    print(json.dumps({"overall": metrics["overall"], "reader_replay": metrics["reader_replay"]}, indent=2), flush=True)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", help="Existing completed run directory; RUN_DIR must not be empty")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--selection", choices=("empty", "all"), default="empty")
    parser.add_argument("--evidence-policy", choices=("original", "sources_only"), default="original")
    parser.add_argument("--reader-model")
    parser.add_argument("--concurrency", type=int)
    parser.add_argument("--max-completion-tokens", type=int)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Validate inputs and print the plan without API calls or writes")
    args = parser.parse_args()
    if not args.run_dir.strip():
        parser.error("RUN_DIR is empty; pass the actual completed run directory")
    try:
        replay(run_dir=Path(args.run_dir), output_dir=args.output_dir, selection=args.selection,
               evidence_policy=args.evidence_policy, resume=args.resume, model=args.reader_model,
               concurrency=args.concurrency, max_completion_tokens=args.max_completion_tokens, dry_run=args.dry_run)
    except KeyboardInterrupt:
        print("\n[reader-replay] Interrupted. Re-run the same command with --resume to reuse saved answers and scores.",
              file=sys.stderr, flush=True)
        raise SystemExit(130) from None


if __name__ == "__main__":
    main()
