#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from evaluation.harness import (
    aggregate_metrics,
    generate_all_reader_outputs,
    make_eval_config,
    score_prediction,
    utc_now_iso,
)

DEFAULT_RUN_DIR = Path(
    "runs/upstream_gateway_web_prefilter_top10_20260901_130444"
)
RETRIEVAL_TIMEOUT_IDS = {
    "0401f0c8",
    "07b49858",
    "4252cc1c",
    "73297783",
    "86f00073",
    "97e1d977",
}


def load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_args(run_dir: Path) -> SimpleNamespace:
    run_args = load_json(run_dir / "run_args.json")
    run_args.pop("started_at_utc", None)
    run_args.setdefault(
        "api_keys_env",
        run_args.pop("reader_api_keys_env", "READER_API_KEYS"),
    )
    run_args.setdefault(
        "api_key_env",
        run_args.pop("reader_api_key_env", "READER_API_KEY"),
    )
    run_args.setdefault("api_key_file", None)
    run_args.setdefault(
        "timeout_seconds",
        run_args.pop("reader_timeout_seconds", 43200.0),
    )
    run_args.setdefault("base_url", run_args.pop("reader_base_url", None))
    run_args.setdefault("temperature", run_args.pop("reader_temperature", 0.6))
    run_args.setdefault("top_p", run_args.pop("reader_top_p", 0.95))
    run_args.setdefault("top_k", run_args.pop("reader_top_k", 20))
    run_args.setdefault("presence_penalty", None)
    run_args.setdefault("repetition_penalty", None)
    run_args.setdefault("reasoning_effort", None)
    run_args["model"] = "userprofile_reader_2"
    run_args["reader_max_concurrent_requests"] = 2
    return SimpleNamespace(**run_args)


def build_metrics(
    run_dir: Path,
    records: list[dict[str, Any]],
    *,
    selected_ids: list[str],
    updated_ids: list[str],
    failed_ids: list[str],
) -> dict[str, Any]:
    metrics_path = run_dir / "aggregated_metrics.json"
    metrics = load_json(metrics_path) if metrics_path.exists() else {}
    metrics.update(aggregate_metrics(records))

    prompt_tokens = sum(
        int((row.get("usage") or {}).get("prompt_tokens", 0) or 0)
        for row in records
    )
    completion_tokens = sum(
        int((row.get("usage") or {}).get("completion_tokens", 0) or 0)
        for row in records
    )
    metrics["tokens"] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "avg_prompt_tokens": prompt_tokens / len(records),
        "avg_completion_tokens": completion_tokens / len(records),
        "avg_total_tokens": (prompt_tokens + completion_tokens) / len(records),
    }
    metrics["completed_at_utc"] = utc_now_iso()
    metrics["reader_unknown_partial_rerun"] = {
        "model": "userprofile_reader_2",
        "selection": "originally UNKNOWN with non-empty memory; retrieval timeouts excluded",
        "selected_question_ids": selected_ids,
        "updated_question_ids": updated_ids,
        "failed_question_ids": failed_ids,
    }
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rerun Web Top-10 UNKNOWN answers that have non-empty memory."
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    args_cli = parser.parse_args()
    run_dir = args_cli.run_dir.expanduser().resolve()

    prompt_rows = load_jsonl(run_dir / "prompt_rows.jsonl")
    records = load_jsonl(run_dir / "per_question.jsonl")
    prompt_by_id = {row["question_id"]: row for row in prompt_rows}
    records_by_id = {row["question_id"]: row for row in records}

    unknown_ids = sorted(
        qid for qid, record in records_by_id.items() if record.get("is_unknown")
    )
    excluded_timeout_ids = sorted(set(unknown_ids) & RETRIEVAL_TIMEOUT_IDS)
    excluded_empty_memory_ids = sorted(
        qid
        for qid in unknown_ids
        if qid not in RETRIEVAL_TIMEOUT_IDS
        and (
            qid not in prompt_by_id
            or not prompt_by_id[qid].get("memory_context")
            or int(prompt_by_id[qid].get("memory_context_token_count", 0) or 0) <= 0
        )
    )
    selected_ids = sorted(
        set(unknown_ids)
        - set(excluded_timeout_ids)
        - set(excluded_empty_memory_ids)
    )
    print(f"Original UNKNOWN ({len(unknown_ids)}): {unknown_ids}", flush=True)
    print(
        f"Excluded Retrieval timeouts ({len(excluded_timeout_ids)}): "
        f"{excluded_timeout_ids}",
        flush=True,
    )
    print(
        f"Excluded other empty-memory rows ({len(excluded_empty_memory_ids)}): "
        f"{excluded_empty_memory_ids}",
        flush=True,
    )
    if not selected_ids:
        raise RuntimeError("No UNKNOWN questions with non-empty memory were found")

    selected = [prompt_by_id[qid] for qid in selected_ids]
    print(
        "Rerunning originally UNKNOWN Web questions with non-empty memory:",
        flush=True,
    )
    for row in selected:
        print(
            f"  {row['question_id']} {row['category']} "
            f"memory_tokens={row.get('memory_context_token_count')}",
            flush=True,
        )

    args = build_args(run_dir)
    outputs = asyncio.run(generate_all_reader_outputs(args, selected))

    rerun_path = run_dir / "reader_rerun_unknown_nonempty_memory_reader2.jsonl"
    with rerun_path.open("w", encoding="utf-8") as fp:
        for qid in selected_ids:
            fp.write(
                json.dumps(
                    {
                        "question_id": qid,
                        "model": "userprofile_reader_2",
                        "output": outputs[qid],
                    },
                    ensure_ascii=True,
                )
                + "\n"
            )

    per_question_path = run_dir / "per_question.jsonl"
    metrics_path = run_dir / "aggregated_metrics.json"
    backup_per_question = (
        run_dir / "per_question.before_unknown_reader2_rerun.jsonl"
    )
    backup_metrics = (
        run_dir / "aggregated_metrics.before_unknown_reader2_rerun.json"
    )
    if not backup_per_question.exists():
        shutil.copy2(per_question_path, backup_per_question)
    if metrics_path.exists() and not backup_metrics.exists():
        shutil.copy2(metrics_path, backup_metrics)

    eval_config = make_eval_config(args)
    updated_ids: list[str] = []
    failed_ids: list[str] = []
    for qid in selected_ids:
        output = outputs[qid]
        response_raw = str(output.get("response_raw", ""))
        if not response_raw.strip():
            failed_ids.append(qid)
            continue

        scoring_row = {
            **prompt_by_id[qid],
            "response_raw": response_raw,
            "response_parsed_boxed": output["response_parsed_boxed"],
            "is_unknown": output["is_unknown"],
            "usage": output["usage"],
        }
        score_bool, _, _ = score_prediction(scoring_row, eval_config)

        record = records_by_id[qid]
        record["response_raw"] = response_raw
        record["response_parsed_boxed"] = output["response_parsed_boxed"]
        record["is_unknown"] = output["is_unknown"]
        record["usage"] = output["usage"]
        record["score_bool"] = score_bool
        record["score"] = 1.0 if score_bool else 0.0
        record["timestamp_utc"] = utc_now_iso()
        record["reader_model_after_rerun"] = "userprofile_reader_2"
        record["reader_rerun_reason"] = "originally_unknown_with_nonempty_memory"
        updated_ids.append(qid)

    metrics = build_metrics(
        run_dir,
        records,
        selected_ids=selected_ids,
        updated_ids=updated_ids,
        failed_ids=failed_ids,
    )
    per_question_temp = run_dir / "per_question.jsonl.tmp"
    metrics_temp = run_dir / "aggregated_metrics.json.tmp"
    with per_question_temp.open("w", encoding="utf-8") as fp:
        for record in records:
            fp.write(json.dumps(record, ensure_ascii=True) + "\n")
    metrics_temp.write_text(
        json.dumps(metrics, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    os.replace(per_question_temp, per_question_path)
    os.replace(metrics_temp, metrics_path)

    correct = sum(bool(row.get("score_bool")) for row in records)
    unknown = sum(bool(row.get("is_unknown")) for row in records)
    empty = sum(not str(row.get("response_raw", "")).strip() for row in records)
    new_unknown_ids = sorted(
        qid for qid in selected_ids if records_by_id[qid].get("is_unknown")
    )

    print(f"\nSelected: {selected_ids}", flush=True)
    print(f"Updated: {updated_ids}", flush=True)
    print(f"Failed again; retained old records: {failed_ids}", flush=True)
    print(f"Still UNKNOWN among rerun rows: {new_unknown_ids}", flush=True)
    print(f"Correct: {correct}/{len(records)}", flush=True)
    print(f"Accuracy: {correct / len(records):.1%}", flush=True)
    print(f"UNKNOWN: {unknown}", flush=True)
    print(f"Empty responses: {empty}", flush=True)
    print(f"Backup: {backup_per_question}", flush=True)
    print(f"Rerun outputs: {rerun_path}", flush=True)


if __name__ == "__main__":
    main()
