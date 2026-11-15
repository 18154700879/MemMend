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
    "runs/upstream_gateway_enterprise_prefilter_top10_20260901_025229"
)
QUESTION_IDS = {
    "2d4e08b9",
    "6fdda2fc",
    "eb3cfd03",
    "95ae824f",
    "c60f4681",
    "ce9aa351",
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

    if "api_keys_env" not in run_args:
        run_args["api_keys_env"] = run_args.pop(
            "reader_api_keys_env",
            "READER_API_KEYS",
        )
    if "api_key_env" not in run_args:
        run_args["api_key_env"] = run_args.pop(
            "reader_api_key_env",
            "READER_API_KEY",
        )
    if "timeout_seconds" not in run_args:
        run_args["timeout_seconds"] = run_args.pop(
            "reader_timeout_seconds",
            43200.0,
        )
    if "base_url" not in run_args:
        run_args["base_url"] = run_args.pop("reader_base_url", None)
    if "temperature" not in run_args:
        run_args["temperature"] = run_args.pop("reader_temperature", 0.6)
    if "top_p" not in run_args:
        run_args["top_p"] = run_args.pop("reader_top_p", 0.95)
    if "top_k" not in run_args:
        run_args["top_k"] = run_args.pop("reader_top_k", 20)

    run_args.setdefault("api_key_file", None)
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
    updated: list[str],
    still_empty: list[str],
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
    metrics["reader_partial_rerun"] = {
        "model": "userprofile_reader_2",
        "question_ids": sorted(updated),
        "failed_question_ids": sorted(still_empty),
    }

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Rerun six Top-10 Reader outputs with userprofile_reader_2."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=DEFAULT_RUN_DIR,
    )
    args_cli = parser.parse_args()
    run_dir = args_cli.run_dir.expanduser().resolve()

    args = build_args(run_dir)
    prompt_rows = load_jsonl(run_dir / "prompt_rows.jsonl")
    prompt_by_id = {row["question_id"]: row for row in prompt_rows}
    missing = QUESTION_IDS - set(prompt_by_id)
    if missing:
        raise RuntimeError(f"prompt_rows.jsonl missing questions: {sorted(missing)}")

    selected = [prompt_by_id[qid] for qid in sorted(QUESTION_IDS)]
    print("Using userprofile_reader_2 to rerun:", flush=True)
    for row in selected:
        print(
            f"  {row['question_id']} {row['category']} "
            f"memory_tokens={row.get('memory_context_token_count')}",
            flush=True,
        )

    outputs = asyncio.run(generate_all_reader_outputs(args, selected))

    rerun_path = run_dir / "reader_rerun_6_reader2.jsonl"
    with rerun_path.open("w", encoding="utf-8") as fp:
        for row in selected:
            qid = row["question_id"]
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
    backup_per_question = run_dir / "per_question.before_rerun_6_reader2.jsonl"
    backup_metrics = run_dir / "aggregated_metrics.before_rerun_6_reader2.json"

    if not backup_per_question.exists():
        shutil.copy2(per_question_path, backup_per_question)
    if metrics_path.exists() and not backup_metrics.exists():
        shutil.copy2(metrics_path, backup_metrics)

    records = load_jsonl(per_question_path)
    records_by_id = {row["question_id"]: row for row in records}
    missing_records = QUESTION_IDS - set(records_by_id)
    if missing_records:
        raise RuntimeError(
            f"per_question.jsonl missing questions: {sorted(missing_records)}"
        )
    eval_config = make_eval_config(args)
    updated: list[str] = []
    still_empty: list[str] = []

    for qid in sorted(QUESTION_IDS):
        output = outputs[qid]
        response_raw = str(output.get("response_raw", ""))
        if not response_raw.strip():
            still_empty.append(qid)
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
        updated.append(qid)

    metrics = build_metrics(
        run_dir,
        records,
        updated=updated,
        still_empty=still_empty,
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

    print(f"\nUpdated: {updated}", flush=True)
    print(f"Failed again; retained old records: {still_empty}", flush=True)
    print(f"Correct: {correct}/{len(records)}", flush=True)
    print(f"Accuracy: {correct / len(records):.1%}", flush=True)
    print(f"UNKNOWN: {unknown}", flush=True)
    print(f"Empty responses: {empty}", flush=True)
    print(f"Backup: {backup_per_question}", flush=True)
    print(f"Rerun outputs: {rerun_path}", flush=True)


if __name__ == "__main__":
    main()
