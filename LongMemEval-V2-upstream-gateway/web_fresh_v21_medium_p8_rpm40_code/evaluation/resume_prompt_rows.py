#!/usr/bin/env python3
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation.harness import (
    aggregate_metrics,
    generate_all_reader_outputs,
    make_eval_config,
    require,
    score_prediction,
    utc_now_iso,
)


def load_json(path: Path) -> Any:
    require(path.exists(), f"Missing file: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    require(path.exists(), f"Missing file: {path}")
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def save_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resume Reader generation and scoring from completed prompt rows."
    )
    parser.add_argument("run_dir")
    args_cli = parser.parse_args()

    run_dir = Path(args_cli.run_dir).expanduser().resolve()
    run_args = load_json(run_dir / "run_args.json")
    run_args.pop("started_at_utc", None)
    run_args.setdefault("api_keys_env", run_args.pop("reader_api_keys_env", "READER_API_KEYS"))
    run_args.setdefault("api_key_env", run_args.pop("reader_api_key_env", "READER_API_KEY"))
    run_args.setdefault("api_key_file", None)
    run_args.setdefault("timeout_seconds", run_args.pop("reader_timeout_seconds", 43200.0))
    run_args.setdefault("model", run_args.pop("reader_model", None))
    run_args.setdefault("base_url", run_args.pop("reader_base_url", None))
    run_args.setdefault("temperature", run_args.pop("reader_temperature", None))
    run_args.setdefault("top_p", run_args.pop("reader_top_p", None))
    run_args.setdefault("top_k", run_args.pop("reader_top_k", None))
    run_args.setdefault("presence_penalty", None)
    run_args.setdefault("repetition_penalty", None)
    args = SimpleNamespace(**run_args)
    prompt_rows = load_jsonl(run_dir / "prompt_rows.jsonl")
    require(prompt_rows, "prompt_rows.jsonl is empty")

    summary = load_json(run_dir / "prompt_build_summary.json")
    require(
        summary.get("prompt_row_count") == len(prompt_rows),
        "prompt row count does not match prompt_build_summary.json",
    )
    require(
        len({row.get("question_id") for row in prompt_rows}) == len(prompt_rows),
        "prompt_rows.jsonl contains duplicate question ids",
    )

    reader_outputs_path = run_dir / "reader_outputs.jsonl"
    if reader_outputs_path.exists():
        saved_outputs = load_jsonl(reader_outputs_path)
        outputs = {row["question_id"]: row["output"] for row in saved_outputs}
        require(
            set(outputs) == {row["question_id"] for row in prompt_rows},
            "reader_outputs.jsonl does not cover the current prompt rows",
        )
        print(f"Reusing {len(outputs)} saved Reader outputs from {run_dir}", flush=True)
    else:
        print(f"Reusing {len(prompt_rows)} prompt rows from {run_dir}", flush=True)
        outputs = asyncio.run(generate_all_reader_outputs(args, prompt_rows))
        with reader_outputs_path.open("w", encoding="utf-8") as fp:
            for row in prompt_rows:
                qid = row["question_id"]
                fp.write(
                    json.dumps(
                        {"question_id": qid, "output": outputs[qid]},
                        ensure_ascii=True,
                    )
                    + "\n"
                )

    records: list[dict[str, Any]] = []
    eval_config = make_eval_config(args)
    per_question_path = run_dir / "per_question.jsonl"
    with per_question_path.open("w", encoding="utf-8") as fp:
        for prompt_row in prompt_rows:
            qid = prompt_row["question_id"]
            output = outputs[qid]
            row = {
                **prompt_row,
                "response_raw": output["response_raw"],
                "response_parsed_boxed": output["response_parsed_boxed"],
                "is_unknown": output["is_unknown"],
                "usage": output["usage"],
            }
            score_bool, _, _ = score_prediction(row, eval_config)
            record = {
                "index": row["index"],
                "stream_index": row["stream_index"],
                "question_id": qid,
                "question_type": row["question_type"],
                "category": row["category"],
                "is_abstention_problem": row["is_abstention_problem"],
                "eval_function": row["eval_function"],
                "question_text": row["question_text"],
                "question_image": row["question_image"],
                "haystack_ids": row["haystack_ids"],
                "memory_context": row["memory_context"],
                "memory_query_duration_seconds": row["memory_query_duration_seconds"],
                "memory_post_query_duration_seconds": row[
                    "memory_post_query_duration_seconds"
                ],
                "memory_post_query_metadata": row["memory_post_query_metadata"],
                "memory_context_original_token_count": row[
                    "memory_context_original_token_count"
                ],
                "memory_context_token_count": row["memory_context_token_count"],
                "memory_context_was_truncated": row["memory_context_was_truncated"],
                "prompt_messages": row["prompt_messages"],
                "answer_gold": row["answer_gold"],
                "response_raw": row["response_raw"],
                "response_parsed_boxed": row["response_parsed_boxed"],
                "is_unknown": row["is_unknown"],
                "score": 1.0 if score_bool else 0.0,
                "score_bool": score_bool,
                "usage": row["usage"],
                "timestamp_utc": utc_now_iso(),
            }
            fp.write(json.dumps(record, ensure_ascii=True) + "\n")
            fp.flush()
            records.append(record)

    aggregated = aggregate_metrics(records)
    total_prompt_tokens = sum(row["usage"]["prompt_tokens"] for row in records)
    total_completion_tokens = sum(
        row["usage"]["completion_tokens"] for row in records
    )
    aggregated["tokens"] = {
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_tokens": total_prompt_tokens + total_completion_tokens,
        "avg_prompt_tokens": total_prompt_tokens / len(records),
        "avg_completion_tokens": total_completion_tokens / len(records),
        "avg_total_tokens": (
            total_prompt_tokens + total_completion_tokens
        ) / len(records),
    }

    original_tokens = [row["memory_context_original_token_count"] for row in records]
    final_tokens = [row["memory_context_token_count"] for row in records]
    aggregated["memory_context"] = {
        "avg_original_tokens": sum(original_tokens) / len(records),
        "avg_final_tokens": sum(final_tokens) / len(records),
        "num_truncated_sequences": sum(
            int(row["memory_context_was_truncated"]) for row in records
        ),
    }

    query_durations = sorted(
        float(row["memory_query_duration_seconds"]) for row in records
    )
    post_query_durations = sorted(
        float(row["memory_post_query_duration_seconds"]) for row in records
    )

    def duration_metrics(values: list[float]) -> dict[str, float]:
        return {
            "avg_seconds": sum(values) / len(values),
            "p50_seconds": values[len(values) // 2],
            "p95_seconds": values[
                min(len(values) - 1, int(0.95 * len(values)))
            ],
            "max_seconds": values[-1],
            "total_seconds": sum(values),
        }

    aggregated["memory_query"] = duration_metrics(query_durations)
    aggregated["memory_post_query"] = duration_metrics(post_query_durations)
    aggregated["completed_at_utc"] = utc_now_iso()
    aggregated["shared_haystack"] = bool(
        prompt_rows
        and all(
            row["haystack_ids"] == prompt_rows[0]["haystack_ids"]
            for row in prompt_rows[1:]
        )
    )
    if aggregated["shared_haystack"]:
        aggregated["shared_haystack_ids"] = prompt_rows[0]["haystack_ids"]
    save_json(run_dir / "aggregated_metrics.json", aggregated)
    print(f"Completed resumed evaluation: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
