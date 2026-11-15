#!/usr/bin/env python3
"""Export final-round citation mismatches from a saved review run.

Place this file in the project root, next to memory_modules. No model calls,
credentials, scoring, or changes to the original run are needed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterator

from memory_modules.answer_verification import (
    CITABLE_FIELDS,
    FIELD_ALIASES,
    build_source_catalog,
    normalized,
)


def log(message: str) -> None:
    print(f"[quote-audit] {message}", flush=True)


def read_rows(path: Path) -> Iterator[dict[str, Any]]:
    # Saved prompts may contain large embedded images. Read one row at a time.
    with path.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            value = json.loads(line)
            if not isinstance(value, dict):
                raise ValueError(f"{path.name} 第 {number} 行不是JSON对象")
            yield value


def sha256(path: Path) -> str:
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def compare_citations(last: dict[str, Any], sources: dict[str, Any]) -> tuple[list, dict]:
    comparisons, used = [], {}
    proposal = last.get("proposal")
    checks = proposal.get("checks") if isinstance(proposal, dict) else None
    for i, check in enumerate(checks if isinstance(checks, list) else []):
        if not isinstance(check, dict) or not isinstance(check.get("evidence"), list):
            continue
        for j, citation in enumerate(check["evidence"]):
            if not isinstance(citation, dict):
                continue
            sid, field, quote = (citation.get(key) for key in ("source_id", "field", "quote"))
            source = sources.get(sid) if isinstance(sid, str) else None
            field = FIELD_ALIASES.get(field, field) if isinstance(field, str) else None
            allowed = bool(source and field in CITABLE_FIELDS[source["kind"]])
            text = source.get(field) if allowed else None
            if source:
                used[sid] = source
            comparisons.append({
                "check_index": i,
                "citation_index": j,
                "condition": check.get("condition"),
                "citation": citation,
                "canonical_field": field,
                "quote_repr": repr(quote),
                "citable_field": allowed,
                "valid_quote_length": isinstance(quote, str) and 3 <= len(quote.strip()) <= 16000,
                "match_after_whitespace_normalization": (
                    normalized(quote) in normalized(text)
                    if isinstance(quote, str) and isinstance(text, str) else None
                ),
            })
    return comparisons, used


def inspect(review_dir: Path, source_run: Path | None = None, output: Path | None = None) -> Path:
    review_dir = review_dir.expanduser().resolve()
    manifest = json.loads((review_dir / "answer_review_manifest.json").read_text(encoding="utf-8"))
    source_run = (source_run or Path(manifest["source_run_dir"])).expanduser().resolve()
    source_file = source_run / "prompt_rows.jsonl"
    output = (output or review_dir / "quote_mismatch_cases.json").expanduser().resolve()
    reserved = {"per_question.jsonl", "review_outputs.jsonl", "aggregated_metrics.json",
                "answer_review_manifest.json", "prompt_rows.jsonl", "run_args.json"}
    if output.name in reserved or {"review_checkpoints", "score_checkpoints"}.intersection(output.parts):
        raise ValueError("输出路径不能覆盖原始结果或检查点")

    log("读取核验记录，只筛选最后一轮仍有 quote_not_in_source 的无效核验")
    targets = {}
    for row in read_rows(review_dir / "review_outputs.jsonl"):
        review = row["review"]
        rounds = review.get("rounds", [])
        if (review["status"] == "invalid_review" and rounds
                and "quote_not_in_source" in rounds[-1]["validation"]["errors"]):
            qid = row["question_id"]
            if qid in targets:
                raise ValueError(f"核验记录题号重复：{qid}")
            targets[qid] = row
    log(f"筛出 {len(targets)} 题")

    size_mb = source_file.stat().st_size / 1024 / 1024
    log(f"核验原始提示文件哈希（{size_mb:.1f} MB），文件较大时需要等待")
    source_hash = sha256(source_file)
    if source_hash != manifest["identity"]["source_files"]["prompt_rows.jsonl"]:
        raise ValueError("原始 prompt_rows.jsonl 已变化，停止对照，避免使用错误来源")

    cases = []
    found = set()
    if targets:
        log("逐题读取原始来源并对照引文")
        for prompt in read_rows(source_file):
            qid = prompt["question_id"]
            row = targets.get(qid)
            if row is None:
                continue
            if qid in found:
                raise ValueError(f"原始提示题号重复：{qid}")
            found.add(qid)
            catalog = build_source_catalog(
                prompt["memory_context"], haystack_ids=prompt["haystack_ids"],
                context_truncated=bool(prompt.get("memory_context_was_truncated")),
            )
            last = row["review"]["rounds"][-1]
            comparisons, used = compare_citations(last, catalog["sources"])
            cases.append({
                "question_id": qid,
                "question": prompt["question_text"],
                "original_answer": row.get("original_response_raw"),
                "rounds": row["review"]["rounds"],
                "last_round_citation_comparisons": comparisons,
                "cited_original_sources": used,
                "available_source_ids": list(catalog["sources"]),
                "catalog_warnings": catalog["warnings"],
            })
            log(f"已对照 {len(cases)}/{len(targets)}：{qid}")
    if found != set(targets):
        raise ValueError("部分题目缺少原始提示：" + ", ".join(sorted(set(targets) - found)))

    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({
        "run_fingerprint": manifest["fingerprint"],
        "source_prompt_rows_sha256": source_hash,
        "count": len(cases),
        "note": "仅作引文对照；匹配不证明语义支持，也不更改原核验结果。",
        "cases": cases,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    log(f"完成，导出 {len(cases)} 题：{output}")
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description="只读导出最终引文不匹配题目的原始返回、来源和逐条对照结果。")
    parser.add_argument("review_dir", type=Path, help="本轮 review_conditions 输出目录")
    parser.add_argument("--source-run", type=Path, help="原始运行目录移动后，可在此指定新位置")
    parser.add_argument("--output", type=Path, help="默认写入核验目录中的 quote_mismatch_cases.json")
    args = parser.parse_args()
    try:
        inspect(args.review_dir, args.source_run, args.output)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        raise SystemExit("\n已中断；原始结果与检查点未修改。") from None


if __name__ == "__main__":
    main()
