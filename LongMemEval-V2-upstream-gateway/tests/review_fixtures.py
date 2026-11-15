"""Small recorded-source fixtures; no real gateway, credentials, or benchmark gold."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from memory_modules.answer_verification import build_source_catalog


URL = "https://instance.test/now/nav/ui/classic/params/target/sc_cat_item.do%3Fsys_id%3Ddevice"
TREE = """[1] RootWebArea 'Developer Laptop (Mac)'
  [2] LabelText 'Storage'
    [3] StaticText 'Storage'
  [4] combobox 'Storage' value='500GB', 2 items, expanded=True
    [5] option '250GB', selected=False
    [6] option '500GB', selected=True
  [7] textbox 'Justification', required=True
"""
QUESTION = "Which storage option is selected? Select ONE.\nA. 250GB\nB. 500GB\nPut the answer in \\boxed{}."


def prompt(qid: str = "q1", question: str = QUESTION) -> dict:
    header = "### Trajectory span 1: trajectory states 3-4\n\nGoal\n- Create user profile -> Order device -> Create hardware profile.\n\nStart URL\n- " + URL + "\n\nActions\n1. fill('4', '500GB')\n\nLinked state evidence\n"
    context = [{"type": "text", "value": header}]
    for number in (20, 21):
        tree = TREE if number == 21 else TREE.replace("value='500GB'", "value='250GB'").replace(
            "'250GB', selected=False", "'250GB', selected=True").replace("'500GB', selected=True", "'500GB', selected=False")
        context.append({"type": "text", "value": f"State {number} (step {number})\n- URL: {URL}\n- Action: noop()\n- AXTree:\n{tree}"})
    context.extend([{"type": "image", "value": "/fixture/source.png"},
                    {"type": "text", "value": "## Unverified Retrieval-Agent Analysis\nThe selector offers 1TB."}])
    content = [{"type": "text", "text": item["value"]} if item["type"] == "text" else
               {"type": "image_url", "image_url": {"url": "data:image/png;base64,SOURCE"}} for item in context]
    content.append({"type": "text", "text": "### Question to answer:\n" + question})
    content.append({"type": "image_url", "image_url": {"url": "data:image/png;base64,QUESTION"}})
    messages = [{"role": "system", "content": "Use the evidence and return a boxed answer."},
                {"role": "user", "content": content}]
    return {"question_id": qid, "question_text": question, "question_image": "/fixture/question.png",
        "question_type": "static-environment", "category": "static", "is_abstention_problem": False,
        "answer_gold": "B", "eval_function": "norm_phrase_set_match", "eval_name": "norm_phrase_set_match",
        "haystack_ids": ["trajectory"], "question_item": {"id": qid, "question": question, "answer": "B"},
        "memory_context": context, "memory_context_token_count": 300, "memory_context_original_token_count": 300,
        "memory_context_was_truncated": False, "messages": messages, "prompt_messages": copy.deepcopy(messages)}


def record(row: dict, answer: str = "A", correct: bool = False) -> dict:
    return {**{key: copy.deepcopy(value) for key, value in row.items() if key not in {"eval_name", "question_item", "messages"}},
        "response_raw": "An existing explanation. \\boxed{" + answer + "}", "response_parsed_boxed": answer,
        "is_unknown": False, "score_bool": correct, "score": float(correct),
        "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12}}


def catalog(row: dict | None = None) -> dict:
    row = row or prompt()
    return build_source_catalog(row["memory_context"], haystack_ids=row["haystack_ids"],
                                context_truncated=row["memory_context_was_truncated"])


def revise(answer: str = "B") -> dict:
    return {"decision": "REVISE", "reason": "The selected source option differs from the candidate.",
        "answer": answer, "answer_kind": "direct", "scope": {"entity": "matched", "time": "not_required",
        "source_ids": ["trajectory:4"]}, "checks": [{"condition": "The selected option", "status": "supported",
        "evidence": [{"source_id": "trajectory:4", "field": "observation", "quote": "option '500GB', selected=True"}]}],
        "completeness": [], "lookups": []}


def need_evidence() -> dict:
    return {"decision": "NEED_EVIDENCE", "reason": "Inspect the control's complete option set.",
        "lookups": [{"source_id": "trajectory:4", "label": "Storage", "match_index": 0, "neighbors": True}]}


def event(proposal: dict | str | None, status: str = "ok", retryable: bool = False, usage: bool = True) -> dict:
    return {"status": status, "retryable": retryable,
        "response_raw": json.dumps(proposal) if isinstance(proposal, dict) else proposal or "",
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120} if usage else None,
        "finish_reason": "stop", "error_type": None, "http": {"status": 200, "content_type": "application/json",
        "response_bytes": 200, "body_shape": "json_like", "request_id_sha256": None}}


def write_source(root: Path, rows: list[dict], records: list[dict] | None = None) -> None:
    root.mkdir(parents=True, exist_ok=True)
    for name, values in (("prompt_rows.jsonl", rows), ("per_question.jsonl", records or [record(row) for row in rows])):
        (root / name).write_text("".join(json.dumps(row) + "\n" for row in values), encoding="utf-8")
    (root / "run_args.json").write_text(json.dumps({"model": "fixture_reader", "base_url": "https://gateway.test/v1",
        "evaluator_model": "fixture_judge", "evaluator_base_url": "https://gateway.test/v1",
        "temperature": 0.6, "max_completion_tokens": 20000}), encoding="utf-8")
