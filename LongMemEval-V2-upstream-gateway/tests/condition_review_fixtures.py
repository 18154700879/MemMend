"""Synthetic ledgers for condition-review protocol tests, never benchmark answers."""
from __future__ import annotations

from memory_modules.answer_conditions import required_facets
from tests.review_fixtures import QUESTION


def citation(quote="option '500GB', selected=True", *, sid="trajectory:4", field="observation"):
    return {"source_id": sid, "field": field, "quote": quote}


def check(facet, question=QUESTION, *, evidence=None, status="supported", bindings=None):
    result = {"facet": facet, "condition": "Check the requested " + facet,
              "question_quote": question.splitlines()[0], "status": status,
              "evidence": [citation()] if evidence is None else evidence}
    if bindings is not None:
        result["bindings"] = bindings
    if status == "unresolved":
        result["gap"] = "The requested property or state is not in the saved evidence."
    return result


def binding(attribute, expected, *, cid="4", sid="trajectory:4", **kwargs):
    return {"source_id": sid, "control_id": cid, "attribute": attribute, "expected": expected, **kwargs}


def proposal(decision="REVISE", answer="B", question=QUESTION):
    result = {"decision": decision, "reason": "Use the recorded selected control.", "answer_kind": "direct",
              "scope": {"entity": "matched", "time": "not_required", "time_requirement": "none",
                        "source_ids": ["trajectory:4"]},
              "checks": [check(f, question, evidence=[] if f == "format" else None)
                         for f in required_facets(question)], "completeness": [], "lookups": []}
    if decision == "REVISE":
        result["answer"] = answer
    if decision in {"UNRESOLVED", "NEED_EVIDENCE"}:
        result["checks"][1] = check("answer", question, evidence=[], status="unresolved")
    if decision == "NEED_EVIDENCE":
        result["lookups"] = [{"source_id": "trajectory:4", "label": "Storage", "match_index": 0, "neighbors": True}]
    return result
