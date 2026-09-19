"""Synthetic sources and compact A2 judgments; no benchmark answer labels."""
from __future__ import annotations

import hashlib

from memory_modules import answer_verification as original
from memory_modules.answer_conditions_v2 import required_facets
from memory_modules.condition_evidence import build_index
from tests.review_fixtures import QUESTION, URL, catalog


def state(sid, text, *, url=URL, complete=True):
    trajectory, position = sid.rsplit(":", 1)
    return {"id": sid, "kind": "state", "trajectory_id": trajectory,
            "position": int(position), "displayed_state_index": int(position),
            "observation": text, "observation_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "url": url, "action": "noop()", "action_timing": "unknown_from_saved_context",
            "identity": original._identity(url, text), "complete_saved_text": complete}


def source_catalog(*sources, truncated=False):
    return {"sources": {s["id"]: s for s in sources}, "annotations": {},
            "warnings": [], "context_truncated": truncated}


def find_ref(index, text, *, sid=None, field="observation"):
    return next(ref for ref, unit in index["units"].items()
                if text in unit["text"] and unit["field"] == field
                and (sid is None or unit["source_id"] == sid))


def proposal(decision="REVISE", answer="B", question=QUESTION, *, source=None, index=None):
    source = source or catalog()
    index = index or build_index(source)
    sid = list(source["sources"])[-1]
    refs = [ref for ref, unit in index["units"].items() if unit["source_id"] == sid and unit["field"] == "observation"]
    chosen = next((ref for ref in refs if "combobox 'Storage'" in index["units"][ref]["text"]), refs[-1])
    value = {"decision": decision, "reason": "Inspect the saved control and requested scope.",
             "checks": [{"id": facet, "status": "supported", "refs": [refs[0] if facet == "scope" else chosen],
                         "reason": "The cited source establishes the requested " + facet + "."}
                        for facet in required_facets(question)]}
    if decision == "REVISE":
        value["answer"] = answer
    if decision in {"UNRESOLVED", "NEED_EVIDENCE"}:
        value["checks"][1].update(status="unresolved", refs=[], reason="The requested answer property has not been recorded.")
    if decision == "NEED_EVIDENCE":
        value["lookups"] = [index["sources"][sid]["alias"]]
    return value
