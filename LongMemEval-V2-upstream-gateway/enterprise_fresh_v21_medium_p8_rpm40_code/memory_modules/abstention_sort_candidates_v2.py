"""Reject unsupported sort renderers and unowned filters; preserve v1 proposals.

The frozen v1 implementation owns question routing, component/row validation,
source references and image binding. Successful objects are returned unchanged,
including their proof hashes. This guard changes no answer semantics.
"""
from __future__ import annotations

import re

from . import abstention_sort_candidates as frozen
from .abstention_state_index import _hash
from .answer_verification import SPAN_RE, build_source_catalog
from .condition_evidence import build_index
from .focused_search import tree_nodes

GUARD_VERSION = 2
UNSUPPORTED_INPUT_ROLES = {"textbox", "searchbox", "spinbutton"}
SORT_LIKE = re.compile(r"\b(?:sort(?:ing)?|Order results)\b", re.I)


def _guard(result, catalog):
    if result["status"] != "candidate":
        return result
    references = build_index(catalog)
    proofs = {source["source_id"]: source for source in result["proof"]["sources"]}

    def reject(reason, sid, details):
        result.pop("proof_sha256")
        result.update(status="skip", answer=None, skip_reason=reason)
        result["proof"].pop("candidate_kind", None)
        result["proof"]["renderer_guard"] = {"version": GUARD_VERSION, "source_id": sid, **details}
        result["proof_sha256"] = _hash(result)
        return result

    for sid, source in catalog["sources"].items():
        if source.get("kind") != "state":
            continue
        lines, nodes = tree_nodes(source.get("observation", ""))
        for node in nodes:
            if node["role"] not in UNSUPPORTED_INPUT_ROLES or not SORT_LIKE.search(lines[node["start"]]):
                continue
            return reject("unsupported_sort_input_renderer", sid, {"role": node["role"],
                "start_line": node["start"] + 1, "declaration_sha256": _hash(lines[node["start"]])})
        by_line = {node["start"] + 1: i for i, node in enumerate(nodes)}

        def nearest_row(i):
            parent = nodes[i]["parent"]
            while parent is not None:
                if nodes[parent]["role"] == "row":
                    return parent
                parent = nodes[parent]["parent"]
            return None

        for pair in proofs[sid]["excluded_filter_pairs"]:
            ordinals = []
            for ref in pair["refs"]:
                unit = references["units"][ref]
                if unit["source_id"] != sid or unit["field"] != "observation":
                    raise ValueError("filter_guard_reference_mismatch")
                ordinals.append(by_line[unit["line"]])
            rows = [i for i in ordinals if nodes[i]["role"] == "row"]
            controls = [i for i in ordinals if nodes[i]["role"] == "combobox"]
            if len(rows) != 1 or len(controls) != 2 or any(nearest_row(i) != rows[0] for i in controls):
                return reject("filter_pair_nearest_row_mismatch", sid, {"pair_refs": list(pair["refs"])})
    return result


def propose_from_catalog(question, catalog):
    return _guard(frozen.propose_from_catalog(question, catalog), catalog)


def build_sort_candidate(record, prompt):
    result = frozen.build_sort_candidate(record, prompt)
    if result["status"] != "candidate":
        return result
    memory = prompt["memory_context"]  # Already validated by the frozen builder.
    trajectories = list(dict.fromkeys(m[1] for x in memory if x["type"] == "text" and (m := SPAN_RE.match(x["value"]))))
    catalog = build_source_catalog(memory, haystack_ids=trajectories,
        context_truncated=bool(prompt.get("memory_context_was_truncated", False)))
    return _guard(result, catalog)
