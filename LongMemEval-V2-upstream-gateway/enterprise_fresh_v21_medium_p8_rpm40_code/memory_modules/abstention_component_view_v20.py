"""Complete saved components and all original images for a focused selector.

This view does not establish answer correctness or page-wide absence. Existing
candidate receipts locate components only after their source witnesses have
been reconstructed. No answers, grades or question IDs determine extraction.
The original complete packet stays on the job for independent audit.
"""
from __future__ import annotations

import copy
import hashlib

from . import abstention_completion_link_candidates as completion
from . import abstention_field_inventory_candidates as inventory
from . import abstention_owned_button_candidates as owned
from . import abstention_retained_field_candidates as retained
from .abstention_evidence_v18 import complete_raw_evidence
from .abstention_state_index import _hash, _identity, _normal
from .condition_evidence import build_index, resolve
from .focused_search import tree_nodes

VERSION = 1
COMPONENT_ROLES = {"form", "region", "group", "fieldset", "tabpanel"}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _kind_and_contract(proof, question):
    if proof.get("candidate_kind") == "recorded_owned_component_correction":
        kind, parser, field = "owned_buttons", owned.question_contract, "question_contract"
    elif proof.get("candidate_kind") == "recorded_successful_completion_link_inventory":
        kind, parser, field = "completion_links", completion.question_contract, "question_contract"
    elif proof.get("method") == retained.METHOD:
        kind, parser, field = "retained_field", retained.question_contract, "contract"
    elif proof.get("method") == inventory.METHOD:
        kind, parser, field = "field_inventory", inventory.question_contract, "contract"
    else:
        raise ValueError("component_view_unsupported_candidate_kind")
    contract = parser(question)
    _require(contract is not None and proof.get(field) == contract,
             "component_view_question_contract_mismatch")
    return kind, contract


def _verify_refs(value, catalog, references, source_id=None):
    """Check refs with or without quote copies, including nested stage refs."""
    if isinstance(value, list):
        for child in value:
            _verify_refs(child, catalog, references, source_id)
    elif isinstance(value, dict):
        if "source_id" in value:
            source_id = value["source_id"]
            if source_id is not None:
                _require(source_id in catalog["sources"], "component_view_unknown_source")
        for key, refs in value.items():
            if key == "refs" or key.endswith("_refs"):
                _require(isinstance(refs, list), "component_view_invalid_refs")
                for ref in refs:
                    original = resolve(ref, catalog, references) if isinstance(ref, str) else None
                    _require(original is not None and original["field"] == "observation"
                             and (source_id is None or original["source_id"] == source_id),
                             "component_view_reference_mismatch")
        if "quotes" in value:
            quotes = value["quotes"]
            _require(isinstance(quotes, list) and value.get("refs") ==
                     [q.get("ref") if isinstance(q, dict) else None for q in quotes],
                     "component_view_quote_inventory_mismatch")
        if "quote" in value:
            original = resolve(value.get("ref", ""), catalog, references)
            _require(original is not None and original["field"] == "observation"
                     and original["quote"] == value["quote"]
                     and (source_id is None or original["source_id"] == source_id),
                     "component_view_quote_mismatch")
        for child in value.values():
            if isinstance(child, (list, dict)):
                _verify_refs(child, catalog, references, source_id)


def _verify_original(job, candidate):
    catalog, references = job["catalog"], job["reference_index"]
    _require(not catalog.get("warnings") and not catalog.get("context_truncated"),
             "component_view_incomplete_catalog")
    _require(build_index(catalog) == references, "component_view_reference_index_mismatch")
    rebuilt, diagnostics = complete_raw_evidence(job)
    _require(rebuilt == job.get("raw_evidence_parts"), "component_view_original_packet_changed")
    _require(diagnostics == job["packet_diagnostics"].get("raw_evidence"),
             "component_view_original_directory_changed")
    _require(candidate.get("status") == "candidate" and candidate.get("proof_sha256") ==
             _hash({k: v for k, v in candidate.items() if k != "proof_sha256"}),
             "component_view_receipt_hash_mismatch")
    proof = candidate["proof"]
    if "catalog_sha256" in proof:
        _require(proof["catalog_sha256"] == _hash(catalog), "component_view_catalog_hash_mismatch")
    original_bindings = [{k: v for k, v in b.items() if k != "ref"}
                         for b in job["image_refs"].values()]
    _require(proof.get("image_bindings") == original_bindings,
             "component_view_proof_image_bindings_mismatch")
    states = {sid: source for sid, source in catalog["sources"].items() if source["kind"] == "state"}
    _require(bool(states) and all(s.get("complete_saved_text") is True for s in states.values()),
             "component_view_incomplete_original_state")
    _require(all(any(b["kind"] == "source" and b["source_id"] == sid for b in original_bindings)
                 for sid in states), "component_view_missing_original_state_image")
    _verify_refs(proof, catalog, references)
    return states, rebuilt, diagnostics


def _witnesses(job, candidate, kind, contract, states):
    """Reconstruct original source witnesses; a rehashed receipt is insufficient."""
    proof, catalog, references = candidate["proof"], job["catalog"], job["reference_index"]
    expected, rejected = {}, {}
    for sid, source in states.items():
        if kind == "owned_buttons":
            item, reason = owned._source_group(sid, source, contract, catalog, references)
        elif kind == "retained_field":
            identity, error = _identity(source)
            _require(error is None and identity == proof["object_identity"],
                     "component_view_object_identity_mismatch")
            item, reason = retained._snapshot(source, contract, catalog, references)
        elif kind == "field_inventory":
            _, nodes = tree_nodes(source["observation"])
            if inventory._known_non_form_kb(source, nodes, contract):
                rejected[sid] = {"reason": "explicit_kb_article_without_target_form", "url": source["url"],
                                 "observation_sha256": source["observation_sha256"]}
                continue
            identity, error = _identity(source)
            _require(error is None and identity == proof["object_identity"],
                     "component_view_object_identity_mismatch")
            item, reason = inventory._inventory(source, contract, catalog, references)
        else:
            page = completion._page(source)
            _require(page is not None, "component_view_unsupported_completion_page")
            if page["endpoint"] == completion.LIST_ENDPOINT:
                rejected[sid] = {"source_id": sid, "url": source["url"],
                    "observation_sha256": _sha(source["observation"]),
                    "reason": "different_list_page_not_completion_frame"}
                continue
            item, reason = completion._status_content(sid, source, catalog, references)
            if item is not None and not item["successful"]:
                rejected[sid] = {"source_id": sid, "reason": "explicitly_not_successful_status",
                                 "status_values": item["status_values"]}
                continue
        if item is None:
            _require(kind == "retained_field", "component_view_source_witness_invalid:" + str(reason))
            rejected[sid] = reason
        else:
            expected[sid] = item
    supplied = proof.get("sources")
    _require(isinstance(supplied, list) and len(supplied) == len(expected)
             and len({s["source_id"] for s in supplied}) == len(supplied)
             and all(expected.get(s["source_id"]) == s for s in supplied),
             "component_view_source_witness_mismatch")
    if kind == "owned_buttons":
        _require(len(states) == len(expected) == 1 and not rejected,
                 "component_view_owned_state_coverage_mismatch")
    elif kind in {"retained_field", "field_inventory"}:
        _require(proof.get("not_used_sources") == rejected,
                 "component_view_excluded_source_mismatch")
    else:
        _require(proof.get("excluded_sources") == list(rejected.values()),
                 "component_view_excluded_source_mismatch")
        pages = [completion._page(s) for s in states.values()]
        _require(len({(p["origin"], p["trajectory_id"]) for p in pages}) == 1,
                 "component_view_completion_origin_mismatch")
    expected_ids = list(states) if kind in {"owned_buttons", "completion_links"} else [s["source_id"] for s in supplied]
    _require(candidate.get("source_ids") == expected_ids, "component_view_candidate_source_ids_mismatch")
    return expected


def _ancestors(nodes, index):
    result = []
    parent = nodes[index]["parent"]
    while parent is not None:
        result.append(parent)
        parent = nodes[parent]["parent"]
    return list(reversed(result))


def _main_root(nodes):
    frames = [i for i, node in enumerate(nodes)
              if node["role"] == "Iframe" and _normal(node["name"]).casefold() == "main content"]
    if len(frames) != 1:
        return None
    roots = [i for i, node in enumerate(nodes) if node["role"] == "RootWebArea" and node["parent"] == frames[0]]
    return roots[0] if len(roots) == 1 else None


def _component(source, witness, kind, contract):
    raw = source["observation"]
    lines, nodes = tree_nodes(raw)
    dialogs = [i for i, node in enumerate(nodes) if node["role"] in {"dialog", "alertdialog"}]
    main = _main_root(nodes)
    selected, purpose = None, "complete_original_observation_fallback"
    if dialogs:
        if main is not None and all(main in _ancestors(nodes, i) or i == main for i in dialogs):
            selected, purpose = main, "dialog_requires_complete_main_content"
        else:
            purpose = "dialog_requires_complete_original_observation"
    elif kind == "completion_links":
        selected, purpose = main, "complete_main_content"
        if witness is not None:
            _require(selected is not None, "component_view_missing_completion_frame")
            span = witness["recorded_content"]
            _require(span["start_line"] == nodes[selected]["start"] + 1
                     and span["end_line"] == nodes[selected]["end"]
                     and span["raw_text"] == "".join(lines[nodes[selected]["start"]:nodes[selected]["end"]]),
                     "component_view_completion_span_mismatch")
    else:
        if kind == "owned_buttons":
            component = witness["component"]
            matches = [i for i, n in enumerate(nodes) if n["id"] == component["node_id"]
                       and n["role"] == component["role"] and n["name"] == component["name"]]
        else:
            names = {contract["form"].casefold() + suffix for suffix in (" form", " form section")}
            matches = [i for i, n in enumerate(nodes) if n["role"] in COMPONENT_ROLES
                       and _normal(n["name"]).casefold() in names]
        if len(matches) == 1:
            selected, purpose = matches[0], "complete_named_form_component"
            if witness is not None and kind in {"retained_field", "field_inventory"}:
                scope = witness["scope"][-1]
                _require(nodes[selected]["role"] == scope["role"]
                         and _normal(nodes[selected]["name"]) == scope["name"],
                         "component_view_named_scope_mismatch")
        else:
            _require(witness is None, "component_view_nonunique_witness_component")
            selected, purpose = main, "unmatched_state_complete_main_content"
    start, end = (0, len(lines)) if selected is None else (nodes[selected]["start"], nodes[selected]["end"])
    _require(type(start) is int and type(end) is int and 0 <= start < end <= len(lines),
             "component_view_invalid_raw_span")
    raw_lines = lines[start:end]
    text = "".join(raw_lines)
    if witness is not None and kind == "field_inventory" and not dialogs:
        _require(witness["recorded_form_sha256"] == _hash(raw_lines),
                 "component_view_inventory_span_hash_mismatch")
    node = nodes[selected] if selected is not None else None
    context = []
    for i in _ancestors(nodes, selected) if selected is not None else []:
        ancestor = nodes[i]
        header = lines[ancestor["start"]]
        context.append({"node_id": ancestor["id"], "role": ancestor["role"], "name": ancestor["name"],
                        "start_line": ancestor["start"] + 1, "raw_text": header, "raw_sha256": _sha(header)})
    return {"source_id": source["id"], "kind": purpose,
            "node_id": node["id"] if node else None, "role": node["role"] if node else None,
            "name": node["name"] if node else None, "start_line": start + 1, "end_line": end,
            "raw_text": text, "raw_sha256": _sha(text), "raw_lines_sha256": _hash(raw_lines),
            "observation_sha256": source["observation_sha256"], "owner_context": context,
            "complete_recorded_component": True, "complete_original_observation": start == 0 and end == len(lines),
            "outside_component_ax_text_omitted": start != 0 or end != len(lines),
            "dialog_present_in_original_state": bool(dialogs), "candidate_witness_state": witness is not None}


def selection_view(source_job):
    """Return (JSON-safe view, deduplicated image parts, all image bindings).

    All raw spans are exact original substrings. Every state remains represented,
    including excluded list/KB pages and unused states. Dialog states retain the
    entire main document, or the entire observation if the dialog lies outside it.
    Missing/ambiguous component boundaries enlarge the view, never trim it.
    """
    candidate = source_job["program_candidate"]
    _require(isinstance(candidate, dict), "component_view_missing_program_candidate")
    states, raw_parts, diagnostics = _verify_original(source_job, candidate)
    kind, contract = _kind_and_contract(candidate["proof"], source_job["question"])
    witnesses = _witnesses(source_job, candidate, kind, contract, states)
    components = [_component(source, witnesses.get(sid), kind, contract) for sid, source in states.items()]
    # complete_raw_evidence emits all original source text pairs, then image
    # identity/image pairs. Reuse its verified deduplication and full bindings.
    image_offset = 2 * len(source_job["catalog"]["sources"])
    images = copy.deepcopy(raw_parts[image_offset:])
    bindings = copy.deepcopy(diagnostics["image_bindings"])
    _require(len(bindings) == len(source_job["image_refs"]), "component_view_omitted_original_image")
    tasks = [{"source_id": sid, **copy.deepcopy(s), "raw_text_sha256": _sha(s["task"])}
             for sid, s in source_job["catalog"]["sources"].items() if s["kind"] == "task"]
    directory = [{"source_id": sid, **copy.deepcopy({k: v for k, v in s.items() if k != "observation"})}
                 for sid, s in states.items()]
    return {"version": VERSION,
        "scope": "Complete saved named components or main-content documents; other AX text is omitted. "
                 "Every original task, state identity and screenshot is retained. This is not whole-page "
                 "text verification and does not establish global absence, spatial order or widget continuity.",
        "candidate_mechanism": kind, "question_contract": copy.deepcopy(contract),
        "tasks": tasks, "sources": directory, "components": components,
        "outside_component_ax_text_omitted": any(c["outside_component_ax_text_omitted"] for c in components),
        "all_original_states_represented": True, "all_original_images_retained": True,
        "original_image_count": len(bindings), "unique_image_count": len(images) // 2,
        "semantic_entailment_checked": False}, images, bindings
