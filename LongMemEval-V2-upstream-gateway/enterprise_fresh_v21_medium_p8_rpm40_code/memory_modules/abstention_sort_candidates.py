"""Narrow, source-bound sort proposals for a subsequent full-packet selector.

This module never selects an answer. It counts explicit picker/operator rows in
fully parsed recorded components, not all UI rows or application states. The
selector must still check the requested list, default timing and original images.
No scores, saved answers, task actions or dataset categories enter proposals.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import re

from .abstention_single_state_index import index_catalog
from .abstention_state_index import _declaration, _hash, _normal
from .answer_verification import SPAN_RE, build_source_catalog
from .condition_evidence import build_index, resolve
from .focused_search import tree_nodes
from .web_review_packet import build_packet

VERSION = 1
HEADING = "Order results by the following fields"
PICKER = re.compile(re.escape(HEADING) + r"\. (.+)", re.I)
FILTER_PICKER = re.compile(r"All of these conditions must be met\. (.+)", re.I)
CONTAINERS = {"table", "rowgroup", "row", "gridcell", "group", "region", "fieldset", "form"}
FORMAT_SUFFIX = re.compile(
    r"\n\s*Mark your final answer \(should be one or more short phrases\) in "
    + re.escape(r"\boxed{}") + r"\.?\s*$")
REQUEST = re.compile(
    r"Before selecting the target field, what (?:is the )?default "
    r"(?:(?P<priority>primary|secondary) )?sort field (?:is )?(?:initially )?shown "
    r"in the (?:(?P<ordinal>first|second) )?sort row\?", re.I)
CONTEXT = re.compile(
    r"I am working (?:with|in) (?:our|the) [\w -]+ portal"
    r"(?: while sorting (?:the )?(?P<list>[\w -]+) list)?\.\s*", re.I)


def question_contract(question):
    """Accept a full narrow request, never just keywords in a richer question."""
    if not isinstance(question, str):
        return None
    stem = FORMAT_SUFFIX.sub("", question).strip()
    context = CONTEXT.match(stem)
    target = context["list"] if context else None
    request = REQUEST.fullmatch(stem[context.end():].strip() if context else stem)
    if request is None:
        return None
    priority, ordinal = request["priority"], request["ordinal"]
    priority = priority.casefold() if priority else None
    ordinal = ordinal.casefold() if ordinal else None
    if (priority == "secondary" and ordinal != "second") or (priority == "primary" and ordinal == "second"):
        return None
    return {"requested_sort_row": 2 if ordinal == "second" else 1,
            "requested_property": "preselection_default_field", "list_text": target,
            "question_stem": stem}


def _source_component(sid, source, catalog, references, indexed_facts):
    if source.get("complete_saved_text") is not True:
        return None, "incomplete_saved_source"
    text = source.get("observation")
    if not isinstance(text, str) or not text:
        return None, "empty_saved_source"
    lines, nodes = tree_nodes(text)
    parsed = [_declaration(lines[n["start"]], n) for n in nodes]
    paths = []
    for i, n in enumerate(nodes):
        paths.append((paths[n["parent"]] if n["parent"] is not None else []) + [i])
    headings = [i for i, n in enumerate(nodes) if n["role"] == "heading" and _normal(n["name"]).casefold() == HEADING.casefold()]
    pickers = [i for i, n in enumerate(nodes) if n["role"] == "combobox" and PICKER.fullmatch(_normal(n["name"]))]
    # A malformed or differently named possible picker must not disappear from
    # the count merely because it failed the supported renderer grammar.
    for i, node in enumerate(nodes):
        if node["role"] == "combobox" and re.search(r"\b(?:sort|Order results)\b", lines[node["start"]], re.I):
            if i not in pickers or parsed[i] is None:
                return None, "unresolved_sort_like_control"
        if node["role"] == "combobox" and "Operator For Condition" in lines[node["start"]] and parsed[i] is None:
            return None, "unparsed_condition_operator"
    if len(headings) != 1 or len(pickers) != 1:
        return None, "nonunique_or_missing_explicit_sort_heading_or_picker"
    heading, picker = headings[0], pickers[0]
    shared = [i for i in paths[picker][:-1] if i in paths[heading][:-1] and nodes[i]["role"] in CONTAINERS]
    if not shared:
        return None, "no_local_sort_component"
    component = shared[-1]
    sub = [i for i, n in enumerate(nodes) if nodes[component]["start"] <= n["start"] < nodes[component]["end"]]
    row = next((i for i in reversed(paths[picker][:-1]) if nodes[i]["role"] == "row"), None)
    if row is None:
        return None, "no_explicit_sort_row"
    row_sub = [i for i, n in enumerate(nodes) if nodes[row]["start"] <= n["start"] < nodes[row]["end"]]
    checked = set(sub + row_sub + paths[picker] + paths[heading])
    if any(parsed[i] is None for i in checked):
        return None, "unparsed_sort_component"
    ids = [nodes[i]["id"] for i in checked if nodes[i]["id"] is not None]
    if len(ids) != len(set(ids)):
        return None, "duplicate_sort_node_identity"
    if any(nodes[i]["role"] in {"dialog", "alertdialog", "navigation"} for i in paths[picker][:-1]):
        return None, "unsupported_sort_document_scope"
    if any(_normal(nodes[i]["name"]).startswith("All of these conditions must be met") for i in set(sub + row_sub)):
        return None, "sort_component_contains_filter_controls"
    controls = [i for i in sub if nodes[i]["role"] == "combobox"]
    row_controls = [i for i in row_sub if nodes[i]["role"] == "combobox"]
    operators = [i for i in controls if re.fullmatch(r"Operator For Condition \d+: .+", _normal(nodes[i]["name"]), re.I)]
    if len(controls) != 2 or set(controls) != set(row_controls) or len(operators) != 1:
        return None, "ambiguous_sort_row_controls"
    operator = operators[0]
    if next((i for i in reversed(paths[operator][:-1]) if nodes[i]["role"] == "row"), None) != row:
        return None, "operator_not_owned_by_sort_row"

    def document_chain(i):
        return tuple(j for j in paths[i] if nodes[j]["role"] in {"RootWebArea", "Iframe"})

    if len({document_chain(i) for i in (heading, picker, operator, row, component)}) != 1:
        return None, "cross_document_sort_component"
    field = PICKER.fullmatch(_normal(nodes[picker]["name"]))[1]
    if re.fullmatch(r"[\w][\w ./\'(),&%:+-]{0,119}", field) is None:
        return None, "unsupported_sort_field_label"
    direction = parsed[operator]["attributes"].get("value")
    operator_text = re.sub(r"^Operator For Condition \d+: ", "", _normal(nodes[operator]["name"]), flags=re.I)
    if not isinstance(direction, str) or not direction.strip() or operator_text != field + " " + _normal(direction):
        return None, "picker_operator_field_mismatch"
    picker_value = parsed[picker]["attributes"].get("value")
    if picker_value is not None and picker_value != field:
        return None, "picker_value_label_mismatch"
    # An unrecognized second picker may still have a standard operator label.
    # Exclude other operators only after binding them to an explicit filter
    # picker in their own row and document. Otherwise inventory is unresolved.
    excluded_filter_pairs = []
    for i, node in enumerate(nodes):
        if i == operator or node["role"] != "combobox" or not re.match(r"Operator For Condition\b", _normal(node["name"]), re.I):
            continue
        other_row = next((j for j in reversed(paths[i][:-1]) if nodes[j]["role"] == "row"), None)
        if other_row is None or parsed[i] is None:
            return None, "unowned_condition_operator"
        row_combos = [j for j, n in enumerate(nodes) if n["role"] == "combobox"
                      and nodes[other_row]["start"] < n["start"] < nodes[other_row]["end"]]
        filters = [j for j in row_combos if FILTER_PICKER.fullmatch(_normal(nodes[j]["name"]))]
        if len(row_combos) != 2 or len(filters) != 1 or parsed[filters[0]] is None:
            return None, "unowned_condition_operator"
        filter_picker = filters[0]
        if len({document_chain(j) for j in (other_row, i, filter_picker)}) != 1:
            return None, "cross_document_filter_component"
        filter_field = FILTER_PICKER.fullmatch(_normal(nodes[filter_picker]["name"]))[1]
        filter_value = parsed[i]["attributes"].get("value")
        expected = filter_field + " " + _normal(filter_value) if isinstance(filter_value, str) else None
        if re.sub(r"^Operator For Condition \d+: ", "", _normal(node["name"]), flags=re.I) != expected:
            return None, "unowned_condition_operator"
        excluded_filter_pairs.append([other_row, filter_picker, i])

    by_line = defaultdict(list)
    for ref, unit in references["units"].items():
        if unit["source_id"] == sid and unit["field"] == "observation":
            by_line[unit["line"]].append(ref)

    def evidence(ordinals):
        refs = list(dict.fromkeys(ref for i in ordinals for ref in by_line[nodes[i]["start"] + 1]))
        quotes = []
        for ref in refs:
            found = resolve(ref, catalog, references)
            if found is None or found["source_id"] != sid or found["field"] != "observation":
                raise ValueError("sort_candidate_reference_mismatch")
            quotes.append({"ref": ref, "quote": found["quote"]})
        return {"refs": refs, "quotes": quotes}

    for i in (picker, operator):
        expected = evidence([i])
        matches = [f for f in indexed_facts if f["source_id"] == sid and f["kind"] == "sort_control"
                   and f["name"] == nodes[i]["name"] and f["refs"] == expected["refs"]]
        if len(matches) != 1 or matches[0]["quotes"] != expected["quotes"]:
            return None, "single_state_fact_binding_mismatch"
    documents = [i for i in paths[picker] if nodes[i]["role"] in {"RootWebArea", "Iframe"}]
    if not documents or not isinstance(source.get("url"), str) or not source["url"]:
        return None, "missing_document_identity"
    return {"source_id": sid, "url": source["url"], "position": source.get("position"),
            "trajectory_id": source.get("trajectory_id"),
            "document_names": [nodes[i]["name"] for i in documents],
            "component": {"node_id": nodes[component]["id"], "role": nodes[component]["role"],
                          "start_line": nodes[component]["start"] + 1, "end_line": nodes[component]["end"]},
            "row": {"node_id": nodes[row]["id"], "start_line": nodes[row]["start"] + 1},
            "field": field, "picker_count": 1, "paired_sort_row_count": 1,
            "picker": evidence([picker]), "operator": evidence([operator]),
            "row_evidence": evidence(row_sub), "component_path": evidence(paths[component]),
            "excluded_filter_pairs": [evidence(pair) for pair in excluded_filter_pairs],
            "recorded_component": evidence(sub),
            "recorded_component_sha256": _hash(lines[nodes[component]["start"]:nodes[component]["end"]]),
            "complete_extraction_of_recorded_component": True, "complete_page": False,
            "condition_number_used_as_ordinal": False}, None


def propose_from_catalog(question, catalog):
    """Pure proposal entry for an already source-validated catalog.

    Every saved state must supply one unambiguous row; no source is silently
    omitted and no temporal or persistent-object identity is inferred.
    """
    contract = question_contract(question)
    result = {"method": "recorded_sort_candidate_v1", "version": VERSION, "status": "skip",
              "skip_reason": None, "answer": None, "contract": contract,
              "sources": [], "requires_full_packet_selection": True,
              "selection_obligations": ["requested list and component scope", "original screenshot row count",
                                        "pre-selection default timing", "retain complete scoped premise correction"],
              "semantic_answer_correctness_checked": False, "global_absence_inferred": False}

    def finish(reason=None):
        result["skip_reason"] = reason
        public = {key: result[key] for key in ("status", "answer", "skip_reason")}
        public["proof"] = {key: value for key, value in result.items() if key not in public}
        public["source_ids"] = [s["source_id"] for s in result["sources"]]
        public["proof_sha256"] = _hash(public)
        return public

    if contract is None:
        return finish("outside_narrow_sort_question_contract")
    if catalog.get("warnings") or catalog.get("context_truncated"):
        return finish("untrusted_or_truncated_catalog")
    sources = [(sid, s) for sid, s in catalog["sources"].items() if s.get("kind") == "state"]
    result["considered_source_ids"] = [sid for sid, _ in sources]
    if not sources:
        return finish("no_saved_states")
    index = index_catalog(catalog)
    result["single_state_index_sha256"] = index["index_sha256"]
    references = build_index(catalog)
    for sid, source in sources:
        component, reason = _source_component(sid, source, catalog, references, index["facts"])
        if reason:
            result["failed_source_id"] = sid
            return finish(reason)
        result["sources"].append(component)
    signatures = {(s["trajectory_id"], s["url"], tuple(s["document_names"]), s["field"], s["picker_count"])
                  for s in result["sources"]}
    if len(signatures) != 1 or not result["sources"][0]["trajectory_id"]:
        return finish("source_scope_or_field_inconsistent")
    field = result["sources"][0]["field"]
    if contract["requested_sort_row"] == 2:
        answer = (f"Each saved sort component records one explicit sort field picker showing {field}; "
                  "these component records do not establish a second sort row or its default field. "
                  "A filter condition or an operator's Condition number does not establish a second sort row.")
        kind = "recorded_component_premise_correction"
    else:
        answer, kind = field, "recorded_field_pending_default_confirmation"
    result.update(status="candidate", answer=answer, candidate_kind=kind)
    return finish()


def build_sort_candidate(record, prompt):
    """Return status/answer/proof/source_ids/skip_reason/proof_sha256.

    ``proof_sha256`` hashes the whole returned object except the hash itself,
    binding the proposed answer to its question, text witnesses and images.
    A candidate is not permission to replace a current answer: full original
    packet selection remains mandatory. Missing images cause a skip.
    """
    if record.get("question_id") != prompt.get("question_id"):
        raise ValueError("record_prompt_question_id_mismatch")
    memory = prompt.get("memory_context")
    if not isinstance(memory, list) or any(not isinstance(x, dict) or x.get("type") not in {"text", "image"}
            or not isinstance(x.get("value"), str) for x in memory):
        raise ValueError("invalid_saved_memory_context")
    trajectories = list(dict.fromkeys(m[1] for x in memory if x["type"] == "text" and (m := SPAN_RE.match(x["value"]))))
    catalog = build_source_catalog(memory, haystack_ids=trajectories,
        context_truncated=bool(prompt.get("memory_context_was_truncated", False)))
    result = propose_from_catalog(prompt.get("question_text"), catalog)
    if result["status"] != "candidate":
        return result
    packet = build_packet(prompt, catalog, build_index(catalog))
    result.pop("proof_sha256")
    bindings = packet["diagnostics"]["image_bindings"]
    result["proof"].update(image_bindings=bindings, original_packet_preserved=True)
    bound = Counter(b["source_id"] for b in bindings if b["kind"] == "source")
    if result["status"] == "candidate" and any(bound[sid] < 1 for sid in result["source_ids"]):
        result.update(status="skip", skip_reason="missing_original_source_image", answer=None)
        result["proof"].pop("candidate_kind", None)
    result["proof_sha256"] = _hash(result)
    return result
