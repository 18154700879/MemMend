"""Complete saved form inventories for a bounded disappearance candidate.

This module compares positive visible field names and roles in a reliable
same-record before/after pair. It does not infer columns from AXTree order,
widget continuity, global absence, or any application decision. A full original
text/image selector must compare the candidate with the current answer.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import re
from urllib.parse import parse_qs, urlsplit

from .abstention_state_index import FIELD_ROLES, _ancestors, _declaration, _fields, _hash, _identity, _normal, index_catalog
from .answer_verification import SPAN_RE, build_source_catalog
from .condition_evidence import build_index, resolve
from .focused_search import tree_nodes
from .web_review_packet import build_packet

VERSION = 1
METHOD = "saved_complete_field_inventory_candidate_v1"
FORMAT_SUFFIX = re.compile(r"\n\s*Mark your final answer \(should be one or more short phrases\) in "
                           + re.escape(r"\boxed{}") + r"\.?\s*$")
CONTEXT = re.compile(r"I am working (?:with|in) (?:our|the) [\w -]+ portal\.\s*", re.I)
REQUEST = re.compile(
    r'After (?:a|an|the) (?P<form>[\w -]+?) is marked as (?P<marker>[\w -]+?) '
    r'and the progress changes from "(?P<before>[^"\n]{1,100})" to "(?P<after>[^"\n]{1,100})", '
    r'which field disappears from the (?P<column>right|left) column on the form where '
    r'"(?P<anchor>[^"\n]{1,100})" is the first row\?', re.I)
LOGIC_WORDS = re.compile(r"\b(?:and|or|unless|not|either|neither|except|without|before|after)\b", re.I)
COMPONENT_ROLES = {"form", "region", "group", "fieldset", "tabpanel"}
PARSED_ROLES = FIELD_ROLES | {"region", "form", "group", "fieldset", "table", "rowgroup", "row", "gridcell",
    "LayoutTable", "LayoutTableRow", "LayoutTableCell", "list", "listitem", "generic", "StaticText",
    "LabelText", "note", "button", "option", "link", "heading", "paragraph"}


def question_contract(question):
    if not isinstance(question, str):
        return None
    stem = FORMAT_SUFFIX.sub("", question).strip()
    context = CONTEXT.match(stem)
    match = REQUEST.fullmatch(stem[context.end():].strip() if context else stem)
    if match is None:
        return None
    contract = {key: _normal(value) for key, value in match.groupdict().items()}
    if (contract["before"].casefold() == contract["after"].casefold()
            or any(LOGIC_WORDS.search(contract[key]) for key in ("form", "marker"))):
        return None
    contract.update(relation="field_disappearance", question_stem=stem,
                    spatial_relation="column_with_anchor_as_first_row")
    return contract


def _same_text(one, two):
    return isinstance(one, str) and _normal(one).casefold() == _normal(two).casefold()


def _form_nodes(nodes, contract):
    names = {contract["form"].casefold() + suffix for suffix in (" form", " form section")}
    return [index for index, node in enumerate(nodes)
            if node["role"] in COMPONENT_ROLES and _normal(node["name"]).casefold() in names]


def _known_non_form_kb(source, nodes, contract):
    """Ignore only an explicit KB article route that contains no target form."""
    if _form_nodes(nodes, contract):
        return False
    try:
        parsed = urlsplit(source["url"])
        params = parse_qs(parsed.query)
    except (ValueError, TypeError):
        return False
    return bool(parsed.scheme in {"http", "https"} and parsed.hostname and not parsed.username
                and parsed.path.startswith("/kb/") and params.get("id") == ["kb_article_view"]
                and len(params.get("sys_kb_id", [])) == 1
                and re.fullmatch(r"[A-Za-z0-9_-]{8,128}", params["sys_kb_id"][0]))


def _inventory(source, contract, catalog, references):
    lines, nodes = tree_nodes(source["observation"])
    matched = _form_nodes(nodes, contract)
    if len(matched) != 1:
        return None, "missing_or_ambiguous_named_form"
    root = matched[0]
    component = nodes[root]
    descendants = [(index, node) for index, node in enumerate(nodes)
                   if component["start"] <= node["start"] < component["end"]]
    starts = {node["start"] for _, node in descendants}
    if any(lines[index].strip() and index not in starts for index in range(component["start"], component["end"])):
        return None, "unparsed_form_lines"
    declarations = {}
    all_ids = Counter(node["id"] for node in nodes if node["id"] is not None)
    for index, node in descendants:
        if node["role"] not in PARSED_ROLES:
            return None, "unsupported_form_node_role"
        declaration = _declaration(lines[node["start"]], node)
        if declaration is None:
            return None, "unparsed_form_declaration"
        if node["id"] is not None and all_ids[node["id"]] != 1:
            return None, "duplicate_node_identity"
        declarations[index] = declaration
    if declarations[root]["attributes"].get("visible") is not True:
        return None, "form_visibility_unconfirmed"
    groups, _ = _fields(source, catalog, references)
    scopes = [(scope, group) for scope, group in groups.items()
              if scope[-1] == (component["role"], _normal(component["name"]))]
    if len(scopes) != 1 or not scopes[0][1]["inventory_unambiguous"]:
        return None, "ambiguous_form_field_inventory"
    scope, group = scopes[0]
    field_nodes = [(index, node) for index, node in descendants if node["role"] in FIELD_ROLES]
    if not field_nodes or len(field_nodes) != len(group["fields"]):
        return None, "form_field_inventory_incomplete"
    by_line = {field["line"]: field for field in group["fields"].values()}
    for index, node in field_nodes:
        field = by_line.get(node["start"] + 1)
        if field is None or field["role"] != node["role"] or field["visible"] is not True:
            return None, "field_presence_or_visibility_unconfirmed"
        ancestors = _ancestors(nodes, node)
        if root not in ancestors:
            return None, "field_outside_named_form"
        within = ancestors[ancestors.index(root) + 1:]
        if any(nodes[parent]["role"] in COMPONENT_ROLES for parent in within):
            return None, "unresolved_nested_field_scope"
        if any(declarations[parent]["attributes"].get("visible") is False for parent in within):
            return None, "hidden_field_ancestor"
    fields = sorted(group["fields"].values(), key=lambda field: field["line"])
    if len({_normal(field["name"]).casefold() for field in fields}) != len(fields):
        return None, "ambiguous_normalized_field_name"
    anchors = [field for field in fields if _same_text(field["name"], contract["anchor"])]
    if len(anchors) != 1 or not anchors[0]["value_recorded"]:
        return None, "missing_or_ambiguous_anchor_value"
    stage_nodes = []
    for index, node in descendants:
        stage = re.fullmatch(r"Current stage (.+) ([1-9]\d*) of ([1-9]\d*)", _normal(node["name"]))
        if node["role"] == "generic" and stage:
            if declarations[index]["attributes"].get("visible") is not True or int(stage[2]) > int(stage[3]):
                return None, "current_stage_visibility_or_syntax_unconfirmed"
            stage_nodes.append((node, stage[1]))
    if len(stage_nodes) != 1 or not _same_text(stage_nodes[0][1], anchors[0]["value"]):
        return None, "missing_or_conflicting_current_stage"
    stage_line = stage_nodes[0][0]["start"] + 1
    stage_refs = [ref for ref, unit in references["units"].items()
                  if unit["source_id"] == source["id"] and unit["field"] == "observation" and unit["line"] == stage_line]
    if not stage_refs:
        return None, "missing_current_stage_reference"
    refs = list(dict.fromkeys([ref for field in fields for ref in field["refs"]] + stage_refs))
    quotes = []
    for ref in refs:
        resolved = resolve(ref, catalog, references)
        if resolved is None or resolved["source_id"] != source["id"] or resolved["field"] != "observation":
            raise ValueError("field_inventory_reference_mismatch")
        quotes.append({"ref": ref, "quote": resolved["quote"]})
    return {"source_id": source["id"], "position": source["position"], "url": source["url"],
            "observation_sha256": source["observation_sha256"],
            "scope": [{"role": role, "name": name} for role, name in scope], "fields": fields,
            "anchor": anchors[0], "current_stage": stage_nodes[0][1], "current_stage_refs": stage_refs,
            "refs": refs, "quotes": quotes, "recorded_form_complete_parse": True,
            "recorded_form_sha256": _hash(lines[component["start"]:component["end"]]),
            "original_form_field_count": len(fields)}, None


def build_field_inventory_candidate(record, prompt):
    """Produce a source-bound candidate only; record is read for qid alignment."""
    if record.get("question_id") != prompt.get("question_id"):
        raise ValueError("record_prompt_question_id_mismatch")
    contract = question_contract(prompt.get("question_text"))
    result = {"status": "skip", "answer": None, "skip_reason": None, "source_ids": [],
              "proof": {"method": METHOD, "version": VERSION, "contract": contract, "apply": False,
                "requires_full_packet_selection": True, "semantic_answer_correctness_checked": False,
                "global_absence_inferred": False, "spatial_column_inferred": False,
                "widget_identity_established": False, "continuous_presence_inferred": False,
                "causal_relationship_inferred": False, "all_original_sources_required_in_selector": True,
                "selection_obligations": ["exact requested object and all conditions",
                    "all original images: column membership, anchor first-row premise and moved fields",
                    "same field name and role do not establish widget continuity",
                    "keep the bounded statement complete; do not directly apply this candidate"]}}

    def finish(reason=None):
        result["skip_reason"] = reason
        result["proof_sha256"] = _hash(result)
        return result

    if contract is None:
        return finish("outside_narrow_field_disappearance_contract")
    memory = prompt.get("memory_context")
    if not isinstance(memory, list) or any(not isinstance(item, dict) or item.get("type") not in {"text", "image"}
            or not isinstance(item.get("value"), str) for item in memory):
        raise ValueError("invalid_saved_memory_context")
    trajectories = list(dict.fromkeys(match[1] for item in memory if item["type"] == "text"
        and (match := SPAN_RE.match(item["value"]))))
    catalog = build_source_catalog(memory, haystack_ids=trajectories,
        context_truncated=bool(prompt.get("memory_context_was_truncated", False)))
    if catalog["warnings"] or catalog["context_truncated"]:
        return finish("untrusted_or_truncated_catalog")
    states = [source for source in catalog["sources"].values() if source["kind"] == "state"]
    if not states:
        return finish("no_saved_states")
    references = build_index(catalog)
    inventories, identities, not_used = {}, {}, {}
    for source in states:
        if source.get("complete_saved_text") is not True:
            return finish("incomplete_saved_source")
        if hashlib.sha256(source["observation"].encode()).hexdigest() != source["observation_sha256"]:
            raise ValueError("raw_source_observation_hash_mismatch")
        _, nodes = tree_nodes(source["observation"])
        if _known_non_form_kb(source, nodes, contract):
            not_used[source["id"]] = {"reason": "explicit_kb_article_without_target_form",
                                     "url": source["url"], "observation_sha256": source["observation_sha256"]}
            continue
        identity, error = _identity(source)
        if error:
            return finish("unresolved_target_object_identity:" + error)
        inventory, error = _inventory(source, contract, catalog, references)
        if error:
            result["proof"]["failed_source_id"] = source["id"]
            return finish(error)
        inventories[source["id"]], identities[source["id"]] = inventory, identity
    result["proof"]["not_used_sources"] = not_used
    if len(inventories) < 2:
        return finish("fewer_than_two_target_form_states")
    if len({_hash(identity) for identity in identities.values()}) != 1:
        return finish("cross_object_target_forms")
    state_index = index_catalog(catalog)
    matched = []
    for pair in state_index["pairs"]:
        first, second = inventories.get(pair["first_source_id"]), inventories.get(pair["second_source_id"])
        if first is None or second is None or first["scope"] != second["scope"]:
            continue
        if not _same_text(first["current_stage"], contract["before"]) or not _same_text(second["current_stage"], contract["after"]):
            continue
        markers = [field for field in second["fields"] if field["role"] == "combobox"
                   and field["value_recorded"] and _same_text(field["value"], contract["marker"])]
        if len(markers) != 1:
            return finish("missing_or_ambiguous_marked_post_value")
        after = {field["name"]: field for field in second["fields"]}
        if any(field["name"] not in after or after[field["name"]]["role"] != field["role"] for field in first["fields"]):
            return finish("original_field_name_or_role_not_preserved")
        components = [component for component in pair["components"] if component["scope"] == first["scope"]]
        if len(components) != 1 or not components[0]["one_sided_inventory_emitted"]:
            return finish("state_index_component_inventory_not_reliable")
        shared = components[0]["retained_fields"]
        if len(shared) != len(first["fields"]) or {item["name"] for item in shared} != {field["name"] for field in first["fields"]}:
            return finish("state_index_retained_inventory_mismatch")
        matched.append((pair, first, second, markers[0]))
    if len(matched) != 1:
        return finish("missing_or_ambiguous_required_before_after_pair")
    pair, first, second, marker = matched[0]
    # Every target observation must be part of this exact transition. An extra
    # ambiguous or conflicting phase is not silently dropped to obtain a proof.
    if set(inventories) != {first["source_id"], second["source_id"]}:
        return finish("additional_target_states_outside_verified_pair")
    try:
        packet = build_packet(prompt, catalog, references)
    except ValueError as exc:
        result["proof"]["packet_error"] = str(exc)
        return finish("original_packet_validation_failed")
    bindings = packet["diagnostics"]["image_bindings"]
    image_counts = Counter(binding["source_id"] for binding in bindings if binding["kind"] == "source")
    if any(image_counts[source["id"]] < 1 for source in states):
        return finish("missing_original_source_image")
    identity = identities[first["source_id"]]
    first_names = [field["name"] for field in first["fields"]]
    second_names = [field["name"] for field in second["fields"]]
    result["source_ids"] = [first["source_id"], second["source_id"]]
    result["proof"].update(object_identity=identity, object_identity_sha256=_hash(identity),
        catalog_sha256=_hash(catalog), original_packet_sha256=_hash(packet["content"]),
        image_bindings=bindings, original_packet_preserved=True, sources=[first, second],
        original_field_count=len(first_names), post_field_count=len(second_names), retained_field_names=first_names,
        post_names_not_recorded_in_first=[name for name in second_names if name not in first_names],
        matched_pair={key: pair[key] for key in ("first_source_id", "second_source_id", "canonical_position_gap", "action_alignment")},
        marked_post_value={"field": marker["name"], "value": marker["value"], "refs": marker["refs"]})
    result.update(status="candidate", answer=(
        f'In the matching saved {contract["form"]} form for the same record, all {len(first_names)} field names '
        f'recorded with current stage "{contract["before"]}" are still recorded as visible fields with the same roles '
        f'at current stage "{contract["after"]}" and "{marker["name"]}" = "{contract["marker"]}". '
        f'No original field name is missing from that saved form inventory. This does not establish the claimed '
        f'disappearance from the {contract["column"]} column, the column membership of those fields, or their uninterrupted presence between the snapshots.'))
    return finish()
