"""Bounded retained-field witnesses; never an answer application or selector.

The narrow replacement contract needs two reliable same-object saved post states.
It proves positive field presence only, not widget identity, uninterrupted
presence, causality, or the absence of a spatial replacement. Full original
states and images remain mandatory inputs to any subsequent selector.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import re

from .abstention_state_index import _ancestors, _declaration, _fields, _hash, _identity, _normal, index_catalog
from .answer_verification import SPAN_RE, build_source_catalog
from .condition_evidence import build_index, resolve
from .focused_search import tree_nodes
from .web_review_packet import build_packet

VERSION = 1
METHOD = "saved_retained_field_witness_candidate_v1"
FORMAT_SUFFIX = re.compile(r"\n\s*Mark your final answer \(should be one or more short phrases\) in "
                           + re.escape(r"\boxed{}") + r"\.?\s*$")
CONTEXT = re.compile(r"I am working (?:with|in) (?:our|the) [\w -]+ portal\.\s*", re.I)
REQUEST = re.compile(
    r'After (?:a|an|the) (?P<object>[\w -]+?) is marked as (?P<marker>[\w -]+?) '
    r'and the progress changes from "(?P<before>[^"\n]{1,100})" to "(?P<after>[^"\n]{1,100})", '
    r'which field replaces "(?P<target>[^"\n]{1,100})" directly below the '
    r'"(?P<anchor>[^"\n]{1,100})" field on the (?P<form>[\w -]+?) form\?', re.I)
LOGIC_WORDS = re.compile(r"\b(?:and|or|unless|not|either|neither|except|without|before|after)\b", re.I)


def question_contract(question):
    """Parse a complete affirmative relation; no value, field or qid whitelist."""
    if not isinstance(question, str):
        return None
    stem = FORMAT_SUFFIX.sub("", question).strip()
    context = CONTEXT.match(stem)
    request = REQUEST.fullmatch(stem[context.end():].strip() if context else stem)
    if request is None:
        return None
    contract = {key: _normal(value) for key, value in request.groupdict().items()}
    if (any(LOGIC_WORDS.search(contract[key]) for key in ("object", "marker", "form"))
            or contract["object"].casefold() != contract["form"].casefold()
            or contract["before"].casefold() == contract["after"].casefold()
            or contract["target"].casefold() == contract["anchor"].casefold()):
        return None
    contract.update(relation="replacement", question_stem=stem,
                    scope="named_form_and_explicit_current_stage", spatial_relation="directly_below")
    return contract


def _same_text(first, second):
    return isinstance(first, str) and _normal(first).casefold() == _normal(second).casefold()


def _snapshot(source, contract, catalog, references):
    """Find positive visible witnesses in one uniquely named complete form."""
    groups, diagnostics = _fields(source, catalog, references)
    expected = {contract["form"].casefold() + suffix for suffix in (" form", " form section")}
    matches = [(scope, group) for scope, group in groups.items()
               if scope and scope[-1][0] in {"form", "region", "group", "fieldset"}
               and scope[-1][1].casefold() in expected]
    if len(matches) != 1:
        return None, "missing_or_ambiguous_named_form"
    scope, group = matches[0]
    if not group["inventory_unambiguous"]:
        return None, "ambiguous_saved_form_inventory"
    fields = group["fields"]

    def named(name):
        found = [field for field in fields.values() if _same_text(field["name"], name)]
        return found[0] if len(found) == 1 else None

    anchor, target = named(contract["anchor"]), named(contract["target"])
    if anchor is None or target is None:
        return None, "missing_or_ambiguous_requested_fields"
    if anchor["visible"] is not True or target["visible"] is not True:
        return None, "requested_field_visibility_unconfirmed"
    if not anchor["value_recorded"] or not _same_text(anchor["value"], contract["after"]):
        return None, "requested_post_state_not_observed"
    markers = [field for field in fields.values() if field["role"] == "combobox"
               and field["visible"] is True and field["value_recorded"]
               and _same_text(field["value"], contract["marker"])]
    if len(markers) != 1:
        return None, "missing_or_ambiguous_marked_value"
    marker = markers[0]
    # This is an exclusion guard only. Tree succession is NOT visual adjacency.
    ordered = sorted(fields.values(), key=lambda field: field["line"])
    anchor_at = ordered.index(anchor)
    if anchor_at + 1 >= len(ordered) or ordered[anchor_at + 1] != target:
        return None, "intervening_recorded_field_or_reversed_tree_order"
    lines, nodes = tree_nodes(source["observation"])
    selected_scope = [index for index, node in enumerate(nodes)
                      if node["role"] == scope[-1][0] and _same_text(node["name"], scope[-1][1])]
    if len(selected_scope) != 1:
        return None, "nonunique_form_node"
    form_index = selected_scope[0]
    # Anonymous nested forms/regions can hold same-named fields from a different
    # component. Do not let the index's named-component projection merge them.
    for field in (anchor, target, marker):
        positions = [index for index, node in enumerate(nodes) if node["start"] + 1 == field["line"]]
        if len(positions) != 1:
            return None, "nonunique_field_node"
        ancestors = _ancestors(nodes, nodes[positions[0]])
        if form_index not in ancestors:
            return None, "field_outside_named_form"
        nested = ancestors[ancestors.index(form_index) + 1:]
        if any(nodes[index]["role"] in {"form", "region", "group", "fieldset", "tabpanel"} for index in nested):
            return None, "unresolved_nested_component_scope"
    current_nodes = []
    for index, node in enumerate(nodes):
        if form_index not in _ancestors(nodes, node) or node["role"] != "generic":
            continue
        match = re.fullmatch(r"Current stage (.+) ([1-9]\d*) of ([1-9]\d*)", _normal(node["name"]))
        if match:
            parsed = _declaration(lines[node["start"]], node)
            if parsed is None or parsed["attributes"].get("visible") is not True or int(match[2]) > int(match[3]):
                return None, "unparsed_current_stage"
            current_nodes.append((index, match[1]))
    if len(current_nodes) != 1 or not _same_text(current_nodes[0][1], contract["after"]):
        return None, "missing_or_conflicting_current_stage"
    stage_line = nodes[current_nodes[0][0]]["start"] + 1
    stage_refs = [ref for ref, unit in references["units"].items()
                  if unit["source_id"] == source["id"] and unit["field"] == "observation" and unit["line"] == stage_line]
    if not stage_refs:
        return None, "current_stage_reference_missing"
    witness_refs = list(dict.fromkeys(anchor["refs"] + target["refs"] + marker["refs"] + stage_refs))
    quotes = []
    for ref in witness_refs:
        resolved = resolve(ref, catalog, references)
        if resolved is None or resolved["source_id"] != source["id"] or resolved["field"] != "observation":
            raise ValueError("retained_field_reference_mismatch")
        quotes.append({"ref": ref, "quote": resolved["quote"]})
    return {"source_id": source["id"], "position": source["position"], "url": source["url"],
            "observation_sha256": source["observation_sha256"], "scope": [{"role": role, "name": name} for role, name in scope],
            "target": target, "anchor": anchor, "marker": marker, "current_stage_refs": stage_refs,
            "refs": witness_refs, "quotes": quotes, "spatial_adjacency_proven": False}, None


def build_retained_field_candidate(record, prompt):
    """Return a proposal receipt, with no current-answer or grade inputs read.

    Missing source data and ambiguous relations skip. The answer may be used only
    as one new candidate for an independent full-evidence selector. It must never
    directly replace the current answer. Disappearance is deliberately unsupported.
    """
    if record.get("question_id") != prompt.get("question_id"):
        raise ValueError("record_prompt_question_id_mismatch")
    contract = question_contract(prompt.get("question_text"))
    result = {"status": "skip", "answer": None, "skip_reason": None, "source_ids": [],
              "proof": {"method": METHOD, "version": VERSION, "contract": contract,
                        "requires_full_packet_selection": True, "apply": False,
                        "semantic_answer_correctness_checked": False, "global_absence_inferred": False,
                        "replacement_disproved": False, "spatial_adjacency_proven": False,
                        "causal_relationship_inferred": False, "continuous_presence_inferred": False,
                        "selection_obligations": ["exact requested object and all conditions",
                            "original images: directly-below position and any moved field",
                            "same-name controls are not automatically the same widget",
                            "missing pre-state and unsaved intermediate transitions",
                            "keep the scoped correction complete; never apply the candidate directly"]}}

    def finish(reason=None):
        result["skip_reason"] = reason
        result["proof_sha256"] = _hash(result)
        return result

    if contract is None:
        return finish("outside_narrow_replacement_question_contract")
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
    sources = [source for source in catalog["sources"].values() if source["kind"] == "state"]
    if len(sources) < 2:
        return finish("fewer_than_two_saved_states")
    identities = []
    for source in sources:
        if source.get("complete_saved_text") is not True:
            return finish("incomplete_saved_source")
        if hashlib.sha256(source["observation"].encode()).hexdigest() != source["observation_sha256"]:
            raise ValueError("raw_source_observation_hash_mismatch")
        identity, error = _identity(source)
        if error:
            return finish("unresolved_object_identity:" + error)
        identities.append(identity)
    if len({_hash(identity) for identity in identities}) != 1:
        return finish("cross_object_sources")
    result["proof"]["object_identity"] = identities[0]
    references = build_index(catalog)
    state_index = index_catalog(catalog)
    snapshots, rejected = {}, {}
    for source in sources:
        snapshot, reason = _snapshot(source, contract, catalog, references)
        if snapshot is None:
            rejected[source["id"]] = reason
        else:
            snapshots[source["id"]] = snapshot
    result["proof"]["not_used_sources"] = rejected
    if len(snapshots) < 2:
        return finish("fewer_than_two_unambiguous_requested_post_states")
    matched = []
    for pair in state_index["pairs"]:
        first, second = snapshots.get(pair["first_source_id"]), snapshots.get(pair["second_source_id"])
        if first is None or second is None or first["scope"] != second["scope"]:
            continue
        components = [c for c in pair["components"] if c["scope"] == first["scope"]]
        if len(components) != 1:
            continue
        fields = {field["name"]: field for field in components[0]["retained_fields"]}
        target = fields.get(first["target"]["name"])
        anchor = fields.get(first["anchor"]["name"])
        if target is None or anchor is None or target["first"]["refs"] != first["target"]["refs"] or target["second"]["refs"] != second["target"]["refs"]:
            continue
        matched.append({"first_source_id": first["source_id"], "second_source_id": second["source_id"],
                        "canonical_position_gap": pair["canonical_position_gap"], "action_alignment": pair["action_alignment"]})
    if not matched:
        return finish("no_reliable_same_object_post_state_pair")
    signatures = {(_hash(snapshot["scope"]), snapshot["target"]["name"], snapshot["anchor"]["name"],
                   snapshot["marker"]["name"]) for snapshot in snapshots.values()}
    if len(signatures) != 1:
        return finish("conflicting_post_state_witnesses")
    # A positive witness cannot be substituted for a contradictory clean post
    # state elsewhere in the same packet. Ambiguous snapshots remain explicit.
    contradictions = {sid: reason for sid, reason in rejected.items()
                      if reason in {"intervening_recorded_field_or_reversed_tree_order",
                                    "requested_field_visibility_unconfirmed", "missing_or_ambiguous_requested_fields"}}
    if contradictions:
        return finish("other_saved_state_conflicts_with_field_witness")
    try:
        packet = build_packet(prompt, catalog, references)
    except ValueError as exc:
        result["proof"]["packet_error"] = str(exc)
        return finish("original_packet_validation_failed")
    bindings = packet["diagnostics"]["image_bindings"]
    bound = Counter(binding["source_id"] for binding in bindings if binding["kind"] == "source")
    if any(bound[source["id"]] < 1 for source in sources):
        return finish("missing_original_source_image")
    result["source_ids"] = sorted(snapshots, key=lambda sid: snapshots[sid]["position"])
    result["proof"].update(sources=[snapshots[sid] for sid in result["source_ids"]],
        reliable_post_state_pairs=matched, image_bindings=bindings, original_packet_preserved=True,
        all_original_states_required_in_selector=True, before_state_proven=False,
        only_recorded_post_state_presence_established=True)
    witness = snapshots[result["source_ids"][0]]
    result.update(status="candidate", answer=(
        f'The matching saved {contract["form"]} form states show current stage "{contract["after"]}", '
        f'"{witness["anchor"]["name"]}" = "{contract["after"]}" and '
        f'"{witness["marker"]["name"]}" = "{contract["marker"]}"; "{witness["target"]["name"]}" is still recorded as a visible field. '
        f'This establishes its presence in those snapshots, but not its exact position directly below "{contract["anchor"]}". '
        f'These post-state records do not establish a replacement of "{contract["target"]}" or '
        f'what happened during the claimed "{contract["before"]}" to "{contract["after"]}" transition.'))
    return finish()
