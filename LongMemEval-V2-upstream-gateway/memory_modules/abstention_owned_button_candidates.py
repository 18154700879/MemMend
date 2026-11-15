"""Narrow saved-component proposals; never select or apply an answer.

Only explicit field/value questions requesting a fourth-or-later adjacent
button are supported. A complete local AX group supplies positive ownership
facts, not visual order, action execution, or application-wide absence. Every
candidate still requires selection against the full original text and images.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import re

from .abstention_state_index import _declaration, _field_name, _hash, _normal
from .answer_verification import SPAN_RE, build_source_catalog
from .condition_evidence import build_index, resolve
from .focused_search import tree_nodes
from .web_review_packet import build_packet

VERSION = 1
MIN_ORDINAL = 4
FIELD_ROLES = {"textbox", "searchbox", "combobox", "spinbutton"}
CONTAINERS = {"form", "region", "group", "fieldset"}
EXCLUDED = {"navigation", "banner", "contentinfo", "complementary", "search", "dialog", "alertdialog"}
ORDINALS = {word: number for number, word in enumerate(
    ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"), 1)}
ORDINALS.update({str(n) + ("st" if n == 1 else "nd" if n == 2 else "rd" if n == 3 else "th"): n
                 for n in range(1, 11)})
FORMAT_SUFFIX = re.compile(
    r"\n\s*Mark your final answer \(should be one or more short phrases\) in "
    + re.escape(r"\boxed{}") + r"\.?\s*$")
INTRO = re.compile(r"I am working (?:with|in) (?:our|the) ServiceNow(?: based)? portal\.\s*", re.I)
REQUEST = re.compile(
    r"In the (?P<form>[A-Za-z][A-Za-z0-9 /_-]{0,79}) form,\s*after (?:you enter|entering) "
    r"(?P<vquote>[\"'`])(?P<value>[^\"'`\n]{1,160})(?P=vquote) in the "
    r"(?P<fquote>[\"'`])(?P<field>[A-Za-z][A-Za-z0-9 /_-]{0,79})(?P=fquote) field,\s*"
    r"what is the name of the (?P<ordinal>" + "|".join(ORDINALS) + r") "
    r"(?P<control>button|icon) that appears (?P<relation>to the right of|beside|next to) "
    r"(?:that|the) field\?", re.I)
OWNER = re.compile(r".+\bfor field:\s*(?P<field>[^:\n]+)", re.I)


def question_contract(question):
    """Parse the whole supported request, retaining all conditions verbatim."""
    if not isinstance(question, str):
        return None
    stem = FORMAT_SUFFIX.sub("", question).strip()
    intro = INTRO.match(stem)
    request = REQUEST.fullmatch(stem[intro.end():] if intro else stem)
    if request is None:
        return None
    if any(request[key] != request[key].strip() for key in ("form", "field", "value")):
        return None
    return {"form": request["form"], "field": request["field"], "value": request["value"],
            "ordinal": ORDINALS[request["ordinal"].casefold()], "ordinal_text": request["ordinal"],
            "control_word": request["control"], "requested_relation": request["relation"],
            "question_stem": stem, "temporal_claim_verified": False}


def _same_name(one, two):
    return _normal(one).casefold() == _normal(two).casefold()


def _source_group(sid, source, contract, catalog, references):
    text = source.get("observation")
    if not isinstance(text, str) or not text:
        return None, "missing_observation"
    lines, nodes = tree_nodes(text)
    parsed = [_declaration(lines[n["start"]], n) for n in nodes]
    children, paths = defaultdict(list), []
    for i, node in enumerate(nodes):
        children[node["parent"]].append(i)
        paths.append((paths[node["parent"]] if node["parent"] is not None else []) + [i])
    # Do not silently drop hidden duplicates, alternate forms or malformed
    # declarations from the uniqueness check.
    targets = [i for i, n in enumerate(nodes) if n["role"] in FIELD_ROLES
               and _same_name(_field_name(nodes, n, children), contract["field"])]
    if len(targets) != 1:
        return None, "nonunique_or_missing_target_field"
    target = targets[0]
    parent = nodes[target]["parent"]
    if parent is None or nodes[parent]["role"] not in CONTAINERS or not nodes[parent]["name"].strip():
        return None, "missing_named_local_component"
    path = paths[target]
    if any(nodes[i]["role"] in EXCLUDED for i in path):
        return None, "unsupported_target_scope"
    if any(n["role"] in {"dialog", "alertdialog"} for n in nodes):
        return None, "dialog_may_obscure_component"
    docs = [i for i in path if nodes[i]["role"] == "RootWebArea"]
    if not docs or any(parsed[i] is None for i in path):
        return None, "unparsed_document_or_field"
    document = nodes[docs[-1]]["name"]
    title_parts = [part.strip() for part in document.split("|")]
    if not any(_same_name(part, contract["form"]) or
               part.casefold().startswith(contract["form"].casefold() + " - ") for part in title_parts):
        return None, "question_form_not_matched"
    attrs = parsed[target]["attributes"]
    if attrs.get("visible") is not True or parsed[parent]["attributes"].get("visible") is not True:
        return None, "target_or_component_visibility_unknown"
    if any(parsed[i]["attributes"].get("visible") is False or
           parsed[i]["attributes"].get("hidden") is True or
           parsed[i]["attributes"].get("aria-hidden") in {True, "true"} for i in path):
        return None, "hidden_target_ancestor"
    if "value" not in attrs or not isinstance(attrs["value"], str) or attrs["value"] != contract["value"]:
        return None, "question_value_not_recorded"
    if attrs.get("expanded") is True:
        return None, "expanded_field_popup"
    siblings = children[parent]
    location = siblings.index(target)
    if not location or nodes[siblings[location - 1]]["role"] != "LabelText":
        return None, "missing_immediate_field_label"
    label = siblings[location - 1]
    next_labels = [i for i in siblings[location + 1:] if nodes[i]["role"] == "LabelText"]
    if not next_labels:
        return None, "unbounded_local_group"
    boundary = next_labels[0]
    boundary_position = siblings.index(boundary)
    if boundary_position + 1 == len(siblings) or nodes[siblings[boundary_position + 1]]["role"] not in FIELD_ROLES:
        return None, "unproven_next_field_boundary"
    next_field = siblings[boundary_position + 1]
    start, end = nodes[label]["start"], nodes[boundary]["start"]
    local = [i for i, n in enumerate(nodes) if start <= n["start"] < end]
    boundary_nodes = [i for i, n in enumerate(nodes)
                      if nodes[boundary]["start"] <= n["start"] < nodes[boundary]["end"]] + [next_field]
    checked = set(local + boundary_nodes + path)
    if any(parsed[i] is None for i in checked):
        return None, "unparsed_local_group"
    recognized = {nodes[i]["start"] for i in local}
    if any(lines[i].strip() and i not in recognized for i in range(start, end)):
        return None, "unparsed_local_line"
    counts = Counter(n["id"] for n in nodes if n["id"] is not None)
    if any(nodes[i]["id"] is not None and counts[nodes[i]["id"]] != 1 for i in checked):
        return None, "duplicate_local_node_identity"

    def label_matches(label_node, field_node):
        content = [n["name"] for n in nodes if nodes[label_node]["start"] < n["start"] < nodes[label_node]["end"]
                   and n["role"] == "StaticText" and any(c.isalnum() for c in n["name"])]
        return (len(content) == 1 and _same_name(content[0], _field_name(nodes, nodes[field_node], children))
                and parsed[label_node]["attributes"].get("visible") is True)

    if not label_matches(label, target) or not label_matches(boundary, next_field):
        return None, "ambiguous_field_label_boundary"
    if parsed[next_field]["attributes"].get("visible") is not True:
        return None, "next_field_visibility_unknown"
    if [i for i in local if nodes[i]["role"] in FIELD_ROLES] != [target]:
        return None, "multiple_fields_in_local_group"
    buttons = [i for i in local if nodes[i]["role"] == "button"]
    if not buttons:
        return None, "no_explicit_owned_button"
    if [i for i in siblings if i in local] != [label, target, *buttons]:
        return None, "unknown_local_sibling"
    if any(nodes[i]["role"] not in {"LabelText", "note", "StaticText", "button"} | FIELD_ROLES for i in local):
        return None, "unknown_local_control_or_wrapper"
    if any(parsed[i]["attributes"].get("clickable") is True for i in local
           if i not in {label, target, *buttons}):
        return None, "unknown_clickable_local_descendant"
    for i in local:
        if i in {label, target, *buttons}:
            continue
        branch = next((j for j in paths[i] if nodes[j]["parent"] == parent), None)
        if branch == label:
            if nodes[i]["role"] not in {"note", "StaticText"}:
                return None, "unsupported_label_descendant"
        elif branch in {target, *buttons}:
            if nodes[i]["role"] != "StaticText":
                return None, "unsupported_control_descendant"
        else:
            return None, "unknown_local_descendant_scope"
    for i in buttons:
        owner = OWNER.fullmatch(nodes[i]["name"])
        if owner is None or not _same_name(owner["field"], contract["field"]):
            return None, "unknown_or_different_local_button_owner"
        if nodes[i]["parent"] != parent or parsed[i]["attributes"].get("visible") is not True:
            return None, "nested_or_nonvisible_local_button"
    for i, node in enumerate(nodes):
        owner = OWNER.fullmatch(node["name"]) if node["role"] in {"button", "link"} else None
        if owner is not None and _same_name(owner["field"], contract["field"]) and i not in buttons:
            return None, "target_control_outside_local_group"
    if len(buttons) >= contract["ordinal"]:
        return None, "requested_ordinal_may_exist"
    by_line = defaultdict(list)
    for ref, unit in references["units"].items():
        if unit["source_id"] == sid and unit["field"] == "observation":
            by_line[unit["line"]].append(ref)

    def evidence(indices):
        refs = list(dict.fromkeys(ref for i in indices for ref in by_line[nodes[i]["start"] + 1]))
        quotes = []
        for ref in refs:
            found = resolve(ref, catalog, references)
            if found is None or found["source_id"] != sid or found["field"] != "observation":
                raise ValueError("owned_button_quote_binding_mismatch")
            quotes.append({"ref": ref, "quote": found["quote"]})
        if not refs:
            raise ValueError("owned_button_missing_source_reference")
        return {"refs": refs, "quotes": quotes}

    return {"source_id": sid, "url": source.get("url"), "position": source.get("position"),
        "observation_sha256": hashlib.sha256(text.encode()).hexdigest(), "document": document,
        "component": {"node_id": nodes[parent]["id"], "role": nodes[parent]["role"], "name": nodes[parent]["name"],
                      **evidence([parent])},
        "field": {"name": contract["field"], "value": attrs["value"], "node_id": nodes[target]["id"],
                  "raw_attributes": attrs, **evidence([label, target])},
        "owned_buttons": [{"name": nodes[i]["name"], "node_id": nodes[i]["id"],
                           "association": "explicit_for_field", **evidence([i])} for i in buttons],
        "recorded_owned_button_count": len(buttons), "local_group": {"start_line": start + 1, "end_line": end,
            "raw_text": "".join(lines[start:end]), **evidence(local)},
        "next_field_boundary": evidence(boundary_nodes), "document_path": evidence(path),
        "complete_saved_text": True, "complete_page": False, "spatial_order_verified": False}, None


def build_owned_button_candidate(record, prompt):
    """Return a hash-bound candidate or conservative skip; no model/network.

    Only question ID equality is read from record. The hash covers the entire
    result except proof_sha256. A successful result is a proposal for a full
    original-text/image selector, never an authorization to apply its answer.
    """
    if record.get("question_id") != prompt.get("question_id"):
        raise ValueError("record_prompt_question_id_mismatch")
    result = {"status": "skip", "answer": None, "source_ids": [], "skip_reason": None,
        "proof": {"version": VERSION, "question_contract": question_contract(prompt.get("question_text")),
            "requires_full_packet_selection": True, "candidate_alone_authorizes_application": False,
            "semantic_answer_correctness_checked": False, "spatial_order_verified": False,
            "global_absence_inferred": False, "action_execution_inferred": False, "sources": []}}

    def finish(reason=None):
        result["skip_reason"] = reason
        result["proof_sha256"] = _hash(result)
        return result

    contract = result["proof"]["question_contract"]
    if contract is None:
        return finish("outside_narrow_owned_button_contract")
    if contract["ordinal"] < MIN_ORDINAL:
        return finish("ordinal_outside_conservative_contract")
    memory = prompt.get("memory_context")
    if not isinstance(memory, list) or any(not isinstance(x, dict) or x.get("type") not in {"text", "image"}
            or not isinstance(x.get("value"), str) for x in memory):
        raise ValueError("invalid_saved_memory_context")
    trajectories = list(dict.fromkeys(m[1] for x in memory if x["type"] == "text" and (m := SPAN_RE.match(x["value"]))))
    catalog = build_source_catalog(memory, haystack_ids=trajectories,
        context_truncated=bool(prompt.get("memory_context_was_truncated", False)))
    result["proof"]["catalog_sha256"] = _hash(catalog)
    if catalog.get("warnings") or catalog.get("context_truncated"):
        return finish("untrusted_or_truncated_catalog")
    states = [(sid, s) for sid, s in catalog["sources"].items() if s.get("kind") == "state"]
    result["source_ids"] = [sid for sid, _ in states]
    # The historical catalog marks every task excerpt incomplete. Tasks are
    # bound unchanged by catalog_sha256, but are not premises of this rule.
    # Completeness below is explicitly limited to recorded state AX text.
    result["proof"]["task_sources"] = [{"source_id": sid, "complete_saved_text": s["complete_saved_text"]}
        for sid, s in catalog["sources"].items() if s.get("kind") == "task"]
    result["proof"]["task_rules_used"] = False
    if any(s.get("complete_saved_text") is not True for _, s in states):
        return finish("incomplete_original_state")
    # The current contract intentionally avoids choosing among sampled times,
    # records or views. It reports a single saved component, not a transition.
    if len(states) != 1:
        return finish("requires_one_unambiguous_saved_state")
    sid, source = states[0]
    references = build_index(catalog)
    group, reason = _source_group(sid, source, contract, catalog, references)
    if reason:
        return finish(reason)
    result["proof"]["sources"] = [group]
    try:
        packet = build_packet(prompt, catalog, references)
    except ValueError as exc:
        result["proof"]["packet_error"] = str(exc)
        return finish("invalid_original_packet")
    bindings = packet["diagnostics"]["image_bindings"]
    result["proof"]["image_bindings"] = bindings
    if not any(b["kind"] == "source" and b["source_id"] == sid for b in bindings):
        return finish("missing_original_source_image")
    result["proof"].update(original_packet_preserved=True,
        image_verification_scope=packet["diagnostics"]["image_verification_scope"],
        candidate_kind="recorded_owned_component_correction")
    labels = "; ".join('"' + button["name"] + '"' for button in group["owned_buttons"])
    count = group["recorded_owned_button_count"]
    answer = (f'The saved "{contract["field"]}" component at value "{contract["value"]}" records '
              f'{count} explicitly owned button' + ("s" if count != 1 else "") + f': {labels}. '
              f'These saved component records do not establish a {contract["ordinal_text"]} '
              f'{contract["control_word"]} beside that field.')
    result.update(status="candidate", answer=answer)
    return finish()
