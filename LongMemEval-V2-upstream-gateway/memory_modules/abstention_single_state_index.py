"""Traceable single-observation relations, without answers or absence verdicts.

Node instances, rather than labels or persistent record IDs, delimit relations.
Draft forms (including sys_id=-1) are valid single-state evidence. The caller
retains the original packet; this index does not certify a complete page.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import re

from .abstention_state_index import _declaration, _hash, _normal
from .answer_verification import SPAN_RE, build_source_catalog
from .condition_evidence import build_index, resolve
from .focused_search import tree_nodes
from .web_review_packet import build_packet

VERSION = 1
FIELD_ROLES = {"textbox", "searchbox", "combobox", "spinbutton"}
DOCUMENT_ROLES = {"RootWebArea", "Iframe"}
COMPONENT_ROLES = {"form", "region", "group", "fieldset", "table", "grid", "tabpanel",
                   "dialog", "alertdialog", "tablist", "radiogroup", "listbox"}
CHROME_ROLES = {"navigation", "banner", "contentinfo", "complementary", "search"}
GROUP_MEMBERS = {"tablist": "tab", "radiogroup": "radio"}
MAX_GROUP_MEMBERS = 32
MAX_STATIC_MEMBERS = 16
MAX_STATIC_CHARS = 2400


def index_catalog(catalog):
    """Pure low-level entry; all quotes resolve against the supplied catalog."""
    references = build_index(catalog)
    facts, sources, diagnostics = [], [], Counter()
    for sid, source in catalog["sources"].items():
        if source.get("kind") != "state":
            continue
        text = source.get("observation", "")
        metadata = {"source_id": sid, "position": source.get("position"), "url": source.get("url"),
            "observation_sha256": hashlib.sha256(text.encode()).hexdigest(),
            "complete_saved_text": source.get("complete_saved_text", False),
            "extraction_is_complete_page": False}
        sources.append(metadata)
        if not text:
            diagnostics["empty_observation"] += 1
            metadata["facts_emitted"] = 0
            continue
        before = len(facts)
        lines, nodes = tree_nodes(text)
        parsed = [_declaration(lines[n["start"]], n) for n in nodes]
        children, line_refs = defaultdict(list), defaultdict(list)
        paths = []
        for i, n in enumerate(nodes):
            children[n["parent"]].append(i)
            paths.append((paths[n["parent"]] if n["parent"] is not None else []) + [i])
            if parsed[i] is None:
                diagnostics["unparsed_declarations"] += 1
        for ref, unit in references["units"].items():
            if unit["source_id"] == sid and unit["field"] == "observation":
                line_refs[unit["line"]].append(ref)
        quote_cache = {}

        def evidence(ordinals):
            refs = list(dict.fromkeys(ref for i in ordinals for ref in line_refs[nodes[i]["start"] + 1]))
            for ref in refs:
                if ref not in quote_cache:
                    found = resolve(ref, catalog, references)
                    if found is None or found["source_id"] != sid or found["field"] != "observation":
                        raise ValueError("single_state_quote_binding_mismatch")
                    quote_cache[ref] = {"ref": ref, "quote": found["quote"]}
            return {"refs": refs, "quotes": [quote_cache[ref] for ref in refs]}

        def descriptor(i):
            n = nodes[i]
            return {"node_id": n["id"], "start_line": n["start"] + 1,
                    "role": n["role"], "name": n["name"], "refs": evidence([i])["refs"]}

        def scope(i, *, own=False):
            path = paths[i] if own else paths[i][:-1]
            docs = [j for j in path if nodes[j]["role"] in DOCUMENT_ROLES]
            components = [j for j in path if nodes[j]["role"] in COMPONENT_ROLES]
            relevant = docs + components
            if not docs or any(parsed[j] is None for j in relevant):
                return None
            component = components[-1] if components else docs[-1]
            return {"source_id": sid, "document": [descriptor(j) for j in docs],
                    "node": descriptor(component)}

        def scope_key(component):
            return (tuple(x["start_line"] for x in component["document"]), component["node"]["start_line"])

        def useful(i):
            return not any(nodes[j]["role"] in CHROME_ROLES for j in paths[i][:-1])

        def descendants(i):
            end = nodes[i]["end"]
            return [j for j in range(i + 1, len(nodes)) if nodes[j]["start"] < end]

        def fact(kind, i, extra=None, *, refs_from=None, own=False):
            component = scope(i, own=own)
            if component is None or parsed[i] is None:
                diagnostics["unproven_component"] += 1
                return None
            value = {"source_id": sid, "kind": kind, "component": component,
                     **evidence([i] if refs_from is None else refs_from)}
            value.update(extra or {})
            facts.append(value)
            return value

        def member(i):
            n, declaration = nodes[i], parsed[i]
            return {"name": declaration["name"], "role": n["role"], "node_id": n["id"],
                    "attributes": declaration["attributes"], **evidence([i])}

        def label_notes(i):
            siblings = children[nodes[i]["parent"]]
            location = siblings.index(i)
            if not location or nodes[siblings[location - 1]]["role"] != "LabelText":
                return nodes[i]["name"], []
            label = siblings[location - 1]
            if location > 1 and nodes[siblings[location - 2]]["role"] == "LabelText":
                diagnostics["ambiguous_preceding_labels"] += 1
                return nodes[i]["name"], []
            sub = [label] + descendants(label)
            if any(parsed[j] is None for j in sub):
                diagnostics["unparsed_label_block"] += 1
                return nodes[i]["name"], []
            names = [_normal(nodes[j]["name"]) for j in sub if nodes[j]["role"] == "StaticText"
                     and any(c.isalnum() for c in nodes[j]["name"])]
            note_ids = [j for j in sub if nodes[j]["role"] == "note" and nodes[j]["name"].strip()]
            raw_name = _normal(nodes[i]["name"])
            if len(names) != 1:
                return nodes[i]["name"], []
            matches = raw_name == names[0] or (len(note_ids) == 1
                and raw_name == _normal(nodes[note_ids[0]]["name"]) + " " + names[0])
            if not matches:
                diagnostics["label_name_mismatch"] += 1
                return nodes[i]["name"], []
            return names[0], [{"text": nodes[j]["name"], **evidence(sub)} for j in note_ids]

        fields_by_scope = defaultdict(list)
        bad_field_scopes = set()
        fields_by_node = {}
        for i, n in enumerate(nodes):
            if n["role"] not in FIELD_ROLES or not useful(i):
                continue
            component = scope(i)
            if component is None:
                continue
            key = scope_key(component)
            if parsed[i] is None:
                bad_field_scopes.add(key)
                continue
            name, notes = label_notes(i)
            attrs = parsed[i]["attributes"]
            raw_flags = {k: attrs.get(k) for k in ("required", "readonly", "disabled")}
            raw_flags.update({k: attrs[k] for k in ("aria-required", "aria-readonly", "aria-disabled", "readOnly") if k in attrs})
            item = fact("field", i, {"name": name, "accessible_name": n["name"], "role": n["role"],
                "value_recorded": "value" in attrs, **({"value": attrs["value"]} if "value" in attrs else {}),
                "raw_flags": raw_flags, "raw_attributes": attrs, "label_notes": notes,
                "missing_flags_mean": "unknown"})
            fields_by_scope[key].append((i, item))
            fields_by_node[i] = item

        # Associations are local to an exact component instance and one field.
        for i, n in enumerate(nodes):
            if n["role"] not in {"button", "link"} or parsed[i] is None or not useful(i):
                continue
            target = re.search(r"\bfor field:\s*(.+)$", n["name"], re.I)
            component = scope(i)
            if target is None or component is None:
                continue
            key = scope_key(component)
            matches = [(j, f) for j, f in fields_by_scope[key] if _normal(f["name"]) == _normal(target[1])]
            if len(matches) != 1 or key in bad_field_scopes:
                diagnostics["ambiguous_or_missing_for_field_target"] += 1
                continue
            j, field = matches[0]
            fact("owned_control", i, {"association": "explicit_for_field", "field_name": field["name"],
                "field_refs": field["refs"], "control_name": n["name"],
                "control_refs": evidence([i])["refs"], "role": n["role"]}, refs_from=[j, i])

        for i, n in enumerate(nodes):
            if n["role"] not in GROUP_MEMBERS or parsed[i] is None or not useful(i):
                continue
            sub = descendants(i)
            role = GROUP_MEMBERS[n["role"]]
            members = [j for j in sub if nodes[j]["role"] == role
                       and next((k for k in reversed(paths[j][:-1]) if nodes[k]["role"] == n["role"]), None) == i]
            member_ids = [nodes[j]["id"] for j in members if nodes[j]["id"] is not None]
            bad = (any(parsed[j] is None for j in sub) or len(member_ids) != len(set(member_ids))
                   or len(members) > MAX_GROUP_MEMBERS or source.get("complete_saved_text") is not True)
            emitted = [] if bad else [member(j) for j in members]
            if bad:
                diagnostics["choice_groups_omitted_for_ambiguity_or_budget"] += 1
            fact("choice_group", i, {"name": n["name"], "role": n["role"], "members": emitted,
                "observed": len(members), "emitted": len(emitted), "omitted": len(members) - len(emitted),
                "complete_page": False, "extraction_complete_within_recorded_group": not bad,
                "omission_reason": "ambiguous_incomplete_or_over_budget" if bad else None},
                refs_from=[i] + ([] if bad else members), own=True)

        # Explicit picker/operator wording is preserved without interpreting
        # condition numbers as sort counts or joining layout rows by proximity.
        for i, n in enumerate(nodes):
            if parsed[i] is None or not useful(i):
                continue
            if n["role"] == "combobox" and re.search(
                    r"^(?:Order results by the following fields\b|Operator For Condition\b|All of these conditions must be met\b)", n["name"], re.I):
                fact("sort_control", i, {"name": n["name"], "role": n["role"],
                    "raw_attributes": parsed[i]["attributes"], "condition_number_is_not_sort_count": True})
            attrs = parsed[i]["attributes"]
            if n["role"] in {"region", "status", "alert"} and ("live" in attrs or n["role"] in {"status", "alert"}):
                texts = [j for j in descendants(i) if nodes[j]["role"] == "StaticText" and nodes[j]["name"].strip()]
                if texts and len(texts) <= MAX_STATIC_MEMBERS and all(parsed[j] is not None for j in texts):
                    if sum(len(nodes[j]["name"]) for j in texts) <= MAX_STATIC_CHARS:
                        fact("announcement", i, {"text": "\n".join(nodes[j]["name"] for j in texts),
                            "raw_attributes": attrs, "action_completion_inferred": False}, refs_from=[i] + texts)

        # Small static lists keep their original roles and local introductory
        # paragraph. They are not transformed into configurable option groups.
        for i, n in enumerate(nodes):
            if n["role"] != "list" or parsed[i] is None or not useful(i):
                continue
            sub = descendants(i)
            if any(nodes[j]["role"] == "list" for j in sub):
                continue
            leaf_text = [j for j in sub if nodes[j]["role"] == "StaticText" and nodes[j]["name"].strip()]
            if not leaf_text or len(leaf_text) > MAX_STATIC_MEMBERS or sum(len(nodes[j]["name"]) for j in leaf_text) > MAX_STATIC_CHARS:
                continue
            if any(parsed[j] is None or nodes[j]["role"] not in {"listitem", "StaticText", "ListMarker", "paragraph", "strong", "emphasis"} for j in sub):
                continue
            siblings = children[n["parent"]]
            at = siblings.index(i)
            context = []
            if at and nodes[siblings[at - 1]]["role"] in {"paragraph", "heading"}:
                previous = siblings[at - 1]
                possible = [previous] + descendants(previous)
                if all(parsed[j] is not None for j in possible) and sum(len(nodes[j]["name"]) for j in possible) <= 400:
                    context = possible
            fact("static_context", i, {"members": [member(j) for j in leaf_text],
                "context": [member(j) for j in context], "observed": len(leaf_text),
                "emitted": len(leaf_text), "omitted": 0, "complete_page": False,
                "configurability_inferred": False}, refs_from=context + [i] + leaf_text)
        metadata["facts_emitted"] = len(facts) - before
    result = {"kind": "saved_single_state_relation_index", "version": VERSION, "facts": facts,
        "sources": sources, "diagnostics": dict(diagnostics),
        "interpretation": "Recorded single-state attributes and explicitly scoped relations only. Missing markers are unknown. Observed member counts do not prove UI completeness. No new/disappeared/replaced/global-absence or execution conclusions are inferred."}
    result["index_sha256"] = _hash(result)
    return result


def build_single_state_index(record, prompt):
    """Validate the saved packet; record is used only for matching question ID."""
    if record.get("question_id") != prompt.get("question_id"):
        raise ValueError("record_prompt_question_id_mismatch")
    memory = prompt.get("memory_context")
    if not isinstance(memory, list):
        raise ValueError("missing_saved_memory_context")
    if any(not isinstance(x, dict) or x.get("type") not in {"text", "image"}
           or not isinstance(x.get("value"), str) for x in memory):
        raise ValueError("invalid_saved_memory_item")
    trajectories = list(dict.fromkeys(m[1] for x in memory if x["type"] == "text" and (m := SPAN_RE.match(x["value"]))))
    catalog = build_source_catalog(memory, haystack_ids=trajectories,
        context_truncated=bool(prompt.get("memory_context_was_truncated", False)))
    packet = build_packet(prompt, catalog, build_index(catalog))
    result = index_catalog(catalog)
    result.pop("index_sha256")
    result.update(image_bindings=packet["diagnostics"]["image_bindings"],
        source_images=packet["diagnostics"]["source_images"], question_images=packet["diagnostics"]["question_images"],
        original_packet_preserved=True, catalog_warnings=list(catalog["warnings"]))
    result["index_sha256"] = _hash(result)
    return result
