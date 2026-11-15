"""Offline, conservative field comparisons between saved observations.

This is an optional data index, not a replacement evidence packet or an answer
validator. No model, retrieval, score, question-text or answer inputs are used.
Nothing imports this module into the running v12 experiment.
"""
from __future__ import annotations

import ast
from collections import Counter, defaultdict
import hashlib
import json
import re
from typing import Any
from urllib.parse import urlsplit

from .answer_verification import SPAN_RE, build_source_catalog
from .condition_evidence import build_index, resolve
from .enterprise_ui_facts import _query_contexts
from .focused_search import NODE_RE, QUOTED_RE, tree_nodes
from .web_review_packet import build_packet

VERSION = 1
IDENTITY_PARAMETERS = ("sys_id", "sysparm_sys_id", "sysparm_pworker_sysid")
FIELD_ROLES = {"textbox", "searchbox", "combobox", "spinbutton"}
DOCUMENT_ROLES = {"RootWebArea", "Iframe"}
COMPONENT_ROLES = {"form", "region", "group", "fieldset", "table", "grid", "tabpanel"}
EXCLUDED_ROLES = {"navigation", "banner", "contentinfo", "complementary", "search", "dialog", "alertdialog"}
_ATTRIBUTE = re.compile(r"([A-Za-z_][A-Za-z0-9_-]*)(?:=(" + QUOTED_RE.pattern + r"|[^,\s]+))?")


def _hash(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(",", ":")).encode()).hexdigest()


def _normal(value: str) -> str:
    return " ".join(value.split())


def _identity(source: dict[str, Any]) -> tuple[dict[str, Any] | None, str | None]:
    """Only explicit object identifiers, never titles or equal missing IDs."""
    url = source.get("url")
    if not isinstance(url, str):
        return None, "missing_url"
    try:
        parsed = urlsplit(url)
        if parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password:
            return None, "unsupported_url"
        origin = parsed.scheme.lower() + "://" + parsed.hostname.lower()
        if parsed.port is not None:
            origin += ":" + str(parsed.port)
        contexts = list(_query_contexts(url))
    except ValueError:
        return None, "invalid_url"
    if not contexts:
        return None, "missing_url_context"
    _, endpoint, parameters = contexts[-1]
    if not endpoint or "%" in endpoint or endpoint.rstrip("/").endswith("nav_to.do"):
        return None, "unresolved_navigation_target"
    identity = {}
    for key in IDENTITY_PARAMETERS:
        values = [value for name, value in parameters if name == key]
        if len(values) > 1:
            return None, "duplicate_identity_parameter"
        if values:
            value = values[0]
            # Opaque persisted identifiers only; drafts and display labels are
            # not stable object identities. The string is never dereferenced.
            if not re.fullmatch(r"[A-Za-z0-9_-]{8,128}", value) or value.casefold() in {"undefined", "unknown"}:
                return None, "nonpersistent_identity"
            identity[key] = value
    if not identity:
        return None, "missing_explicit_object_id"
    trajectory = source.get("trajectory_id")
    if not isinstance(trajectory, str) or not trajectory:
        return None, "missing_trajectory_identity"
    return {"trajectory_id": trajectory, "origin": origin, "endpoint": endpoint.lstrip("/"),
            "parameters": identity}, None


def _declaration(line: str, node: dict[str, Any]) -> dict[str, Any] | None:
    """Read the quoted label then attributes, including space-prefixed value=.

    Reject ambiguous syntax instead of absorbing ``value=`` into the label.
    This intentionally does not guess unescaped apostrophes or duplicate attrs.
    """
    header = NODE_RE.match(line.rstrip())
    if header is None:
        return None
    remainder = line[header.end():].lstrip()
    label = QUOTED_RE.match(remainder)
    if label is None:
        return None
    try:
        name = ast.literal_eval(label.group())
    except (ValueError, SyntaxError):
        return None
    if not isinstance(name, str) or name != node["name"]:
        return None
    tail = remainder[label.end():]
    attributes = {}
    first = True
    while tail.strip():
        had_space = bool(tail and tail[0].isspace())
        tail = tail.lstrip()
        if tail.startswith(","):
            tail = tail[1:].lstrip()
        elif not first or not had_space:
            return None
        if not tail:
            return None
        match = _ATTRIBUTE.match(tail)
        if match is None or match[1] in attributes:
            return None
        value = match[2]
        if value is None:
            attributes[match[1]] = True
        elif value.startswith(("'", '"')):
            try:
                attributes[match[1]] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                return None
        elif value.casefold() in {"true", "false"}:
            attributes[match[1]] = value.casefold() == "true"
        else:
            attributes[match[1]] = value
        tail = tail[match.end():]
        first = False
    return {"name": name, "attributes": attributes}


def _ancestors(nodes: list[dict[str, Any]], node: dict[str, Any]) -> list[int]:
    result = []
    parent = node["parent"]
    while parent is not None:
        result.append(parent)
        parent = nodes[parent]["parent"]
    return list(reversed(result))


def _field_name(nodes: list[dict[str, Any]], node: dict[str, Any], siblings: dict) -> str:
    name = _normal(node["name"])
    preceding = [index for index in siblings[node["parent"]] if nodes[index]["start"] < node["start"]]
    if not preceding:
        return name
    previous = nodes[preceding[-1]]
    if previous["role"] != "LabelText":
        return name
    labels, notes = [], []
    for item in nodes:
        if not previous["start"] < item["start"] < previous["end"]:
            continue
        text = _normal(item["name"])
        if item["role"] == "StaticText" and text and any(char.isalnum() for char in text):
            labels.append(text)
        if item["role"] == "note" and text:
            notes.append(text)
    # Strip a changing renderer prefix only when the immediately preceding
    # label block explicitly records both that exact prefix and field label.
    if len(labels) == 1 and len(notes) == 1 and name == notes[0] + " " + labels[0]:
        return labels[0]
    return name


def _fields(source: dict[str, Any], catalog: dict, index: dict) -> tuple[dict, Counter]:
    lines, nodes = tree_nodes(source["observation"])
    diagnostics = Counter()
    dialog_present = any(node["role"] in {"dialog", "alertdialog"} for node in nodes)
    if dialog_present:
        # Even an empty overlay can hide or prune underlying page controls in
        # the saved tree. Shared fields remain comparable, but missing fields
        # cannot support a one-sided inventory across this observation.
        diagnostics["dialog_blocks_one_sided_inventory"] += 1
    siblings = defaultdict(list)
    for ordinal, node in enumerate(nodes):
        siblings[node["parent"]].append(ordinal)
    references = defaultdict(list)
    for ref, unit in index["units"].items():
        if unit["source_id"] == source["id"] and unit["field"] == "observation":
            resolve(ref, catalog, index)
            references[unit["line"]].append(ref)
    candidates = []
    document_instances = defaultdict(set)
    all_document_instances = defaultdict(set)
    scope_instances = defaultdict(set)
    # Include empty named components when checking uniqueness: a field moving
    # between two same-named forms is not a uniquely owned retained field.
    for ordinal, node in enumerate(nodes):
        path = _ancestors(nodes, node) + [ordinal]
        docs = [i for i in path if nodes[i]["role"] in DOCUMENT_ROLES]
        if not docs or any(not nodes[i]["name"].strip() for i in docs):
            continue
        document = tuple((nodes[i]["role"], _normal(nodes[i]["name"])) for i in docs)
        if node["role"] in DOCUMENT_ROLES:
            all_document_instances[document].add(ordinal)
        if node["role"] in COMPONENT_ROLES and node["name"].strip():
            components = [i for i in path if nodes[i]["role"] in COMPONENT_ROLES and nodes[i]["name"].strip()]
            scope = document + tuple((nodes[i]["role"], _normal(nodes[i]["name"])) for i in components)
            scope_instances[scope].add(tuple(components))
    for ordinal, node in enumerate(nodes):
        if node["role"] not in FIELD_ROLES:
            continue
        ancestors = _ancestors(nodes, node)
        if any(nodes[i]["role"] in EXCLUDED_ROLES for i in ancestors):
            diagnostics["excluded_chrome_or_dialog_fields"] += 1
            continue
        docs = [i for i in ancestors if nodes[i]["role"] in DOCUMENT_ROLES]
        if not docs or any(not nodes[i]["name"].strip() for i in docs):
            diagnostics["fields_without_named_document"] += 1
            continue
        document = tuple((nodes[i]["role"], _normal(nodes[i]["name"])) for i in docs)
        components = [i for i in ancestors if nodes[i]["role"] in COMPONENT_ROLES and nodes[i]["name"].strip()]
        scope = document + tuple((nodes[i]["role"], _normal(nodes[i]["name"])) for i in components)
        document_instances[document].add(docs[-1])
        scope_instances[scope].add(tuple(components))
        candidates.append((ordinal, scope, document))
    # A saved outer URL does not identify records shown inside another iframe.
    # Until frame-specific URLs are available, multiple field documents are
    # deliberately omitted rather than guessed to be the same record.
    if len(document_instances) != 1 or any(len(value) != 1 or len(all_document_instances[key]) != 1
                                          for key, value in document_instances.items()):
        diagnostics["ambiguous_field_documents"] += bool(candidates)
        return {}, diagnostics
    groups = {}
    id_counts = Counter(nodes[i]["id"] for i, _, _ in candidates if nodes[i]["id"] is not None)
    for ordinal, scope, _ in candidates:
        if len(scope_instances[scope]) != 1:
            diagnostics["ambiguous_component_fields"] += 1
            continue
        group = groups.setdefault(scope, {"fields": defaultdict(list), "inventory_unambiguous": not dialog_present})
        node = nodes[ordinal]
        parsed = _declaration(lines[node["start"]], node)
        name = _field_name(nodes, node, siblings)
        refs = references[node["start"] + 1]
        if parsed is None or not name or not refs or node["id"] is not None and id_counts[node["id"]] != 1:
            diagnostics["unparsed_or_nonunique_fields"] += 1
            group["inventory_unambiguous"] = False
            continue
        attrs = parsed["attributes"]
        group["fields"][name].append({"name": name, "accessible_name": parsed["name"],
            "role": node["role"], "node_id": node["id"], "refs": refs,
            "line": node["start"] + 1, "value_recorded": "value" in attrs,
            "value": attrs.get("value"), "visible": attrs.get("visible") if type(attrs.get("visible")) is bool else None})
    for group in groups.values():
        duplicates = {name for name, values in group["fields"].items() if len(values) != 1}
        diagnostics["duplicate_field_names"] += len(duplicates)
        group["inventory_unambiguous"] &= not duplicates
        group["ambiguous_names"] = duplicates
        group["fields"] = {name: values[0] for name, values in group["fields"].items() if len(values) == 1}
    return groups, diagnostics


def index_catalog(catalog: dict[str, Any]) -> dict[str, Any]:
    """Low-level pure index; caller retains the source text and screenshots.

    Adjacent entries below mean successive *saved observations of this explicit
    object*, not consecutive actions or proof that the intervening UI was seen.
    """
    index = build_index(catalog)
    snapshots, grouped = [], defaultdict(list)
    diagnostics = Counter()
    for source in catalog["sources"].values():
        if source.get("kind") != "state":
            continue
        summary = {"source_id": source["id"], "position": source.get("position"),
                   "observation_sha256": hashlib.sha256(source.get("observation", "").encode()).hexdigest()}
        snapshots.append(summary)
        identity, error = _identity(source)
        if error:
            summary["omitted_reason"] = error
            diagnostics[error] += 1
            continue
        summary["object_identity"] = identity
        if source.get("complete_saved_text") is not True or not source.get("observation") or type(source.get("position")) is not int:
            summary["omitted_reason"] = "incomplete_or_unpositioned_observation"
            diagnostics[summary["omitted_reason"]] += 1
            continue
        fields, counts = _fields(source, catalog, index)
        diagnostics.update(counts)
        summary.update(object_identity=identity, component_count=len(fields),
                       extracted_unique_fields=sum(len(group["fields"]) for group in fields.values()))
        grouped[_hash(identity)].append((source, summary, fields))
    pairs = []
    for identity_key, observations in sorted(grouped.items()):
        positions = [source["position"] for source, _, _ in observations]
        if len(positions) != len(set(positions)):
            diagnostics["duplicate_object_positions"] += 1
            continue
        observations.sort(key=lambda item: item[0]["position"])
        for (first, first_summary, first_groups), (second, _, second_groups) in zip(observations, observations[1:]):
            components = []
            for scope in sorted(first_groups.keys() & second_groups.keys()):
                a, b = first_groups[scope], second_groups[scope]
                one, two = a["fields"], b["fields"]
                banned = a["ambiguous_names"] | b["ambiguous_names"]
                shared = sorted((one.keys() & two.keys()) - banned)
                retained = [{"name": name, "first": one[name], "second": two[name]} for name in shared]
                changed = [name for name in shared if one[name]["value_recorded"] and two[name]["value_recorded"]
                           and one[name]["value"] != two[name]["value"]]
                clean = bool(a["inventory_unambiguous"] and b["inventory_unambiguous"])
                # A shared field anchors the matched component. A component
                # consisting entirely of different names is not a safe join.
                if not shared:
                    diagnostics["components_without_retained_anchor"] += 1
                    continue
                components.append({"scope": [{"role": role, "name": name} for role, name in scope],
                    "retained_fields": retained, "value_changed_fields": changed,
                    "one_sided_inventory_emitted": clean,
                    "only_in_first_observation": [one[name] for name in sorted(one.keys() - two.keys())] if clean else [],
                    "only_in_second_observation": [two[name] for name in sorted(two.keys() - one.keys())] if clean else []})
            if components:
                pairs.append({"object_key": identity_key, "object_identity": first_summary["object_identity"],
                    "first_source_id": first["id"], "second_source_id": second["id"],
                    "first_position": first["position"], "second_position": second["position"],
                    "canonical_position_gap": second["position"] - first["position"],
                    "action_alignment": "unknown", "causal_relationship_inferred": False,
                    "components": components})
    return {"kind": "saved_same_object_field_index", "version": VERSION,
        "interpretation": "Only recorded field names and explicit values in matched saved observations. One-sided presence is not UI creation, removal, replacement or completeness. No action causality is inferred. Missing values and ambiguous matches remain unknown. Keep all original evidence and images.",
        "sources": snapshots, "pairs": pairs, "diagnostics": dict(diagnostics),
        "coverage": {"source_states": len(snapshots), "states_with_explicit_identity": sum("object_identity" in s for s in snapshots),
            "pairs_emitted": len(pairs), "components_emitted": sum(len(p["components"]) for p in pairs)}}


def build_state_index(record: dict[str, Any], prompt: dict[str, Any]) -> dict[str, Any]:
    """Validate the original saved packet and return an append-only data index.

    ``record`` is used solely to confirm the question ID. Questions, previous
    answers, gold, categories and scores cannot affect the extracted index.
    The returned image bindings identify original images; they do not replace
    the image content in a future Reader request.
    """
    if record.get("question_id") != prompt.get("question_id"):
        raise ValueError("record_prompt_question_id_mismatch")
    memory = prompt.get("memory_context")
    if not isinstance(memory, list):
        raise ValueError("missing_saved_memory_context")
    if any(not isinstance(item, dict) or item.get("type") not in {"text", "image"}
           or not isinstance(item.get("value"), str) for item in memory):
        raise ValueError("invalid_saved_memory_item")
    trajectories = list(dict.fromkeys(match[1] for item in memory if item["type"] == "text"
        and (match := SPAN_RE.match(item["value"]))))
    catalog = build_source_catalog(memory, haystack_ids=trajectories,
        context_truncated=bool(prompt.get("memory_context_was_truncated", False)))
    packet = build_packet(prompt, catalog, build_index(catalog))
    result = index_catalog(catalog)
    result.update(image_bindings=packet["diagnostics"]["image_bindings"],
        source_images=packet["diagnostics"]["source_images"],
        question_images=packet["diagnostics"]["question_images"],
        original_packet_preserved=True, catalog_warnings=list(catalog["warnings"]))
    result["index_sha256"] = _hash(result)
    return result
