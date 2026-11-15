"""Extract bounded, source-bound URL and AXTree facts without model calls.

Only saved attributes are reported. No action alignment, component completeness,
missing option, business rule, or answer is inferred. This module is independent
of the live Reader protocol; callers may append its output as extra source data.
"""
from __future__ import annotations

import ast
from collections import defaultdict
import hashlib
import json
import re
from typing import Any, Iterator
from urllib.parse import parse_qsl, unquote, urlsplit

MAX_SUMMARY_CHARS = 12000
_NODE = re.compile(r"^(?:\[(?P<id>[^\]\r\n]+)\]\s+)?(?P<role>[A-Za-z][A-Za-z0-9_-]*)\b(?P<tail>.*)$")
_ATTRIBUTE = re.compile(r"[A-Za-z_][A-Za-z0-9_-]*\Z")
_SORT = re.compile(r"(ORDERBYDESC|ORDERBY)([A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*)\Z")
_PARAMETERS = {"sysparm_query", "sysparm_record_list"}
_NAMED_ANCESTORS = {"radiogroup", "group", "listbox", "combobox", "form", "dialog", "region", "RootWebArea", "Iframe"}
_GROUP_ROLES = {"radio": {"radiogroup"}, "checkbox": {"group"}, "option": {"listbox", "combobox", "group"}}
_DOCUMENT_ROLES = {"RootWebArea", "Iframe"}


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _attributes(tail: str) -> dict[str, str] | None:
    """Split attribute commas outside quoted values; reject ambiguous syntax."""
    if not tail:
        return {}
    if not tail.startswith(","):
        return None
    pieces, start, quote, escaped = [], 1, None, False
    for position in range(1, len(tail)):
        char = tail[position]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
        elif char in "\"'":
            quote = char
        elif char == ",":
            pieces.append(tail[start:position].strip())
            start = position + 1
    if quote:
        return None
    pieces.append(tail[start:].strip())
    result = {}
    for piece in pieces:
        key, separator, value = piece.partition("=")
        key, value = key.strip(), value.strip()
        if not _ATTRIBUTE.fullmatch(key) or key in result:
            return None
        if separator:
            if not value:
                return None
            if value.startswith(("'", '"')):
                try:
                    if not isinstance(ast.literal_eval(value), str):
                        return None
                except (ValueError, SyntaxError):
                    return None
            elif not re.fullmatch(r"[A-Za-z0-9_.:-]+", value):
                return None
        result[key] = value if separator else ""
    return result


def _parse_node(body: str) -> dict[str, Any] | None:
    match = _NODE.fullmatch(body)
    if not match:
        return None
    node = {"node_id": match["id"], "role": match["role"], "label": None, "attributes": {}}
    tail = match["tail"].strip()
    if not tail:
        return node
    if tail[0] not in "\"'":
        return None
    quote, escaped = tail[0], False
    for end in range(1, len(tail)):
        char = tail[end]
        if escaped:
            escaped = False
            continue
        if char == "\\":
            escaped = True
            continue
        if char != quote:
            continue
        suffix = tail[end + 1:].strip()
        if suffix and not suffix.startswith(","):
            continue
        attributes = _attributes(suffix)
        if attributes is None:
            # This is the first possible label boundary. Searching beyond a
            # malformed suffix can absorb an earlier checked attribute into the
            # label, then falsely accept a later duplicate checked attribute.
            return None
        literal = tail[:end + 1]
        try:
            label = ast.literal_eval(literal)
        except (ValueError, SyntaxError):
            # Some AXTree renderers enclose an unescaped apostrophe in single
            # quotes. Its boundary is still explicit when attributes parse.
            if "\\" in literal[1:-1]:
                continue
            label = literal[1:-1]
        if isinstance(label, str):
            node.update(label=label, attributes=attributes)
            return node
    return None


def _boolean(raw: str | None) -> bool | None:
    if raw is None:
        return None
    if raw.startswith(("'", '"')):
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return None
    if not isinstance(raw, str):
        return None
    return {"true": True, "false": False}.get(raw.lower())


def _node_identity(node: dict[str, Any], *, label: bool = False) -> dict[str, Any]:
    result = {"role": node["role"], "node_id": node["node_id"]}
    if label or node["role"] in _NAMED_ANCESTORS:
        result["label"] = node["label"]
    return result


def _recorded_flag(node: dict[str, Any], attribute: str) -> bool | None:
    attributes = node["attributes"]
    if attribute not in attributes:
        return None
    if attributes[attribute] == "":
        return True  # The renderer's explicit bare `visible`/`disabled` flag.
    return _boolean(attributes[attribute])


def _recorded_ids(raw: str | None) -> tuple[str, ...]:
    if not raw:
        return ()
    if raw.startswith(("'", '"')):
        try:
            raw = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            return ()
    return tuple(raw.split()) if isinstance(raw, str) else ()


def _source_ref(index: dict[str, Any], sid: str) -> str | None:
    aliases = index.get("aliases", {})
    if not isinstance(aliases, dict):
        return None
    found = [alias for alias, native in aliases.items() if native == sid and isinstance(alias, str)]
    return found[0] if len(found) == 1 else None


def _reference_map(index: dict[str, Any], sid: str, field: str, text: str) -> dict[int, list[str]]:
    """Use existing units, never derive O numbers from physical line numbers."""
    units = index.get("units", {})
    if not isinstance(units, dict):
        return {}
    found = []
    for key, unit in units.items():
        if not isinstance(unit, dict) or unit.get("source_id") != sid or unit.get("field") != field:
            continue
        start, end = unit.get("start"), unit.get("end")
        if not (type(start) is int and type(end) is int and 0 <= start < end <= len(text)):
            continue
        if unit.get("text") != text[start:end] or unit.get("ref") != key or not isinstance(key, str):
            continue
        if type(unit.get("line")) is int:
            found.append((start, end, unit["line"], key))
    result: dict[int, list[str]] = defaultdict(list)
    for _, _, line, key in sorted(found):
        result[line].append(key)
    return dict(result)


def _query_contexts(url: str) -> Iterator[tuple[str, str, list[tuple[str, str]]]]:
    """Decode only known navigation boundaries, then parse their query values.

    In particular, do not unquote a whole ordinary URL before splitting its
    query: an encoded '&' inside a filter must remain inside that value.
    """
    pending = [(url, "saved_url", 0)]
    seen = set()
    while pending:
        value, context, depth = pending.pop(0)
        if value in seen or depth > 4:
            continue
        seen.add(value)
        try:
            parsed = urlsplit(value)
            pairs = parse_qsl(parsed.query, keep_blank_values=True)
        except ValueError:
            continue
        yield context, parsed.path, pairs
        marker = "/now/nav/ui/classic/params/target/"
        if marker in parsed.path:
            target = parsed.path.split(marker, 1)[1]
            decoded = unquote(target)
            if decoded != target:
                pending.append((decoded, "classic_target", depth + 1))
        if parsed.path.rstrip("/").endswith("/nav_to.do") or parsed.path == "nav_to.do":
            targets = [target for key, target in pairs if key == "uri"]
            if len(targets) == 1:
                pending.append((targets[0], "nav_to_uri", depth + 1))
        # A known nested target can itself have an extra encoding layer.
        # Stop as soon as its query boundary is visible; value escapes then
        # belong to parse_qsl, not to another whole-URL unquote.
        if context != "saved_url" and not parsed.query and re.search(r"%25(?:3[fF])|%3[fF]", value):
            decoded = unquote(value)
            if decoded != value:
                pending.append((decoded, context, depth + 1))


def _url_facts(sid: str, source: dict[str, Any], index: dict[str, Any]) -> Iterator[dict[str, Any]]:
    url = source.get("url")
    if not isinstance(url, str) or not url:
        return
    references = [ref for refs in _reference_map(index, sid, "url", url).values() for ref in refs]
    base = {"source_id": sid, "source_ref": _source_ref(index, sid), "refs": references,
            "temporal_scope": "saved_snapshot_only", "url_sha256": _sha(url)}
    for context, endpoint, pairs in _query_contexts(url):
        for parameter, value in pairs:
            if parameter not in _PARAMETERS or sum(name == parameter for name, _ in pairs) != 1:
                continue
            # Literal/escaped carets are outside this deliberately small parser.
            if "^^" in value:
                continue
            for position, term in enumerate(value.split("^")):
                match = _SORT.fullmatch(term)
                if match:
                    yield {**base, "kind": "url_sort_directive", "parameter": parameter,
                           "url_context": context, "endpoint": endpoint,
                           "parameter_scope": "record_list_navigation" if parameter == "sysparm_record_list" else "query_parameter",
                           "raw_parameter_value": value, "encoded_term_index": position,
                           "sort_field": match[2], "direction": "descending" if match[1] == "ORDERBYDESC" else "ascending"}


def _choice_groups(sid: str, source: dict[str, Any], index: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    observation = source.get("observation")
    diagnostics = {"unparsed_choice_lines": 0, "choice_nodes_without_explicit_boolean": 0}
    if not isinstance(observation, str) or not observation:
        return [], diagnostics
    references = _reference_map(index, sid, "observation", observation)
    stack: list[tuple[int, dict[str, Any] | None, int, str | None]] = []
    nodes = []
    by_id: dict[tuple, list[dict[str, Any] | None]] = defaultdict(list)
    for number, raw in enumerate(observation.splitlines(), 1):
        body = raw.lstrip(" \t")
        if not body:
            continue
        depth = len(raw[:len(raw) - len(body)].expandtabs(8))
        while stack and stack[-1][0] >= depth:
            stack.pop()
        header = _NODE.fullmatch(body)
        raw_role = header["role"] if header else None
        frame_scope = tuple(line for _, _, line, role in stack if role in _DOCUMENT_ROLES)
        node = _parse_node(body)
        if node:
            node.update(line_number=number, ancestor_stack=tuple(stack),
                        frame_scope=frame_scope)
            nodes.append(node)
        else:
            diagnostics["unparsed_choice_lines"] += raw_role in _GROUP_ROLES
        # A rejected attribute suffix must not erase a document boundary or a
        # duplicate target ID. Its raw header is used only to restrict joins.
        if header and header["id"]:
            by_id[(frame_scope, header["id"])].append(node)
        stack.append((depth, node, number, raw_role))

    # Only explicit controls/owns targets matching a unique bracket ID within
    # the same frame are joined. A listbox label is never used as an ID.
    owners: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for node in nodes:
        for relation in ("owns", "controls"):
            for target_id in _recorded_ids(node["attributes"].get(relation)):
                targets = by_id.get((node["frame_scope"], target_id), [])
                if len(targets) == 1 and targets[0] is not None:
                    owners[targets[0]["line_number"]].append({
                        "relation": relation, "target_id": target_id,
                        "owner": {**_node_identity(node, label=True), "line_number": node["line_number"],
                                  "refs": references.get(node["line_number"], [])}})

    groups: dict[tuple, dict[str, Any]] = {}
    for node in nodes:
        role = node["role"]
        if role not in _GROUP_ROLES:
            continue
        attribute = "selected" if role == "option" else "checked"
        state = _boolean(node["attributes"].get(attribute))
        if state is None:
            diagnostics["choice_nodes_without_explicit_boolean"] += 1
            continue
        ancestors = node["ancestor_stack"]
        group_node, group_position = None, len(ancestors) - 1
        for position in range(len(ancestors) - 1, -1, -1):
            ancestor = ancestors[position][1]
            if ancestor is None or ancestors[position][3] in _DOCUMENT_ROLES:
                break
            if ancestor["role"] in _GROUP_ROLES[role]:
                group_node, group_position = ancestor, position
                break
        if group_node:
            key = ("group", group_node["line_number"])
            group_identity = {**_node_identity(group_node, label=True),
                "line_number": group_node["line_number"], "refs": references.get(group_node["line_number"], []),
                "visible": _recorded_flag(group_node, "visible"),
                "disabled": _recorded_flag(group_node, "disabled"),
                "expanded": _recorded_flag(group_node, "expanded")}
        else:
            # An ungrouped bucket is only a shared syntactic parent path, not a
            # claim that these controls form one semantic option group.
            key = ("ungrouped", tuple(line for _, _, line, _ in ancestors))
            group_identity = None
        if key not in groups:
            groups[key] = {"kind": "choice_group", "group": group_identity,
                "ancestors": [_node_identity(a) for _, a, _, _ in ancestors[:group_position + 1] if a],
                "ancestry_incomplete": any(a is None for _, a, _, _ in ancestors[:group_position + 1]),
                "owners": owners.get(group_node["line_number"], []) if group_node else [], "items": []}
        item = {**_node_identity(node, label=True), "attribute": attribute, "state": state,
                "line_number": node["line_number"], "refs": references.get(node["line_number"], []),
                "visible": _recorded_flag(node, "visible"), "disabled": _recorded_flag(node, "disabled")}
        relative = [_node_identity(a) for _, a, _, _ in ancestors[group_position + 1:] if a]
        if relative:
            item["ancestors"] = relative
        groups[key]["items"].append(item)
    return list(groups.values()), diagnostics


def _source_specs(job: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, int], int]:
    catalog = job.get("catalog", {})
    sources = catalog.get("sources", {}) if isinstance(catalog, dict) else {}
    index = job.get("reference_index", {})
    if not isinstance(index, dict):
        index = {}
    diagnostics = {"unparsed_choice_lines": 0, "choice_nodes_without_explicit_boolean": 0}
    if not isinstance(sources, dict):
        return [], diagnostics, 0
    result, state_count = [], 0
    for sid in sorted(key for key in sources if isinstance(key, str)):
        source = sources[sid]
        if not isinstance(source, dict) or source.get("kind") != "state":
            continue
        state_count += 1
        queries: dict[tuple, dict[str, Any]] = {}
        for fact in _url_facts(sid, source, index):
            key = tuple(fact[k] for k in ("url_context", "endpoint", "parameter", "raw_parameter_value"))
            if key not in queries:
                queries[key] = {"kind": "url_query", **{k: fact[k] for k in (
                    "url_context", "endpoint", "parameter", "parameter_scope", "raw_parameter_value", "refs")},
                    "items": []}
            queries[key]["items"].append({k: fact[k] for k in ("sort_field", "direction", "encoded_term_index")})
        groups, counts = _choice_groups(sid, source, index)
        for name, count in counts.items():
            diagnostics[name] += count
        buckets = list(queries.values()) + groups
        if buckets:
            result.append({"source_id": sid, "source_ref": _source_ref(index, sid),
                "url_sha256": _sha(source["url"]) if isinstance(source.get("url"), str) else None,
                "observation_sha256": _sha(source["observation"]) if isinstance(source.get("observation"), str) else None,
                "buckets": buckets})
    return result, diagnostics, state_count


def _counts(observed: int, emitted: int) -> dict[str, int]:
    return {"observed": observed, "emitted": emitted, "omitted": observed - emitted}


def _render(specs: list[dict[str, Any]], selected: dict[tuple[int, int], int],
            diagnostics: dict[str, int], state_count: int) -> str:
    sources = []
    totals = {"groups": [0, 0], "choice_states": [0, 0], "sort_directives": [0, 0]}
    for source_number, spec in enumerate(specs):
        groups, observed, emitted = [], 0, 0
        for group_number, bucket in enumerate(spec["buckets"]):
            count = selected.get((source_number, group_number), 0)
            size = len(bucket["items"])
            kind = "choice_states" if bucket["kind"] == "choice_group" else "sort_directives"
            totals[kind][0] += size
            totals[kind][1] += count
            totals["groups"][0] += 1
            totals["groups"][1] += bool(count)
            observed += size
            emitted += count
            if count:
                group = {key: value for key, value in bucket.items() if key != "items"}
                group.update(coverage=_counts(size, count))
                group["choices" if kind == "choice_states" else "directives"] = bucket["items"][:count]
                groups.append(group)
        if groups:
            source = {key: value for key, value in spec.items() if key != "buckets"}
            source.update(groups=groups, coverage={"items": _counts(observed, emitted),
                "groups": _counts(len(spec["buckets"]), len(groups))})
            sources.append(source)
    summary = {"kind": "program_extracted_ui_facts", "version": 2,
        "temporal_scope": "saved_snapshot_only", "truncated": any(a != b for a, b in totals.values()),
        "interpretation": "Recorded URL/AXTree attributes only; null means unknown. Coverage counts extracted items, not UI completeness. No missing-option, action-timing or answer inference. Saved URLs do not describe unsaved editors.",
        "coverage": {"source_states_seen": state_count,
            "sources_with_items": _counts(len(specs), len(sources)),
            **{key: _counts(*value) for key, value in totals.items()}},
        "parse_diagnostics": diagnostics, "sources": sources}
    return _json(summary)


def summarize_ui_facts(job: dict[str, Any]) -> str:
    """Return deterministic, source/group-compressed JSON, at most 12000 chars.

    Only catalog sources and the existing reference index are read. Question
    IDs, questions, old answers, gold and action strings never enter the output.
    Each round offers one additional item per source, rotating across its groups.
    A rejected item stops that group's suffix, not other sources or groups.
    Every emitted group and source records extracted/emitted/omitted counts.
    These counts describe extraction coverage, never UI component completeness.
    """
    specs, diagnostics, state_count = _source_specs(job)
    selected: dict[tuple[int, int], int] = {}
    blocked: set[tuple[int, int]] = set()
    cursors = [0] * len(specs)
    while True:
        attempted = False
        for source_number, spec in enumerate(specs):
            buckets = spec["buckets"]
            for offset in range(len(buckets)):
                group_number = (cursors[source_number] + offset) % len(buckets)
                key = (source_number, group_number)
                old_count = selected.get(key, 0)
                if key in blocked or old_count == len(buckets[group_number]["items"]):
                    continue
                attempted = True
                cursors[source_number] = (group_number + 1) % len(buckets)
                selected[key] = old_count + 1
                if len(_render(specs, selected, diagnostics, state_count)) > MAX_SUMMARY_CHARS:
                    selected[key] = old_count
                    blocked.add(key)
                break
        if not attempted:
            return _render(specs, selected, diagnostics, state_count)
