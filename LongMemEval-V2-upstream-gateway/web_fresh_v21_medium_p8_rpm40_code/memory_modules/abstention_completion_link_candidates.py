"""Positive link inventories from a uniquely saved successful deletion status.

No answers, grades, model calls or question-ID routing. The proposal describes
one original main-content frame; list-page job links never complete its ordinal.
Full original-text/image selection is required before any answer is applied.
"""
from __future__ import annotations

import hashlib
import json
import re
from urllib.parse import urlsplit

from .abstention_state_index import _declaration, _hash, _identity, _normal
from .answer_verification import SPAN_RE, build_source_catalog
from .condition_evidence import build_index, resolve
from .enterprise_ui_facts import _query_contexts
from .focused_search import NODE_RE, tree_nodes
from .web_review_packet import build_packet

VERSION = 1
STATUS_ENDPOINT = "dm_delete_status.do"
LIST_ENDPOINT = "sys_dm_delete_list.do"
ORDINALS = {name: n for n, name in enumerate(
    ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"), 1)}
ORDINALS.update({str(n) + ("st" if n == 1 else "nd" if n == 2 else "rd" if n == 3 else "th"): n
                for n in range(1, 11)})
INTRO = re.compile(r"I am working (?:with|in) (?:our|the) ServiceNow(?: based)? portal\.\s*", re.I)
FORMAT_SUFFIX = re.compile(r"\n\s*Mark your final answer \(should be one or more short phrases\) in "
                           + re.escape(r"\boxed{}") + r"\.?\s*$")
REQUEST = re.compile(
    r"When you delete multiple records using Data Management (?:Deletion|Delete) Jobs "
    r"and the job completes successfully, what is (?:the name of )?the (?P<ordinal>"
    + "|".join(ORDINALS) + r") (?P<kind>hyperlink|link) that appears"
    r"(?P<purpose> for reopening the deletion job)?\?", re.I)
FIELD_ROLES = {"textbox", "searchbox", "combobox", "spinbutton"}
KNOWN_ROLES = {"RootWebArea", "region", "Section", "form", "LayoutTable", "LayoutTableRow",
    "LayoutTableCell", "LabelText", "note", "StaticText", "textbox", "link", "status", "generic",
    "complementary", "button"}


def question_contract(question):
    if not isinstance(question, str):
        return None
    stem = FORMAT_SUFFIX.sub("", question).strip()
    intro = INTRO.match(stem)
    request = REQUEST.fullmatch(stem[intro.end():] if intro else stem)
    if request is None:
        return None
    return {"question_stem": stem, "ordinal": ORDINALS[request["ordinal"].casefold()],
            "ordinal_text": request["ordinal"], "link_word": request["kind"],
            "requested_purpose": (request["purpose"] or "").strip(),
            "required_status": {"State": "Complete", "Completion code": "Success"}}


def _parse(line, node):
    parsed = _declaration(line, node)
    if parsed is not None:
        return parsed
    # The saved renderer represents empty live-region sentinels as unquoted
    # `generic, live=...`. Accept only this known anonymous role, preserving all
    # parsed attributes; do not repair malformed link/field declarations.
    header = NODE_RE.match(line.rstrip())
    if header is not None and node["role"] == "generic":
        tail = line[header.end():]
        if not tail.strip() or tail.lstrip().startswith(","):
            return _declaration(line[:header.end()] + " ''" + tail, {**node, "name": ""})
    return None


def _page(source):
    url = source.get("url")
    if not isinstance(url, str):
        return None
    try:
        parsed = urlsplit(url)
        contexts = list(_query_contexts(url))
        if (parsed.scheme not in {"http", "https"} or not parsed.hostname or parsed.username or parsed.password
                or not contexts):
            return None
        endpoint = contexts[-1][1].lstrip("/")
        # A classic target without a query string remains an ordinary path in
        # _query_contexts; strip only this exact documented routing prefix.
        endpoint = endpoint.removeprefix("now/nav/ui/classic/params/target/")
        if endpoint not in {STATUS_ENDPOINT, LIST_ENDPOINT}:
            return None
        origin = (parsed.scheme.casefold(), parsed.hostname.casefold(), parsed.port)
        trajectory = source.get("trajectory_id")
        if not isinstance(trajectory, str) or not trajectory:
            return None
        return {"endpoint": endpoint, "origin": origin, "trajectory_id": trajectory}
    except (TypeError, ValueError):
        return None


def _status_content(sid, source, catalog, references):
    identity, reason = _identity(source)
    if reason:
        return None, "unresolved_status_object_identity"
    text = source.get("observation")
    if not isinstance(text, str) or not text:
        return None, "missing_status_observation"
    lines, nodes = tree_nodes(text)
    parsed = [_parse(lines[n["start"]], n) for n in nodes]
    paths = []
    for i, n in enumerate(nodes):
        paths.append((paths[n["parent"]] if n["parent"] is not None else []) + [i])
    if any(n["role"] in {"dialog", "alertdialog"} for n in nodes):
        return None, "dialog_obscures_status_scope"
    frames = [i for i, n in enumerate(nodes) if n["role"] == "Iframe" and _normal(n["name"]).casefold() == "main content"]
    if len(frames) != 1:
        return None, "nonunique_main_content_frame"
    frame = frames[0]
    if any(n["role"] == "Iframe" and i != frame for i, n in enumerate(nodes)):
        return None, "additional_saved_frame"
    roots = [i for i, n in enumerate(nodes) if n["role"] == "RootWebArea" and n["parent"] == frame]
    if len(roots) != 1:
        return None, "unresolved_main_content_document"
    root = roots[0]
    if parsed[frame] is None or parsed[frame]["attributes"].get("visible") is not True:
        return None, "main_content_frame_not_visible"
    root_sub = [i for i, n in enumerate(nodes) if nodes[root]["start"] <= n["start"] < nodes[root]["end"]]
    if any(nodes[i]["role"] in {"Iframe", "RootWebArea"} for i in root_sub if i != root):
        return None, "nested_status_document"
    checked = set(root_sub + paths[frame])
    if any(parsed[i] is None for i in checked):
        return None, "unparsed_status_content"
    recognized = {nodes[i]["start"] for i in root_sub}
    if any(lines[i].strip() and i not in recognized for i in range(nodes[root]["start"], nodes[root]["end"])):
        return None, "unparsed_status_content_line"
    if any(nodes[i]["role"] not in KNOWN_ROLES for i in root_sub):
        return None, "unknown_status_renderer_role"
    ids = [nodes[i]["id"] for i in checked if nodes[i]["id"] is not None]
    if len(ids) != len(set(ids)):
        return None, "duplicate_status_node_identity"
    for i in checked:
        attrs = parsed[i]["attributes"]
        if attrs.get("visible") is False or attrs.get("hidden") is True or attrs.get("aria-hidden") in {True, "true"}:
            return None, "hidden_status_content"
    for i in root_sub:
        n, attrs = nodes[i], parsed[i]["attributes"]
        if n["role"] == "generic" and (parsed[i]["name"].strip() or n["end"] > n["start"] + 1
                or set(attrs) - {"visible", "live", "atomic", "relevant"}):
            return None, "unknown_generic_status_control"
        if n["role"] in {"textbox", "link", "button"} and attrs.get("visible") is not True:
            return None, "status_control_visibility_unknown"
        if n["role"] not in {"textbox", "link", "button", "LabelText"} and attrs.get("clickable") is True:
            return None, "untyped_clickable_status_control"
    required = {}
    for name in ("State", "Completion code"):
        matches = [i for i in root_sub if nodes[i]["role"] in FIELD_ROLES
                   and _normal(nodes[i]["name"]).casefold() == name.casefold()]
        if len(matches) != 1:
            return None, "nonunique_status_field"
        i = matches[0]
        attrs = parsed[i]["attributes"]
        if nodes[i]["role"] != "textbox" or "value" not in attrs or not isinstance(attrs["value"], str):
            return None, "status_value_not_explicit"
        required[name] = i
    # Both markers must be owned by the single status form section. Do not
    # borrow State from one embedded record and Completion code from another.
    sections = [i for i in root_sub if nodes[i]["role"] in {"Section", "form"}]
    if (len(sections) != 1 or nodes[sections[0]]["parent"] != root
            or any(sections[0] not in paths[i] for i in required.values())
            or parsed[sections[0]]["attributes"].get("visible") is not True):
        return None, "ambiguous_status_form_scope"
    links = [i for i in root_sub if nodes[i]["role"] == "link"]
    for i in links:
        if not nodes[i]["name"].strip() or not any(c.isalnum() for c in nodes[i]["name"]):
            return None, "unnamed_status_link"
    by_line = {}
    for ref, unit in references["units"].items():
        if unit["source_id"] == sid and unit["field"] == "observation":
            by_line.setdefault(unit["line"], []).append(ref)

    def evidence(indices):
        refs = list(dict.fromkeys(ref for i in indices for ref in by_line.get(nodes[i]["start"] + 1, [])))
        quotes = []
        for ref in refs:
            found = resolve(ref, catalog, references)
            if found is None or found["source_id"] != sid or found["field"] != "observation":
                raise ValueError("completion_link_quote_binding_mismatch")
            quotes.append({"ref": ref, "quote": found["quote"]})
        if not refs:
            raise ValueError("completion_link_missing_reference")
        return {"refs": refs, "quotes": quotes}

    values = {name: parsed[i]["attributes"]["value"] for name, i in required.items()}
    return {"source_id": sid, "url": source["url"], "position": source.get("position"),
        "object_identity": identity, "observation_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "complete_saved_text": True, "complete_application": False,
        "status_values": values, "successful": values == {"State": "Complete", "Completion code": "Success"},
        "status_fields": [{"name": name, "value": values[name], "node_id": nodes[i]["id"], **evidence([i])}
                          for name, i in required.items()],
        "frame": {"node_id": nodes[frame]["id"], "name": nodes[frame]["name"], **evidence(paths[frame] + [root])},
        "form_section": {"node_id": nodes[sections[0]]["id"], **evidence(sections)},
        "links": [{"node_id": nodes[i]["id"], "name": nodes[i]["name"], **evidence([i])} for i in links],
        "recorded_link_count": len(links),
        "recorded_content": {"start_line": nodes[root]["start"] + 1, "end_line": nodes[root]["end"],
            "raw_text": "".join(lines[nodes[root]["start"]:nodes[root]["end"]]), **evidence(root_sub)}}, None


def build_completion_link_candidate(record, prompt):
    """Return status/answer/proof/source_ids/skip_reason and whole-result hash."""
    if record.get("question_id") != prompt.get("question_id"):
        raise ValueError("record_prompt_question_id_mismatch")
    result = {"status": "skip", "answer": None, "source_ids": [], "skip_reason": None,
        "proof": {"version": VERSION, "question_contract": question_contract(prompt.get("question_text")),
            "requires_full_packet_selection": True, "candidate_alone_authorizes_application": False,
            "semantic_answer_correctness_checked": False, "global_absence_inferred": False,
            "tree_order_is_visual_order": False, "action_execution_inferred": False,
            "task_rules_used": False, "sources": [], "excluded_sources": []}}

    def finish(reason=None):
        result["skip_reason"] = reason
        result["proof_sha256"] = _hash(result)
        return result

    contract = result["proof"]["question_contract"]
    if contract is None:
        return finish("outside_narrow_completion_link_contract")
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
    if not states or any(s.get("complete_saved_text") is not True for _, s in states):
        return finish("missing_or_incomplete_saved_state")
    result["proof"]["task_sources"] = [{"source_id": sid, "complete_saved_text": s["complete_saved_text"]}
        for sid, s in catalog["sources"].items() if s.get("kind") == "task"]
    pages = [_page(s) for _, s in states]
    if any(page is None for page in pages):
        return finish("unsupported_or_unresolved_saved_page")
    if len({(page["origin"], page["trajectory_id"]) for page in pages}) != 1:
        return finish("cross_instance_or_trajectory_sources")
    references = build_index(catalog)
    for (sid, source), page in zip(states, pages):
        if page["endpoint"] == LIST_ENDPOINT:
            result["proof"]["excluded_sources"].append({"source_id": sid, "url": source["url"],
                "observation_sha256": hashlib.sha256(source["observation"].encode()).hexdigest(),
                "reason": "different_list_page_not_completion_frame"})
            continue
        content, reason = _status_content(sid, source, catalog, references)
        if reason:
            result["proof"]["failed_source_id"] = sid
            return finish(reason)
        if not content["successful"]:
            result["proof"]["excluded_sources"].append({"source_id": sid,
                "reason": "explicitly_not_successful_status", "status_values": content["status_values"]})
        else:
            result["proof"]["sources"].append(content)
    if len(result["proof"]["sources"]) != 1:
        return finish("requires_unique_successful_completion_state")
    content = result["proof"]["sources"][0]
    if not content["links"]:
        return finish("no_positive_link_inventory")
    if content["recorded_link_count"] >= contract["ordinal"]:
        return finish("requested_ordinal_may_exist")
    try:
        packet = build_packet(prompt, catalog, references)
    except ValueError as exc:
        result["proof"]["packet_error"] = str(exc)
        return finish("invalid_original_packet")
    bindings = packet["diagnostics"]["image_bindings"]
    bound = {b["source_id"] for b in bindings if b["kind"] == "source"}
    result["proof"]["image_bindings"] = bindings
    if any(sid not in bound for sid, _ in states):
        return finish("missing_original_source_image")
    result["proof"].update(original_packet_preserved=True,
        image_verification_scope=packet["diagnostics"]["image_verification_scope"],
        candidate_kind="recorded_successful_completion_link_inventory")
    labels = "; ".join(json.dumps(link["name"], ensure_ascii=False) for link in content["links"])
    count = content["recorded_link_count"]
    purpose = (" " + contract["requested_purpose"]) if contract["requested_purpose"] else ""
    answer = (f'The saved completion content shows State = "{content["status_values"]["State"]}" and '
              f'Completion code = "{content["status_values"]["Completion code"]}", and records '
              f'{count} link' + ("s" if count != 1 else "") + f': {labels}. '
              f'This saved content does not establish a {contract["ordinal_text"]} {contract["link_word"]}{purpose}.')
    result.update(status="candidate", answer=answer)
    return finish()
