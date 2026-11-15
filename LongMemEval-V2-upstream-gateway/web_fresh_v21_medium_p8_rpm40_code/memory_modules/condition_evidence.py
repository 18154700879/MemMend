"""Immutable reference IDs and budgeted reads of one question's saved sources.

Reference markers are presentation only. Quotes, offsets, hashes and control
ownership are reconstructed from the original source, never from model text.
"""
from __future__ import annotations

from collections import Counter, defaultdict, deque
import copy
import hashlib
import re
from typing import Any

from . import answer_verification as original
from .focused_search import tree_nodes


VERSION = 1
MAX_UNIT_CHARS = 1600
FIELD_CODES = {"observation": "O", "url": "U", "action": "A", "task": "T"}


def build_index(catalog: dict[str, Any], *, prefix: str = "S") -> dict[str, Any]:
    units, sources, aliases = {}, {}, {}
    for ordinal, (sid, source) in enumerate(catalog["sources"].items(), 1):
        alias = f"{prefix}{ordinal}"
        aliases[alias] = sid
        fields = {}
        for field in original.CITABLE_FIELDS[source["kind"]]:
            text = source.get(field, "")
            refs, offset, number = [], 0, 0
            nodes = tree_nodes(text)[1] if field == "observation" else []
            by_line = {node["start"] + 1: node for node in nodes}
            for line_number, raw in enumerate(text.splitlines(keepends=True), 1):
                body = raw.rstrip("\r\n")
                for start in range(0, len(body), MAX_UNIT_CHARS):
                    piece = body[start:start + MAX_UNIT_CHARS]
                    if not piece.strip():
                        continue
                    number += 1
                    ref = f"{alias}.{FIELD_CODES[field]}{number}"
                    node = by_line.get(line_number)
                    units[ref] = {"ref": ref, "source_id": sid, "field": field,
                        "start": offset + start, "end": offset + start + len(piece),
                        "text": piece, "line": line_number,
                        "control_id": node["id"] if node and start == 0 else None,
                        "node_start": node["start"] if node else None}
                    refs.append(ref)
                offset += len(raw)
            fields[field] = {"refs": refs, "chars": len(text),
                             "sha256": hashlib.sha256(text.encode()).hexdigest()}
        sources[sid] = {"alias": alias, "fields": fields}
    return {"version": VERSION, "sources": sources, "aliases": aliases, "units": units}


def resolve(ref: Any, catalog: dict[str, Any], index: dict[str, Any]) -> dict[str, Any] | None:
    if not isinstance(ref, str) or ref not in index["units"]:
        return None
    unit = index["units"][ref]
    source = catalog["sources"][unit["source_id"]]
    text = source[unit["field"]]
    quote = text[unit["start"]:unit["end"]]
    source_hash = hashlib.sha256(text.encode()).hexdigest()
    if (quote != unit["text"] or not quote.strip()
            or source_hash != index["sources"][unit["source_id"]]["fields"][unit["field"]]["sha256"]):
        raise ValueError("source_changed_after_reference_index")
    return {"ref": ref, "source_id": unit["source_id"], "field": unit["field"],
        "quote": quote, "start": unit["start"], "end": unit["end"],
        "line": unit["line"], "control_id": unit["control_id"],
        "quote_sha256": hashlib.sha256(quote.encode()).hexdigest(), "source_sha256": source_hash}


def render_refs(refs: list[str], index: dict[str, Any]) -> str:
    return "\n".join(f"[{ref}] {index['units'][ref]['text']}" for ref in refs)


def _annotate_memory(value: str, annotation: str, catalog: dict[str, Any], index: dict[str, Any]) -> str:
    match = re.search(r"\[SOURCE ([^ :]+:\d+):", annotation)
    if match and match.group(1) in index["sources"]:
        sid = match.group(1)
        parsed = original.STATE_RE.match(value)
        if parsed:
            fields = index["sources"][sid]["fields"]
            return (annotation + "\n" + value.splitlines()[0]
                + "\n- URL:\n" + render_refs(fields["url"]["refs"], index)
                + "\n- Stored action (alignment remains unknown):\n" + render_refs(fields["action"]["refs"], index)
                + "\n- AXTree (reference markers added; source text retained):\n"
                + render_refs(fields["observation"]["refs"], index))
    span = original.SPAN_RE.match(value)
    if span:
        sid = span.group(1) + ":task"
        goal = re.search(r"\nGoal\n- ([\s\S]*?)\n\nStart URL\n", value)
        if goal and sid in index["sources"]:
            numbered = render_refs(index["sources"][sid]["fields"]["task"]["refs"], index)
            value = value[:goal.start(1)] + numbered + value[goal.end(1):]
    return (annotation + "\n" if annotation else "") + value


def annotated_messages(prompt: dict[str, Any], catalog: dict[str, Any], index: dict[str, Any]) -> tuple[list, list]:
    """Add IDs to saved source text; preserve question, analysis and image order."""
    messages = copy.deepcopy(prompt["messages"])
    expected = Counter(item["value"] for item in prompt["memory_context"] if item.get("type") == "text")
    replacements: dict[str, deque[str]] = defaultdict(deque)
    for position, item in enumerate(prompt["memory_context"]):
        if item.get("type") == "text":
            replacements[item["value"]].append(_annotate_memory(item["value"],
                catalog.get("annotations", {}).get(position, ""), catalog, index))
    for message in messages:
        if message.get("role") != "user" or not isinstance(message.get("content"), list):
            continue
        for part in message["content"]:
            value = part.get("text") if part.get("type") == "text" else None
            if isinstance(value, str) and expected[value] > 0:
                expected[value] -= 1
                part["text"] = replacements[value].popleft()
    if any(expected.values()):
        raise ValueError("saved_messages_do_not_match_memory")
    archived = [m for m in messages if m.get("role") in {"system", "developer"}]
    return [m for m in messages if m.get("role") not in {"system", "developer"}], archived


def source_directory(catalog: dict[str, Any], index: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"source": item["alias"], "source_id": sid, "kind": catalog["sources"][sid]["kind"],
        "fields": {field: {"first_ref": info["refs"][0] if info["refs"] else None,
                           "last_ref": info["refs"][-1] if info["refs"] else None,
                           "source_chars": info["chars"], "sha256": info["sha256"]}
                   for field, info in item["fields"].items()},
        "original_snapshot_complete": catalog["sources"][sid].get("complete_saved_text", False)}
        for sid, item in index["sources"].items()]


def _lookup_selection(target: str, catalog: dict[str, Any], index: dict[str, Any], question: str) -> tuple[str, list[str], bool]:
    if target in index["aliases"]:
        sid = index["aliases"][target]
        field = "observation" if catalog["sources"][sid]["kind"] == "state" else "task"
        refs = index["sources"][sid]["fields"][field]["refs"]
        # Put relevant saved controls/paragraphs first without losing source identity.
        terms = set(re.findall(r"[A-Za-z][A-Za-z_-]{3,}", question.casefold())) - {
            "what", "which", "with", "that", "this", "from", "have", "your", "answer", "servicenow", "portal"}
        ranked = sorted(enumerate(refs), key=lambda pair: (
            -sum(term in index["units"][pair[1]]["text"].casefold() for term in terms), pair[0]))
        chosen = []
        for position, ref in ranked:
            for nearby in refs[max(0, position - 2):position + 3]:
                if nearby not in chosen:
                    chosen.append(nearby)
        return sid, chosen, False
    unit = index["units"][target]
    sid, field = unit["source_id"], unit["field"]
    all_refs = index["sources"][sid]["fields"][field]["refs"]
    position = all_refs.index(target)
    selected = set(all_refs[max(0, position - 2):position + 4])
    if field == "observation":
        nodes = tree_nodes(catalog["sources"][sid][field])[1]
        node = next((n for n in nodes if n["start"] == unit["node_start"]), None)
        if node:
            relevant_lines = set(range(max(0, node["start"] - 2), node["end"]))
            parent = node["parent"]
            while parent is not None:
                relevant_lines.add(nodes[parent]["start"])
                parent = nodes[parent]["parent"]
            selected.update(ref for ref in all_refs if index["units"][ref]["line"] - 1 in relevant_lines)
    # The requested unit has priority; then nearby/ancestor context in source order.
    refs = [target] + [ref for ref in all_refs if ref in selected and ref != target]
    return sid, refs, len(selected) < len(all_refs)


def _fair_allocations(lengths: list[int], budget: int) -> list[int]:
    allocations = [0] * len(lengths)
    pending = {i for i, length in enumerate(lengths) if length}
    while pending and budget:
        share = max(1, budget // len(pending))
        for i in sorted(pending):
            amount = min(share, lengths[i] - allocations[i], budget)
            allocations[i] += amount
            budget -= amount
            if allocations[i] == lengths[i]:
                pending.remove(i)
            if not budget:
                break
    return allocations


def lookup_evidence(targets: list[str], catalog: dict[str, Any], index: dict[str, Any], *,
                    question: str = "", max_chars: int = 24000) -> dict[str, Any]:
    """One fair batch. Budget exhaustion is never represented as an empty source."""
    if (not isinstance(targets, list) or not 1 <= len(targets) <= 4
            or type(max_chars) is not int or not 1 <= max_chars <= 24000):
        raise ValueError("invalid_lookup_budget")
    if any(not isinstance(t, str) or t not in index["units"] and t not in index["aliases"] for t in targets):
        raise ValueError("unknown_lookup_reference")
    if len(set(targets)) != len(targets):
        raise ValueError("duplicate_lookup_target")
    selections = [_lookup_selection(target, catalog, index, question) for target in targets]
    rendered = [render_refs(refs, index) for _, refs, _ in selections]
    shares = _fair_allocations([len(text) for text in rendered], max_chars)
    results = []
    for target, (sid, refs, focused), text, share in zip(targets, selections, rendered, shares):
        field = index["units"][refs[0]]["field"] if refs else ("observation" if catalog["sources"][sid]["kind"] == "state" else "task")
        original_text = catalog["sources"][sid][field]
        kept = text[:share]
        truncated = share < len(text)
        results.append({"target": target, "source_id": sid, "field": field,
            "original_chars": len(original_text), "source_nonempty": bool(original_text.strip()),
            "returned_chars": len(kept), "budget_allocation": share,
            "truncated_for_budget": truncated,
            "truncation_reason": "budget_exhausted" if truncated and not kept else "character_budget" if truncated else None,
            "focused_excerpt": focused,
            "complete_saved_scope": bool(catalog["sources"][sid].get("complete_saved_text")) and not truncated and not focused,
            "original_snapshot_complete": catalog["sources"][sid].get("complete_saved_text", False),
            "source_sha256": hashlib.sha256(original_text.encode()).hexdigest(), "text": kept})
    return {"results": results, "scope": "original_saved_memory_only", "budget_chars": max_chars,
        "remaining_char_budget": max_chars - sum(len(r["text"]) for r in results),
        "additional_lookup_batches_allowed": 0,
        "note": "Empty or partial returned text may reflect the display budget. Check source_nonempty and original_chars. "
                "The original sources remain in the initial messages. Missing properties stay unknown."}


def repair_targets(value: Any, index: dict[str, Any], issues: list[dict[str, Any]]) -> list[str]:
    """Prefer evidence for faulty checks, with at least one slot per cited source."""
    if not isinstance(value, dict):
        return []
    checks = value.get("checks")
    checks = checks if isinstance(checks, list) else []
    faulty = {issue["check_id"] for issue in issues
              if isinstance(issue, dict) and isinstance(issue.get("check_id"), str)}
    valid_checks = [c for c in checks if isinstance(c, dict) and isinstance(c.get("id"), str)]
    ordered = [c for c in valid_checks if c["id"] in faulty]
    ordered += [c for c in valid_checks if c["id"] not in faulty]
    selected, sources = [], set()
    for check in ordered:
        refs = check.get("refs", [])
        for ref in refs if isinstance(refs, list) else []:
            if not isinstance(ref, str):
                continue
            alias = ref.split(".", 1)[0]
            sid = index["aliases"].get(alias)
            if sid is None or sid in sources:
                continue
            selected.append(ref if ref in index["units"] else alias)
            sources.add(sid)
            if len(selected) == 4:
                return selected
    return selected
