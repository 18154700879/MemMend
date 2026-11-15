"""On-demand local search and inspection for the unchanged semantic Top-10.

This module is also copied into the retrieval sandbox as search_evidence.py.
It uses recorded observations/actions and task specifications, never evaluation
labels, answers, thoughts, outcome metadata, or additional model requests.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
from typing import Any

if __package__:
    from .action_timing import resolve_action_alignment, transition_action
else:
    from action_timing import resolve_action_alignment, transition_action


VERSION = 1
WORKFLOW_INSTRUCTIONS = """

# Focused search within the semantic Top-10

The original shortlist, full haystack, final span schema, and 20-state budget
still apply. Use the following local tools to resolve missing evidence:

- `python scripts/search_evidence.py` searches the question STEM within Top-10.
  Results are navigation hints, not evidence. It ignores multiple-choice options
  for this default search only; still evaluate every option against sources.
- `python scripts/search_evidence.py --query 'exact subject or field'` performs
  a separate focused search. For a comparison, search each named side separately.
- `python scripts/search_evidence.py --trajectory ID --state N --label 'label'`
  shows a matching recorded control, its associated label and all children,
  with ancestor scopes. Inspect `matches` and use `--match-index N` when the
  same label occurs on the background page and inside a dialog. Read subsequent
  `--offset` pages whenever `has_more` is true. Never infer absence from one page.
- Omit `--label` to page through the ENTIRE original AXTree of one state.
  Use `--task --trajectory ID` for the full recorded task specification.
- `python scripts/search_evidence.py --timeline --trajectory ID` lists local
  actions in order and resolves each target only against the before observation.
  Continue with `--offset` using `next_offset`. Unknown timing remains unknown.
- If Top-10 misses the exact entity or workflow, explicitly search another
  `--trajectory ID`, or use `--all-trajectories --query 'specific subject'`.

Verify each requested property separately: name, value, required status,
prepopulation, editability, scope, and whether the observation precedes or
follows the relevant action. A visible or blank field does not establish that
it is mandatory. A source must substantiate every property you assert.
For procedural questions, distinguish the recorded task specification from
observed execution. Match the asked workflow before inspecting its ordered
actions; do not substitute a familiar generic workflow. For a failure scenario,
inspect the reported state and the relevant transition before proposing a fix.
Read the question image when supplied; textual similarity alone cannot align it.

Keep Support Analysis short and source-bound. Cite trajectory/state and exact
observed wording for factual claims. Explain a contradicted premise only when
the source supports that contradiction; otherwise identify the specific gap.
Tool excerpts and task requests do not certify complete UI behavior. The final
Reader receives the original Agent-selected spans, not these search results.
"""

SAVE_INSTRUCTIONS = """

Use the available save_memory tool to write memory_module_output.json. This
specific output mechanism takes precedence over the generic apply_patch editing
instruction for that file. Save a small valid source-backed result as soon as
useful evidence is found, then update it if further inspection changes it.
Keep the original output schema and at most 20 inclusive source states. If no
useful evidence is found, save an explicit empty-span result with the gap stated.
"""

STOP_WORDS = set("a an and are as at be been by can could do does for from has have how i in into is it its me my of on or our please should that the their them there these this to us was we were what when where which who why will with would you your working using answer final format select one put mark".split())
TOKEN_RE = re.compile(r"[^\W_]+(?:[-_][^\W_]+)*|>=|<=|==|!=", re.UNICODE)
NODE_RE = re.compile(r"^\s*(?:\[([A-Za-z0-9_-]+)\]\s*)?([A-Za-z][A-Za-z ]*?)(?=\s+['\"]|,|$)")
QUOTED_RE = re.compile(r"'(?:\\.|[^'\\])*'|\"(?:\\.|[^\"\\])*\"")
CONTROL_ROLES = {"textbox", "searchbox", "combobox", "button", "checkbox", "radio", "switch", "slider", "spinbutton", "listbox", "option", "link"}
TERMINAL_ACTIONS = {"send_msg_to_user", "send_message", "report_infeasible", "finish"}


def question_stem(text: str) -> str:
    options = list(re.finditer(r"(?m)^\s*[A-Z][.)]\s+\S", text))
    if len(options) >= 2:
        text = text[:options[0].start()]
    return re.split(r"(?im)^\s*(?:put|mark|give) your final answer\b", text)[0].strip()


def tokens(text: str) -> list[str]:
    return [word for word in TOKEN_RE.findall(text.casefold()) if len(word) > 1 and word not in STOP_WORDS]


def quoted_phrases(text: str) -> list[str]:
    matches = re.finditer(r"`([^`\n]+)`|\"([^\"\n]+)\"|(?<!\w)'([^'\n]+)'(?!\w)", text)
    return list(dict.fromkeys(next(group for group in match.groups() if group).casefold()
                             for match in matches if 1 < len(next(group for group in match.groups() if group)) <= 100))


def browser_action(value: Any) -> str:
    value = str(value or "")
    try:
        call = ast.parse(value, mode="eval").body
        name = (call.func.id if isinstance(call.func, ast.Name) else call.func.attr if isinstance(call.func, ast.Attribute) else None) if isinstance(call, ast.Call) else None
        if name in TERMINAL_ACTIONS:
            return ""
    except SyntaxError:
        pass
    return value


def action_targets(action: str, before_tree: str) -> list[dict[str, Any]]:
    """Resolve only locally present IDs; never borrow a later/earlier page's ID."""
    try:
        call = ast.parse(action, mode="eval").body
    except SyntaxError:
        return []
    if not isinstance(call, ast.Call):
        return []
    name = call.func.id if isinstance(call.func, ast.Name) else call.func.attr if isinstance(call.func, ast.Attribute) else None
    count = 2 if name == "drag_and_drop" else 1
    ids = {arg.value for arg in call.args[:count] if isinstance(arg, ast.Constant) and isinstance(arg.value, str)}
    result = []
    for number, line in enumerate(before_tree.splitlines(), 1):
        match = re.match(r"^\s*\[([A-Za-z0-9_-]+)\]\s+", line)
        if match and match.group(1) in ids:
            result.append({"line": number, "text": line[:800], "preview_truncated": len(line) > 800})
    return result


def _page(text: str, offset: int, chars: int) -> dict[str, Any]:
    if offset < 0 or not 1 <= chars <= 12000 or offset > len(text):
        raise ValueError("Invalid character page; chars must be 1..12000")
    end = min(len(text), offset + chars)
    return {"text": text[offset:end], "start_char": offset, "end_char": end, "total_chars": len(text),
            "has_more": end < len(text), "next_offset": end if end < len(text) else None,
            "complete_in_this_page": offset == 0 and end == len(text),
            "sha256": hashlib.sha256(text.encode()).hexdigest()}


def tree_nodes(text: str) -> tuple[list[str], list[dict[str, Any]]]:
    lines = text.splitlines(keepends=True)
    nodes, stack = [], []
    for index, line in enumerate(lines):
        if not line.strip():
            continue
        indent = len(line.expandtabs(8)) - len(line.expandtabs(8).lstrip())
        while stack and nodes[stack[-1]]["indent"] >= indent:
            nodes[stack.pop()]["end"] = index
        match = NODE_RE.match(line.rstrip())
        quoted = QUOTED_RE.search(line[match.end():]) if match else None
        try:
            name = ast.literal_eval(quoted.group()) if quoted else ""
        except (ValueError, SyntaxError):
            name = ""
        nodes.append({"start": index, "end": len(lines), "indent": indent,
                      "parent": stack[-1] if stack else None, "role": match.group(2) if match else "",
                      "id": match.group(1) if match else None, "name": name})
        stack.append(len(nodes) - 1)
    return lines, nodes


def inspect_state(trajectory: dict[str, Any], position: int, *, label: str | None = None,
                  match_index: int = 0, offset: int = 0, chars: int = 8000) -> dict[str, Any]:
    states = trajectory["states"]
    if not 0 <= position < len(states):
        raise ValueError("State must be a canonical zero-based list position")
    state = states[position]
    tree = str(state.get("text") or "")
    result = {"trajectory_id": trajectory["id"], "state_position": position, "url": state.get("url"),
              "screenshot": state.get("screenshot"), "source_already_truncated": "[truncated]" in tree,
              "scope_note": "Recorded text only; pagination, hidden/closed controls and source truncation do not establish absence."}
    if label is None:
        return {**result, "observation": _page(tree, offset, chars)}
    if not label.strip():
        raise ValueError("Label must not be empty")
    lines, nodes = tree_nodes(tree)
    matched = [i for i, node in enumerate(nodes) if node["role"] in CONTROL_ROLES
               and label.casefold() in node["name"].casefold()]

    def ancestors(node: dict[str, Any]) -> list[dict[str, Any]]:
        path = []
        parent = node["parent"]
        while parent is not None:
            value = nodes[parent]
            raw = lines[value["start"]].rstrip("\r\n")
            path.append({"line": value["start"] + 1, "text": raw[:600], "preview_truncated": len(raw) > 600})
            parent = value["parent"]
        return list(reversed(path))

    result["match_count"] = len(matched)
    result["match_policy"] = "Literal substring of accessible name; inspect the full name and ancestors for exact scope."
    if not matched:
        return {**result, "matches": [], "match_list_has_more": False, "next_match_index": None}
    if not 0 <= match_index < len(matched):
        raise ValueError("match-index is outside the matching controls")
    match_start = match_index // 30 * 30
    match_end = min(len(matched), match_start + 30)
    result["matches"] = [{"match_index": rank, "line": nodes[i]["start"] + 1, "id": nodes[i]["id"],
                           "role": nodes[i]["role"], "name": nodes[i]["name"][:200]}
                          for rank, i in enumerate(matched[match_start:match_end], match_start)]
    result["match_list_has_more"] = match_end < len(matched)
    result["next_match_index"] = match_end if match_end < len(matched) else None
    selected_index = matched[match_index]
    node = nodes[selected_index]
    start = node["start"]
    # ServiceNow-style label blocks precede a sibling control. Include a label
    # only if it explicitly names this control; never borrow another field's note.
    preceding = [other for other in nodes[:selected_index] if other["parent"] == node["parent"]]
    if preceding:
        previous = preceding[-1]
        # Compare complete names, not the user's possibly shorter search string.
        # Ignore decorative characters for association only; retain the raw
        # source and never assign any glyph a required/optional meaning.
        def name_words(name: str) -> list[str]:
            return re.findall(r"[^\W_]+", name.casefold())
        selected_name = name_words(node["name"])
        label_names = [name_words(other["name"]) for other in nodes[:selected_index]
                       if previous["start"] <= other["start"] < previous["end"]
                       and other["role"] in {"LabelText", "StaticText"}]
        if (previous["role"] == "LabelText" and selected_name and selected_name in label_names
                and not "".join(lines[previous["end"]:start]).strip()):
            start = previous["start"]
    body = "".join(lines[start:node["end"]])
    return {**result, "selected_match_index": match_index, "ancestors": ancestors(node),
            "source_line_start": start + 1, "source_line_end": node["end"],
            "control": _page(body, offset, chars)}


def timeline(trajectory: dict[str, Any], *, offset: int = 0, limit: int = 12) -> dict[str, Any]:
    states = trajectory["states"]
    alignment = resolve_action_alignment(trajectory)
    total = len(states) - 1 if alignment != "unknown" else len(states)
    if not 0 <= offset <= total or not 1 <= limit <= 20:
        raise ValueError("Invalid timeline page")
    result = []
    for index in range(offset, min(total, offset + limit)):
        if alignment == "unknown":
            action, stored = browser_action(states[index].get("action")), index
            entry = {"stored_at": stored, "action": action[:600], "action_preview_truncated": len(action) > 600,
                     "timing": "unknown", "targets": []}
        else:
            action, stored = transition_action(trajectory, index, alignment)
            action = browser_action(action)
            entry = {"before_state": index, "after_state": index + 1, "stored_at": stored,
                     "action": action[:600], "action_preview_truncated": len(action) > 600,
                     "targets": action_targets(action, str(states[index].get("text") or "")),
                     "url_changed": states[index].get("url") != states[index + 1].get("url"),
                     "observation_text_changed": states[index].get("text") != states[index + 1].get("text")}
        result.append(entry)
    end = min(total, offset + limit)
    return {"trajectory_id": trajectory["id"], "action_alignment": alignment, "entries": result,
            "total_positions": total, "has_more": end < total, "next_offset": end if end < total else None,
            "note": "Text/URL change is not proof of success or a causal effect. Inspect both observations. Task intent and observed execution differ."}


def search_states(query: str, trajectories: list[dict[str, Any]], *, limit: int = 8) -> dict[str, Any]:
    if not 1 <= limit <= 12:
        raise ValueError("Search limit must be 1..12")
    query_terms = list(dict.fromkeys(tokens(query)))[:80]
    phrases = quoted_phrases(query)
    docs = []
    for trajectory in trajectories:
        for position, state in enumerate(trajectory["states"]):
            tree = str(state.get("text") or "")
            action = browser_action(state.get("action"))
            text = tree + "\n" + str(state.get("url") or "") + "\n" + action
            counts = Counter(tokens(text))
            docs.append((trajectory, position, tree, text, counts, sum(counts.values())))
    count = len(docs)
    average = sum(doc[5] for doc in docs) / count if count else 1
    weights = {term: math.log(1 + (count - sum(term in doc[4] for doc in docs) + .5)
                             / (sum(term in doc[4] for doc in docs) + .5)) for term in query_terms}
    ranked = []
    for trajectory, position, tree, text, counts, length in docs:
        terms = [term for term in query_terms if term in counts]
        hits = [phrase for phrase in phrases if phrase in text.casefold()]
        goal_terms = set(tokens(str(trajectory.get("goal") or "")))
        goal_hits = [term for term in query_terms if term in goal_terms]
        if not terms and not hits and not goal_hits:
            continue
        score = sum(weights[term] * counts[term] * 2.2 / (counts[term] + 1.2 * (.25 + .75 * length / max(1, average))) for term in terms)
        score += .25 * sum(weights[term] for term in goal_hits) + 2 * len(hits)
        # Repeated identical observations are navigation duplicates. Do not
        # merge different URLs or trajectories, including comparison sides.
        fingerprint = (trajectory["id"], trajectory["states"][position].get("url"), hashlib.sha256(tree.encode()).hexdigest())
        ranked.append((score, trajectory, position, tree, terms, hits, fingerprint, goal_hits))
    ranked.sort(key=lambda value: -value[0])  # stable tie order follows the original Top-10
    results, seen, per_trajectory = [], set(), Counter()
    for score, trajectory, position, tree, terms, phrases_hit, fingerprint, goal_hits in ranked:
        tid = trajectory["id"]
        if fingerprint in seen or per_trajectory[tid] >= 2:
            continue
        seen.add(fingerprint)
        per_trajectory[tid] += 1
        line_hits = []
        for number, line in enumerate(tree.splitlines(), 1):
            line_score = sum(weights[term] for term in set(terms).intersection(tokens(line)))
            line_score += 3 * sum(phrase in line.casefold() for phrase in phrases_hit)
            if line_score:
                line_hits.append((line_score, number, line))
        line_hits.sort(key=lambda hit: -hit[0])
        excerpts = [{"line": number, "text": line[:500], "preview_truncated": len(line) > 500}
                    for _, number, line in sorted(line_hits[:3], key=lambda hit: hit[1])]
        state = trajectory["states"][position]
        results.append({"trajectory_id": tid, "state_position": position, "navigation_score": round(score, 6),
                        "url": str(state.get("url") or "")[:350], "matched_terms": terms,
                        "matched_phrases": phrases_hit, "task_specification_matches": goal_hits, "excerpts": excerpts,
                        "inspect_span": [max(0, position - 1), min(len(trajectory["states"]) - 1, position + 1)]})
        if len(results) == limit:
            break
    return {"query": query, "trajectory_ids": [t["id"] for t in trajectories], "states_searched": count,
            "results": results, "note": "Navigation only. Scores/excerpts and lack of matches cannot establish a fact or absence. Verify original states and exact scope."}


def load_trajectory(root: Path, tid: str) -> dict[str, Any]:
    if not re.fullmatch(r"[A-Za-z0-9_-]+", tid):
        raise ValueError("Invalid trajectory ID")
    data = json.loads((root / tid / "trajectory.json").read_text(encoding="utf-8"))
    if not isinstance(data, dict) or data.get("id") != tid or not isinstance(data.get("states"), list):
        raise ValueError("Invalid recorded trajectory")
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query")
    parser.add_argument("--trajectory", action="append")
    parser.add_argument("--all-trajectories", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--state", type=int)
    modes.add_argument("--timeline", action="store_true")
    modes.add_argument("--task", action="store_true")
    parser.add_argument("--label")
    parser.add_argument("--match-index", type=int, default=0)
    parser.add_argument("--offset", type=int, default=0, help="Character offset for text; position offset for timeline")
    parser.add_argument("--chars", type=int, default=8000)
    parser.add_argument("--limit", type=int, default=8)
    args = parser.parse_args()
    root = Path("trajectories")
    if args.all_trajectories and args.trajectory:
        parser.error("Choose explicit trajectories or --all-trajectories")
    if args.label is not None and args.state is None:
        parser.error("--label requires --state")
    inspecting = args.state is not None or args.timeline or args.task
    if inspecting and (not args.trajectory or len(args.trajectory) != 1):
        parser.error("Inspection requires exactly one --trajectory")
    if args.trajectory:
        ids, scope = list(dict.fromkeys(args.trajectory)), "explicit_trajectories"
    elif args.all_trajectories:
        ids, scope = sorted(path.parent.name for path in root.glob("*/trajectory.json")), "full_current_haystack"
    else:
        hints = json.loads(Path("retrieval_hints.json").read_text(encoding="utf-8"))
        if hints.get("status") != "ok" or hints.get("mode") != "semantic_top10":
            parser.error("Top-10 hints unavailable; use explicit --trajectory or --all-trajectories")
        ids = [item["trajectory_id"] for item in hints["candidate_trajectories"]]
        scope = "original_semantic_top10"
    trajectories = [load_trajectory(root, tid) for tid in ids]
    if args.state is not None:
        result = inspect_state(trajectories[0], args.state, label=args.label, match_index=args.match_index, offset=args.offset, chars=args.chars)
    elif args.timeline:
        result = timeline(trajectories[0], offset=args.offset, limit=args.limit)
    elif args.task:
        result = {"trajectory_id": ids[0], "task_specification": _page(str(trajectories[0].get("goal") or ""), args.offset, args.chars),
                  "note": "Recorded task specification, not evidence that it was executed successfully."}
    else:
        question = json.loads(Path("question.json").read_text(encoding="utf-8"))["question"] if args.query is None else args.query
        if isinstance(question, dict):
            question = question.get("text")
        if not isinstance(question, str):
            parser.error("question text must be a string")
        result = search_states(question_stem(question) if args.query is None else question, trajectories, limit=args.limit)
        result["query_source"] = "question_stem" if args.query is None else "explicit_query"
    print(json.dumps({"schema_version": VERSION, "search_scope": scope, **result}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
