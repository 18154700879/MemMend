"""B ablation: complete AXTree units from a fixed trajectory shortlist.

This module has no model calls and consumes only questions and recorded states.
An intact recorded subtree is not a claim that an entire UI/database was observed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
import re
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from .action_timing import resolve_action_alignment, transition_action


VERSION = 1
PROTOCOL = """# Complete recorded evidence
Answer the question using the following source observations. Each unit has its own
page/widget scope; do not combine options or properties of different controls,
forms, list filters, dialogs, records, or sites. Similarity is not confidence.
Units preserve whole recorded subtrees or explicitly named property projections.
Other units/states may be omitted. An intact subtree alone does not prove that
all possible items were loaded: check expansion, filters, pagination, counts,
and the question's scope before drawing an absence conclusion. A complete
observed header sequence can establish adjacency within that table. A complete
bounded option set can establish that an alleged extra option is absent there.
Event units preserve every recorded action between their endpoint observations;
they need not cover a whole workflow. An action is not proof of its success.
Decide whether the evidence supports the question, contradicts its premise, or
is insufficient. Explain a specific evidenced premise error in \\boxed{...};
otherwise answer in the required boxed format, or use \\boxed{UNKNOWN} when
evidence is insufficient. Task goals and agent thoughts are not observations.
"""

STOP = set("i am working with our the a an in on of to for and or is are was were "
           "it its that this these those what which how many do does did there "
           "have has be been as at by from my your you we when then than into "
           "question answer final mark boxed should one more short phrases "
           "please english service now servicenow portal environment company".split())
CONTROL_ROLES = {"textbox", "combobox", "checkbox", "radio", "switch", "spinbutton",
                 "button", "link", "slider", "searchbox"}
CONTAINER_ROLES = {"listbox", "menu", "dialog", "alertdialog", "radiogroup", "fieldset"}
CONTEXT_ROLES = {"rootwebarea", "iframe", "form", "region", "dialog", "alertdialog",
                 "fieldset", "group", "table", "grid", "listbox", "menu"}
CHROME_ROLES = {"navigation", "banner", "contentinfo", "complementary"}
LINE_RE = re.compile(r"^\s*(?:\[([^\]]+)\]\s*)?([A-Za-z][\w-]*)(?:\s+'((?:\\.|[^'])*)')?")
ACTION_ID_RE = re.compile(r"(?:click|fill|clear|press|select_option|check|uncheck|hover)\(\s*['\"]([^'\"]+)['\"]")
TERMINAL_RE = re.compile(r"\b(save|update|submit|confirm|finish|complete|delete|publish|proceed)\b", re.I)
MESSAGE_RE = re.compile(r"\b(error|failed|invalid|denied|required|suggestions? available|no results|success|completed)\b", re.I)


def tokens(text: str) -> set[str]:
    return {t for t in re.findall(r"[\w]+", text.lower().replace("_", " ")) if t not in STOP and len(t) > 1}


def question_hash(query: str) -> str:
    return hashlib.sha256(query.encode("utf-8")).hexdigest()


def page_scope(url: str) -> str:
    """Resolve ServiceNow's encoded /target/ route instead of collapsing to /now/nav."""
    parsed = urlsplit(url)
    decoded = unquote(unquote(parsed.path))
    target = decoded.split("/target/", 1)[-1] if "/target/" in decoded else decoded
    target_parts = urlsplit(target)
    query = parse_qs(target_parts.query or parsed.query)
    record = query.get("sys_id", [""])[0]
    suffix = f"?sys_id={record}" if record else ""
    return f"{parsed.netloc.lower()}/{target_parts.path.lstrip('/')}{suffix}"


@dataclass
class Node:
    line: int
    end: int
    indent: int
    parent: int | None
    role: str
    label: str
    object_id: str


class AXTree:
    def __init__(self, text: str):
        self.lines = text.splitlines()
        self.nodes: list[Node] = []
        self.by_id: dict[str, int] = {}
        stack: list[int] = []
        for line_number, line in enumerate(self.lines):
            if not line.strip():
                continue
            indent = len(line[:len(line) - len(line.lstrip())].expandtabs(4))
            while stack and self.nodes[stack[-1]].indent >= indent:
                self.nodes[stack.pop()].end = line_number
            match = LINE_RE.match(line)
            node = Node(line_number, len(self.lines), indent, stack[-1] if stack else None,
                        match.group(2).lower() if match else "text",
                        (match.group(3) or "") if match else line.strip(),
                        (match.group(1) or "") if match else "")
            index = len(self.nodes)
            self.nodes.append(node)
            if node.object_id:
                self.by_id[node.object_id] = index
            stack.append(index)

    def ancestors(self, index: int) -> list[int]:
        result = []
        parent = self.nodes[index].parent
        while parent is not None:
            result.append(parent)
            parent = self.nodes[parent].parent
        return result

    def content_node(self, index: int) -> bool:
        return not any(self.nodes[i].role in CHROME_ROLES for i in self.ancestors(index))

    def path(self, index: int) -> str:
        indexes = list(reversed(self.ancestors(index))) + [index]
        return " / ".join(self.lines[self.nodes[i].line].strip() for i in indexes
                          if self.nodes[i].role in CONTEXT_ROLES or i == index)

    def projection(self, indexes: list[int]) -> str:
        """Retain complete selected subtrees and their exact ancestor lines."""
        selected: set[int] = set()
        for index in indexes:
            node = self.nodes[index]
            selected.update(range(node.line, node.end))
            selected.update(self.nodes[i].line for i in self.ancestors(index))
        out: list[str] = []
        previous = -1
        for number in sorted(selected):
            if previous >= 0 and number > previous + 1:
                out.append("[Other, non-projected subtrees omitted]")
            out.append(self.lines[number])
            previous = number
        return "\n".join(out)

    def field_root(self, index: int) -> int:
        for parent in self.ancestors(index):
            node = self.nodes[parent]
            if node.role in {"layouttablerow", "row", "fieldset", "group"}:
                return parent
            if node.role in {"form", "table", "grid", "rootwebarea", "dialog"}:
                break
        return index


@dataclass
class Unit:
    trajectory_id: str
    trajectory_rank: int
    states: tuple[int, ...]
    kind: str
    scope: str
    widget: str
    body: str
    source_lines: tuple[tuple[int, int, int], ...]
    terms: set[str]
    score: float = 0.0

    def render(self) -> str:
        source_warning = ("Source contains pre-existing truncation markers; it cannot establish completeness.\n"
                          if "[truncated]" in self.body else "")
        return (f"## {self.kind}\nTrajectory: {self.trajectory_id}\n"
                f"Canonical states: {', '.join(map(str, self.states))}\n"
                f"Page scope: {self.scope}\nWidget path: {self.widget}\n{source_warning}{self.body}")

    def metadata(self) -> dict[str, Any]:
        return {"trajectory_id": self.trajectory_id, "trajectory_rank": self.trajectory_rank,
                "state_positions": list(self.states), "kind": self.kind, "scope": self.scope,
                "widget_path": self.widget, "score": self.score,
                "source_line_ranges": [list(row) for row in self.source_lines],
                "source_has_truncation_marker": "[truncated]" in self.body,
                "text_sha256": question_hash(self.render()), "chars": len(self.render())}


def state_units(trajectory_id: str, rank: int, position: int, state: dict[str, Any]) -> tuple[list[Unit], AXTree]:
    raw_text = state.get("text") or ""
    tree = AXTree(raw_text)
    url = state.get("url") or ""
    scope = page_scope(url)
    units: list[Unit] = []
    emitted: set[tuple[str, tuple[int, ...]]] = set()

    def emit(kind: str, indexes: list[int], label: str) -> None:
        indexes = sorted(set(indexes))
        if not indexes or (kind, tuple(indexes)) in emitted:
            return
        emitted.add((kind, tuple(indexes)))
        text = tree.projection(indexes)
        body = f"URL: {url}\nProjection: {label}\n{text}"
        units.append(Unit(trajectory_id, rank, (position,), kind, scope,
                          tree.path(indexes[0]), body,
                          tuple((position, tree.nodes[i].line, tree.nodes[i].end - 1) for i in indexes),
                          tokens(body + " " + scope)))

    headers: dict[int | None, list[int]] = {}
    schemas: dict[int, list[int]] = {}
    for index, node in enumerate(tree.nodes):
        if not tree.content_node(index):
            continue
        ancestors = tree.ancestors(index)
        if node.role in CONTAINER_ROLES:
            emit("widget", [index], "complete recorded widget subtree")
        if node.role == "columnheader":
            owner = next((i for i in ancestors if tree.nodes[i].role in {"table", "grid"}), None)
            headers.setdefault(owner, []).append(index)
        if node.role in CONTROL_ROLES:
            root = tree.field_root(index)
            emit("field", [root], "complete recorded field/control subtree, including its local siblings when grouped")
            owner = next((i for i in ancestors if tree.nodes[i].role in {"form", "dialog", "rootwebarea"}), index)
            schemas.setdefault(owner, []).append(root)
        if node.role in {"row", "layouttablerow", "alert", "status"}:
            emit("row_or_message", [index], "complete recorded row/message subtree")
        if node.role == "statictext" and MESSAGE_RE.search(tree.lines[node.line]):
            emit("message", [index], "complete recorded message subtree")
    for owner, indexes in headers.items():
        label = ("ALL recorded columnheader subtrees in source order within this table; data rows excluded"
                 if owner is not None else "Recorded columnheaders without an enclosing table; table scope/completeness UNKNOWN")
        emit("table_headers", indexes, label)
    for owner, indexes in schemas.items():
        label = ("ALL recorded content controls in this form/root (navigation chrome excluded); not all page text"
                 if tree.nodes[owner].role in {"form", "dialog", "rootwebarea"}
                 else "Recorded local control; enclosing form scope/completeness UNKNOWN")
        emit("form_controls", indexes, label)
    if not units and raw_text.strip():
        emit("observation", [i for i, n in enumerate(tree.nodes) if n.parent is None], "complete recorded observation")
    return units, tree


def _local_score(unit: Unit, query_terms: set[str], weights: dict[str, float], query: str) -> float:
    overlap = query_terms & unit.terms
    if not overlap:
        return 0.0
    score = sum(weights[t] for t in overlap) / max(sum(weights.values()), 1.0)
    if unit.kind == "table_headers" and re.search(r"column|header|between", query, re.I):
        score += 0.25
    if unit.kind == "widget" and re.search(r"option|checkbox|dialog|dropdown|menu", query, re.I):
        score += 0.15
    if unit.kind == "form_controls" and re.search(r"mandatory|required|forms?", query, re.I):
        score += 0.10
    # Page identity is a ranking feature, never an inferred fact about the answer.
    if re.search(r"\bform\b", query, re.I) and "_list.do" in unit.scope.lower() and not re.search(r"\blist\b|filter", query, re.I):
        score *= 0.55
    for phrase in re.findall(r"[`\"]([^`\"]{2,100})[`\"]", query):
        if phrase.lower() in unit.body.lower():
            score += 0.08
    return score


def build_packet(*, query: str, trajectories: list[dict[str, Any]], max_items: int = 24,
                 max_unit_chars: int = 60000, max_total_chars: int = 200000,
                 max_states: int = 20, max_event_steps: int = 6,
                 action_alignment: str = "outgoing") -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Local ranking only; every candidate comes from the supplied ordered Top-10."""
    if any(not isinstance(v, int) or isinstance(v, bool) or v <= 0
           for v in [max_items, max_unit_chars, max_total_chars, max_states, max_event_steps]):
        raise ValueError("Complete-evidence budgets must be positive integers")
    if len(PROTOCOL) >= max_total_chars:
        raise ValueError("Complete-evidence budget cannot fit the protocol")
    query_terms = tokens(query)
    all_units: list[Unit] = []
    states_by_trajectory: dict[str, list[tuple[list[Unit], AXTree]]] = {}
    for rank, trajectory in enumerate(trajectories, 1):
        trajectory_id = trajectory["id"]
        views = []
        for position, state in enumerate(trajectory["states"]):
            units, tree = state_units(trajectory_id, rank, position, state)
            views.append((units, tree))
            all_units.extend(units)
        states_by_trajectory[trajectory_id] = views
    weights = {t: math.log(1 + len(all_units) / (1 + sum(t in u.terms for u in all_units))) + 1
               for t in query_terms}
    for unit in all_units:
        unit.score = _local_score(unit, query_terms, weights, query)

    # Build event-bounded windows from action targets, retaining each intermediate
    # action and whole observation projections. The default preserves historical
    # B behavior. Evidence-first explicitly resolves the source storage convention.
    want_events = bool(re.search(r"\b(after|before|when|steps?|workflow|process|next|change|changed|happen)\b", query, re.I))
    if want_events:
        for rank, trajectory in enumerate(trajectories, 1):
            tid = trajectory["id"]
            states = trajectory["states"]
            views = states_by_trajectory[tid]
            alignment = resolve_action_alignment(trajectory, action_alignment)
            if alignment == "unknown":
                continue
            for start in range(len(states) - 1):
                units, tree = views[start]
                action, _ = transition_action(trajectory, start, alignment)
                object_ids = ACTION_ID_RE.findall(action)
                anchors = [tree.by_id[o] for o in object_ids if o in tree.by_id]
                if not anchors or not any(u.score > 0 for u in units):
                    continue
                target_text = " ".join(tree.path(i) for i in anchors)
                anchor_terms = tokens(target_text)
                if not (anchor_terms & query_terms) and not TERMINAL_RE.search(target_text):
                    continue
                end = start + 1
                if not TERMINAL_RE.search(target_text):
                    for step in range(start + 1, min(len(states) - 1, start + max_event_steps)):
                        step_tree = views[step][1]
                        step_action, _ = transition_action(trajectory, step, alignment)
                        step_ids = ACTION_ID_RE.findall(step_action)
                        step_targets = " ".join(step_tree.path(step_tree.by_id[o]) for o in step_ids if o in step_tree.by_id)
                        end = step + 1
                        if TERMINAL_RE.search(step_targets) or page_scope(states[step + 1].get("url") or "") != page_scope(states[step].get("url") or ""):
                            break
                blocks: list[str] = []
                source_lines: list[tuple[int, int, int]] = []
                event_terms: set[str] = set()
                for position in range(start, end + 1):
                    local_units, local_tree = views[position]
                    # Whole form/widget/header projections preserve the candidate
                    # sets needed for before/after comparisons; never trim members.
                    options = [u for u in local_units if u.kind in {"form_controls", "widget", "table_headers"}]
                    if not options:
                        options = local_units
                    options = sorted(options, key=lambda u: (-len(u.terms & (query_terms | anchor_terms)), -u.score, u.widget))
                    selected = options[:2]
                    blocks.append(f"Observation at canonical state {position}\n" + "\n\n".join(u.body for u in selected))
                    source_lines.extend(row for u in selected for row in u.source_lines)
                    event_terms.update(t for u in selected for t in u.terms)
                    if position < end:
                        edge_action, stored_at = transition_action(trajectory, position, alignment)
                        label = (f"Recorded action at state {position}, before observation {position + 1}"
                                 if alignment == "outgoing" else
                                 f"Action BETWEEN observations {position} and {position + 1}, stored at state {stored_at}")
                        blocks.append(f"{label}:\n{edge_action or '<none>'}")
                body = "\n\n".join(blocks)
                event = Unit(tid, rank, tuple(range(start, end + 1)), "event", page_scope(states[start].get("url") or ""),
                             target_text, body, tuple(source_lines), event_terms)
                event.score = _local_score(event, query_terms, weights, query) + 0.15
                all_units.append(event)

    ranked = sorted(all_units, key=lambda u: (-u.score, u.trajectory_rank, u.states, u.kind, u.widget))
    context = [{"type": "text", "value": PROTOCOL}]
    selected_units: list[Unit] = []
    selected_states: set[tuple[str, int]] = set()
    seen: set[str] = set()
    total_chars = len(PROTOCOL)
    skipped = {"no_query_match": 0, "duplicate": 0, "unit_budget": 0, "total_budget": 0, "state_budget": 0, "item_budget": 0}
    for unit in ranked:
        if unit.score <= 0:
            skipped["no_query_match"] += 1
            continue
        # Static duplicate controls across repeated states do not buy more evidence.
        fingerprint = question_hash(unit.trajectory_id + unit.scope + unit.kind + unit.body)
        if fingerprint in seen:
            skipped["duplicate"] += 1
            continue
        text = unit.render()
        new_states = {(unit.trajectory_id, s) for s in unit.states}
        if len(text) > max_unit_chars:
            skipped["unit_budget"] += 1
        elif total_chars + len(text) > max_total_chars:
            skipped["total_budget"] += 1
        elif len(selected_states | new_states) > max_states:
            skipped["state_budget"] += 1
        elif len(selected_units) >= max_items:
            skipped["item_budget"] += 1
        else:
            context.append({"type": "text", "value": text})
            total_chars += len(text)
            selected_states.update(new_states)
            selected_units.append(unit)
            seen.add(fingerprint)
    metadata = {"schema_version": VERSION, "status": "used" if selected_units else "no_fitting_evidence",
                "query_sha256": question_hash(query), "candidate_trajectory_ids": [t["id"] for t in trajectories],
                "candidate_unit_count": len(all_units), "selected_unit_count": len(selected_units),
                "selected_state_count": len(selected_states), "total_chars": total_chars,
                "max_items": max_items, "max_unit_chars": max_unit_chars,
                "max_total_chars": max_total_chars, "max_states": max_states, "max_event_steps": max_event_steps,
                "truncated_units": 0, "skipped_units": skipped,
                "selected_units": [u.metadata() for u in selected_units]}
    # No protocol-only memory that could be confused with successful retrieval.
    return (context if selected_units else []), metadata


def replay_candidates(run_dir: str, question_id: str, query: str, haystack_ids: set[str]) -> dict[str, Any]:
    """Reuse the final A attempt's shortlist, independent of answer/score."""
    from pathlib import Path
    if not re.fullmatch(r"[A-Za-z0-9_-]+", question_id):
        raise ValueError("Invalid question ID for candidate replay")
    paths = sorted((Path(run_dir) / "query_traces" / question_id).glob("attempt_*/summary.json"),
                   key=lambda p: int(p.parent.name.split("_", 1)[1]))
    if not paths:
        raise ValueError(f"No baseline attempt summary for {question_id}")
    path = paths[-1]
    summary = json.loads(path.read_text(encoding="utf-8"))
    payload = summary.get("question_payload", {}).get("question")
    baseline_query = payload.get("text") if isinstance(payload, dict) else payload
    if baseline_query != query:
        raise ValueError(f"Baseline question text differs for {question_id}")
    result = summary.get("hybrid_prefilter")
    if not isinstance(result, dict) or result.get("mode") != "semantic_top10" or result.get("status") != "ok":
        raise ValueError("Baseline final attempt must contain a successful semantic_top10 prefilter")
    candidates = result.get("candidate_trajectories", [])
    ids = [c.get("trajectory_id") for c in candidates]
    if len(ids) != min(10, len(haystack_ids)) or len(set(ids)) != len(ids) or not set(ids) <= haystack_ids:
        raise ValueError("Baseline shortlist is not a valid Top-10 of the current haystack")
    if [c.get("rank") for c in candidates] != list(range(1, len(ids) + 1)):
        raise ValueError("Baseline candidate ranks are invalid")
    return {**result, "candidate_replay": {"summary_path": str(path.resolve()),
            "summary_sha256": hashlib.sha256(path.read_bytes()).hexdigest()}}
