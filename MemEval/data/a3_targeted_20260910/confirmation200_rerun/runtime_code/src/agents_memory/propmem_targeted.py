"""Question-only routing for A3 experiments; no labels, answers, or Judge access."""
from __future__ import annotations

from dataclasses import replace
import json
import math
import re
import sqlite3

from agents_memory.propmem import PropMemSystem
from agents_memory.propmem_retrieval import A3_RAW_SESSIONS_ADJACENT_RETRIEVAL

A9_NAME = "a9_routed_inference"
A10_NAME = "a10_routed_list_recall"
A11_NAME = "a11_routed_combined"
TARGETED_VARIANTS = (A9_NAME, A10_NAME, A11_NAME)
TARGETED_CONFIGS = {name: replace(A3_RAW_SESSIONS_ADJACENT_RETRIEVAL, name=name) for name in TARGETED_VARIANTS}
EXTRA_SESSION_LIMIT = 3
EXTRA_EVIDENCE_CHARS = 16000

INFERENCE_RULE = """7. Match the answer form to the question. If it offers alternatives, choose the
best-supported alternative by name, rather than saying yes to both. For a yes/no
question, start with Yes or No and give at most one short reason when needed.
8. For a hypothetical preference, recommendation, or capability, combine the
person's documented interests, constraints and behavior with established general
knowledge. A fitting book, place or activity need not have been explicitly named
in the conversation. Keep the personal premises grounded in the records. Do not
invent a personal event, transaction, endorsement, relationship or past action.
9. Prefer the specific conclusion best supported by the person's evidence over
generic plausible suggestions. Respect negative experiences and stated constraints.
Give a brief direct answer; keep the explanation in reasoning."""

LIST_RULE = """7. This question requests a set, count, or shared attribute. Scan the supplied
sessions for all distinct values of the exact requested relation, including later
mentions. A mention is not necessarily a new event: deduplicate repeated references.
Keep who did what to whom explicit in reasoning. For a shared attribute, check
each named person and return their intersection, not the union of their facts.
8. Answer with the requested items or count, not supporting quotations or related
biography. Preserve source names and meaningful qualifiers. Do not expand a list
with merely plausible items. If the question asks what happened, suggestions and
intentions are not completed events. Retain None when its premise is unsupported."""


def question_route(question: str) -> str | None:
    """A deliberately narrow English router, independent of benchmark categories."""
    q = question.lower().strip().replace("’", "'")
    if re.match(r"^(when\b|how long\b|(?:on |in )?what (?:date|time|year|month|day)\b)", q):
        return None
    if re.search(r"\b(?:(would|could|should)(?:n't)?|might|prefer)\b", q) or " or " in q:
        return "inference"
    if re.match(r"^how many\b", q):
        return "list"
    if re.match(r"^(what|which)\b", q):
        if re.search(r"\b(both|shared|in common)\b", q):
            return "list"
        if re.match(r"^what are\b", q):
            return "list"
        if re.match(r"^(what|which)\s+(?:[\w'-]+\s+){0,3}[a-z]+s\s+(do|does|did|has|have|had|are|were|is|have)\b", q):
            return "list"
        if re.match(r"^which\s+(?:of\s+)?[\w'`-]+(?:\s+[\w'`-]+){0,2}\s+(have|has|are|were)\b", q):
            return "list"
    return None


def route_for_variant(question: str, variant: str) -> str | None:
    route = question_route(question)
    if variant == A9_NAME:
        return route if route == "inference" else None
    if variant == A10_NAME:
        return route if route == "list" else None
    if variant == A11_NAME:
        return route
    raise ValueError(f"Unknown targeted variant: {variant}")


def effective_route(question: str, variant: str, baseline_answer: str | None) -> str | None:
    route = route_for_variant(question, variant)
    # A list-recall intervention must not turn an explicit A3 abstention into a
    # speculative answer. This uses the system's own output, never a reference.
    if route == "list" and (
        baseline_answer is None or re.match(
            r"^(none|unknown|not (?:stated|mentioned|specified|available)|insufficient (?:information|evidence)|no (?:evidence|information))[.!\s]*$",
            baseline_answer.strip(), re.I,
        )
    ):
        return None
    return route


def policy_manifest() -> dict:
    return {
        "router_inputs": ["question text"],
        "untouched_route": "reuse contemporaneous A3 result and Judge to isolate the intervention from sampling noise",
        "list_guard": "Preserve explicit A3 abstentions; list recall uses an initial A3 answer plus a second Reader only for eligible lists",
        "answer_decoder": "v2: preserve strings; join nonempty lists of strings with commas; render numeric and boolean scalars; reject other types",
        "inference_rule": INFERENCE_RULE,
        "list_rule": LIST_RULE,
        "list_recall": {"retriever": "raw-turn SQLite FTS5 BM25 with Porter stemming; OR query excluding stop words and speaker names",
                        "extra_session_limit": EXTRA_SESSION_LIMIT, "extra_evidence_chars": EXTRA_EVIDENCE_CHARS,
                        "source_policy": "retain every A3 source session; add whole sessions in source order"},
    }


_STOP_WORDS = set("what which who whom whose how many kind kinds types are is was were has have had do does did a an the to of for in on at with and or both shared all that this these those they their them he she his her it its from as by been be not other besides".split())


def normalize_answer_value(value):
    """Serialize an already generated answer without changing its factual content."""
    if isinstance(value, str):
        return value
    if isinstance(value, list) and value and all(isinstance(v, str) and v.strip() for v in value):
        return ", ".join(v.strip() for v in value)
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, float)) and math.isfinite(value):
        return str(value)
    return value


def supplement_list_sessions(system: PropMemSystem, question: str, selected):
    """Add raw-source sessions using lexical hits; never remove A3 evidence."""
    names = {token for name in system.entity_names for token in re.findall(r"\w+", name.lower())}
    tokens = [t for t in re.findall(r"[a-z0-9]+", question.lower()) if t not in _STOP_WORDS and t not in names and len(t) > 1]
    selected_ids = {session.session_id for session in selected}
    records = [(session, turn) for session in sorted(system.raw_sessions.values(), key=lambda s: s.session_index)
               for turn in session.turns if turn.text.strip()]
    if not tokens or not records:
        return list(selected), {"added_session_ids": [], "recall_query_tokens": tokens}
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE VIRTUAL TABLE turns USING fts5(text, tokenize='porter unicode61')")
        db.executemany("INSERT INTO turns(rowid,text) VALUES (?,?)", [(i + 1, turn.text) for i, (_, turn) in enumerate(records)])
        query = " OR ".join('"' + token + '"' for token in dict.fromkeys(tokens))
        hits = db.execute("SELECT rowid FROM turns WHERE turns MATCH ? ORDER BY bm25(turns), rowid LIMIT 100", (query,)).fetchall()
    finally:
        db.close()
    added, used, visited = [], 0, set(selected_ids)
    for (rowid,) in hits:
        session, _ = records[rowid - 1]
        if session.session_id in visited:
            continue
        visited.add(session.session_id)
        size = len(system._serialize_raw_session(session)) + 2
        if used + size > EXTRA_EVIDENCE_CHARS:
            continue
        added.append(session)
        used += size
        if len(added) == EXTRA_SESSION_LIMIT:
            break
    output = sorted([*selected, *added], key=lambda s: s.session_index)
    return output, {"added_session_ids": [s.session_id for s in added], "added_evidence_chars": used,
                    "recall_query_tokens": tokens}


def routed_reader_client(client, route: str, question: str, entity_names: list[str]):
    """Patch A3's instruction block only, preserving source content and request options."""
    from copy import deepcopy
    from types import SimpleNamespace

    def create(**kwargs):
        messages = kwargs.get("messages")
        if not isinstance(messages, list) or len(messages) != 1 or messages[0].get("role") != "user":
            raise ValueError("Targeted Reader requires the A3 single-message template")
        content = messages[0].get("content")
        marker = f"\nQuestion: {question}\n\nRules:\n"
        if not isinstance(content, str) or content.count(marker) != 1:
            raise ValueError("Cannot identify the A3 instruction boundary")
        source, instructions = content.split(marker)
        if "Return JSON:" not in instructions:
            raise ValueError("Missing A3 output contract")
        rules, output = instructions.split("Return JSON:", 1)
        if route == "inference":
            source = source.replace(
                "Answer the question using ONLY the exact source conversation sessions below.",
                "Answer the question using the source conversation sessions below as the authority for personal facts. For hypothetical inferences, apply the specific rules below.",
                1,
            )
            rules = re.sub(r"(?m)^3\. .*\n", "3. Ground personal information in the source records. Use the inference rules below for hypothetical questions.\n", rules, count=1)
            extra = INFERENCE_RULE
        elif route == "list":
            if re.search(r"\b(both|shared|in common)\b", question.lower()):
                requested = [n for n in entity_names if re.search(r"\b" + re.escape(n) + r"\b", question, re.I)]
                if len(requested) >= 2:
                    rules = re.sub(r"(?m)^2\. .*\n", "2. Check each requested person separately: " + ", ".join(requested) + ". Keep their facts separate when comparing them.\n", rules, count=1)
            extra = LIST_RULE
        else:
            raise ValueError("Only explicitly routed questions may use this prompt")
        patched = deepcopy(messages)
        patched[0]["content"] = source + marker + rules.rstrip() + "\n" + extra + "\n\nReturn JSON:" + output
        response = client.chat.completions.create(**{**kwargs, "messages": patched})
        # The capture proxy below us persists the original response before this
        # deterministic interface adaptation; no model call is retried here.
        if response is not None and getattr(response, "choices", None):
            try:
                payload = json.loads(response.choices[0].message.content)
            except (TypeError, ValueError):
                return response
            if isinstance(payload, dict):
                value = normalize_answer_value(payload.get("answer"))
                if isinstance(value, str) and not isinstance(payload.get("answer"), str):
                    response = deepcopy(response)
                    payload["answer"] = value
                    response.choices[0].message.content = json.dumps(payload, ensure_ascii=False)
        return response
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
