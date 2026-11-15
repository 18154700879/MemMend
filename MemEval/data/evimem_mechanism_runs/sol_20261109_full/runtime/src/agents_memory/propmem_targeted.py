"""Question-only routing for A3 experiments; no labels, answers, or Judge access."""
from __future__ import annotations

from dataclasses import replace
import json
import math
import re
import sqlite3

from agents_memory.propmem import PropMemSystem, _complete_answer_payload
from agents_memory.gateway import redact_credentials
from agents_memory.propmem_retrieval import A3_RAW_SESSIONS_ADJACENT_RETRIEVAL

A9_NAME = "a9_routed_inference"
A10_NAME = "a10_routed_list_recall"
A11_NAME = "a11_routed_combined"
A12_NAME = "a12_anchored_list_recall"
A13_NAME = "a13_compact_list_patch"
A14_NAME = "a14_guarded_inference"
A15_NAME = "a15_guarded_combined"
A16_NAME = "a16_source_list_review"
A17_NAME = "a17_source_review_combined"
A18_NAME = "a18_a16_scope_review"
TARGETED_VARIANTS = (A9_NAME, A10_NAME, A11_NAME, A12_NAME, A13_NAME, A14_NAME, A15_NAME, A16_NAME, A17_NAME, A18_NAME)
ANCHORED_VARIANTS = (A12_NAME, A13_NAME, A14_NAME, A15_NAME, A16_NAME, A17_NAME, A18_NAME)
BRANCH_COMPOSITIONS = ((A11_NAME, A9_NAME, A10_NAME), (A15_NAME, A14_NAME, A13_NAME), (A17_NAME, A14_NAME, A16_NAME))
TARGETED_CONFIGS = {name: replace(A3_RAW_SESSIONS_ADJACENT_RETRIEVAL, name=name) for name in TARGETED_VARIANTS}
EXTRA_SESSION_LIMIT = 3
EXTRA_EVIDENCE_CHARS = 16000
SCOPE_REVIEW_MAX_TOKENS = 1200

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
    if variant in (A13_NAME, A16_NAME, A18_NAME):
        return route_for_variant(question, A12_NAME)
    if variant in (A14_NAME, A15_NAME, A17_NAME):
        q = question.lower().replace("’", "'")
        hypothetical = re.search(r"\b(would(?:n't)?|could(?:n't)?|should(?:n't)?|might|prefer)\b", q)
        preference = re.search(r"\b(enjoy|like|prefer|recommend|suitable|fit|discomfort|happy)\b", q)
        if question_route(question) == "inference" and hypothetical and preference:
            return "inference"
        return route_for_variant(question, A13_NAME) if variant in (A15_NAME, A17_NAME) else None
    route = question_route(question)
    if variant == A9_NAME:
        return route if route == "inference" else None
    if variant == A10_NAME:
        return route if route == "list" else None
    if variant == A11_NAME:
        return route
    if variant == A12_NAME:
        explicit_plural = re.match(
            r"^(what|which)\s+(?:[\w'-]+\s+){0,2}[a-z]+s\s+(do|does|did|has|have|had|are|were)\b",
            question.lower().strip(),
        )
        return "list" if route == "list" and explicit_plural else None
    raise ValueError(f"Unknown targeted variant: {variant}")


def effective_route(question: str, variant: str, baseline_answer: str | None) -> str | None:
    route = route_for_variant(question, variant)
    if variant in ANCHORED_VARIANTS and baseline_answer is None:
        return None
    if variant in (A14_NAME, A15_NAME, A17_NAME) and route == "inference":
        abstained = re.match(
            r"^(none|unknown|not (?:stated|mentioned|specified|available)|insufficient (?:information|evidence)|no (?:evidence|information))[.!\s]*$",
            baseline_answer.strip(), re.I,
        )
        # Resolve a refusal on a hypothetical preference, or condense an
        # overlong answer to explicit alternatives. Preserve concise answers.
        return route if abstained or (" or " in question.lower() and len(baseline_answer.split()) > 6) else None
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


def requires_baseline_pass(variant: str, route: str | None) -> bool:
    return route != "inference" or variant in (A14_NAME, A15_NAME, A17_NAME)


def prerequisite_reader_variants(variant: str, route: str | None) -> tuple[str, ...]:
    """Additional deployed stages, excluding the already accounted A3 pass."""
    return (A16_NAME,) if variant == A18_NAME and route == "list" else ()


def policy_manifest() -> dict:
    return {
        "router_inputs": ["question text"],
        "untouched_route": "reuse contemporaneous A3 result and Judge to isolate the intervention from sampling noise",
        "list_guard": "Preserve explicit A3 abstentions; list recall uses an initial A3 answer plus a second Reader only for eligible lists",
        "answer_decoder": "v2: preserve strings; join nonempty lists of strings with commas; render numeric and boolean scalars; reject other types",
        "anchored_list_policy": "A12: only explicit plural-object questions; retain A3 unless an add/correct decision cites valid newly retrieved sources. No count, shared-attribute, or hypothetical route. Final text comes from answer, never concatenated evidence claims.",
        "compact_patch_policy": "A13: same A12 route, abstention guard and supplemental sources; answer-first compact JSON. Each proposed change must cite real sources, including at least one new source. Old supporting citations may coexist. Exact displayed session/turn coordinates are validated against their actual session.",
        "guarded_inference_policy": "A14: only hypothetical preference questions with A3 abstention, or explicit alternatives with an A3 answer longer than six words. Review the A3 answer using original sources and general knowledge; any update needs actual personal-premise citations. No new sessions. A15 combines the disjoint A13/A14 routes.",
        "source_list_policy": "A16: same A13 route, source supplement and compact schema; each change may be grounded in original or new sources. This ablates the requirement that all changes include new evidence. A17 combines A16 with A14.",
        "scope_review_policy": {
            "variant": A18_NAME,
            "anchor": A16_NAME,
            "route": "Unchanged A16 question route and A3 abstention guard; review all eligible list answers, including A16 keeps.",
            "inputs": ["question", "original A3 answer", "contemporaneous A16 answer", "exact same source sessions as A16"],
            "task": "Check subject, relation, answer type, cardinality, event status and qualifiers for every answer item. Preserve supported in-scope content; repair omissions or remove out-of-scope items. May explicitly abstain when the premise lacks support.",
            "model": "same Reader model as A16",
            "max_output_tokens": SCOPE_REVIEW_MAX_TOKENS,
            "fallback": "Keep A16 verbatim and record internal review failure; never silently fall back to an earlier A3 answer.",
            "cost": "A3 first pass + A16 review + A18 scope review; token cost is reported without an acceptance threshold.",
        },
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


def normalized_answer_client(client):
    from copy import deepcopy
    from types import SimpleNamespace
    def create(**kwargs):
        response = client.chat.completions.create(**kwargs)
        try:
            payload = json.loads(response.choices[0].message.content)
        except (AttributeError, IndexError, TypeError, ValueError):
            return response
        if isinstance(payload, dict):
            value = normalize_answer_value(payload.get("answer"))
            if isinstance(value, str) and not isinstance(payload.get("answer"), str):
                response = deepcopy(response)
                payload["answer"] = value
                response.choices[0].message.content = json.dumps(payload, ensure_ascii=False)
        return response
    return SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))


def anchored_list_answer(system, question, baseline_answer, baseline_ids, sessions, client, model, behavior):
    """Conservative second pass, conditioned on A3 and new raw-source evidence."""
    additional = [s for s in sessions if s.session_id not in set(baseline_ids)]
    if not additional:
        return baseline_answer, {"anchored_decision": "keep", "anchored_status": "no_new_source"}
    evidence = system._serialize_raw_sessions(sessions)
    prompt = f"""Audit an existing answer to a list question against exact conversation records.
The existing answer is a draft, not evidence. Preserve its correct content.

{evidence}

Question: {question}
Existing answer: {json.dumps(baseline_answer, ensure_ascii=False)}
Newly retrieved source session IDs: {json.dumps([s.session_id for s in additional])}

Rules:
1. Identify the precise requested relation, actor, object and scope. Check the new
   sessions for a directly supported missing item or a specific error in the draft.
2. Keep every supported draft item. Add only explicit values of the same requested
   relation, deduplicating repetitions. Recommendations, intentions, examples and
   actual past actions are different relations; do not mix them.
3. Correct an existing item only if source evidence establishes its error. Related
   biography, broad categories and plausible examples are not new answer items.
4. If new evidence does not establish a specific addition or correction, choose
   keep and return the existing answer verbatim. Do not rewrite merely for style.
5. For add or correct, cite exact displayed dia_id or session_id values from the
   NEW sessions supporting the change. Do not include labels around a citation.
6. Put the concise complete final answer in answer. Include only requested items,
   using the source's names and terms. Keep evidence and explanation in reasoning.
Return JSON: {{"reasoning":"brief evidence check", "decision":"keep|add|correct",
"new_evidence_ids":["exact displayed source ID"], "answer":"final answer string"}}"""
    try:
        payload = _complete_answer_payload(normalized_answer_client(client), model, prompt, behavior)
    except Exception as exc:
        return baseline_answer, {"anchored_decision": "keep", "anchored_status": "reader_error_fallback",
                                 "anchored_error": redact_credentials(str(exc))}
    decision = payload.get("decision")
    citations = payload.get("new_evidence_ids")
    aliases = system._source_citation_aliases(additional)
    valid = isinstance(citations, list) and bool(citations) and all(
        isinstance(item, str) and item.strip() in aliases for item in citations
    )
    if decision in ("add", "correct") and valid and payload["answer"].strip() != "None":
        return payload["answer"].strip(), {"anchored_decision": decision, "anchored_status": "accepted",
                                           "change_source_ids": [aliases[item.strip()] for item in citations]}
    return baseline_answer, {"anchored_decision": "keep", "anchored_status": "kept_or_unvalidated_change"}


def exact_turn_aliases(system, sessions):
    """Add only coordinates actually displayed for a turn in this session."""
    aliases = system._source_citation_aliases(sessions)
    for session in sessions:
        for turn in session.turns:
            canonical = turn.dia_id or f"{session.session_id}:turn={turn.turn_index}"
            aliases[f"{session.session_id}:turn={turn.turn_index}"] = canonical
            aliases[f"{session.session_id} turn={turn.turn_index}"] = canonical
    return aliases


def compact_anchored_answer(system, question, baseline_answer, baseline_ids, sessions,
                            client, model, behavior, route, require_new_evidence=True):
    """A13/A14: retain a final answer field and validate evidence per change."""
    additional = [s for s in sessions if s.session_id not in set(baseline_ids)]
    if route == "list" and require_new_evidence and not additional:
        return baseline_answer, {"anchored_decision": "keep", "anchored_status": "no_new_source"}
    evidence = system._serialize_raw_sessions(sessions)
    if route == "list" and require_new_evidence:
        task = f"""Audit the existing answer to a list question. Preserve its supported items.
Check the newly retrieved sessions for missing items of the exact requested
relation or evidence that an existing item is wrong. Distinguish completed acts
from plans, suggestions and examples; deduplicate repeats.
New source sessions: {json.dumps([s.session_id for s in additional])}
Propose each specific addition/correction in changes. For each change, cite at
least one NEW source supporting that change. Other real supporting sources may
also be cited. A source for an unchanged item is not evidence of a new item.
Without a supported change choose keep. Do not rewrite for style."""
    elif route == "list":
        task = """Audit the existing answer to a list question using ALL supplied records.
Preserve supported items and look for missing items of the exact requested
relation or evidence that an existing item is wrong. Distinguish completed acts
from plans, suggestions and examples; deduplicate repeats. Supporting evidence
may be in the original sources or the newly retrieved sources.
Propose each specific addition/correction in changes, with actual source IDs
supporting that change. Do not treat related biography as another answer item.
Without a supported change choose keep. Do not rewrite merely for style."""
    elif route == "inference":
        task = """Resolve a hypothetical preference using the person's documented interests,
constraints and experiences together with established general knowledge.
The existing answer is a draft, not evidence. This is an inference task: a
recommendation or suitable option need not have been explicitly named, but the
personal premises must be stated in the records. Do not infer an unrecorded past
event, actual endorsement or private fact. Respect dislikes and negative facts.
For offered alternatives, return only the best-supported option's name/phrase.
For an open recommendation, prefer the closest specific fit over generic options.
Keep None if the personal evidence is insufficient. Preserve an existing answer
unless you can resolve its refusal or its overlong alternative-choice wording.
Describe the proposed resolution in changes and cite actual source records for
its personal premises; world knowledge is a bridge, not a personal fact."""
    else:
        raise ValueError(f"Unsupported compact route: {route}")
    prompt = f"""Review an existing answer against the exact conversation records below.

{evidence}

Question: {question}
Existing answer: {json.dumps(baseline_answer, ensure_ascii=False)}

{task}
Return compact JSON, putting answer FIRST. Keep explanation under 25 words total.
Use at most 4 change entries with short item names. Citation IDs must be exact
displayed dia_id, session_id, or session_id:turn=N coordinates. Return the concise
complete final answer in answer, not evidence quotations. If keeping the draft,
return it verbatim with an empty changes list.
{{"answer":"final answer", "decision":"keep|update",
"changes":[{{"item":"specific change", "source_ids":["exact source ID"]}}],
"reason":"brief justification"}}"""
    try:
        payload = _complete_answer_payload(normalized_answer_client(client), model, prompt, behavior)
    except Exception as exc:
        return baseline_answer, {"anchored_decision": "keep", "anchored_status": "reader_error_fallback",
                                 "anchored_error": redact_credentials(str(exc))}
    diagnostics = {"anchored_decision": "keep", "anchored_status": "kept_or_unvalidated_change",
                   "proposed_decision": payload.get("decision")}
    if payload.get("decision") != "update":
        return baseline_answer, diagnostics
    changes = payload.get("changes")
    all_aliases = exact_turn_aliases(system, sessions)
    new_aliases = exact_turn_aliases(system, additional)
    citations = []
    valid = isinstance(changes, list) and 0 < len(changes) <= 4
    for change in changes if valid else []:
        if not isinstance(change, dict) or not isinstance(change.get("item"), str) or not change["item"].strip():
            valid = False
            break
        refs = change.get("source_ids")
        if not isinstance(refs, list) or not refs or any(not isinstance(r, str) or r.strip() not in all_aliases for r in refs):
            valid = False
            break
        if route == "list" and require_new_evidence and not any(r.strip() in new_aliases for r in refs):
            valid = False
            break
        citations.extend(all_aliases[r.strip()] for r in refs)
    answer = payload["answer"].strip()
    if valid and answer and answer.lower() != "none" and answer != baseline_answer:
        return answer, {**diagnostics, "anchored_decision": "update", "anchored_status": "accepted",
                        "change_source_ids": list(dict.fromkeys(citations))}
    return baseline_answer, {**diagnostics, "patch_validation_failed": not valid}


def scope_review_answer(system, question, earlier_answer, current_answer, sessions,
                        client, model, behavior):
    """A18: review the actual A16 output, keeping source and model identities."""
    if not isinstance(current_answer, str) or not current_answer.strip():
        raise ValueError("A18 requires a valid contemporaneous A16 answer")
    evidence = system._serialize_raw_sessions(sessions)
    prompt = f"""Check and refine a conversation-memory answer using the exact records below.
The two draft answers are not evidence. Personal facts must come from records.

{evidence}

Question: {question}
Earlier draft: {json.dumps(earlier_answer, ensure_ascii=False)}
Current answer: {json.dumps(current_answer, ensure_ascii=False)}

Work out the requested subject, relation, answer type, cardinality and qualifiers
before checking items. A supported fact is relevant only if it satisfies ALL of
these requirements. Check the complete source set for missing valid items too.

Rules:
1. Keep who did what explicit. Separate the subject's own actions from another
   person's actions, plans, suggestions, imagined events and negated statements.
2. Respect the requested type and granularity. A country is not a state; a plan
   is not a completed visit; an example or a category is not another instance.
   For kind/type questions, give the requested category or concise phrase rather
   than every related detail. For shared attributes, return the intersection.
3. Respect any explicit quantity, time, place or event restriction. If the
   question requests a fixed number of primary items, do not append secondary
   details. Do not transfer facts between distinct events involving similar items.
4. Retain every supported in-scope item and recover omitted ones present in the
   records. Remove an item only because it is unsupported or violates the actual
   question, never simply to shorten an already correct list.
5. Return a direct, minimal complete answer using the records' names and terms.
   Put evidence and explanation outside answer. Preserve existing correct wording;
   do not rewrite for style or add supporting biography to the final answer.
6. If the current answer is already correct and complete, choose keep and return
   it verbatim. For update, list the final answer items in support with real source
   IDs for each item. For an unsupported premise, choose abstain and answer None;
   do not invent facts to fill a requested number or make an exhaustive list.

Return JSON with answer FIRST. Keep constraints and reason short. Use exact
displayed dia_id, session_id or session_id:turn=N citation IDs. support item text
must be a short answer phrase, not a quotation. The final response is answer.
{{"answer":"final answer", "decision":"keep|update|abstain",
"constraints":"subject; relation; type; cardinality; scope",
"support":[{{"item":"short answer item", "source_ids":["exact source ID"]}}],
"reason":"why a change is needed, or why the current answer is complete"}}"""
    review_behavior = replace(behavior, max_output_tokens=SCOPE_REVIEW_MAX_TOKENS)
    try:
        payload = _complete_answer_payload(normalized_answer_client(client), model, prompt, review_behavior)
    except Exception as exc:
        return current_answer, {"anchored_decision": "keep", "anchored_status": "reader_error_fallback",
                                "anchored_error": redact_credentials(str(exc)), "anchor_variant": A16_NAME}
    diagnostics = {"anchored_decision": "keep", "anchored_status": "kept_or_unvalidated_change",
                   "proposed_decision": payload.get("decision"), "anchor_variant": A16_NAME}
    decision, answer = payload.get("decision"), payload["answer"].strip()
    if decision == "keep":
        return current_answer, diagnostics
    if decision == "abstain" and answer.lower() == "none" and payload.get("support") == []:
        return "None", {**diagnostics, "anchored_decision": "abstain", "anchored_status": "accepted"}
    support = payload.get("support")
    aliases = exact_turn_aliases(system, sessions)
    citations = []
    valid = decision == "update" and isinstance(support, list) and bool(support)
    for item in support if valid else []:
        if not isinstance(item, dict) or not isinstance(item.get("item"), str) or not item["item"].strip():
            valid = False
            break
        refs = item.get("source_ids")
        if not isinstance(refs, list) or not refs or any(not isinstance(r, str) or r.strip() not in aliases for r in refs):
            valid = False
            break
        citations.extend(aliases[r.strip()] for r in refs)
    if valid and answer and answer.lower() != "none" and answer != current_answer:
        return answer, {**diagnostics, "anchored_decision": "update", "anchored_status": "accepted",
                        "change_source_ids": list(dict.fromkeys(citations))}
    return current_answer, {**diagnostics, "patch_validation_failed": not valid}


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
