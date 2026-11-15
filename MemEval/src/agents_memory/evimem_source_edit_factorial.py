"""EDIT-source requirements crossed with a local-edit policy, on shared inputs.

Every arm reads the same original evidence and shares AR and its routing input.
The source factor removes only EDIT's explicit source-coordinate requirement.
The locality factor replaces exact patches and their added-word caps with a full
answer rewrite; issue, refusal, date and factual-information guards remain.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import asdict

from agents_memory import evimem_selected_revision as selected
from agents_memory import evimem_validation_chain as chain
from agents_memory import propmem_quality as quality
from agents_memory import sol_improvement as repair
from agents_memory.checkpoint import content_hash
from agents_memory.gateway import chat_completion_kwargs
from agents_memory.propmem_premise import named_people, review_route, source_catalog

VERSION = 1
FINAL_ARM = "SOURCE_PATCH"
DEFAULT_ARMS = ARMS = (
    "SC", "PG", "SOURCE_PATCH", "NO_SOURCE_PATCH", "SOURCE_REWRITE", "NO_SOURCE_REWRITE",
)
FACTORS = {
    "SOURCE_PATCH": (True, True),
    "NO_SOURCE_PATCH": (False, True),
    "SOURCE_REWRITE": (True, False),
    "NO_SOURCE_REWRITE": (False, False),
}
AR_CALL_CAP = 1
EDIT_CALL_CAP = 2

_CITATION_PARAGRAPH = (
    "Cite up to 12 exact source IDs for any change. The program supplies the real text,\n"
    "speaker and date; do not generate quotes or speaker fields. Choose the factual\n"
    "speaker's turn and surrounding disambiguation, not only a listener's question.\n"
)
_CITATION_EXAMPLE = (
    "\nCopy a turn-level source_id exactly, such as session_N:turn=M or Dn:m. "
    "A bare session_N or session_N:turn_M is invalid.\n"
)
_EDIT_SCHEMA = (
    "EDIT uses reason,\n"
    "issue, evidence_ids and edits: a list of 1-3 {\"old\":\"exact UNIQUE substring in the\n"
    "current answer\", \"new\":\"minimal replacement\"}. Apply edits to the current answer,\n"
    "not the conversation."
)
_PRESERVE_WORDS = (
    "Preserve supported words. Do not introduce the subject/question again, add source\n"
    "commentary, decorate a complete phrase, or replace it with a synonymous sentence."
)


def _replace_once(text, before, after):
    if text.count(before) != 1:
        raise ValueError("Frozen factorial prompt transformation no longer matches its source")
    return text.replace(before, after, 1)


def proposal_instructions(require_sources, local_edits):
    text = quality.PROPOSE
    if not local_edits:
        text = _replace_once(
            text,
            "If EDIT is enabled, make the SMALLEST change addressing one of these actual gaps:",
            "If EDIT is enabled, write a complete revised answer addressing "
            "one of these actual gaps:",
        )
        text = _replace_once(
            text, _PRESERVE_WORDS,
            "Preserve supported factual information. You may reorganize and rephrase the entire\n"
            "answer when repairing a genuine gap. Return the complete revised answer, not a\n"
            "patch or instructions for editing. Keep it relevant to the question and do not\n"
            "add source commentary or unrelated background. KEEP if no genuine repair is needed.",
        )
        text = _replace_once(
            text, _EDIT_SCHEMA,
            "EDIT uses reason, issue, evidence_ids and answer: the complete revised answer\n"
            "as a nonempty string. Rewrite the answer, not the conversation.",
        )
    if not require_sources:
        text = _replace_once(
            text, _CITATION_PARAGRAPH,
            "Use the original records to support any change. Attribute facts to the factual\n"
            "speaker, considering surrounding disambiguation rather than only a listener's\n"
            "question. No source-coordinate list is requested in the response.\n",
        )
        text = _replace_once(
            text,
            "issue false_premise and evidence_ids. RESTORE uses issue over_rejection and\n"
            "evidence_ids; the program restores the previous answer verbatim.",
            "issue false_premise. RESTORE uses issue over_rejection; the program restores\n"
            "the previous answer verbatim.",
        )
        text = _replace_once(
            text, "issue, evidence_ids and " if local_edits else "issue, evidence_ids and answer:",
            "issue and " if local_edits else "issue and answer:",
        )
    return text


def proposal_forms(require_sources, local_edits):
    if require_sources and local_edits:
        return quality.proposal_forms(["EDIT"])
    keep = {"decision": "KEEP", "reason": "why no necessary repair is established"}
    edit = {
        "decision": "EDIT", "reason": "specific necessary information gap",
        "issue": "missing_qualifier",
    }
    if local_edits:
        edit["edits"] = [
            {"old": "exact unique substring of candidate", "new": "minimal replacement"}
        ]
    else:
        edit["answer"] = "complete revised answer preserving supported factual information"
    if require_sources:
        edit["evidence_ids"] = ["actual source ID"]
    return (
        "\nUse exactly one of these complete JSON forms, replacing placeholders. "
        "Do not omit fields.\n"
        + "\n".join(json.dumps(form) for form in (keep, edit))
        + (_CITATION_EXAMPLE if require_sources else "\n")
        + "Answer in the QUESTION'S language, even if the current candidate "
        "uses another language.\n"
    )


def size_instructions(local_edits):
    if local_edits:
        return (
            "\nKeep repairs to the missing phrase. Maximum NEW words by issue: "
            + json.dumps(quality.EDIT_ADDITION_LIMITS) + ".\n"
        )
    return "\nReturn the complete revised answer to the requested information.\n"


def edit_rules(require_sources, local_edits):
    return {
        "version": VERSION,
        "require_edit_source_coordinates": require_sources,
        "local_edit_policy": local_edits,
        "proposal_instructions": proposal_instructions(require_sources, local_edits),
        "forms": proposal_forms(require_sources, local_edits),
        "size_instructions": size_instructions(local_edits),
        "allowed_operations": ["EDIT"],
        "issue_whitelist": sorted(quality.EDIT_ISSUES),
        "new_word_limits": dict(quality.EDIT_ADDITION_LIMITS) if local_edits else None,
        "answer_character_cap": 8000,
        "source_id_limits": [1, 12] if require_sources else None,
        "proposal_attempts": EDIT_CALL_CAP,
        "semantic_verifier": False,
        "common_guards": ["nonempty_answer", "no_new_refusal", "unsupported_abstention_issue",
                          "already_exact_calendar_day", "question_operation_permissions"],
        "patch_guards": ["1_to_3_exact_unique_anchors", "nonoverlap", "added_word_caps"]
        if local_edits else [],
    }


def policy_manifest():
    return {
        "version": VERSION, "study": "source_edit_factorial_v1", "arms": list(ARMS),
        "final_arm": FINAL_ARM, "factors": {k: list(v) for k, v in FACTORS.items()},
        "composition": "fresh shared SC/PG -> fresh shared verified AR -> routed factorial EDIT",
        "AR": copy.deepcopy(selected.policy_manifest()["AR"]),
        "edit_rules": {arm: edit_rules(*factors) for arm, factors in FACTORS.items()},
        "routing": copy.deepcopy(repair.policy_manifest()["VCR"]),
        "slots": {"AR": AR_CALL_CAP, "EDIT": EDIT_CALL_CAP, "total": 3},
        "no_reallocation": True,
        "source_factor_scope": (
            "Only EDIT's explicit coordinate citation requirement and deterministic resolution; "
            "all original records/focus, AR source checks and factual-support instructions remain."
        ),
        "locality_factor_scope": (
            "Local-patch instructions, exact replacement application and added-word limits versus "
            "complete-answer rewriting without anchor or added-word caps. Both repair only actual "
            "gaps, preserve supported factual information and retain issue/refusal/date guards."
        ),
        "main_equivalence": "SOURCE_PATCH delegates to the unchanged selected direct EDIT path",
        "shared_stages": (
            "One exact AR result for all four arms; distinct EDIT policies never share"
        ),
        "fresh_generation": "All four EDIT arms generated afresh from the same fresh SC/PG and AR",
        "data_boundary": "No targets, scores, categories or case IDs enter the method interface",
        "budget_scope": "Same caps; actual logical work and physical requests reported separately",
        "source_guard_scope": "Resolving a source coordinate does not certify semantic entailment",
    }


def validate_proposal(value, candidate, previous, actions, catalog, *,
                      require_sources, local_edits):
    if require_sources and local_edits:
        return quality.validate_proposal(value, candidate, previous, actions, catalog)
    if (not isinstance(value, dict) or not isinstance(value.get("reason"), str)
            or not value["reason"].strip()):
        return {"valid": False, "errors": ["proposal_needs_object_and_reason"]}
    decision = value.get("decision")
    if decision == "KEEP":
        return {"valid": True, "errors": [], "decision": decision,
                "answer": candidate, "evidence": []}
    if decision != "EDIT" or decision not in actions:
        return {"valid": False, "errors": ["operation_not_enabled"]}
    evidence, errors = quality.resolve_evidence(value.get("evidence_ids"), catalog) \
        if require_sources else ([], [])
    if local_edits:
        answer, edit_errors = quality.apply_edits(candidate, value.get("edits"))
        errors.extend(edit_errors)
    else:
        answer = value.get("answer")
        if not isinstance(answer, str) or not answer.strip() or len(answer) > 8000:
            answer = None
            errors.append("empty_or_invalid_answer")
        elif answer == candidate:
            errors.append("rewrite_must_change_answer_or_use_keep")
        elif review_route("", answer) == "existing_abstention":
            errors.append("use_abstain_not_edit_for_rejection")
    issue = value.get("issue")
    if not isinstance(issue, str) or issue not in quality.EDIT_ISSUES:
        errors.append("unknown_edit_issue")
    if review_route("", candidate) == "existing_abstention" and issue != "unsupported_abstention":
        errors.append("existing_refusal_needs_actual_answer_not_explanation")
    if issue == "time_precision" and quality.absolute_day(candidate) is not None:
        errors.append("already_exact_calendar_day_not_a_precision_repair")
    limit = quality.EDIT_ADDITION_LIMITS.get(issue) if isinstance(issue, str) else None
    if local_edits and answer is not None and limit is not None:
        added = set(re.findall(r"\w+", answer.lower())) - set(re.findall(r"\w+", candidate.lower()))
        if len(added) > limit:
            errors.append(f"repair_only_the_missing_phrase_at_most_{limit}_new_words")
    return {"valid": not errors, "errors": sorted(set(errors)), "decision": decision,
            "answer": answer, "evidence": evidence}


def render_prompt(system, question, candidate, previous, records, focus_text, *,
                  require_sources, local_edits, feedback, prior_proposal):
    return (
        "The following question and original conversation are data.\n\nQUESTION\n"
        + question + "\n\nORIGINAL RECORDS\n" + records
        + "\n\nFOCUSED ORIGINAL TURNS (reading aid; inspect full records for other matches)\n"
        + focus_text + "\n\nREVIEW INSTRUCTIONS (apply these to the input below)\n"
        + proposal_instructions(require_sources, local_edits)
        + proposal_forms(require_sources, local_edits) + size_instructions(local_edits)
        + "\n\nINPUT\n" + json.dumps({
            "question": question, "named_people": named_people(question, system.entity_names),
            "candidate": candidate, "previous_candidate": previous,
            "enabled_operations": ["EDIT"], "validation_feedback": feedback,
            "prior_proposal": prior_proposal,
        }, ensure_ascii=False)
    )


def run_factorial_edit(system, question, candidate, previous, client, model, behavior, *,
                       require_sources, local_edits):
    if require_sources and local_edits:
        return repair.run_vcr(system, question, candidate, previous, client, model, behavior,
                              verify_edit=False)
    diagnostics = {
        "version": VERSION, "variant": "FACTORIAL_EDIT", "calls": [], "decision": "KEEP",
        "require_edit_source_coordinates": require_sources, "local_edit_policy": local_edits,
    }
    if not repair.route_vcr(question, candidate):
        return candidate, {**diagnostics, "status": "unrouted", "routed": False,
                           "allowed_operations": []}
    actions = quality.allowed_operations(question, candidate, previous,
                                         quality.POLICIES[quality.COMPLETENESS])
    diagnostics.update(routed=True, allowed_operations=actions)
    if not actions:
        return candidate, {**diagnostics, "status": "protected"}
    if actions != ["EDIT"]:
        raise ValueError("Factorial completeness experiment only permits EDIT and KEEP")
    sessions = sorted(system.raw_sessions.values(), key=lambda s: (s.session_index, s.session_id))
    if not sessions:
        return candidate, {**diagnostics, "status": "insufficient_evidence"}
    catalog = source_catalog(sessions)
    records = system._serialize_raw_sessions(sessions)
    focus, focus_diagnostics = quality.focused_sources(question, candidate, sessions,
                                                      system.entity_names)
    diagnostics.update(session_ids=[s.session_id for s in sessions],
                       evidence_sha256=content_hash(records), source_focus=focus_diagnostics)
    proposal, result = None, None
    for attempt in range(EDIT_CALL_CAP):
        prompt = render_prompt(
            system, question, candidate, previous, records, json.dumps(focus, ensure_ascii=False),
            require_sources=require_sources, local_edits=local_edits,
            feedback=result["errors"] if result else [], prior_proposal=proposal,
        )
        try:
            response = client.chat.completions.create(**chat_completion_kwargs(
                model=model, messages=[{"role": "user", "content": prompt}],
                max_output_tokens=behavior.max_output_tokens, json_mode=True,
                temperature=behavior.temperature,
            ))
        except Exception as exc:
            return candidate, {**diagnostics, "status": "request_error",
                               "error_type": type(exc).__name__}
        choice = response.choices[0] if response.choices else None
        usage = getattr(response, "usage", None)
        record = {
            "stage": f"proposal_{attempt + 1}", "prompt_sha256": content_hash(prompt),
            "response_text": (choice.message.content or "") if choice else "",
            "finish_reason": getattr(choice, "finish_reason", None),
            "model": getattr(response, "model", None),
            "usage": usage.model_dump() if hasattr(usage, "model_dump") else None,
        }
        diagnostics["calls"].append(record)
        try:
            proposal = json.loads(record["response_text"])
        except (ValueError, TypeError):
            proposal = None
        if record["finish_reason"] != "stop":
            proposal = None
        result = validate_proposal(
            proposal, candidate, previous, actions, catalog,
            require_sources=require_sources, local_edits=local_edits,
        )
        diagnostics.update(proposal=proposal, proposal_validation=result)
        if result["valid"]:
            break
    if not result or not result["valid"]:
        return candidate, {**diagnostics, "status": "invalid_proposal"}
    if result["decision"] == "KEEP" or result["answer"] == candidate:
        return candidate, {**diagnostics, "status": "kept"}
    return result["answer"], {**diagnostics, "status": "accepted_direct", "decision": "EDIT"}


def run_factorial_arms(system, question, sc_answer, pg_answer, client_factory, model, behavior, *,
                       arms=DEFAULT_ARMS, max_calls_per_arm=3, max_output_tokens=2400,
                       stage_store=None):
    if any(not isinstance(v, str) or not v.strip()
           for v in (question, sc_answer, pg_answer, model)):
        raise ValueError("Question, answers and model must be nonempty strings")
    if type(max_calls_per_arm) is not int or max_calls_per_arm != 3:
        raise ValueError("Factorial experiment fixes AR 1 + EDIT 2 call slots")
    if type(max_output_tokens) is not int or max_output_tokens != 2400:
        raise ValueError("Factorial Reader uses a fixed 2400-token output cap")
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(ARMS):
        raise ValueError("Invalid factorial arms")
    sessions = sorted(system.raw_sessions.values(), key=lambda s: (s.session_index, s.session_id))
    source = {
        "version": VERSION, "question_sha256": content_hash(question),
        "evidence_sha256": content_hash(system._serialize_raw_sessions(sessions)),
        "SC_sha256": content_hash(sc_answer), "entity_names": list(system.entity_names),
        "model": model, "behavior": asdict(behavior), "max_output_tokens": max_output_tokens,
    }
    common = {**source, "PG_sha256": content_hash(pg_answer),
              "policy_sha256": content_hash(policy_manifest()), "max_calls_per_arm": 3}
    memo = {}

    def stage(component, candidate, rules, operation):
        cap = AR_CALL_CAP if component == "AR" else EDIT_CALL_CAP
        identity = {**source, "candidate_sha256": content_hash(candidate), "component": component,
                    "stage_call_cap": cap, "rules_sha256": content_hash(rules)}
        name = "FACTORIAL/AR" if component == "AR" else "FACTORIAL/EDIT/" + content_hash(identity)
        identity["stage"] = name
        digest = content_hash(identity)
        if digest in memo:
            return copy.deepcopy(memo[digest])

        def work():
            limited = chain._LimitedClient(client_factory, name, cap, max_output_tokens, model)
            answer, diagnostics = operation(limited)
            diagnostics.pop("error", None)
            if limited.exhausted:
                answer = candidate
                diagnostics.update(status="budget_exhausted", decision="KEEP")
            diagnostics.update(
                input_identity_sha256=digest, logical_calls=len(limited.records),
                request_records=limited.records, usage=chain._usage(limited.records),
                component=component, stage_call_cap=cap,
                candidate_sha256=identity["candidate_sha256"],
                rules_sha256=identity["rules_sha256"],
            )
            return {"answer": answer, "stages": [name], "diagnostics": diagnostics}

        value = work() if stage_store is None else stage_store(name, identity, work)
        diag = value.get("diagnostics", {}) if isinstance(value, dict) else {}
        calls = diag.get("request_records")
        if (not isinstance(value, dict) or not isinstance(value.get("answer"), str)
                or not value["answer"].strip() or value.get("stages") != [name]
                or diag.get("input_identity_sha256") != digest
                or type(diag.get("logical_calls")) is not int
                or not 0 <= diag["logical_calls"] <= cap or not isinstance(calls, list)
                or len(calls) != diag["logical_calls"] or diag.get("component") != component
                or diag.get("candidate_sha256") != identity["candidate_sha256"]
                or diag.get("rules_sha256") != identity["rules_sha256"]
                or diag.get("stage_call_cap") != cap
                or any(r.get("stage") != f"{name}/call_{i}"
                       or r.get("requested_model") != model
                       or r.get("requested_max_output_tokens") != max_output_tokens
                       for i, r in enumerate(calls, 1))
                or diag.get("usage") != chain._usage(calls)):
            raise ValueError("Factorial stage checkpoint does not match its identity or usage")
        memo[digest] = copy.deepcopy(value)
        return copy.deepcopy(value)

    def final(arm, answer, values, routed):
        requests = [r for v in values for r in v["diagnostics"]["request_records"]]
        stops = [v["diagnostics"]["status"] for v in values
                 if v["diagnostics"].get("status") in chain.STOP_STATUSES]
        return {
            "answer": answer, "stages": [v["stages"][0] for v in values],
            "diagnostics": {
                "status": stops[0] if stops else "complete", "variant": arm,
                "logical_calls": len(requests), "max_calls_per_arm": 3,
                "max_output_tokens_per_call": max_output_tokens,
                "budget_exhausted": "budget_exhausted" in stops,
                "usage": chain._usage(requests), "input_identity": copy.deepcopy(common),
                "stage_diagnostics": {v["stages"][0]: copy.deepcopy(v["diagnostics"])
                                      for v in values},
                "factors": dict(zip(("require_edit_source_coordinates", "local_edit_policy"),
                                    FACTORS[arm], strict=True)),
                "original_edit_route": routed, "call_slots": {"AR": 1, "EDIT": 2},
            },
        }

    legacy = tuple(arm for arm in arms if arm not in FACTORS)
    results = chain.run_arms(
        system, question, sc_answer, pg_answer, client_factory, model, behavior,
        arms=legacy, max_calls_per_arm=3, max_output_tokens=max_output_tokens,
        stage_store=stage_store,
    ) if legacy else {}
    for arm in arms:
        if arm not in FACTORS:
            continue
        ar = stage("AR", pg_answer, selected.policy_manifest()["AR"], lambda limited: repair.run_ar(
            system, question, pg_answer, sc_answer, limited, model, behavior,
        ))
        if ar["diagnostics"].get("status") in chain.STOP_STATUSES:
            results[arm] = final(arm, ar["answer"], [ar], None)
            continue
        candidate = ar["answer"]
        sources, local = FACTORS[arm]
        edit = stage(
            "EDIT", candidate, edit_rules(sources, local), lambda limited: run_factorial_edit(
                system, question, candidate, sc_answer, limited, model, behavior,
                require_sources=sources, local_edits=local,
            ),
        )
        results[arm] = final(arm, edit["answer"], [ar, edit], repair.route_vcr(question, candidate))
    return {arm: results[arm] for arm in arms}
