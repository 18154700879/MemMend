"""Component deletions around the unchanged selected direct revision method.

AR has one fixed call slot and direct EDIT has two. Identical EDIT inputs and
rules share a single stage result, including between a routed control and the
route-deletion arm. Source text, prior SC and the selected method's default
prompts and deterministic guards are unchanged. No labels enter this module.
"""

from __future__ import annotations

import copy
import json
from dataclasses import asdict

from agents_memory import evimem_selected_revision as selected
from agents_memory import evimem_validation_chain as chain
from agents_memory import propmem_quality as quality
from agents_memory import sol_improvement as repair
from agents_memory.checkpoint import content_hash

VERSION = 1
FINAL_ARM = "NO_VAR_DIRECT"
ARMS = DEFAULT_ARMS = (
    "SC", "PG", FINAL_ARM, "DIRECT_NO_AR", "DIRECT_NO_ROUTE", "DIRECT_NO_BOUNDS",
    "VAR_AR_VCR", "GENERIC_REVISION", "CRITIQUE_REWRITE",
)
COMPONENTS = {
    FINAL_ARM: (True, True, True),
    "DIRECT_NO_AR": (False, True, True),
    "DIRECT_NO_ROUTE": (True, False, True),
    "DIRECT_NO_BOUNDS": (True, True, False),
}
AR_CALL_CAP = 1
EDIT_CALL_CAP = 2


def _edit_rules(enforce_limits):
    policy = copy.deepcopy(quality.policy_manifest(quality.POLICIES[quality.COMPLETENESS]))
    policy.update(
        verification_prompt=None,
        verify_edit=False,
        maximum_calls_per_routed_question=EDIT_CALL_CAP,
        enforce_edit_addition_limits=enforce_limits,
        addition_limit_prompt=(
            "\nKeep repairs to the missing phrase. Maximum NEW words by issue: "
            + json.dumps(quality.EDIT_ADDITION_LIMITS) + ".\n"
            if enforce_limits else "\nKeep repairs to the missing phrase.\n"
        ),
    )
    if not enforce_limits:
        policy["answer_precision_limits"] = None
    return policy


def policy_manifest() -> dict:
    return {
        "version": VERSION,
        "study": "direct_revision_ablation_v1",
        "arms": list(ARMS),
        "final_arm": FINAL_ARM,
        "composition": "shared SC/PG -> verified AR -> selectively routed direct EDIT",
        "main_policy": copy.deepcopy(selected.policy_manifest()),
        "edit_rules": _edit_rules(True),
        "edit_rules_without_addition_limits": _edit_rules(False),
        "call_slots": {"AR": AR_CALL_CAP, "EDIT": EDIT_CALL_CAP, "total": 3},
        "unused_calls": "Omitted or unused slots are never reassigned to another component",
        "ablations": {
            "DIRECT_NO_AR": "Remove independent AR only; direct EDIT can still use previous SC",
            "DIRECT_NO_ROUTE": (
                "Bypass only sol.route_vcr; keep quality.allowed_operations and all EDIT guards"
            ),
            "DIRECT_NO_BOUNDS": (
                "Remove only issue-specific added-word limits and their prompt sentence; "
                "retain minimal-edit instructions, source checks, exact unique anchors, "
                "1-3 nonoverlapping edits, 8000 characters, refusal and precision/issue guards"
            ),
        },
        "shared_stages": (
            "AR shared across arms; identical candidate, previous SC, question, raw sources, "
            "entity names, model/settings, EDIT rules and fixed slots share one EDIT response. "
            "Gate and AR-path flags are excluded from executed EDIT identity; unrouted skips "
            "have a separate execution identity. Bounded and unbounded rules never share."
        ),
        "stage_names": {"AR": "DIRECT/AR", "EDIT": "DIRECT/EDIT/<input-and-rules-sha256>"},
        "comparators": "Unchanged chain.run_arms for SC, PG and all three legacy comparators",
        "data_boundary": "question, SC/PG, original raw sessions and entity names only",
        "request_failure": "request_error remains incomplete; never count it as completed KEEP",
        "budget_comparison": "Equal caps; measure actual logical and physical usage separately",
        "source_guard_scope": "Valid coordinates establish provenance, not semantic correctness",
    }


def run_direct_ablation_arms(
    system, question, sc_answer, pg_answer, client_factory, model, behavior, *,
    arms=DEFAULT_ARMS, max_calls_per_arm=3, max_output_tokens=2400, stage_store=None,
) -> dict:
    """Run fixed direct-revision components, shared counterfactuals and comparators."""
    if any(not isinstance(v, str) or not v.strip()
           for v in (question, sc_answer, pg_answer, model)):
        raise ValueError("Question, model and frozen answers must be nonempty strings")
    if type(max_calls_per_arm) is not int or max_calls_per_arm != AR_CALL_CAP + EDIT_CALL_CAP:
        raise ValueError("Direct ablation requires the fixed budget 3 (AR 1 + EDIT 2)")
    if type(max_output_tokens) is not int or max_output_tokens < 1:
        raise ValueError("Output-token cap must be a positive integer")
    arms = tuple(arms)
    if not arms or len(set(arms)) != len(arms) or set(arms) - set(ARMS):
        raise ValueError("Requested arms must be a unique nonempty subset of direct ARMS")
    sessions = sorted(system.raw_sessions.values(), key=lambda s: (s.session_index, s.session_id))
    source = {
        "version": VERSION,
        "question_sha256": content_hash(question),
        "evidence_sha256": content_hash(system._serialize_raw_sessions(sessions)),
        "SC_sha256": content_hash(sc_answer),
        "entity_names": list(system.entity_names),
        "model": model,
        "behavior": asdict(behavior),
        "max_output_tokens": max_output_tokens,
    }
    common = {
        **source, "PG_sha256": content_hash(pg_answer),
        "max_calls_per_arm": max_calls_per_arm,
        "policy_sha256": content_hash(policy_manifest()),
    }
    memo = {}

    def stage(component, candidate, rules, operation, *, execution=None, enforce_limits=None):
        cap = AR_CALL_CAP if component == "AR" else EDIT_CALL_CAP
        identity = {
            **source, "candidate_sha256": content_hash(candidate), "component": component,
            "stage_call_cap": cap, "rules_sha256": content_hash(rules),
        }
        if component == "EDIT":
            identity.update(execution=execution, enforce_edit_addition_limits=enforce_limits)
        name = "DIRECT/AR" if component == "AR" else "DIRECT/EDIT/" + content_hash(identity)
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
            elif diagnostics.get("status") == "request_error":
                answer = candidate
            diagnostics.update(
                input_identity_sha256=digest, logical_calls=len(limited.records),
                request_records=limited.records, usage=chain._usage(limited.records),
                component=component, stage_call_cap=cap,
                candidate_sha256=identity["candidate_sha256"],
                rules_sha256=identity["rules_sha256"],
            )
            if component == "EDIT":
                diagnostics.update(
                    execution=execution, enforce_edit_addition_limits=enforce_limits,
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
                or diag.get("stage_call_cap") != cap
                or diag.get("candidate_sha256") != identity["candidate_sha256"]
                or diag.get("rules_sha256") != identity["rules_sha256"]
                or any(r.get("stage") != f"{name}/call_{i}"
                       or r.get("requested_model") != model
                       or r.get("requested_max_output_tokens") != max_output_tokens
                       for i, r in enumerate(calls, 1))
                or diag.get("usage") != chain._usage(calls)
                or (component == "EDIT" and (diag.get("execution") != execution
                    or diag.get("enforce_edit_addition_limits") is not enforce_limits))):
            raise ValueError("Direct stage cache does not match input, namespace, rules or cost")
        memo[digest] = copy.deepcopy(value)
        return copy.deepcopy(value)

    def final(arm, answer, values, routing):
        requests = [record for value in values
                    for record in value["diagnostics"]["request_records"]]
        stops = [value["diagnostics"]["status"] for value in values
                 if value["diagnostics"].get("status") in chain.STOP_STATUSES]
        enable_ar, apply_route, bounds = COMPONENTS[arm]
        status = stops[0] if stops else "complete"
        return {
            "answer": answer, "stages": [value["stages"][0] for value in values],
            "diagnostics": {
                "status": status, "variant": arm, "logical_calls": len(requests),
                "max_calls_per_arm": max_calls_per_arm,
                "max_output_tokens_per_call": max_output_tokens,
                "budget_exhausted": status == "budget_exhausted", "usage": chain._usage(requests),
                "stage_diagnostics": {value["stages"][0]: copy.deepcopy(value["diagnostics"])
                                      for value in values},
                "input_identity": copy.deepcopy(common),
                "ablation": {"enable_ar": enable_ar, "apply_route": apply_route,
                             "enforce_edit_addition_limits": bounds},
                "original_edit_route": routing,
                "call_slots": {"AR": AR_CALL_CAP, "EDIT": EDIT_CALL_CAP},
                "budget_comparison": "equal caps, measured usage may differ",
            },
        }

    legacy = tuple(arm for arm in arms if arm not in COMPONENTS)
    results = chain.run_arms(
        system, question, sc_answer, pg_answer, client_factory, model, behavior, arms=legacy,
        max_calls_per_arm=max_calls_per_arm, max_output_tokens=max_output_tokens,
        stage_store=stage_store,
    ) if legacy else {}
    ar_rules = selected.policy_manifest()["AR"]
    edit_rules = {bounds: _edit_rules(bounds) for bounds in (False, True)}
    for arm in arms:
        if arm not in COMPONENTS:
            continue
        enable_ar, apply_route, bounds = COMPONENTS[arm]
        values, current = [], pg_answer
        if enable_ar:
            restored = stage("AR", pg_answer, ar_rules, lambda limited: repair.run_ar(
                system, question, pg_answer, sc_answer, limited, model, behavior,
            ))
            values.append(restored)
            current = restored["answer"]
            if restored["diagnostics"]["status"] in chain.STOP_STATUSES:
                results[arm] = final(arm, current, values, None)
                continue
        routed = repair.route_vcr(question, current)
        execution = "review" if not apply_route or routed else "unrouted"
        edited = stage(
            "EDIT", current, edit_rules[bounds],
            lambda limited, candidate=current, gate=apply_route, limits=bounds: repair.run_vcr(
                system, question, candidate, sc_answer, limited, model, behavior,
                verify_edit=False, apply_route=gate, enforce_edit_addition_limits=limits,
            ),
            execution=execution, enforce_limits=bounds,
        )
        values.append(edited)
        results[arm] = final(arm, edited["answer"], values, routed)
    return {arm: results[arm] for arm in arms}
