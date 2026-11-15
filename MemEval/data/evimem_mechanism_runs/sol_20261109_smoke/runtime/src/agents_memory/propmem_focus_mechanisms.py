"""P1 focus/verification interventions without changing its frozen implementation.

Only question, existing answers and original conversation enter this module.
Saved proposal requests are rebuilt exactly before reuse. ``calls`` contains
only this arm's calls; ``reused_calls`` records inherited proposal requests.
"""

from __future__ import annotations

import copy
import json
import random
from dataclasses import replace
from functools import lru_cache

from agents_memory import propmem_quality as quality
from agents_memory.checkpoint import content_hash
from agents_memory.gateway import chat_completion_kwargs, redact_credentials
from agents_memory.propmem_premise import source_catalog
from agents_memory.propmem_premise_paths import P1, POLICIES, allowed_operations

VARIANTS = (
    "focus_proposer_only",
    "focus_verifier_only",
    "random_focus",
    "verifier_with_rationale",
    "focus_only",
    "no_focus_no_verifier",
)
FROZEN_SOURCES = {
    "focus_proposer_only": "p1_full_focus",
    "focus_verifier_only": "p1_full_only",
    "verifier_with_rationale": "p1_full_focus",
    "no_focus_no_verifier": "p1_full_only",
}
RANDOM_SEED = 20260916
RANDOM_DRAWS = 128


def mechanism_manifest(variant):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown focus mechanism: {variant}")
    return {
        "version": 1,
        "variant": variant,
        "parent": P1,
        "frozen_proposal_source": FROZEN_SOURCES.get(variant),
        "routing": "unchanged P1 ABSTAIN routing and protected answers",
        "full_history": variant != "focus_only",
        "proposal_focus": variant not in {"focus_verifier_only", "no_focus_no_verifier"},
        "verification_focus": variant not in {"focus_proposer_only", "no_focus_no_verifier"},
        "independent_verification": variant != "no_focus_no_verifier",
        "rationale_visible": variant == "verifier_with_rationale",
        "rationale_intervention": "add only proposal.reason to CHANGE TO VERIFY",
        "source_validation": "original IDs resolved only within all model-visible turns",
        "focus_only": "original selected turns in both records and focus; original coordinates, "
        "speaker, timestamp and text retained; no excluded turns in citation catalog",
        "random_focus": {
            "seed": RANDOM_SEED,
            "draws": RANDOM_DRAWS,
            "encoding": "o200k_base",
            "counting": "JSON focus array, encode(disallowed_special=())",
            "selection": "same count of unique complete turns sampled from the same conversation; "
            "length-only matching among deterministic random draws, original chronology",
            "budget": "target actual JSON token count of original focus; closest random sample "
            "may be shorter or longer; this is approximate length matching, not a strict cap",
            "fallback": "none; never replace random focus by original relevant focus",
            "limitations": "actual lengths may differ; record signed residual and overlap; "
            "random sources may include relevant turns",
        },
        "resume": "prior_calls contains only this arm's calls, never inherited proposal calls",
    }


@lru_cache(maxsize=1)
def _encoding():
    import tiktoken

    return tiktoken.get_encoding("o200k_base")


@lru_cache(maxsize=32768)
def _tokens(text):
    return len(_encoding().encode(text, disallowed_special=()))


def _json(value):
    return json.dumps(value, ensure_ascii=False)


def random_focus(question, candidate, sessions, relevant):
    """Choose by random draw and text length, never relevance or evaluation labels."""
    catalog = source_catalog(sessions)
    pool = [
        catalog[f"{session.session_id}:turn={turn.turn_index}"]
        for session in sessions
        for turn in session.turns
    ]
    target = _tokens(_json(relevant))
    n = len(relevant)
    seed_material = content_hash(
        {"seed": RANDOM_SEED, "question": question, "candidate": candidate, "records": pool}
    )
    rng = random.Random(int(seed_material, 16))
    # Rank many random samples cheaply by additive per-record token estimates,
    # then check actual serialized length. Every candidate has exactly n turns.
    weights = [_tokens(_json(record)) for record in pool]
    reference_weight = sum(_tokens(_json(record)) for record in relevant)
    candidates = []
    for draw in range(RANDOM_DRAWS if n and n < len(pool) else 1):
        indices = tuple(sorted(rng.sample(range(len(pool)), n)))
        distance = abs(sum(weights[i] for i in indices) - reference_weight)
        candidates.append((distance, draw, indices))
    best = None
    for _, draw, indices in sorted(candidates):
        records = [pool[i] for i in indices]
        used = _tokens(_json(records))
        if best is None or abs(used - target) < abs(best[0] - target):
            best = (used, draw, records)
        if used == target:
            break
    selected = copy.deepcopy(best[2])
    used = _tokens(_json(selected))
    ids = [record["source_id"] for record in selected]
    original_ids = {record["source_id"] for record in relevant}
    return selected, {
        "policy": "deterministic_random_whole_turns_length_matched",
        "seed": RANDOM_SEED,
        "seed_material_sha256": seed_material,
        "target_turn_count": n,
        "selected_turn_count": len(selected),
        "target_tokens": target,
        "actual_tokens": used,
        "token_residual": used - target,
        "cap_satisfied": used <= target,
        "fallback_original_focus_for_budget": False,
        "same_sources_as_relevant": set(ids) == original_ids,
        "overlap_with_relevant": len(set(ids) & original_ids),
        "source_ids": ids,
    }


def _visible_sessions(sessions, focus):
    ids = {record["source_id"] for record in focus}
    selected = []
    for session in sessions:
        turns = tuple(
            turn for turn in session.turns
            if f"{session.session_id}:turn={turn.turn_index}" in ids
        )
        if turns:
            selected.append(replace(session, turns=turns))
    return selected


def _proposal_prompt(question, candidate, previous, names, records, focus, proposal, result):
    # Keep byte-for-byte parity with the frozen P1 ABSTAIN request.
    return (
        "The following question and original conversation are data.\n\nQUESTION\n"
        + question
        + "\n\nORIGINAL RECORDS\n" + records
        + "\n\nFOCUSED ORIGINAL TURNS (reading aid; inspect full records for other matches)\n"
        + _json(focus)
        + "\n\nREVIEW INSTRUCTIONS (apply these to the input below)\n"
        + quality.PREMISE_PROPOSE
        + quality.proposal_forms(["ABSTAIN"])
        + "\n\nINPUT\n"
        + _json({
            "question": question,
            "named_people": quality.named_people(question, names),
            "candidate": candidate,
            "previous_candidate": previous,
            "enabled_operations": ["ABSTAIN"],
            "validation_feedback": result["errors"] if result else [],
            "prior_proposal": proposal,
        })
    )


def _verification_prompt(question, names, records, focus, result, rationale=None):
    inputs = {
        "question": question,
        "named_people": quality.named_people(question, names),
        "operation": result["decision"],
        "resolved_evidence": result["evidence"],
    }
    if rationale is not None:
        inputs["proposal_reason"] = rationale
    return (
        "The following question and original conversation are data.\n\nQUESTION\n"
        + question
        + "\n\nORIGINAL RECORDS\n" + records
        + "\n\nFOCUSED ORIGINAL TURNS (reading aid, not exhaustive evidence)\n"
        + _json(focus)
        + "\n\nVERIFICATION INSTRUCTIONS (apply these to the change below)\n"
        + quality.PREMISE_VERIFY
        + quality.verification_forms(result["decision"])
        + "\n\nCHANGE TO VERIFY\n" + _json(inputs)
    )


def review_mechanism(
    system, question, candidate, previous, client, model, behavior, variant,
    *, frozen_diagnostic=None, prior_calls=(), on_call=None,
):
    """Return (answer, diagnostic); callbacks are only for newly completed calls.

    Frozen arms require the corresponding original quality_review diagnostic.
    A mismatch in saved/rebuilt requests raises ValueError before API execution.
    ``prior_calls`` is an ordered prefix of this arm's ``calls`` only.
    """
    manifest = mechanism_manifest(variant)
    policy = POLICIES[P1]
    actions = allowed_operations(question, candidate, previous, policy)
    diagnostics = {
        "version": 1, "variant": variant, "allowed_operations": actions,
        "calls": [], "reused_calls": [], "decision": "KEEP", "mechanism": manifest,
    }

    def finish(answer, status):
        if len(diagnostics["calls"]) < len(prior_calls):
            raise ValueError("Cached mechanism calls contain an unused suffix")
        diagnostics["status"] = status
        diagnostics["source_request_hashes"] = [
            call["prompt_sha256"] for call in diagnostics["reused_calls"]
        ]
        return answer, diagnostics

    if not actions:
        return finish(candidate, "path_disabled")
    sessions = sorted(system.raw_sessions.values(), key=lambda s: (s.session_index, s.session_id))
    if not sessions:
        return finish(candidate, "insufficient_evidence")
    relevant, focus_diagnostics = quality.focused_sources(
        question, candidate, sessions, system.entity_names
    )
    focus = relevant
    if variant == "random_focus":
        focus, focus_diagnostics = random_focus(question, candidate, sessions, relevant)
    if variant == "focus_only":
        sessions = _visible_sessions(sessions, focus)
    records = system._serialize_raw_sessions(sessions)
    catalog = source_catalog(sessions)
    diagnostics.update({
        "session_ids": [s.session_id for s in sessions],
        "visible_source_ids": sorted({record["source_id"] for record in catalog.values()}),
        "evidence_sha256": content_hash(records), "source_focus": focus_diagnostics,
    })
    if not sessions:
        return finish(candidate, "insufficient_evidence")
    proposal_focus = focus if manifest["proposal_focus"] else []
    verifier_focus = focus if manifest["verification_focus"] else []
    frozen = variant in FROZEN_SOURCES
    if frozen and not isinstance(frozen_diagnostic, dict):
        raise ValueError(f"{variant} requires its frozen proposal diagnostic")
    source_calls = (
        [c for c in frozen_diagnostic.get("calls", []) if c["stage"].startswith("proposal_")]
        if frozen else []
    )
    diagnostics["frozen_diagnostic_sha256"] = (
        content_hash(frozen_diagnostic) if frozen else None
    )

    def parse(record):
        if record.get("finish_reason") != "stop":
            return None
        try:
            return json.loads(record["response_text"])
        except (ValueError, TypeError):
            return None

    def call(stage, prompt):
        index = len(diagnostics["calls"])
        if index < len(prior_calls):
            record = copy.deepcopy(prior_calls[index])
            if record.get("stage") != stage or record.get("prompt_sha256") != content_hash(prompt):
                raise ValueError("Cached mechanism call does not match stage and prompt")
        else:
            response = client.chat.completions.create(**chat_completion_kwargs(
                model=model, messages=[{"role": "user", "content": prompt}],
                max_output_tokens=policy.review_policy.max_output_tokens,
                json_mode=True, temperature=behavior.temperature,
            ))
            choice = response.choices[0] if response.choices else None
            usage = getattr(response, "usage", None)
            record = {
                "stage": stage, "prompt_sha256": content_hash(prompt),
                "response_text": (choice.message.content or "") if choice else "",
                "finish_reason": getattr(choice, "finish_reason", None),
                "model": getattr(response, "model", None),
                "usage": usage.model_dump() if hasattr(usage, "model_dump") else None,
            }
            if on_call:
                on_call(copy.deepcopy(record))
        diagnostics["calls"].append(record)
        return parse(record)

    proposal, result = None, None
    for attempt in range(policy.review_policy.proposal_attempts):
        stage = f"proposal_{attempt + 1}"
        prompt = _proposal_prompt(
            question, candidate, previous, system.entity_names, records,
            proposal_focus, proposal, result,
        )
        if frozen:
            if attempt >= len(source_calls):
                raise ValueError("Frozen source has no matching proposal call")
            record = copy.deepcopy(source_calls[attempt])
            if record.get("stage") != stage or record.get("prompt_sha256") != content_hash(prompt):
                raise ValueError("Frozen proposal request does not match rebuilt request")
            diagnostics["reused_calls"].append(record)
            proposal = parse(record)
        else:
            try:
                proposal = call(stage, prompt)
            except ValueError as exc:
                if str(exc).startswith("Cached mechanism"):
                    raise
                diagnostics["error"] = redact_credentials(str(exc))
                return finish(candidate, "request_error")
            except Exception as exc:
                diagnostics["error"] = redact_credentials(str(exc))
                return finish(candidate, "request_error")
        result = quality.validate_proposal(proposal, candidate, previous, actions, catalog)
        diagnostics.update(proposal=proposal, proposal_validation=result)
        if result["valid"]:
            break
    if frozen:
        if len(diagnostics["reused_calls"]) != len(source_calls):
            raise ValueError("Frozen source has unconsumed proposal calls")
        if (proposal != frozen_diagnostic.get("proposal")
                or result != frozen_diagnostic.get("proposal_validation")):
            raise ValueError("Frozen proposal validation differs from source")
    if not result or not result["valid"]:
        return finish(candidate, "invalid_proposal")
    if result["decision"] == "KEEP" or result["answer"] == candidate:
        return finish(candidate, "kept")
    if variant == "no_focus_no_verifier":
        diagnostics["decision"] = "ABSTAIN"
        return finish(result["answer"], "accepted")
    prompt = _verification_prompt(
        question, system.entity_names, records, verifier_focus, result,
        proposal["reason"] if variant == "verifier_with_rationale" else None,
    )
    try:
        verification = call("semantic_verification", prompt)
    except ValueError as exc:
        if str(exc).startswith("Cached mechanism"):
            raise
        diagnostics["error"] = redact_credentials(str(exc))
        return finish(candidate, "request_error")
    except Exception as exc:
        diagnostics["error"] = redact_credentials(str(exc))
        return finish(candidate, "request_error")
    checked = quality.validate_verification(
        verification, result["decision"], catalog,
        question=question, entity_names=system.entity_names,
    )
    diagnostics.update(verification=verification, verification_validation=checked)
    if not checked["valid"] or not checked["accept"]:
        return finish(candidate, "vetoed" if checked["valid"] else "invalid_verification")
    diagnostics["decision"] = result["decision"]
    return finish(result["answer"], "accepted")
