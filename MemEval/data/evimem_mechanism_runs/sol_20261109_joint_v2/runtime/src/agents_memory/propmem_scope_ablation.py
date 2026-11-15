"""Evidence-scope interventions around the frozen P1 reviewer.

The existing reviewer is never edited or monkey-patched. The no-focus variants
execute its exact code with a private global namespace containing an empty focus
provider. Routing, instructions, source checks and semantic verification remain
unchanged. An empty JSON list occupies the existing focus field in both calls.
"""

from __future__ import annotations

import copy
from dataclasses import replace
from types import FunctionType

from agents_memory import propmem_quality as quality
from agents_memory.checkpoint import content_hash
from agents_memory.propmem_premise_paths import P1, POLICIES, allowed_operations, review_path

RETRIEVED = "p1_retrieved_only"
FULL = "p1_full_only"
FOCUS = "p1_full_focus"
VARIANTS = (RETRIEVED, FULL, FOCUS)


def empty_focus(question, candidate, sessions, entity_names):
    return [], {"policy": "focus_disabled_by_evidence_ablation"}


_original = quality.review_quality
_without_focus = FunctionType(
    _original.__code__,
    {**_original.__globals__, "focused_sources": empty_focus},
    _original.__name__,
    _original.__defaults__,
    _original.__closure__,
)
_without_focus.__kwdefaults__ = _original.__kwdefaults__


def evidence_system(system, variant, retrieved_ids):
    if variant not in VARIANTS:
        raise ValueError(f"Unknown evidence scope: {variant}")
    selected = copy.copy(system)
    if variant == RETRIEVED:
        if not retrieved_ids or len(retrieved_ids) != len(set(retrieved_ids)):
            raise ValueError("Retrieved evidence must have distinct source sessions")
        selected.raw_sessions = {sid: system.raw_sessions[sid] for sid in retrieved_ids}
    else:
        selected.raw_sessions = dict(system.raw_sessions)
    return selected


def scope_manifest(variant):
    return {
        "variant": variant,
        "records": "frozen_A3_shortlist" if variant == RETRIEVED else "all_original_sessions",
        "focused_turns": variant == FOCUS,
        "focus_removal": "empty list in the unchanged focus field",
        "parent": P1,
        "instructions": "unchanged P1 proposal and independent verifier",
        "routing": "unchanged P1 on frozen A19/A18",
        "quality_source_sha256": content_hash(__import__("inspect").getsource(quality)),
    }


def review_scope(
    system,
    question,
    candidate,
    previous,
    client,
    model,
    behavior,
    variant,
    retrieved_ids,
    *,
    prior_calls=(),
    on_call=None,
):
    policy = POLICIES[P1]
    enabled = allowed_operations(question, candidate, previous, policy)
    if not enabled or variant == FOCUS:
        answer, diagnostic = review_path(
            system,
            question,
            candidate,
            previous,
            client,
            model,
            behavior,
            policy,
            prior_calls=prior_calls,
            on_call=on_call,
        )
    else:
        selected = evidence_system(system, variant, retrieved_ids)
        answer, diagnostic = _without_focus(
            selected,
            question,
            candidate,
            previous,
            client,
            model,
            behavior,
            replace(policy.review_policy, name=variant),
            prior_calls=prior_calls,
            on_call=on_call,
        )
    diagnostic = {**diagnostic, "variant": variant, "scope_ablation": scope_manifest(variant)}
    return answer, diagnostic
