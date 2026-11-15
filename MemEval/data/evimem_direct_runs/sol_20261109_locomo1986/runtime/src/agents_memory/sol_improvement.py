"""Isolated, source-grounded repair of frozen Sol answers.

These adapters change routing and composition only. The existing restoration,
completion prompts, source checks and independent verifiers remain unchanged.
No reference answers, labels, grades or question IDs enter this interface.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from agents_memory import propmem_premise_paths as paths
from agents_memory import propmem_quality as quality
from agents_memory.propmem_premise import review_route
from agents_memory.propmem_targeted import question_route

VERSION = 1
AR = "AR"
VCR = "VCR"
ARM_AR_VCR = "AR_VCR"
LONG_ANSWER_WORDS = 20


def route_vcr(question: str, answer: str) -> bool:
    """Use only the question and current answer to select completion reviews."""
    route = review_route(question, answer)
    if route == "explicit_negative_answer":
        return False
    return (
        route == "existing_abstention"
        or question_route(question) == "list"
        or len(answer.split()) > LONG_ANSWER_WORDS
    )


def run_ar(
    system,
    question: str,
    candidate: str,
    previous: str,
    client,
    model: str,
    behavior,
    *,
    prior_calls: Sequence[dict] = (),
    on_call: Callable[[dict], None] | None = None,
):
    """Independently verify the exact frozen SC answer before restoring it.

    A transport failure remains ``status=request_error`` for the runner to retry;
    it must not be counted as a successful KEEP.
    """
    answer, diagnostics = paths.review_path(
        system,
        question,
        candidate,
        previous,
        client,
        model,
        behavior,
        paths.POLICIES[paths.P2],
        prior_calls=prior_calls,
        on_call=on_call,
    )
    return answer, {**diagnostics, "variant": AR, "source_policy": paths.P2}


def run_vcr(
    system,
    question: str,
    candidate: str,
    previous: str,
    client,
    model: str,
    behavior,
    *,
    prior_calls: Sequence[dict] = (),
    on_call: Callable[[dict], None] | None = None,
    verify_edit: bool = True,
    apply_route: bool = True,
    enforce_edit_addition_limits: bool = True,
):
    """Run completion proposals; optional ablations preserve the default policy."""
    if type(verify_edit) is not bool:
        raise ValueError("verify_edit must be a boolean")
    if type(apply_route) is not bool:
        raise ValueError("apply_route must be a boolean")
    if type(enforce_edit_addition_limits) is not bool:
        raise ValueError("enforce_edit_addition_limits must be a boolean")
    if apply_route and not route_vcr(question, candidate):
        if prior_calls:
            raise ValueError("An unrouted VCR question cannot have saved review calls")
        return candidate, {
            "version": VERSION,
            "variant": VCR,
            "source_policy": quality.COMPLETENESS,
            "status": "unrouted",
            "decision": "KEEP",
            "allowed_operations": [],
            "calls": [],
            "routed": False,
            "exact_upstream_reuse": True,
        }
    answer, diagnostics = quality.review_quality(
        system,
        question,
        candidate,
        previous,
        client,
        model,
        behavior,
        quality.POLICIES[quality.COMPLETENESS],
        prior_calls=prior_calls,
        on_call=on_call,
        verify_edit=verify_edit,
        enforce_edit_addition_limits=enforce_edit_addition_limits,
    )
    return answer, {
        **diagnostics,
        "variant": VCR,
        "source_policy": quality.COMPLETENESS,
        "routed": True,
    }


def policy_manifest() -> dict:
    return {
        "version": VERSION,
        "arms": [AR, ARM_AR_VCR],
        "routing_inputs": ["question", "current answer", "previous SC answer"],
        "composition": "AR_VCR uses the same AR answer and calls as the AR arm, then VCR",
        "baseline": "frozen, contemporaneous Sol Full_VAR answers",
        "AR": {
            "policy": paths.policy_manifest(paths.POLICIES[paths.P2]),
            "candidate": "frozen Full_VAR answer",
            "previous": "frozen SC answer from the same Sol question",
            "restoration": "exact SC answer; no newly generated restoration candidate",
        },
        "VCR": {
            "policy": quality.policy_manifest(quality.POLICIES[quality.COMPLETENESS]),
            "candidate": "shared AR output",
            "route": (
                "existing_abstention OR broad question_route=list OR answer word count>20; "
                "explicit No answers are protected"
            ),
            "long_answer_words_exclusive": LONG_ANSWER_WORDS,
            "unrouted": "exact upstream answer and cached grade; zero new Reader calls",
        },
        "evidence": "unchanged whole-conversation raw sessions; no additional retrieval",
        "request_failure": "propagate request_error to runner; never count as a successful KEEP",
        "caching": "existing stage/prompt hashes and on_call checkpoints preserve successful calls",
        "parameters": "runner binds the same Sol model, low reasoning and 16K output budget",
        "selection": "no labels, references, categories, scores or question IDs enter methods",
    }
