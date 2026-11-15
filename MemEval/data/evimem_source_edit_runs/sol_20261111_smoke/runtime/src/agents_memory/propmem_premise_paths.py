"""P1/P2 operation ablations around the unchanged A20 v5 premise reviewer.

Only routing changes. Enabled questions keep the original proposal, exact-source
checks, independent verifier and request parameters. Disabled paths retain A19.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any

from agents_memory import propmem_quality as quality
from agents_memory.propmem import PropMemSystem
from agents_memory.propmem_profiles import CompletionBehavior

VERSION = 1
P1 = "a20_p1_abstain_only"
P2 = "a20_p2_restore_only"


@dataclass(frozen=True)
class PremisePathPolicy:
    name: str
    operation: str

    def __post_init__(self):
        if self.operation not in {"ABSTAIN", "RESTORE"}:
            raise ValueError("A premise path must enable exactly ABSTAIN or RESTORE")

    @property
    def review_policy(self) -> quality.QualityPolicy:
        # The name affects diagnostics only, never the model's prompt.
        return replace(quality.POLICIES[quality.PREMISE], name=self.name)


POLICIES = {
    P1: PremisePathPolicy(P1, "ABSTAIN"),
    P2: PremisePathPolicy(P2, "RESTORE"),
}


def allowed_operations(question, candidate, previous, policy: PremisePathPolicy):
    original = quality.allowed_operations(
        question, candidate, previous, quality.POLICIES[quality.PREMISE]
    )
    return [operation for operation in original if operation == policy.operation]


def policy_manifest(policy: PremisePathPolicy):
    return {
        **quality.policy_manifest(policy.review_policy),
        "path_ablation_version": VERSION,
        "parent_variant": quality.PREMISE,
        "enabled_operations": [policy.operation],
        "disabled_path": "keep the exact A19 answer without a review or new grade",
        "active_path": "unchanged A20 proposal, source checks and independent semantic verifier",
        "restoration": (
            "disabled"
            if policy.operation == "ABSTAIN"
            else "nominate exact A18 answer automatically, require independent support check"
        ),
        "maximum_calls_per_routed_question": (
            policy.review_policy.proposal_attempts + 1 if policy.operation == "ABSTAIN" else 1
        ),
    }


def review_path(
    system: PropMemSystem,
    question: str,
    candidate: str,
    previous: str,
    client,
    model: str,
    behavior: CompletionBehavior,
    policy: PremisePathPolicy,
    *,
    prior_calls: Sequence[dict] = (),
    on_call: Callable[[dict], None] | None = None,
) -> tuple[str, dict[str, Any]]:
    original = quality.allowed_operations(
        question, candidate, previous, quality.POLICIES[quality.PREMISE]
    )
    enabled = [operation for operation in original if operation == policy.operation]
    path = {
        "version": VERSION,
        "parent_variant": quality.PREMISE,
        "enabled_operation": policy.operation,
        "original_allowed_operations": original,
    }
    if not enabled:
        if prior_calls:
            raise ValueError("A disabled or protected path cannot have saved review calls")
        return candidate, {
            "version": quality.VERSION,
            "variant": policy.name,
            "allowed_operations": [],
            "calls": [],
            "decision": "KEEP",
            "status": "path_disabled" if original else "protected",
            "path_ablation": path,
        }

    answer, diagnostics = quality.review_quality(
        system,
        question,
        candidate,
        previous,
        client,
        model,
        behavior,
        policy.review_policy,
        prior_calls=prior_calls,
        on_call=on_call,
    )
    return answer, {**diagnostics, "path_ablation": path}
