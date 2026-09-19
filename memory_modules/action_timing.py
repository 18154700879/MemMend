"""Resolve recorded action timing without consulting questions or annotations."""
from __future__ import annotations

from typing import Any


ACTION_ALIGNMENTS = {"auto", "incoming", "outgoing"}


def resolve_action_alignment(trajectory: dict[str, Any], policy: str = "auto") -> str:
    """Incoming: state i.action leads from i-1 to i; outgoing: from i to i+1.

    The released browser traces have an initial observation with a null action.
    Do not guess a convention for cropped traces lacking either boundary marker.
    Callers with a known format can explicitly select its convention.
    """
    if policy not in ACTION_ALIGNMENTS:
        raise ValueError(f"Unsupported action alignment: {policy}")
    if policy != "auto":
        return policy
    states = trajectory.get("states", [])
    if len(states) < 2:
        return "unknown"
    actions = [bool(str(state.get("action") or "").strip()) for state in states]
    if not actions[0] and actions[-1]:
        return "incoming"
    if actions[0] and not actions[-1]:
        return "outgoing"
    # Both ends empty (or both populated) do not identify the storage convention.
    return "unknown"


def transition_action(trajectory: dict[str, Any], before: int, alignment: str) -> tuple[str, int | None]:
    """Return the action on edge before -> before+1 and its source position."""
    states = trajectory.get("states", [])
    if alignment not in {"incoming", "outgoing"} or not 0 <= before < len(states) - 1:
        return "", None
    stored_at = before + 1 if alignment == "incoming" else before
    return str(states[stored_at].get("action") or ""), stored_at
