"""Direct, snapshot-scoped proposals from retained post-state fields.

The original helper establishes field presence, not visual position or a
continuous before/after history. Its receipt remains nested and immutable.
Independent image/component selection is required before using this proposal.
"""
from __future__ import annotations

import copy
import json

from .abstention_retained_field_candidates import build_retained_field_candidate as original_builder
from .abstention_state_index import _hash, _normal


def build_retained_field_candidate(record, prompt):
    original = original_builder(record, prompt)
    if original["proof_sha256"] != _hash({k: v for k, v in original.items() if k != "proof_sha256"}):
        raise ValueError("retained_field_original_receipt_changed")
    if original["status"] != "candidate":
        return original
    result = copy.deepcopy(original)
    proof = result["proof"]
    contract = proof["contract"]
    target, after, marker = (contract[key] for key in ("target", "after", "marker"))
    same = lambda one, two: (isinstance(one, str) and isinstance(two, str)
                             and _normal(one).casefold() == _normal(two).casefold())
    for source in proof["sources"]:
        field = source["target"]
        if (not same(field["name"], target) or field.get("visible") is not True
                or field.get("value_recorded") is not True or not same(field.get("value"), marker)
                or not same(source["anchor"].get("value"), after)):
            result.update(status="skip", answer=None, skip_reason="direct_post_state_witness_not_matched")
            result["proof_sha256"] = _hash({k: v for k, v in result.items() if k != "proof_sha256"})
            return result
    if not proof["sources"]:
        raise ValueError("retained_field_candidate_missing_sources")
    # Quote recorded names and values, preserving their spelling rather than
    # copying a differently capitalized rendering from the question.
    witness = proof["sources"][0]
    target, after, marker = witness["target"]["name"], witness["anchor"]["value"], witness["target"]["value"]
    quoted = lambda text: json.dumps(text, ensure_ascii=False)
    result["answer"] = (
        f"No replacement field is shown in the saved {quoted(after)} form: "
        f"{quoted(target)} remains visible with value {quoted(marker)}."
    )
    proof["direct_answer_policy"] = {
        "version": 2,
        "scope": "recorded_post_state_only",
        "original_receipt": original,
        "original_image_check_required": True,
        "exact_requested_position_program_verified": False,
        "replacement_disproved_by_program": False,
        "history_or_continuity_claimed": False,
        "candidate_alone_authorizes_application": False,
    }
    result["proof_sha256"] = _hash({k: v for k, v in result.items() if k != "proof_sha256"})
    return result
