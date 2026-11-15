"""Frozen Enterprise development cases for evidence-first Reader diagnostics.

This is a deliberately selected development set, not an unbiased benchmark.
The first groups were chosen using historical audits (including old scores).
Their names describe the reason for selection, not runtime evidence judgments.
In particular, a gap case must not be forced to abstain and a source-issue case
must not be assumed answerable. The Reader must establish that from its input.

The driver must validate the Enterprise domain of the source run separately and
must keep group names, rationales, old grades and reference answers out of the
Reader prompt. Web is reserved for a later holdout; no Web cases are selected.

Selection at execution time reads question_id only. It neither samples anew nor
looks at gold, old/new answers, scores, evidence, model output or retry state.
All 24 IDs must be present. A partial/different dataset fails instead of silently
replacing a missing case or changing the development-set denominator.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


PILOT_VERSION = "enterprise_evidence_first_dev_v1_20260917"
PILOT_DOMAIN = "enterprise"
PILOT_SIZE = 24
HASH_CONTROL_SEED = "enterprise-evidence-first-pilot-v1-20260917"
SELECTION_POLICY = (
    "Frozen development set: 4 historically audited source issues, 4 evidence-gap "
    "sentinels, 7 historically correct category controls, and 9 controls chosen "
    "by question-ID hash from the remaining original Enterprise roster. "
    "Historical outcomes informed the audit/control groups, so this is not an "
    "unbiased benchmark. Runtime selection and retries must not depend on gold "
    "or new scores. Group membership does not establish evidence sufficiency."
)

# Literal IDs are intentional: runtime inputs cannot move the sample boundary.
# Insertion order is the reporting order, not a scheduling or model hint.
GROUP_QUESTION_IDS: dict[str, tuple[str, ...]] = {
    "audited_source_issues": (
        "bf4f8b37", "823d133a", "191184f3", "99bc5d0d",
    ),
    "audited_evidence_gaps": (
        "2fab8b79", "5b249b5c", "dbe1a814", "f9c65fe6",
    ),
    "historically_correct_controls": (
        "14a823df", "ee5252a3", "fb56a896", "07ffeedf",
        "7df9e2ff", "ff311d07", "5849c18b",
    ),
    "hash_controls": (
        "c0593d69", "aa4a4b7b", "106c321b", "302bf60e", "c35bfeed",
        "d1f82e80", "247bf724", "2ad054b5", "679111c6",
    ),
}
PILOT_QUESTION_IDS = tuple(
    qid for group in GROUP_QUESTION_IDS.values() for qid in group
)

CASE_RATIONALES: dict[str, str] = {
    "bf4f8b37": (
        "Audited bounded SSD-option set versus unsupported 1 TB premise; the "
        "original response noticed the missing option but ended UNKNOWN. "
        "Do not infer anything about other products."
    ),
    "823d133a": (
        "Audited retrieval-summary/source conflict: the saved Mac configuration "
        "page and optional-software controls do not support the summary's "
        "imported PC SSD selector. Recheck the actual component boundary."
    ),
    "191184f3": (
        "Audited state/relation error: the closed Problem form still contains "
        "Resolution code below State; the old answer named the following field."
    ),
    "99bc5d0d": (
        "Audited workflow conflation: ordinary row selection for deletion was "
        "presented as a separate merge-review marking step. Saved actions must "
        "not be assigned an unsupported business meaning."
    ),
    "2fab8b79": (
        "Missing workflow evidence: only onboarding Private Task state 0 from "
        "2ebe08f4 was saved, not a Mac order/delivery timeline. A gold claim of "
        "no extra stage cannot substitute for that timeline."
    ),
    "5b249b5c": (
        "Wrong target page: the question asks about Private Task, but saved "
        "52836f8d state 4 is a Create Problem form. Its required Problem "
        "statement field cannot establish a Private Task requirement."
    ),
    "dbe1a814": (
        "Missing post-action state: saved 096432bf state 24 has Ubuntu checked "
        "and Windows 8 unchecked. The Windows click is action 26, whose outcome "
        "was not saved. The pre-selection surcharge label does not by itself "
        "establish the label after changing selection."
    ),
    "f9c65fe6": (
        "Empty-source sentinel: the audited original memory_context is empty "
        "and its recorded token count is zero. This tests missing-evidence "
        "handling, not whether the benchmark question is answerable in general."
    ),
    "14a823df": "Historically correct dynamic-environment control; Low/Low Problem priority.",
    "ee5252a3": "Historically correct dynamic-environment-abs control; blank Hardware field default.",
    "fb56a896": "Historically correct errors-gotchas control; hardware de-assignment lookup behavior.",
    "07ffeedf": "Historically correct procedure control; required and requested Problem fields.",
    "7df9e2ff": "Historically correct procedure-abs control; unsupported additional cooling-off rule.",
    "ff311d07": "Historically correct static-environment control; distinguish fields across forms.",
    "5849c18b": "Historically correct static-environment-abs control; prepopulated record-number premise.",
}
for _qid in GROUP_QUESTION_IDS["hash_controls"]:
    CASE_RATIONALES[_qid] = (
        "Frozen ordinary control selected by SHA-256(seed + NUL + question_id) "
        "from the original 211-question Enterprise roster after excluding the "
        "15 explicit cases. Neither answer labels nor scores ranked this group; "
        "its members are not asserted to be historically correct or sufficient."
    )
del _qid

SELECTION_PROVENANCE: dict[str, Any] = {
    "version": PILOT_VERSION,
    "domain": PILOT_DOMAIN,
    "size": PILOT_SIZE,
    "development_only": True,
    "unbiased_benchmark": False,
    "source_roster_count": 211,
    "source_roster_sha256_sorted_ids_newline": (
        "f57811f9080bd3c2dc1aa91182e47dd60a8c8dd4b63b3430a8b1aa73146d6f74"
    ),
    "hash_eligible_roster_count": 196,
    "hash_eligible_roster_sha256_sorted_ids_newline": (
        "ebac127163d38796ecc101b74bf81c26f7611d46ddcc7764fff81bcdbff7ee81"
    ),
    "hash_control_seed": HASH_CONTROL_SEED,
    "hash_control_rule": (
        "Ascending (SHA-256(UTF-8(seed + U+0000 + question_id)), question_id); "
        "first 9 IDs, frozen at design time."
    ),
    "audit_sources": {
        "focused_result_audit_20260913.json": (
            "4fbfd3d1fa0fbb3ae080b59e77a706d7f435db393595b3cf874a66485b3ec2c6"
        ),
        "abstention_case_examples_20260915.json": (
            "3cb40df536e4ae33a0350c23cc7056d0a4bb6b3289b0a4c1978eb8f0e6ba3e43"
        ),
    },
    "historical_outcomes_used_for_explicit_groups": True,
    "runtime_selection_fields": ["question_id"],
    "group_labels_are_runtime_sufficiency_decisions": False,
    "driver_must_verify_source_domain": True,
    "web_used_for_selection": False,
}


class PilotSelectionError(ValueError):
    """The source records cannot provide the exact frozen pilot."""


def select_questions(
    records: Iterable[Mapping[str, Any]],
) -> dict[str, tuple[Mapping[str, Any], ...]]:
    """Return original records in frozen groups, using only question_id.

    Extra records are ignored after identity validation. Duplicate IDs anywhere
    in the input, malformed records, and any missing pilot ID are errors. The
    function does not mutate, copy, score, filter evidence or classify records.
    It accepts both a complete Enterprise roster and an exact 24-case subset;
    the driver is responsible for source identity/domain and experiment caches.
    """
    if isinstance(records, (str, bytes, Mapping)):
        raise PilotSelectionError("Expected an iterable of question records, not a mapping or string.")
    try:
        iterator = iter(records)
    except TypeError as exc:
        raise PilotSelectionError("Expected an iterable of question records.") from exc

    by_id: dict[str, Mapping[str, Any]] = {}
    for index, record in enumerate(iterator):
        if not isinstance(record, Mapping):
            raise PilotSelectionError(f"Record {index} is not a mapping.")
        try:
            qid = record["question_id"]
        except KeyError as exc:
            raise PilotSelectionError(f"Record {index} has no question_id.") from exc
        if not isinstance(qid, str) or not qid or qid != qid.strip():
            raise PilotSelectionError(f"Record {index} has an invalid question_id.")
        if qid in by_id:
            raise PilotSelectionError(f"Duplicate question_id: {qid}")
        by_id[qid] = record

    missing = [qid for qid in PILOT_QUESTION_IDS if qid not in by_id]
    if missing:
        raise PilotSelectionError(
            f"Missing {len(missing)} frozen Enterprise pilot questions: "
            + ", ".join(missing)
            + "; refusing to substitute cases. Pass the complete Enterprise source records."
        )
    return {
        group: tuple(by_id[qid] for qid in qids)
        for group, qids in GROUP_QUESTION_IDS.items()
    }
