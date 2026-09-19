"""Frozen all-abstention Enterprise cohort with 24 ordinary controls.

Benchmark abstention is the saved Boolean is_abstention_problem, cross-checked
against category and evaluator metadata. It is not an UNKNOWN answer, a model
verdict, or a low historical score. All 56 benchmark abstention cases are kept.

At design time only roster/classification metadata determined the new controls.
The 12 ordinary cases already in dev24 remain; 12 more are a fixed seeded hash
sample from the other 143 ordinary IDs. The previous dev24 was history-informed.
"non_dev24" only means outside those 24 IDs, not an untouched historical holdout.

Runtime selection reads question_id only. The driver must separately call
validate_source_metadata on the original records and saved prompts, validate
the Enterprise domain, and keep labels/groups/grades/gold out of model messages.
No source answer, question body, evidence or model output is stored here.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
import hashlib
import json
from typing import Any


PILOT_VERSION = "enterprise_abs_all_normal24_v1_20260918"
PILOT_DOMAIN = "enterprise"
PILOT_SIZE = 80
ABS_SIZE = 56
NORMAL_CONTROL_SIZE = 24
SOURCE_ROSTER_COUNT = 211
HASH_CONTROL_SEED = "enterprise-abs-normal-controls-v1-20260918"
METADATA_FIELDS = ("question_id", "category", "is_abstention_problem", "eval_name")
ABS_CATEGORIES = frozenset({"dynamic-abs", "static-abs", "procedure-abs"})
NORMAL_CATEGORIES = frozenset({"dynamic", "static", "procedure", "gotchas"})

# Frozen from classification metadata only; each row follows METADATA_FIELDS.
SOURCE_ROSTER_METADATA: tuple[tuple[str, str, bool, str], ...] = (
    ("01307e07", "dynamic", False, "norm_phrase_set_match"),
    ("025db8ef", "procedure", False, "norm_phrase_set_match_ordered"),
    ("057a2d4d", "static", False, "norm_phrase_set_match"),
    ("059974dd", "procedure-abs", True, "llm_abstention_checker"),
    ("07ffeedf", "procedure", False, "mc_choice_match"),
    ("080b0218", "static", False, "norm_phrase_set_match"),
    ("0b50ca0d", "procedure", False, "mc_choice_match"),
    ("0cf979c4", "static", False, "norm_phrase_set_match"),
    ("0d07143c", "dynamic", False, "norm_phrase_set_match"),
    ("0f8c85a6", "static", False, "norm_phrase_set_match"),
    ("0f970f01", "static", False, "norm_phrase_set_match"),
    ("100ff132", "procedure", False, "mc_choice_match"),
    ("106c321b", "static", False, "norm_phrase_set_match"),
    ("109b334c", "dynamic-abs", True, "llm_abstention_checker"),
    ("11cc7ac2", "dynamic-abs", True, "llm_abstention_checker"),
    ("12286151", "dynamic-abs", True, "llm_abstention_checker"),
    ("123b74fb", "static-abs", True, "llm_abstention_checker"),
    ("12f8cfd2", "procedure-abs", True, "llm_abstention_checker"),
    ("14a823df", "dynamic", False, "norm_phrase_set_match"),
    ("17a03f9b", "static", False, "norm_phrase_set_match"),
    ("18b91103", "gotchas", False, "llm_gotchas_checker"),
    ("191184f3", "dynamic-abs", True, "llm_abstention_checker"),
    ("19367bc7", "static", False, "norm_phrase_set_match"),
    ("19935d2d", "static-abs", True, "llm_abstention_checker"),
    ("1bfd2eac", "static", False, "norm_phrase_set_match"),
    ("1cf04706", "procedure", False, "mc_choice_match"),
    ("229675cd", "static", False, "norm_phrase_set_match"),
    ("233f9f09", "dynamic", False, "mc_choice_match"),
    ("237d2cc5", "static", False, "norm_phrase_set_match"),
    ("23c3e290", "static", False, "norm_phrase_set_match"),
    ("247bf724", "static-abs", True, "llm_abstention_checker"),
    ("25b00876", "procedure", False, "norm_phrase_set_match"),
    ("2721ca7f", "dynamic", False, "norm_phrase_set_match"),
    ("285db8ec", "gotchas", False, "llm_gotchas_checker"),
    ("2975030d", "static", False, "norm_phrase_set_match"),
    ("2ad054b5", "static-abs", True, "llm_abstention_checker"),
    ("2b96f402", "static", False, "norm_phrase_set_match"),
    ("2d4e08b9", "dynamic", False, "norm_phrase_set_match_ordered"),
    ("2e90de97", "static", False, "norm_phrase_set_match"),
    ("2f6a21cd", "gotchas", False, "llm_gotchas_checker"),
    ("2fab8b79", "dynamic-abs", True, "llm_abstention_checker"),
    ("302bf60e", "gotchas", False, "llm_gotchas_checker"),
    ("32909aa1", "procedure", False, "norm_phrase_set_match"),
    ("329742b1", "dynamic-abs", True, "llm_abstention_checker"),
    ("32d04f31", "dynamic", False, "norm_phrase_set_match"),
    ("32e719c2", "static", False, "norm_phrase_set_match"),
    ("38726e61", "static", False, "norm_phrase_set_match"),
    ("3a131a42", "static", False, "norm_phrase_set_match"),
    ("3a2e9368", "procedure", False, "mc_choice_match"),
    ("3a7a7880", "static-abs", True, "llm_abstention_checker"),
    ("3a836b31", "static-abs", True, "llm_abstention_checker"),
    ("3b375e30", "static", False, "norm_phrase_set_match"),
    ("3daef058", "static-abs", True, "llm_abstention_checker"),
    ("3fd81278", "dynamic", False, "norm_phrase_set_match"),
    ("41a18e5c", "dynamic", False, "norm_phrase_set_match"),
    ("42a55762", "static", False, "norm_phrase_set_match"),
    ("43d9c5d0", "dynamic-abs", True, "llm_abstention_checker"),
    ("45d1e7f1", "static-abs", True, "llm_abstention_checker"),
    ("4755f316", "static", False, "norm_phrase_set_match"),
    ("48a52262", "gotchas", False, "llm_gotchas_checker"),
    ("4964afed", "gotchas", False, "llm_gotchas_checker"),
    ("4c6d1eb7", "dynamic", False, "norm_phrase_set_match"),
    ("4df5e6b4", "procedure", False, "norm_phrase_set_match"),
    ("4dffe641", "dynamic", False, "mc_choice_match"),
    ("4ed01379", "static", False, "norm_phrase_set_match"),
    ("50711c52", "dynamic", False, "norm_phrase_set_match"),
    ("507a0fe8", "procedure", False, "mc_choice_match"),
    ("50bfa714", "dynamic-abs", True, "llm_abstention_checker"),
    ("50d92f55", "gotchas", False, "llm_gotchas_checker"),
    ("52dd33bb", "procedure", False, "mc_choice_match"),
    ("571b841c", "dynamic-abs", True, "llm_abstention_checker"),
    ("579557d8", "dynamic-abs", True, "llm_abstention_checker"),
    ("57cd3560", "dynamic-abs", True, "llm_abstention_checker"),
    ("5849c18b", "static-abs", True, "llm_abstention_checker"),
    ("58c34839", "procedure", False, "mc_choice_match"),
    ("5aaf0f61", "static", False, "norm_phrase_set_match"),
    ("5b249b5c", "static", False, "norm_phrase_set_match"),
    ("5ca112bf", "static-abs", True, "llm_abstention_checker"),
    ("5edd2533", "dynamic", False, "mc_choice_match"),
    ("5f100f22", "static", False, "norm_phrase_set_match"),
    ("616c238d", "procedure", False, "mc_choice_match"),
    ("634973c3", "static", False, "norm_phrase_set_match_ordered"),
    ("658fa827", "dynamic", False, "norm_phrase_set_match"),
    ("668f7b74", "static", False, "norm_phrase_set_match"),
    ("679111c6", "static", False, "norm_phrase_set_match"),
    ("68107cba", "static", False, "norm_phrase_set_match"),
    ("6a7808c5", "static", False, "norm_phrase_set_match"),
    ("6c285a23", "dynamic-abs", True, "llm_abstention_checker"),
    ("6cb8ce37", "dynamic", False, "norm_phrase_set_match"),
    ("6e0759a2", "dynamic-abs", True, "llm_abstention_checker"),
    ("6fdda2fc", "static-abs", True, "llm_abstention_checker"),
    ("71026f57", "static-abs", True, "llm_abstention_checker"),
    ("71e61e15", "static", False, "norm_phrase_set_match"),
    ("7351cbcc", "procedure-abs", True, "llm_abstention_checker"),
    ("73b6738b", "static", False, "norm_phrase_set_match"),
    ("73cbefdc", "procedure", False, "mc_choice_match"),
    ("756a7434", "procedure", False, "mc_choice_match"),
    ("75816b26", "procedure", False, "mc_choice_match"),
    ("7586cf7c", "gotchas", False, "llm_gotchas_checker"),
    ("767e4106", "procedure", False, "norm_phrase_set_match"),
    ("78686f4e", "dynamic", False, "mc_choice_match"),
    ("7a07e9a0", "static", False, "norm_phrase_set_match"),
    ("7df9e2ff", "procedure-abs", True, "llm_abstention_checker"),
    ("7e32e4a2", "procedure", False, "mc_choice_match"),
    ("7ea13f14", "dynamic", False, "mc_choice_match"),
    ("823d133a", "static-abs", True, "llm_abstention_checker"),
    ("82cdfcc3", "dynamic", False, "norm_phrase_set_match"),
    ("83c35034", "static", False, "norm_phrase_set_match"),
    ("85251f36", "static", False, "norm_phrase_set_match"),
    ("85fc5722", "dynamic", False, "norm_phrase_set_match"),
    ("876c720a", "dynamic", False, "norm_phrase_set_match"),
    ("87711b62", "dynamic", False, "norm_phrase_set_match"),
    ("882965b7", "dynamic", False, "norm_phrase_set_match"),
    ("89439d62", "static", False, "norm_phrase_set_match"),
    ("8b09f378", "static", False, "norm_phrase_set_match"),
    ("8b2a9dd3", "static", False, "norm_phrase_set_match"),
    ("8bc6d989", "procedure-abs", True, "llm_abstention_checker"),
    ("8d0400e5", "static-abs", True, "llm_abstention_checker"),
    ("8e21c6e5", "gotchas", False, "llm_gotchas_checker"),
    ("8e320e42", "static", False, "norm_phrase_set_match"),
    ("8f752563", "static", False, "norm_phrase_set_match"),
    ("901b7d17", "dynamic", False, "norm_phrase_set_match"),
    ("90df8253", "static", False, "norm_phrase_set_match"),
    ("927c65a2", "static", False, "norm_phrase_set_match"),
    ("93d0613b", "dynamic-abs", True, "llm_abstention_checker"),
    ("95ae824f", "procedure", False, "norm_phrase_set_match_ordered"),
    ("9680f077", "static", False, "norm_phrase_set_match"),
    ("984022b1", "dynamic", False, "mc_choice_match"),
    ("99bc5d0d", "procedure-abs", True, "llm_abstention_checker"),
    ("9b34f55b", "procedure-abs", True, "llm_abstention_checker"),
    ("9c074855", "static", False, "norm_phrase_set_match"),
    ("9c24f41e", "dynamic", False, "norm_phrase_set_match"),
    ("9c32bca6", "static", False, "norm_phrase_set_match_ordered"),
    ("9e05978c", "procedure", False, "mc_choice_match"),
    ("9ff0ffff", "dynamic-abs", True, "llm_abstention_checker"),
    ("a3a7b079", "static", False, "norm_phrase_set_match"),
    ("a444cec8", "static", False, "norm_phrase_set_match"),
    ("a45edf3e", "static", False, "norm_phrase_set_match"),
    ("a482c0d9", "static", False, "norm_phrase_set_match"),
    ("a58c5548", "static-abs", True, "llm_abstention_checker"),
    ("a667402d", "static-abs", True, "llm_abstention_checker"),
    ("a7edfb7a", "static", False, "norm_phrase_set_match"),
    ("a8959d04-abs", "static-abs", True, "llm_abstention_checker"),
    ("aa4a4b7b", "static", False, "norm_phrase_set_match"),
    ("aa64a8bd", "dynamic", False, "norm_phrase_set_match"),
    ("aca57021", "procedure", False, "mc_choice_match"),
    ("ad903be2", "static", False, "norm_phrase_set_match"),
    ("adddeaa5", "static", False, "norm_phrase_set_match"),
    ("aedd338d", "static", False, "norm_phrase_set_match"),
    ("aef57896", "static", False, "norm_phrase_set_match"),
    ("af2ebaed", "gotchas", False, "llm_gotchas_checker"),
    ("b15314c0", "static-abs", True, "llm_abstention_checker"),
    ("b54161f8", "dynamic", False, "norm_phrase_set_match"),
    ("b7cc4da2", "procedure", False, "norm_phrase_set_match_ordered"),
    ("b82d0dd6", "procedure-abs", True, "llm_abstention_checker"),
    ("b8cabd09", "dynamic", False, "mc_choice_match"),
    ("bdb825a3", "dynamic", False, "mc_choice_match"),
    ("bdfef1b9", "static-abs", True, "llm_abstention_checker"),
    ("bf4f8b37", "static-abs", True, "llm_abstention_checker"),
    ("bf98bb38", "static", False, "norm_phrase_set_match"),
    ("bfb3bcc4", "procedure", False, "mc_choice_match"),
    ("c0593d69", "static", False, "norm_phrase_set_match"),
    ("c0696888", "dynamic", False, "norm_phrase_set_match"),
    ("c1c000eb", "static", False, "norm_phrase_set_match"),
    ("c35bfeed", "gotchas", False, "llm_gotchas_checker"),
    ("c3dbec17", "static", False, "norm_phrase_set_match"),
    ("c4c0e117", "dynamic-abs", True, "llm_abstention_checker"),
    ("c60f4681", "procedure", False, "mc_choice_match"),
    ("c80ca967", "static", False, "norm_phrase_set_match_ordered"),
    ("c9568c9b", "procedure", False, "norm_phrase_set_match"),
    ("c9c6a06a", "static", False, "norm_phrase_set_match"),
    ("ca8e070b", "static", False, "norm_phrase_set_match"),
    ("cbcd74ae", "static-abs", True, "llm_abstention_checker"),
    ("ccf29914", "procedure", False, "mc_choice_match"),
    ("cdd0e687", "procedure", False, "mc_choice_match"),
    ("ce1cdb2d", "dynamic-abs", True, "llm_abstention_checker"),
    ("ce9aa351", "gotchas", False, "llm_gotchas_checker"),
    ("cf62efad", "static", False, "norm_phrase_set_match"),
    ("d0d61088", "dynamic", False, "norm_phrase_set_match"),
    ("d0e556eb", "static-abs", True, "llm_abstention_checker"),
    ("d1f82e80", "procedure-abs", True, "llm_abstention_checker"),
    ("d3d7ec75", "static", False, "norm_phrase_set_match"),
    ("d63e8a7f", "procedure", False, "mc_choice_match"),
    ("d72fb64d", "procedure-abs", True, "llm_abstention_checker"),
    ("d83c4bf7", "dynamic", False, "norm_phrase_set_match"),
    ("dbe1a814", "dynamic-abs", True, "llm_abstention_checker"),
    ("dc41b134", "procedure-abs", True, "llm_abstention_checker"),
    ("dd53ab77", "dynamic", False, "norm_phrase_set_match"),
    ("de0abc47", "dynamic-abs", True, "llm_abstention_checker"),
    ("e033e796", "dynamic", False, "mc_choice_match"),
    ("e334d5c6", "procedure", False, "mc_choice_match"),
    ("e7292dab", "static", False, "norm_phrase_set_match"),
    ("e823a94a", "static", False, "norm_phrase_set_match"),
    ("e9fde9fe", "static", False, "norm_phrase_set_match"),
    ("eb3cfd03", "procedure", False, "mc_choice_match"),
    ("eb8cf28b", "static-abs", True, "llm_abstention_checker"),
    ("ebad58ed", "static-abs", True, "llm_abstention_checker"),
    ("ecdb7d5e", "procedure", False, "mc_choice_match"),
    ("ee5252a3", "dynamic-abs", True, "llm_abstention_checker"),
    ("f02bec54", "procedure-abs", True, "llm_abstention_checker"),
    ("f0882f6e", "static", False, "norm_phrase_set_match"),
    ("f1d8a168", "static", False, "norm_phrase_set_match"),
    ("f1f9de44", "static", False, "norm_phrase_set_match"),
    ("f3496ca5", "static", False, "norm_phrase_set_match"),
    ("f35bac4a", "dynamic", False, "norm_phrase_set_match"),
    ("f4b2b1fb", "static", False, "norm_phrase_set_match"),
    ("f9c65fe6", "procedure", False, "mc_choice_match"),
    ("fa504f5e", "gotchas", False, "llm_gotchas_checker"),
    ("fb56a896", "gotchas", False, "llm_gotchas_checker"),
    ("fe41b553", "static", False, "norm_phrase_set_match"),
    ("ff311d07", "static", False, "norm_phrase_set_match"),
)
SOURCE_METADATA_SHA256 = "1963440d43d63a8f95643a92f3b5a6856e0097f09b3a9046bff9624b9ba862d7"
SOURCE_ROSTER_SHA256_SORTED_IDS_NEWLINE = "f57811f9080bd3c2dc1aa91182e47dd60a8c8dd4b63b3430a8b1aa73146d6f74"
NORMAL_HASH_ELIGIBLE_SHA256_SORTED_IDS_NEWLINE = "e5f4df10708333050e72586604d5d724b7c37e31151ab2fcfe318225ff5e08e1"
NORMAL_HASH_ELIGIBLE_COUNT = 143
DEV24_QUESTION_IDS = (
    "bf4f8b37", "823d133a", "191184f3", "99bc5d0d", "2fab8b79", "5b249b5c",
    "dbe1a814", "f9c65fe6", "14a823df", "ee5252a3", "fb56a896", "07ffeedf",
    "7df9e2ff", "ff311d07", "5849c18b", "c0593d69", "aa4a4b7b", "106c321b",
    "302bf60e", "c35bfeed", "d1f82e80", "247bf724", "2ad054b5", "679111c6",
)

GROUP_QUESTION_IDS: dict[str, tuple[str, ...]] = {
    "abs_dev24": (
        "bf4f8b37", "823d133a", "191184f3", "99bc5d0d", "2fab8b79", "dbe1a814",
        "ee5252a3", "7df9e2ff", "5849c18b", "d1f82e80", "247bf724", "2ad054b5",
    ),
    "abs_non_dev24": (
        "059974dd", "109b334c", "11cc7ac2", "12286151", "123b74fb", "12f8cfd2",
        "19935d2d", "329742b1", "3a7a7880", "3a836b31", "3daef058", "43d9c5d0",
        "45d1e7f1", "50bfa714", "571b841c", "579557d8", "57cd3560", "5ca112bf",
        "6c285a23", "6e0759a2", "6fdda2fc", "71026f57", "7351cbcc", "8bc6d989",
        "8d0400e5", "93d0613b", "9b34f55b", "9ff0ffff", "a58c5548", "a667402d",
        "a8959d04-abs", "b15314c0", "b82d0dd6", "bdfef1b9", "c4c0e117", "cbcd74ae",
        "ce1cdb2d", "d0e556eb", "d72fb64d", "dc41b134", "de0abc47", "eb8cf28b",
        "ebad58ed", "f02bec54",
    ),
    "normal_dev24": (
        "5b249b5c", "f9c65fe6", "14a823df", "fb56a896", "07ffeedf", "ff311d07",
        "c0593d69", "aa4a4b7b", "106c321b", "302bf60e", "c35bfeed", "679111c6",
    ),
    "normal_hash_control": (
        "876c720a", "a482c0d9", "f35bac4a", "d3d7ec75", "ecdb7d5e", "8f752563",
        "c60f4681", "4dffe641", "aef57896", "4ed01379", "d0d61088", "50711c52",
    ),
}
PILOT_QUESTION_IDS = tuple(qid for group in GROUP_QUESTION_IDS.values() for qid in group)
SELECTED_QUESTION_IDS = PILOT_QUESTION_IDS
SOURCE_CATEGORY_BY_ID = {row[0]: row[1] for row in SOURCE_ROSTER_METADATA}
SOURCE_ABSTENTION_BY_ID = {row[0]: row[2] for row in SOURCE_ROSTER_METADATA}

SELECTION_POLICY = (
    "All 56 benchmark Enterprise abstention cases, regardless of old correctness "
    "or UNKNOWN, plus 24 ordinary controls. Preserve the 12 ordinary cases in "
    "the original dev24; supplement with the first 12 seeded question-ID hashes "
    "among the other 143 ordinary cases. The four groups report dev24 overlap "
    "and metadata classification; they are not Reader hints or evidence judgments. "
    "Outside dev24 does not imply absence of earlier historical exposure."
)
_GROUP_RATIONALES = {
    "abs_dev24": "Benchmark abstention case already in the original dev24; retained regardless of old outcome.",
    "abs_non_dev24": "Benchmark abstention case outside the original dev24; other historical exposure is not ruled out.",
    "normal_dev24": "Ordinary benchmark case already in the original dev24; retained as a control regardless of old outcome.",
    "normal_hash_control": "Ordinary control frozen by seeded question-ID hash, without answers, correctness or UNKNOWN filtering.",
}
CASE_RATIONALES = {qid: _GROUP_RATIONALES[group]
                  for group, qids in GROUP_QUESTION_IDS.items() for qid in qids}
SELECTION_METADATA = {
    "version": PILOT_VERSION,
    "domain": PILOT_DOMAIN,
    "source_metadata_sha256": SOURCE_METADATA_SHA256,
    "hash_control_seed": HASH_CONTROL_SEED,
    "groups": GROUP_QUESTION_IDS,
}
SELECTION_METADATA_SHA256 = "276d10029aa902d278705228ba48c17034321b32e5fa0106e3702011b14870c5"
SELECTION_PROVENANCE: dict[str, Any] = {
    **SELECTION_METADATA,
    "size": PILOT_SIZE,
    "development_only": True,
    "unbiased_benchmark": False,
    "source_roster_count": SOURCE_ROSTER_COUNT,
    "benchmark_abs_count": ABS_SIZE,
    "benchmark_normal_count": 155,
    "normal_control_count": NORMAL_CONTROL_SIZE,
    "source_roster_sha256_sorted_ids_newline": SOURCE_ROSTER_SHA256_SORTED_IDS_NEWLINE,
    "metadata_fields": list(METADATA_FIELDS),
    "metadata_hash_encoding": "SHA-256 of UTF-8 canonical JSON {fields, rows}; rows sorted by question_id, sort_keys=True, separators=(',', ':').",
    "selection_metadata_sha256": SELECTION_METADATA_SHA256,
    "source_category_counts": {"dynamic": 35, "static": 74, "procedure": 32, "gotchas": 14,
                               "dynamic-abs": 20, "static-abs": 24, "procedure-abs": 12},
    "benchmark_classification_field": "is_abstention_problem",
    "benchmark_classification_rule": "Boolean source flag; cross-check category suffix -abs and evaluator llm_abstention_checker.",
    "unknown_answer_used_for_selection": False,
    "scores_used_for_new_selection": False,
    "old_dev24_was_history_informed": True,
    "normal_hash_eligible_count": NORMAL_HASH_ELIGIBLE_COUNT,
    "normal_hash_eligible_sha256_sorted_ids_newline": NORMAL_HASH_ELIGIBLE_SHA256_SORTED_IDS_NEWLINE,
    "hash_control_rule": "Ascending (SHA-256(UTF-8(seed + U+0000 + question_id)), question_id); first 12 ordinary IDs outside dev24, frozen at design time.",
    "runtime_selection_fields": ["question_id"],
    "source_crosscheck_fields": ["question_id", "category", "is_abstention_problem", "eval_function", "eval_name"],
    "driver_must_crosscheck_original_records_and_prompts": True,
    "driver_must_verify_source_domain": True,
    "group_labels_are_runtime_sufficiency_decisions": False,
    "non_dev24_is_claimed_unseen_holdout": False,
    "selected_categories": {qid: SOURCE_CATEGORY_BY_ID[qid] for qid in PILOT_QUESTION_IDS},
    "web_used_for_selection": False,
}


class EnterpriseAbsSelectionError(ValueError):
    """The records cannot provide the frozen Enterprise cohort or metadata."""


# Match the established selector's exception/export contract.
PilotSelectionError = EnterpriseAbsSelectionError


def _index_records(records: Iterable[Mapping[str, Any]], label: str) -> dict[str, Mapping[str, Any]]:
    if isinstance(records, (str, bytes, Mapping)):
        raise EnterpriseAbsSelectionError(f"{label}: expected an iterable of records.")
    try:
        iterator = iter(records)
    except TypeError as exc:
        raise EnterpriseAbsSelectionError(f"{label}: expected an iterable of records.") from exc
    by_id = {}
    for position, record in enumerate(iterator):
        if not isinstance(record, Mapping):
            raise EnterpriseAbsSelectionError(f"{label}: record {position} is not a mapping.")
        try:
            qid = record["question_id"]
        except KeyError as exc:
            raise EnterpriseAbsSelectionError(f"{label}: record {position} lacks question_id.") from exc
        if not isinstance(qid, str) or not qid or qid != qid.strip():
            raise EnterpriseAbsSelectionError(f"{label}: record {position} has an invalid question_id.")
        if qid in by_id:
            raise EnterpriseAbsSelectionError(f"{label}: duplicate question_id: {qid}")
        by_id[qid] = record
    return by_id


def select_questions(records: Iterable[Mapping[str, Any]]) -> dict[str, tuple[Mapping[str, Any], ...]]:
    """Return original records in frozen order, reading question_id only.

    Complete sources and exact selected subsets are accepted; the driver must
    cross-check the full original source metadata separately. Missing selected
    IDs, duplicates anywhere or malformed identities fail without substitutions.
    """
    by_id = _index_records(records, "records")
    missing = [qid for qid in PILOT_QUESTION_IDS if qid not in by_id]
    if missing:
        raise EnterpriseAbsSelectionError(
            f"Missing {len(missing)} frozen Enterprise questions: " + ", ".join(missing)
            + "; refusing to substitute cases.")
    return {group: tuple(by_id[qid] for qid in qids)
            for group, qids in GROUP_QUESTION_IDS.items()}


def _metadata(record: Mapping[str, Any], *, prompt: bool) -> tuple[str, str, bool, str]:
    qid = record["question_id"]
    try:
        category = record["category"]
        flag = record["is_abstention_problem"]
        evaluator = record["eval_function"]
    except KeyError as exc:
        raise EnterpriseAbsSelectionError(f"{qid}: missing classification metadata {exc.args[0]}.") from exc
    if not isinstance(category, str) or category not in ABS_CATEGORIES | NORMAL_CATEGORIES:
        raise EnterpriseAbsSelectionError(f"{qid}: invalid benchmark category.")
    if type(flag) is not bool:
        raise EnterpriseAbsSelectionError(f"{qid}: is_abstention_problem must be Boolean.")
    if not isinstance(evaluator, str) or not evaluator.split("|", 1)[0]:
        raise EnterpriseAbsSelectionError(f"{qid}: invalid eval_function.")
    eval_name = evaluator.split("|", 1)[0]
    try:
        saved_name = record["eval_name"]
    except KeyError:
        if prompt:
            raise EnterpriseAbsSelectionError(f"{qid}: saved prompt lacks eval_name.")
    else:
        if saved_name != eval_name:
            raise EnterpriseAbsSelectionError(f"{qid}: eval_name disagrees with eval_function.")
    if flag != (category in ABS_CATEGORIES):
        raise EnterpriseAbsSelectionError(f"{qid}: abstention flag disagrees with category.")
    if flag != (eval_name == "llm_abstention_checker"):
        raise EnterpriseAbsSelectionError(f"{qid}: abstention flag disagrees with evaluator.")
    return qid, category, flag, eval_name


def validate_source_metadata(
    records: Iterable[Mapping[str, Any]],
    prompt_rows: Iterable[Mapping[str, Any]],
) -> dict[str, Any]:
    """Verify the full 211-case source roster using classification metadata only.

    eval_function must match between the original record and its saved prompt;
    prompt eval_name must match its parsed name. The Boolean benchmark flag,
    category and evaluator must agree, then the full metadata fingerprint must
    match the frozen source. No question/answer text, evidence or grades is read.
    Inputs are consumed but never changed; iterable callers should pass fresh
    iterators when they later select records.
    """
    record_by_id = _index_records(records, "records")
    prompt_by_id = _index_records(prompt_rows, "prompts")
    expected_ids = {row[0] for row in SOURCE_ROSTER_METADATA}
    for label, by_id in (("records", record_by_id), ("prompts", prompt_by_id)):
        missing, extra = expected_ids - set(by_id), set(by_id) - expected_ids
        if missing or extra:
            raise EnterpriseAbsSelectionError(
                f"{label}: source roster changed; missing={sorted(missing)}, unexpected={sorted(extra)}")
    metadata_rows = []
    for qid in sorted(expected_ids):
        record, prompt = record_by_id[qid], prompt_by_id[qid]
        left, right = _metadata(record, prompt=False), _metadata(prompt, prompt=True)
        if left != right or record["eval_function"] != prompt["eval_function"]:
            raise EnterpriseAbsSelectionError(f"{qid}: record/prompt classification metadata mismatch.")
        metadata_rows.append(left)
    payload = {"fields": METADATA_FIELDS, "rows": metadata_rows}
    digest = hashlib.sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                      separators=(",", ":")).encode()).hexdigest()
    if digest != SOURCE_METADATA_SHA256:
        raise EnterpriseAbsSelectionError("Frozen source classification metadata fingerprint changed.")
    return {"source_questions": len(metadata_rows), "benchmark_abs_questions": ABS_SIZE,
            "benchmark_normal_questions": SOURCE_ROSTER_COUNT - ABS_SIZE,
            "source_metadata_sha256": digest, "records_and_prompts_match": True}

