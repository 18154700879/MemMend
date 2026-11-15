"""Metadata-only reproducibility and label-independent Enterprise selection."""
from collections import Counter
from collections.abc import Mapping
import copy
import hashlib
import json
import random
import unittest

from evaluation import enterprise_abs_selection as selection
from evaluation.enterprise_pilot_selection import PILOT_QUESTION_IDS as ORIGINAL_DEV24


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    separators=(",", ":")).encode()).hexdigest()


def roster_hash(qids):
    return hashlib.sha256(("\n".join(sorted(qids)) + "\n").encode()).hexdigest()


class IdentityOnlyRecord(Mapping):
    def __init__(self, qid):
        self.qid = qid

    def __getitem__(self, key):
        if key != "question_id":
            raise AssertionError(f"Selector accessed non-identity field {key}")
        return self.qid

    def __iter__(self):
        raise AssertionError("Selector iterated over record content")

    def __len__(self):
        raise AssertionError("Selector inspected record content size")


class MetadataOnlyRecord(Mapping):
    ALLOWED = {"question_id", "category", "is_abstention_problem", "eval_function", "eval_name"}

    def __init__(self, metadata):
        self.metadata = metadata

    def __getitem__(self, key):
        if key not in self.ALLOWED:
            raise AssertionError(f"Cross-check accessed answer/evidence/grade field {key}")
        return self.metadata[key]

    def __iter__(self):
        raise AssertionError("Cross-check iterated over record content")

    def __len__(self):
        raise AssertionError("Cross-check inspected record content size")


class EnterpriseAbsSelectionTests(unittest.TestCase):
    @staticmethod
    def metadata_records():
        records, prompts = [], []
        for qid, category, flag, eval_name in selection.SOURCE_ROSTER_METADATA:
            row = {"question_id": qid, "category": category,
                   "is_abstention_problem": flag,
                   "eval_function": eval_name + "|require_non_empty=true"}
            records.append(row)
            prompts.append({**row, "eval_name": eval_name})
        return records, prompts

    @staticmethod
    def selected_ids(records):
        return {group: tuple(row["question_id"] for row in rows)
                for group, rows in selection.select_questions(records).items()}

    def test_all_benchmark_abs_and_all_original_normal_controls_are_frozen(self):
        source = selection.SOURCE_ROSTER_METADATA
        self.assertEqual(len(source), 211)
        self.assertEqual(len({row[0] for row in source}), 211)
        self.assertEqual(selection.DEV24_QUESTION_IDS, ORIGINAL_DEV24)
        self.assertEqual(selection.PILOT_SIZE, 80)
        self.assertEqual(len(selection.PILOT_QUESTION_IDS), 80)
        self.assertEqual(len(set(selection.PILOT_QUESTION_IDS)), 80)
        self.assertEqual(list(selection.GROUP_QUESTION_IDS),
                         ["abs_dev24", "abs_non_dev24", "normal_dev24", "normal_hash_control"])
        self.assertEqual([len(v) for v in selection.GROUP_QUESTION_IDS.values()], [12, 44, 12, 12])
        abs_ids = {qid for qid, _, flag, _ in source if flag}
        normal_ids = {qid for qid, _, flag, _ in source if not flag}
        self.assertEqual(len(abs_ids), 56)
        self.assertEqual(len(normal_ids), 155)
        groups = selection.GROUP_QUESTION_IDS
        self.assertEqual(set(groups["abs_dev24"]) | set(groups["abs_non_dev24"]), abs_ids)
        self.assertEqual(set(groups["abs_dev24"]), abs_ids & set(ORIGINAL_DEV24))
        self.assertEqual(set(groups["normal_dev24"]), normal_ids & set(ORIGINAL_DEV24))
        self.assertTrue(set(ORIGINAL_DEV24).issubset(selection.PILOT_QUESTION_IDS))
        self.assertTrue(set(groups["normal_hash_control"]).issubset(normal_ids - set(ORIGINAL_DEV24)))
        self.assertEqual(set(selection.CASE_RATIONALES), set(selection.PILOT_QUESTION_IDS))

    def test_normal_hash_controls_derive_from_all_143_eligible_metadata_ids(self):
        eligible = {qid for qid, _, flag, _ in selection.SOURCE_ROSTER_METADATA
                    if not flag and qid not in selection.DEV24_QUESTION_IDS}
        self.assertEqual(len(eligible), 143)
        ranked = sorted(eligible, key=lambda qid: (hashlib.sha256(
            (selection.HASH_CONTROL_SEED + "\0" + qid).encode()).hexdigest(), qid))
        self.assertEqual(tuple(ranked[:12]), selection.GROUP_QUESTION_IDS["normal_hash_control"])
        self.assertEqual(ranked[0], "876c720a")
        self.assertEqual(ranked[11], "50711c52")
        self.assertEqual(roster_hash(eligible), selection.NORMAL_HASH_ELIGIBLE_SHA256_SORTED_IDS_NEWLINE)

    def test_metadata_and_selection_fingerprints_and_provenance_are_reproducible(self):
        self.assertEqual(canonical_hash({"fields": selection.METADATA_FIELDS,
                                         "rows": selection.SOURCE_ROSTER_METADATA}),
                         selection.SOURCE_METADATA_SHA256)
        self.assertEqual(canonical_hash(selection.SELECTION_METADATA), selection.SELECTION_METADATA_SHA256)
        self.assertEqual(roster_hash(row[0] for row in selection.SOURCE_ROSTER_METADATA),
                         selection.SOURCE_ROSTER_SHA256_SORTED_IDS_NEWLINE)
        categories = Counter(row[1] for row in selection.SOURCE_ROSTER_METADATA)
        self.assertEqual(dict(categories), selection.SELECTION_PROVENANCE["source_category_counts"])
        self.assertEqual(selection.SELECTION_PROVENANCE["benchmark_classification_field"],
                         "is_abstention_problem")
        self.assertEqual(selection.SELECTION_PROVENANCE["runtime_selection_fields"], ["question_id"])
        self.assertFalse(selection.SELECTION_PROVENANCE["unknown_answer_used_for_selection"])
        self.assertFalse(selection.SELECTION_PROVENANCE["scores_used_for_new_selection"])
        self.assertTrue(selection.SELECTION_PROVENANCE["old_dev24_was_history_informed"])
        self.assertFalse(selection.SELECTION_PROVENANCE["non_dev24_is_claimed_unseen_holdout"])
        self.assertTrue(selection.SELECTION_PROVENANCE["driver_must_crosscheck_original_records_and_prompts"])
        self.assertTrue(selection.SELECTION_PROVENANCE["driver_must_verify_source_domain"])
        self.assertFalse(selection.SELECTION_PROVENANCE["group_labels_are_runtime_sufficiency_decisions"])
        self.assertFalse(selection.SELECTION_PROVENANCE["web_used_for_selection"])

    def test_selection_reads_question_id_only_and_returns_original_objects(self):
        records = [IdentityOnlyRecord(qid) for qid in reversed(selection.PILOT_QUESTION_IDS)]
        records.append(IdentityOnlyRecord("unselected"))
        result = selection.select_questions(iter(records))
        self.assertEqual({group: tuple(r["question_id"] for r in rows) for group, rows in result.items()},
                         selection.GROUP_QUESTION_IDS)
        by_id = {record["question_id"]: record for record in records}
        for group in result.values():
            self.assertIsInstance(group, tuple)
            for row in group:
                self.assertIs(row, by_id[row["question_id"]])

    def test_answer_score_unknown_retry_and_label_changes_never_rank_or_replace_cases(self):
        records, _ = self.metadata_records()
        for record in records:
            record.update(answer_gold="SENTINEL", response_raw="UNREAD_ANSWER",
                          score_bool=True, is_unknown=False, retry_status="complete")
        before = copy.deepcopy(records)
        expected = self.selected_ids(records)
        self.assertEqual(records, before)
        random.Random(20260918).shuffle(records)
        for record in records:
            record.update(answer_gold="CHANGED", response_raw="UNKNOWN", score_bool=False,
                          is_unknown=True, retry_status="failed", category="not-used-by-selector",
                          is_abstention_problem=None, eval_function="not-used-by-selector")
        records.append({"question_id": "new_high_score", "score_bool": True})
        changed = copy.deepcopy(records)
        self.assertEqual(self.selected_ids(records), expected)
        self.assertEqual(records, changed)

    def test_missing_and_duplicate_id_fail_without_substituting(self):
        records = [{"question_id": qid} for qid in selection.PILOT_QUESTION_IDS]
        with self.assertRaisesRegex(selection.PilotSelectionError, "Missing 1.*bf4f8b37.*refusing"):
            selection.select_questions(records[1:] + [{"question_id": "replacement", "score_bool": True}])
        with self.assertRaisesRegex(selection.PilotSelectionError, "Missing 80"):
            selection.select_questions([])
        for extra in ([dict(records[0])], [{"question_id": "extra"}, {"question_id": "extra"}]):
            with self.assertRaisesRegex(selection.PilotSelectionError, "duplicate question_id"):
                selection.select_questions(records + extra)

    def test_malformed_records_and_containers_fail_explicitly(self):
        for container in (None, "text", b"text", {"question_id": "bf4f8b37"}):
            with self.subTest(container=container), self.assertRaises(selection.PilotSelectionError):
                selection.select_questions(container)
        for record in ({}, {"question_id": None}, {"question_id": 5}, {"question_id": ""},
                       {"question_id": " qid"}, {"question_id": "qid "}, "record"):
            with self.subTest(record=record), self.assertRaises(selection.PilotSelectionError):
                selection.select_questions([record])

    def test_source_crosscheck_reads_only_metadata_and_does_not_mutate(self):
        records, prompts = self.metadata_records()
        before = copy.deepcopy((records, prompts))
        summary = selection.validate_source_metadata(
            (MetadataOnlyRecord(r) for r in reversed(records)),
            (MetadataOnlyRecord(p) for p in prompts))
        self.assertEqual(summary, {"source_questions": 211, "benchmark_abs_questions": 56,
            "benchmark_normal_questions": 155, "source_metadata_sha256": selection.SOURCE_METADATA_SHA256,
            "records_and_prompts_match": True})
        self.assertEqual((records, prompts), before)

    def test_crosscheck_requires_entire_frozen_roster_not_only_selected_cases(self):
        records, prompts = self.metadata_records()
        selected = set(selection.PILOT_QUESTION_IDS)
        for bad_records, bad_prompts in ((records[:-1], prompts), (records, prompts[:-1]),
                (records + [{"question_id": "unexpected"}], prompts),
                (records, prompts + [dict(prompts[0])]),
                ([r for r in records if r["question_id"] in selected],
                 [p for p in prompts if p["question_id"] in selected])):
            with self.subTest(records=len(bad_records), prompts=len(bad_prompts)), \
                 self.assertRaises(selection.PilotSelectionError):
                selection.validate_source_metadata(bad_records, bad_prompts)

    def test_crosscheck_rejects_nonboolean_flags_or_inconsistent_metadata(self):
        for changed, field, value in (("record", "is_abstention_problem", 1),
                ("record", "is_abstention_problem", "true"),
                ("record", "is_abstention_problem", None),
                ("record", "category", "unknown"),
                ("record", "category", "static-abs"),
                ("record", "eval_function", "llm_abstention_checker"),
                ("prompt", "eval_name", "different_name"),
                ("prompt", "eval_function", "different_name")):
            records, prompts = self.metadata_records()
            index = next(i for i, record in enumerate(records) if not record["is_abstention_problem"])
            row = (records if changed == "record" else prompts)[index]
            row[field] = value
            with self.subTest(changed=changed, field=field, value=value), \
                 self.assertRaises(selection.PilotSelectionError):
                selection.validate_source_metadata(records, prompts)
        for field in ("category", "is_abstention_problem", "eval_function", "eval_name"):
            records, prompts = self.metadata_records()
            del prompts[0][field]
            with self.subTest(missing=field), self.assertRaises(selection.PilotSelectionError):
                selection.validate_source_metadata(records, prompts)

    def test_crosscheck_rejects_changed_category_mapping_or_evaluator_options(self):
        records, prompts = self.metadata_records()
        index = next(i for i, r in enumerate(records) if not r["is_abstention_problem"])
        # Still a valid ordinary category, but it must match the saved record.
        original = records[index]["category"]
        alternate = "static" if original != "static" else "dynamic"
        prompts[index]["category"] = alternate
        with self.assertRaisesRegex(selection.PilotSelectionError, "record/prompt"):
            selection.validate_source_metadata(records, prompts)
        # Changing both sides cannot silently redefine the frozen metadata.
        records[index]["category"] = alternate
        with self.assertRaisesRegex(selection.PilotSelectionError, "fingerprint changed"):
            selection.validate_source_metadata(records, prompts)
        records, prompts = self.metadata_records()
        prompts[0]["eval_function"] += "|changed=true"
        with self.assertRaisesRegex(selection.PilotSelectionError, "record/prompt"):
            selection.validate_source_metadata(records, prompts)


if __name__ == "__main__":
    unittest.main()
