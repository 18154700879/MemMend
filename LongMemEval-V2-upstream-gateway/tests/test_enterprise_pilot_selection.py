"""Offline checks for development-set identity and label-independent selection."""
from collections.abc import Mapping
import copy
import hashlib
import random
import unittest

from evaluation.enterprise_pilot_selection import (
    CASE_RATIONALES,
    GROUP_QUESTION_IDS,
    HASH_CONTROL_SEED,
    PILOT_QUESTION_IDS,
    PILOT_SIZE,
    SELECTION_PROVENANCE,
    PilotSelectionError,
    select_questions,
)


class IdentityOnlyRecord(Mapping):
    """Fail if selection observes answer, evidence, grade or any other content."""

    def __init__(self, qid):
        self.qid = qid

    def __getitem__(self, key):
        if key != "question_id":
            raise AssertionError(f"Selection accessed a non-identity field: {key}")
        return self.qid

    def __iter__(self):
        raise AssertionError("Selection iterated over record contents")

    def __len__(self):
        raise AssertionError("Selection inspected record contents")


class EnterprisePilotSelectionTests(unittest.TestCase):
    def records(self):
        return [
            {"question_id": qid, "answer_gold": "secret", "score_bool": bool(i % 2),
             "new_score": i, "memory_context": [{"text": str(i)}]}
            for i, qid in enumerate(PILOT_QUESTION_IDS)
        ]

    def test_frozen_roster_has_expected_groups_and_explicit_mechanisms(self):
        self.assertEqual(PILOT_SIZE, 24)
        self.assertEqual(len(PILOT_QUESTION_IDS), 24)
        self.assertEqual(len(set(PILOT_QUESTION_IDS)), 24)
        self.assertEqual([len(v) for v in GROUP_QUESTION_IDS.values()], [4, 4, 7, 9])
        self.assertEqual(
            GROUP_QUESTION_IDS["audited_evidence_gaps"],
            ("2fab8b79", "5b249b5c", "dbe1a814", "f9c65fe6"),
        )
        self.assertEqual(set(CASE_RATIONALES), set(PILOT_QUESTION_IDS))
        self.assertTrue(SELECTION_PROVENANCE["development_only"])
        self.assertFalse(SELECTION_PROVENANCE["unbiased_benchmark"])
        self.assertTrue(SELECTION_PROVENANCE["driver_must_verify_source_domain"])
        self.assertFalse(SELECTION_PROVENANCE["web_used_for_selection"])

    def test_selection_accesses_only_question_identity(self):
        records = [IdentityOnlyRecord(qid) for qid in reversed(PILOT_QUESTION_IDS)]
        records.append(IdentityOnlyRecord("unselected"))
        selected = select_questions(iter(records))
        self.assertEqual(
            tuple(r["question_id"] for group in selected.values() for r in group),
            PILOT_QUESTION_IDS,
        )
        self.assertTrue(all(isinstance(v, tuple) for v in selected.values()))

    def test_shuffled_inputs_and_gold_changes_preserve_selection_without_mutation(self):
        records = self.records()
        before = copy.deepcopy(records)
        expected = select_questions(records)
        self.assertEqual(records, before)
        random.Random(3).shuffle(records)
        for record in records:
            record.update(answer_gold="different", score_bool=False, new_score=999,
                          memory_context=[], review_status="failed")
        records.append({"question_id": "00000000", "new_score": 100000})
        actual = select_questions(records)
        self.assertEqual(
            {g: tuple(r["question_id"] for r in rs) for g, rs in actual.items()},
            {g: tuple(r["question_id"] for r in rs) for g, rs in expected.items()},
        )
        for group in actual.values():
            for record in group:
                original = next(r for r in records if r["question_id"] == record["question_id"])
                self.assertIs(record, original)

    def test_missing_known_case_cannot_be_replaced_by_extra_or_high_score(self):
        records = self.records()[1:]
        records.append({"question_id": "replacement", "score_bool": True})
        with self.assertRaisesRegex(PilotSelectionError, "bf4f8b37.*refusing to substitute"):
            select_questions(records)
        with self.assertRaisesRegex(PilotSelectionError, "Missing 24"):
            select_questions([])

    def test_duplicate_identity_rejected_even_when_not_selected(self):
        records = self.records()
        with self.assertRaisesRegex(PilotSelectionError, "Duplicate question_id: bf4f8b37"):
            select_questions(records + [dict(records[0])])
        with self.assertRaisesRegex(PilotSelectionError, "Duplicate question_id: extra"):
            select_questions(records + [{"question_id": "extra"}, {"question_id": "extra"}])

    def test_malformed_record_or_container_fails_explicitly(self):
        for value in (None, "text", {"question_id": "bf4f8b37"}):
            with self.subTest(container=value), self.assertRaises(PilotSelectionError):
                select_questions(value)
        for record in ({}, {"question_id": None}, {"question_id": 1},
                       {"question_id": " "}, {"question_id": "bf4f8b37 "}, "bad"):
            with self.subTest(record=record), self.assertRaises(PilotSelectionError):
                select_questions(self.records() + [record])

    def test_hash_control_order_and_roster_provenance_are_explicit(self):
        # Ordering is checked here; full-roster derivation was frozen at design
        # time from the audited 211 IDs, not recomputed from runtime records.
        qids = GROUP_QUESTION_IDS["hash_controls"]
        ranked = sorted(qids, key=lambda q: (hashlib.sha256(
            (HASH_CONTROL_SEED + "\0" + q).encode()).hexdigest(), q))
        self.assertEqual(tuple(ranked), qids)
        self.assertEqual(qids[0], "c0593d69")
        self.assertEqual(qids[-1], "679111c6")
        self.assertEqual(SELECTION_PROVENANCE["source_roster_count"], 211)
        self.assertEqual(SELECTION_PROVENANCE["hash_eligible_roster_count"], 196)
        self.assertEqual(SELECTION_PROVENANCE["runtime_selection_fields"], ["question_id"])


if __name__ == "__main__":
    unittest.main()
