import copy
import unittest
from unittest.mock import patch

from memory_modules import enterprise_unknown_reader_v11 as protocol
from tests.test_enterprise_evidence_pilot import fixture
import run_enterprise_premise_enrichment_v11 as runner


class UnknownRecoveryTest(unittest.TestCase):
    def test_original_evidence_preserved_and_reference_not_in_messages(self):
        record, prompt = fixture(candidate="UNKNOWN", images=True)
        saved = copy.deepcopy((record, prompt))
        before = protocol.base.prepare_job(record, prompt)
        with patch.object(protocol, "REFERENCE_SHA256", "a" * 64):
            first = protocol.prepare_job(record, prompt)
        with patch.object(protocol, "REFERENCE_SHA256", "b" * 64):
            second = protocol.prepare_job(record, prompt)
        self.assertEqual(first["messages"][1:], before["messages"][1:])
        self.assertEqual(first["messages"], second["messages"])
        self.assertNotEqual(first["input_sha256"], second["input_sha256"])
        for secret in ("SECRET_GOLD", "RECORD_GOLD", "ANALYSIS_SENTINEL", "OLD_REASONING_SENTINEL", "a"*64):
            self.assertNotIn(secret, str(first["messages"]))
        self.assertEqual((record, prompt), saved)

    def test_unbound_recovery_is_rejected(self):
        record, prompt = fixture(candidate="UNKNOWN")
        with patch.object(protocol, "REFERENCE_SHA256", None), self.assertRaises(ValueError):
            protocol.prepare_job(record, prompt)

    def test_scope_guard_and_recovery_priority_do_not_select_by_scores(self):
        previous = {
            "choice": {"status":"kept", "baseline_answer":"A", "baseline_score":True, "candidate_score":None},
            "empty": {"status":"kept", "baseline_answer":"UNKNOWN", "baseline_score":False, "candidate_score":None},
            "field": {"status":"kept", "baseline_answer":"Description", "baseline_score":False, "candidate_score":None}}
        comparisons = {
            "choice":{"group":"g", "status":"correction_proposed", "candidate_answer":"B", "candidate_score":False},
            "empty":{"group":"g", "status":"correction_proposed", "candidate_answer":"No such control exists in the complete dialog.", "candidate_score":True},
            "field":{"group":"g", "status":"correction_proposed", "candidate_answer":"No such field exists in this complete dialog.", "candidate_score":True}}
        prompts={q:{"question_text":"A. one\nB. two" if q=="choice" else "Which field?"} for q in previous}
        recovery={"empty":{"status":"correction_proposed", "candidate_answer":"A different complete answer", "candidate_score":False}}
        before=copy.deepcopy((previous,comparisons,recovery,prompts))
        rows={r["question_id"]:r for r in runner.combine_rows(previous,comparisons,recovery,prompts)}
        self.assertIsNone(rows["choice"]["candidate_score"])
        self.assertEqual(rows["empty"]["origin"],"v11_recovery")
        self.assertIs(rows["empty"]["candidate_score"],False)
        self.assertEqual(rows["field"]["outcome"],"improved")
        self.assertEqual((previous,comparisons,recovery,prompts),before)

    def test_recovery_cannot_replace_an_existing_answer(self):
        old={"q":{"status":"kept","baseline_answer":"Answered","baseline_score":True,"candidate_score":None}}
        comparisons={"q":{"group":"g","status":"kept"}}
        with self.assertRaises(RuntimeError):
            runner.combine_rows(old,comparisons,{"q":{"status":"needs_evidence"}}, {"q":{"question_text":"Question"}})


if __name__=="__main__":
    unittest.main()
