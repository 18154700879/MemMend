"""Offline checks for answer identity, frozen fallback and score-independent routing."""
import copy
import unittest

from memory_modules import enterprise_multi_candidate_gate_v10 as gate
from tests.test_enterprise_evidence_pilot import fixture


def make_job(first="NEW_V5", second="NEW_V6", retained=None):
    record, prompt = fixture(candidate="OLD_FINAL_SENTINEL", images=True)
    members = {}
    for generator, answer in ((gate.blind, first), (gate.facts, second)):
        job = generator.prepare_job(record, prompt)
        validation = generator.validate_assessment({"answer": answer or "UNKNOWN"}, job)
        members[generator.METHOD] = {"input_sha256": job["input_sha256"], "terminal": True,
            "status": "correction_proposed" if answer else "needs_evidence",
            "decision": validation["decision"], "candidate_answer": validation.get("candidate_answer"),
            "validation": validation}
    record["_generation_review"] = {"members": members,
        "retained_review": {"status": "correction_proposed" if retained else "kept", "candidate_answer": retained}}
    return record, prompt, gate.prepare_job(record, prompt)


class MultiCandidateProtocolTest(unittest.TestCase):
    def test_complete_pool_preserves_original_sources_and_hides_origins(self):
        record, prompt, job = make_job()
        before = gate.facts.prepare_job(record, prompt)
        self.assertEqual(job["messages"][1]["content"][:-1], before["messages"][1]["content"])
        self.assertEqual(set(job["gate_answers"].values()), {"OLD_FINAL_SENTINEL", "NEW_V5", "NEW_V6"})
        serialized = str(job["messages"])
        for secret in ("SECRET_GOLD", "RECORD_GOLD", "ANALYSIS_SENTINEL", "OLD_REASONING_SENTINEL",
                       "generation_member_statuses", "gate_answer_origins", gate.blind.METHOD, gate.facts.METHOD):
            self.assertNotIn(secret, serialized)

    def test_every_label_selects_exact_answer_and_tie_retains_v9(self):
        _, _, job = make_job(retained="NEW_V6")
        before = copy.deepcopy(job)
        for label, answer in job["gate_answers"].items():
            result = gate.validate_assessment(gate.parse_assessment("Decisive evidence. \\boxed{"+label+"}"), job)
            self.assertTrue(result["valid"])
            self.assertEqual(result["normalized_proposal"]["answer"], answer)
            self.assertEqual(result["decision"], "KEEP" if answer == "NEW_V6" else "CORRECT")
        self.assertEqual(gate.validate_assessment({"selection": "TIE"}, job)["normalized_proposal"]["answer"], "NEW_V6")
        self.assertEqual(job, before)

    def test_routing_order_and_inputs_ignore_scores_gold_and_cohort_labels(self):
        record, prompt, before = make_job()
        record.update(score_bool=True, score=0.1, answer_gold="SECRET_LABEL", group="SECRET_GROUP")
        prompt.update(answer_gold="OTHER_GOLD", category="OTHER_CATEGORY")
        for member in record["_generation_review"]["members"].values():
            member.update(candidate_score=False, outcome="regressed")
        after = gate.prepare_job(record, prompt)
        for key in ("input_sha256", "messages", "gate_answers", "skip_status"):
            self.assertEqual(after[key], before[key])

    def test_exact_deduplication_and_unavailable_candidates(self):
        self.assertEqual(len(make_job(first="SAME", second="SAME")[2]["gate_answers"]), 2)
        self.assertEqual(len(make_job(first=None)[2]["gate_answers"]), 2)
        job = make_job(first=None, second=None)[2]
        self.assertEqual(job["messages"], [])
        self.assertEqual(job["skip_status"], "no_changed_candidate")
        self.assertFalse(gate.validate_assessment({"selection": "TIE"}, job)["valid"])

    def test_identity_corruption_and_outside_retained_answer_are_rejected(self):
        record, prompt, _ = make_job()
        record["_generation_review"]["members"][gate.blind.METHOD]["input_sha256"] = "bad"
        with self.assertRaises(ValueError):
            gate.prepare_job(record, prompt)
        with self.assertRaises(ValueError):
            make_job(retained="UNSUPPLIED_ANSWER")

    def test_explanation_is_accepted_but_only_one_complete_terminal_selection(self):
        for text, label in (("b", "B"), ("The requested relation favours A. \\boxed{ A }", "A"),
                            ("No supported distinction. \\boxed{TIE}", "TIE")):
            self.assertEqual(gate.parse_assessment(text), {"selection": label})
        for text in ("", "A B", "\\boxed{D}", "\\boxed{A} trailing", "\\boxed{A} \\boxed{B}",
                     "\\boxed{New answer text}", "\\boxed{A", '{"selection":"A"}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                gate.parse_assessment(text)
        job = make_job(first=None)[2]
        self.assertFalse(gate.validate_assessment({"selection": "C"}, job)["valid"])
        self.assertFalse(gate.validate_assessment({"selection": "A", "answer": "invented"}, job)["valid"])


if __name__ == "__main__":
    unittest.main()
