"""Offline anonymous A/B selection over frozen v6 candidates and real SDK SSE."""
from __future__ import annotations

import asyncio
from collections import Counter
import copy
import importlib.util
import json
from pathlib import Path
import re
import unittest
from unittest.mock import patch

from evaluation import harness
from memory_modules import enterprise_pairwise_gate_v9 as protocol
from memory_modules import enterprise_facts_reader_v6 as generator_protocol
from tests import test_enterprise_candidate_gate_v8 as v8_tests
from tests import test_enterprise_blind_runner as blind
from tests import test_enterprise_pilot_runner as base
from tests.test_enterprise_evidence_pilot import fixture


class PairwiseGateProtocolTest(unittest.TestCase):
    def jobs_for_both_orders(self):
        jobs = {}
        for number in range(64):
            record, prompt = fixture(candidate=f"OLD_FINAL_SENTINEL_{number}", images=True)
            record["_generation_review"] = v8_tests.bound_review(record, prompt, "NEW_FINAL_SENTINEL")
            job = protocol.prepare_job(record, prompt)
            jobs[job["gate_answer_origins"]["A"]] = (record, prompt, job)
            if len(jobs) == 2:
                break
        self.assertEqual(set(jobs), {"ORIGINAL", "CANDIDATE"})
        return jobs

    def test_both_answers_visible_but_their_origins_are_not_and_sources_are_unchanged(self):
        for record, prompt, job in self.jobs_for_both_orders().values():
            with self.subTest(origins=job["gate_answer_origins"]):
                before = generator_protocol.prepare_job(record, prompt)
                saved_inputs = copy.deepcopy((record, prompt))
                content = job["messages"][1]["content"]
                self.assertEqual(content[:-1], before["messages"][1]["content"])
                self.assertTrue(content[-1]["text"].startswith("ANSWERS TO COMPARE (data):\n"))
                answers = json.loads(content[-1]["text"].split("\n", 1)[1])
                self.assertEqual(set(answers), {"A", "B"})
                self.assertEqual(set(answers.values()), {job["candidate_final"], "NEW_FINAL_SENTINEL"})
                expected_first = "CANDIDATE" if int(job["generation_input_sha256"][:2], 16) % 2 else "ORIGINAL"
                self.assertEqual(job["gate_answer_origins"]["A"], expected_first)
                serialized = json.dumps(job["messages"])
                for forbidden in ("SECRET_GOLD", "RECORD_GOLD", "NESTED_GOLD", "SECRET_LABEL",
                                  "ANALYSIS_SENTINEL", "OLD_REASONING_SENTINEL", "gate_answer_origins",
                                  '"ORIGINAL"', '"CANDIDATE"', "FIXED ANSWERS TO COMPARE"):
                    self.assertNotIn(forbidden, serialized)
                for forbidden in ("original answer", "candidate answer", "baseline answer"):
                    self.assertNotIn(forbidden, job["messages"][0]["content"].lower())
                self.assertFalse(job["packet_diagnostics"]["answer_origin_visible"])
                self.assertTrue(job["packet_diagnostics"]["candidate_visible"])
                self.assertEqual((record, prompt), saved_inputs)
                for name in ("catalog", "reference_index", "image_refs"):
                    self.assertEqual(job[name], before[name])

    def test_a_b_map_to_the_correct_fixed_answer_for_both_orders_and_tie_retains_old(self):
        for _, _, job in self.jobs_for_both_orders().values():
            for label, origin in job["gate_answer_origins"].items():
                with self.subTest(label=label, origin=origin):
                    result = protocol.validate_assessment(protocol.parse_assessment(label), job)
                    self.assertTrue(result["valid"])
                    changed = origin == "CANDIDATE"
                    self.assertEqual(result["decision"], "CORRECT" if changed else "KEEP")
                    self.assertEqual(result["candidate_answer"], "NEW_FINAL_SENTINEL" if changed else None)
                    self.assertEqual(result["normalized_proposal"]["answer"],
                        "NEW_FINAL_SENTINEL" if changed else job["candidate_final"])
                    self.assertEqual(result["normalized_proposal"]["selection_label"], label)
                    self.assertFalse(result["answer_origin_visible"])
            tie = protocol.validate_assessment(protocol.parse_assessment(r"\boxed{TIE}"), job)
            self.assertTrue(tie["valid"])
            self.assertEqual(tie["decision"], "KEEP")
            self.assertIsNone(tie["candidate_answer"])
            self.assertEqual(tie["normalized_proposal"]["answer"], job["candidate_final"])
            self.assertFalse(tie["unchanged_answer_support_verified"])

    def test_strict_labels_cannot_smuggle_a_third_answer_or_an_origin_hint(self):
        job = next(iter(self.jobs_for_both_orders().values()))[2]
        for text in ("a", "B", "tie", r"\boxed{ A }", r"\boxed{TIE}"):
            self.assertTrue(protocol.validate_assessment(protocol.parse_assessment(text), job)["valid"])
        for text in ("ORIGINAL", "CANDIDATE", "UNKNOWN", "A B", r"A \boxed{B}",
                     r"\boxed{A} \boxed{B}", r"\boxed{B} Explanation", "A third answer", ""):
            with self.subTest(text=text), self.assertRaises(ValueError):
                protocol.parse_assessment(text)
        for proposal in ({"selection": "A", "answer": "Third answer"}, {"selection": []},
                         {"selection": "ORIGINAL"}, {"answer": "A"}, None):
            with self.subTest(proposal=proposal):
                self.assertFalse(protocol.validate_assessment(proposal, job)["valid"])

    def test_scores_and_labels_do_not_change_anonymous_order_input_or_routing(self):
        record, prompt, before = next(iter(self.jobs_for_both_orders().values()))
        record.update(score_bool=True, score=1.0, group="GROUP_SENTINEL", answer_gold="GOLD_SENTINEL")
        record["_generation_review"].update(candidate_score=False, outcome="regressed")
        prompt.update(category="CATEGORY_SENTINEL", answer_gold="GOLD_SENTINEL")
        after = protocol.prepare_job(record, prompt)
        for name in ("messages", "input_sha256", "gate_answer_origins", "skip_status"):
            self.assertEqual(after[name], before[name])

    def test_unchanged_unknown_failed_or_invalid_generation_is_not_a_pairwise_request(self):
        for status in ("unchanged_proposal", "needs_evidence", "invalid_review", "review_failed"):
            with self.subTest(status=status):
                record, prompt = fixture()
                record["_generation_review"] = v8_tests.bound_review(record, prompt, None, status)
                job = protocol.prepare_job(record, prompt)
                self.assertEqual(job["messages"], [])
                self.assertEqual(job["skip_status"], "no_changed_candidate")
                self.assertFalse(protocol.validate_assessment({"selection": "A"}, job)["valid"])


class PairwiseGateSDKTest(unittest.TestCase):
    def setUp(self):
        import run_enterprise_pairwise_gate as wrapper
        self.wrapper = wrapper
        self.fixture = v8_tests.CandidateGateSavedRunTest()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        self.fixture.gate_runner = wrapper.engine
        self.fixture.output = self.fixture.root / "pairwise_v9"
        self.fixture.assert_request = self.assert_request
        self.origins_seen = set()

    def assert_request(self, request):
        body = json.loads(request.content)
        messages = body.pop("messages")
        self.assertEqual(body, {"model": "fixture_saved_reader", "max_tokens": 16384,
            "temperature": 0.6, "top_p": 0.95, "top_k": 20, "stream": True,
            "chat_template_kwargs": {"enable_thinking": True}})
        serialized = json.dumps(messages)
        qid = re.search(r"CASE_ID=([a-z]+)", serialized).group(1)
        record = next(row for row in self.fixture.records if row["question_id"] == qid)
        prompt = next(row for row in self.fixture.fixture.prompts if row["question_id"] == qid)
        checkpoint = json.loads((self.fixture.generation / "review_checkpoints" / qid / "result.json").read_text())
        job = protocol.prepare_job({**record, "_generation_review": checkpoint}, prompt)
        self.assertEqual(messages, job["messages"])
        answers = json.loads(messages[1]["content"][-1]["text"].split("\n", 1)[1])
        self.assertEqual(set(answers), {"A", "B"})
        candidate_label = next(label for label, answer in answers.items() if answer == self.fixture.candidates[qid])
        self.origins_seen.add(candidate_label)
        for forbidden in ("NESTED_GOLD_SENTINEL", "LABEL_SENTINEL", '"answer_gold"',
                          "ANALYSIS_SENTINEL", "ORIGINAL_SYSTEM_SENTINEL", "candidate_score",
                          "score_bool", "gate_answer_origins", '"ORIGINAL"', '"CANDIDATE"'):
            self.assertNotIn(forbidden, serialized)
        for required in (base.IMAGE_URL, base.ENTERPRISE_URL, "S2.O3",
                         "PROGRAM-EXTRACTED SAVED UI ATTRIBUTES (data):"):
            self.assertIn(required, serialized)
        return qid, candidate_label

    def test_all_changed_candidates_are_gated_and_bad_new_answer_can_damage_a_correct_old_answer(self):
        fixture = self.fixture
        calls = Counter()

        async def reply(request):
            qid, candidate_label = self.assert_request(request)
            calls[qid] += 1
            choice = "TIE" if qid == "kept" else "CANDIDATE" if qid == "invalidgate" else candidate_label
            return blind.response(choice)

        with patch.object(self.wrapper.engine, "create_async_client", return_value=base.client_for(reply)), \
             patch.object(self.wrapper.engine, "score_prediction", wraps=harness.score_prediction) as judge:
            metrics = fixture.invoke()
        self.assertEqual(calls, Counter({qid: 1 for qid in
            ("improved", "regressed", "bothwrong", "kept", "invalidgate")}))
        self.assertEqual(self.origins_seen, {"A", "B"})
        self.assertEqual(judge.call_count, 3)
        rows = fixture.rows(fixture.output, "candidate_results.jsonl")
        self.assertEqual(rows["improved"]["outcome"], "improved")
        self.assertEqual(rows["regressed"]["outcome"], "regressed")
        self.assertIs(rows["regressed"]["baseline_score"], True)
        self.assertIs(rows["regressed"]["candidate_score"], False)
        self.assertEqual(rows["bothwrong"]["outcome"], "both_wrong")
        self.assertEqual(rows["kept"]["status"], "kept")
        self.assertEqual(rows["invalidgate"]["status"], "invalid_review")
        for qid in set(rows) - {"improved", "regressed", "bothwrong"}:
            self.assertIsNone(rows[qid]["candidate_score"])
        self.assertEqual(metrics["pilot"]["baseline_correct"], 3)
        self.assertEqual(metrics["pilot"]["if_proposals_applied_correct"], 3)
        self.assertEqual(metrics["pilot"]["improved"], 1)
        self.assertEqual(metrics["pilot"]["regressed"], 1)
        self.assertEqual(metrics["transport"]["requests_started"], 5)
        self.assertEqual(metrics["stage_costs"]["generation"], fixture.generator_metrics["transport"])
        self.assertEqual(metrics["stage_costs"]["gate"], metrics["transport"])
        self.assertEqual(base.snapshot(fixture.source), fixture.source_bytes)
        self.assertEqual(base.snapshot(fixture.generation), fixture.generation_bytes)
        with patch.object(self.wrapper.engine, "create_async_client") as factory, \
             patch.object(self.wrapper.engine, "score_prediction") as judge:
            resumed = fixture.invoke()
        factory.assert_not_called()
        judge.assert_not_called()
        self.assertEqual(resumed["pilot"]["scores_reused"], 3)

    def test_sdk_runs_at_most_four_requests_and_tie_never_calls_judge(self):
        active, peak, calls = 0, 0, []
        release = asyncio.Event()

        async def reply(request):
            nonlocal active, peak
            calls.append(self.assert_request(request)[0])
            active += 1
            peak = max(peak, active)
            try:
                if len(calls) == 4:
                    release.set()
                await asyncio.wait_for(release.wait(), 1)
                await asyncio.sleep(0.01)
                return blind.response("TIE")
            finally:
                active -= 1

        with patch.object(self.wrapper.engine, "create_async_client", return_value=base.client_for(reply)), \
             patch.object(self.wrapper.engine, "score_prediction") as judge:
            metrics = self.fixture.invoke()
        judge.assert_not_called()
        self.assertEqual((peak, active, len(calls)), (4, 0, 5))
        self.assertEqual(metrics["pilot"]["if_proposals_applied_correct"], 3)

    def test_dev_and_full_private_engines_leave_all_older_methods_unchanged(self):
        import run_enterprise_blind_reader as v5
        import run_enterprise_facts_reader as v6
        import run_enterprise_conservative_reader as v7
        import run_enterprise_candidate_gate as v8
        modules = (v5, v6.engine, v7, v8)
        names = ("METHOD", "METHOD_FILES", "OUTPUT_NAME", "ROOT", "__file__", "protocol", "run_pilot",
                 "MAX_TOKENS", "CONCURRENCY", "REQUEST_TIMEOUT_SECONDS")
        before = {module: {name: getattr(module, name) for name in names} for module in modules}
        files = {v8.ROOT / name: (v8.ROOT / name).read_bytes() for name in
            ("run_enterprise_blind_reader.py", "run_enterprise_facts_reader.py",
             "run_enterprise_conservative_reader.py", "run_enterprise_candidate_gate.py",
             "memory_modules/enterprise_blind_reader_v5.py", "memory_modules/enterprise_facts_reader_v6.py",
             "memory_modules/enterprise_conservative_reader_v7.py", "memory_modules/enterprise_candidate_gate_v8.py")}
        for filename in ("run_enterprise_pairwise_gate.py", "run_enterprise_pairwise_gate_abs.py"):
            path = v8.ROOT / filename
            spec = importlib.util.spec_from_file_location("_v9_isolation_" + path.stem, path)
            imported = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(imported)
            for module in modules:
                self.assertEqual(before[module], {name: getattr(module, name) for name in names})
                self.assertIsNot(imported.engine, module)
            self.assertIsNot(imported.engine, self.wrapper.engine)
            self.assertIs(imported.engine.protocol, protocol)
            self.assertIs(imported.engine.run_pilot.__globals__, imported.engine.__dict__)
            self.assertEqual(imported.engine.MAX_TOKENS, 16384)
            self.assertEqual(imported.engine.CONCURRENCY, 4)
            self.assertEqual(imported.engine.REQUEST_TIMEOUT_SECONDS, 450)
            self.assertEqual(Path(imported.engine.__file__).resolve(), path.resolve())
            self.assertIn(filename, imported.engine.METHOD_FILES)
            self.assertIn("memory_modules/enterprise_pairwise_gate_v9.py", imported.engine.METHOD_FILES)
        self.assertEqual(files, {path: path.read_bytes() for path in files})
        self.assertEqual(base.snapshot(self.fixture.generation), self.fixture.generation_bytes)


if __name__ == "__main__":
    unittest.main()
