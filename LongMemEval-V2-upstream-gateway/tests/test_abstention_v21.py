"""Only v21's new focus boundary; v20's existing 40 tests remain unchanged."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack, redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import run_abstention_v20 as frozen_v20
from tests.test_abstention_v20 import engine_state, fixture
from tests.test_review_web_evidence import record

FROZEN_V20 = engine_state(frozen_v20)

import run_abstention_v21 as runner

protocol = runner.protocol
CURRENT = "CURRENT_V17_SECRET"


def job_for(prompt, current=CURRENT, source=None):
    source = record(prompt, "OLD_ANSWER_SECRET", False) if source is None else source
    return protocol.build_generation_job(source, prompt, current, domain="enterprise")


def selection(job, pool=None):
    job["v21_generation_result"] = protocol.validate_program_job(job)
    proposed = job["v21_generation_result"].get("answer")
    if pool is None:
        pool = [job["candidate_final"], "OLDER_POOL_SECRET", proposed]
    return protocol.build_selection_job(job, pool, job["candidate_final"], domain="enterprise")


class V21BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        for name in ("create_async_client", "load_credentials", "score_prediction"):
            self.enterContext(patch.object(runner.engine, name, side_effect=AssertionError(name + " forbidden")))
        self.enterContext(patch.object(runner.engine.transport, "probe_one", side_effect=AssertionError("HTTP forbidden")))

    def check_focus_parts(self, job, selected):
        instructions = selected["messages"][0]["content"]
        parts = selected["messages"][1]["content"]
        locator = json.loads(parts[1]["text"].split("\n", 1)[1])
        view = json.loads(parts[2]["text"].split("\n", 1)[1])
        expected_view, images, bindings = frozen_v20.protocol.selection_view(job)
        expected_instructions, expected_locator = protocol.focus_instructions_and_navigation(job, expected_view)
        self.assertEqual(instructions, expected_instructions)
        self.assertEqual(locator, expected_locator)
        self.assertEqual(view, expected_view)
        self.assertEqual(parts[3:-1], images)
        self.assertEqual(selected["packet_diagnostics"]["selection_image_bindings"], bindings)
        self.assertEqual({binding["ref"]: binding for binding in bindings}, job["image_refs"])
        self.assertLess(len(instructions), len(frozen_v20.protocol.SELECTION_INSTRUCTIONS))
        self.assertEqual(selected["packet_diagnostics"]["selection_navigation_sha256"], protocol.base._hash(locator))
        self.assertEqual(selected["packet_diagnostics"]["selection_instructions_sha256"], protocol.base._hash(instructions))
        self.assertEqual(selected["packet_diagnostics"]["selection_component_view_sha256"], protocol.base._hash(view))
        self.assertEqual(set(selected["gate_answers"].values()),
                         {job["candidate_final"], job["program_candidate"]["answer"]})
        encoded = json.dumps([instructions, locator], ensure_ascii=False)
        # A short existing answer may occur naturally in a source quote. Only
        # planted metadata sentinels test whether private answer fields leaked.
        for secret in ("CURRENT_V17_SECRET", "CHANGED_CURRENT_SECRET", "OLDER_POOL_SECRET",
                       "OLD_ANSWER_SECRET", "GOLD_SECRET", "CATEGORY_SECRET"):
            self.assertNotIn(secret, encoded)
        self.assertNotIn(job["program_candidate"]["answer"], encoded)
        return instructions, locator, view

    def test_focus_and_locator_ignore_current_old_answers_gold_grades_and_qid(self):
        for kind in ("retained", "owned"):
            with self.subTest(kind=kind):
                prompt = fixture(kind)
                source = record(prompt, "OLD_ANSWER_SECRET", False)
                first = job_for(prompt, source=source)
                selected = selection(first)
                expected = self.check_focus_parts(first, selected)
                # The locator is source-only even when called with a different
                # candidate text whose receipt hash has been updated. The full
                # protocol separately rejects such a changed generation input.
                changed_answer = copy.deepcopy(first)
                candidate = changed_answer["program_candidate"]
                candidate["answer"] = "CANDIDATE_ANSWER_SECRET"
                candidate["proof_sha256"] = protocol.base._hash(
                    {key: value for key, value in candidate.items() if key != "proof_sha256"})
                self.assertEqual(protocol.focus_instructions_and_navigation(changed_answer, expected[2]), expected[:2])
                prompt = copy.deepcopy(prompt)
                source = copy.deepcopy(source)
                prompt.update(question_id="different_id", answer_gold="GOLD_SECRET",
                    is_abstention_problem=True, category="CATEGORY_SECRET", question_item={"answer": "GOLD_SECRET"})
                source.update(question_id="different_id", response_raw="CHANGED_OLD_ANSWER_SECRET",
                    response_parsed_boxed="CHANGED_OLD_ANSWER_SECRET", score_bool=True,
                    answer_gold="GOLD_SECRET", category="CATEGORY_SECRET")
                changed = job_for(prompt, "CHANGED_CURRENT_SECRET", source)
                actual = self.check_focus_parts(changed, selection(changed))
                self.assertEqual(actual, expected)
                self.assertEqual(first["candidate_receipts"], changed["candidate_receipts"])
                self.assertEqual(first["raw_evidence_parts"], changed["raw_evidence_parts"])

    def test_new_focus_identity_binds_messages_and_cannot_expand_candidate_pool(self):
        prompt = fixture("owned")
        source = record(prompt, "OLD_ANSWER_SECRET", False)
        previous = frozen_v20.protocol.build_generation_job(source, prompt, CURRENT, domain="enterprise")
        previous["v20_generation_result"] = frozen_v20.protocol.validate_program_job(previous)
        old_selection = frozen_v20.protocol.build_selection_job(previous,
            [CURRENT, previous["program_candidate"]["answer"]], CURRENT, domain="enterprise")
        job = job_for(prompt, source=source)
        chosen = selection(job)
        self.check_focus_parts(job, chosen)
        self.assertEqual(job["candidate_receipts"], previous["candidate_receipts"])
        self.assertEqual(job["raw_evidence_parts"], previous["raw_evidence_parts"])
        self.assertNotEqual(job["input_sha256"], previous["input_sha256"])
        self.assertNotEqual(job["source_input_sha256"], previous["source_input_sha256"])
        self.assertNotEqual(chosen["input_sha256"], old_selection["input_sha256"])
        expected = protocol.base._hash({"method": protocol.SELECTION_METHOD, "domain": "enterprise",
            "source_input_sha256": job["source_input_sha256"], "messages": chosen["messages"],
            "answers": chosen["gate_answers"], "current_answer": CURRENT, "skip_status": chosen["skip_status"]})
        self.assertEqual(chosen["input_sha256"], expected)
        repeated = selection(job, [job["program_candidate"]["answer"], "ANOTHER_OLDER_SECRET", CURRENT])
        self.assertEqual(chosen["messages"], repeated["messages"])
        self.assertEqual(chosen["input_sha256"], repeated["input_sha256"])
        forged = copy.deepcopy(job)
        forged["v21_generation_result"]["answer"] = "FORGED_PROPOSAL"
        with self.assertRaisesRegex(ValueError, "frozen_program_generation_result_mismatch"):
            protocol.build_selection_job(forged, [CURRENT, "FORGED_PROPOSAL"], CURRENT, domain="enterprise")
        self.assertEqual(protocol.parse_selection(r"\boxed{UNRESOLVED}", chosen)["answer"], CURRENT)
        self.assertEqual(protocol.parse_selection(r"\boxed{invented answer}", chosen)["status"], "invalid")

    def test_all_211_keep_v17_four_candidates_zero_generation_http_and_identical_component_images(self):
        with ExitStack() as stack:
            context = runner.FrozenInput("enterprise", runner.engine.DEFAULT_SOURCES["enterprise"],
                runner.engine.DEFAULT_BASELINES["enterprise"], stack, runner.engine.EXPECTED_COUNTS["enterprise"], 155)
            self.assertEqual(len(context.selected), 211)
            self.assertEqual(context.current_root.name, "abstention_v17_20260922")
            self.assertEqual(context.identity["current_baseline"]["correct"], 152)
            self.assertEqual(context.identity["current_baseline"]["abstention_correct"], 26)
            self.assertEqual(context.identity["current_baseline"]["score_reuse_priority"],
                             ["v17", "v13", "v11", "source", "v6", "v5"])
            self.assertEqual((runner.engine.CONCURRENCY, runner.engine.MAX_TOKENS,
                              runner.engine.REQUEST_TIMEOUT_SECONDS), (8, 16384, 450))
            jobs = {("enterprise", qid): job for qid, job in context.jobs.items()}
            with tempfile.TemporaryDirectory() as directory, \
                 patch.object(runner, "_model_request_job", side_effect=AssertionError("No generation model")), \
                 redirect_stdout(io.StringIO()):
                results = asyncio.run(runner.run_phase("generation", {"enterprise": context}, jobs, Path(directory), "test"))
                self.assertEqual(len(results), 211)
                self.assertTrue(all(value["model_request"] is False for value in results.values()))
                self.assertEqual(list(Path(directory).rglob("attempt_*.json")), [])
            eligible = [job for job in context.jobs.values() if not job["skip_status"]]
            self.assertEqual(len(eligible), 4)
            self.assertTrue(all(context.groups[job["question_id"]] == "abstention" for job in eligible))
            for job in eligible:
                self.check_focus_parts(job, selection(job))
                qid = job["question_id"]
                previous = frozen_v20.protocol.build_generation_job(context.records[qid], context.prompts[qid],
                    context.predictions[qid]["answer"], domain="enterprise")
                self.assertEqual(job["candidate_receipts"], previous["candidate_receipts"])
                self.assertEqual(job["raw_evidence_parts"], previous["raw_evidence_parts"])
            self.assertEqual(engine_state(frozen_v20), FROZEN_V20)
            self.assertIsNot(runner.engine, frozen_v20.engine)
            self.assertTrue(set(runner.EXTENSION_METHOD_FILES).issubset(context.method_hashes))
            context.verify()


if __name__ == "__main__":
    unittest.main()
