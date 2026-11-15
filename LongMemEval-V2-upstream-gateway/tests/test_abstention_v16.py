"""Offline contracts for program proposals, full-packet selection and v16 resume."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from tests import test_abstention_v15 as overlay_fixtures
from tests.test_abstention_sort_candidates import prompt as sort_prompt
from tests.test_review_web_evidence import record
import run_abstention_v13 as frozen_v13
import run_abstention_v15 as frozen_v15


def runner_state(module):
    engine = module.engine
    return (engine, engine.METHOD, engine.LAUNCHER, engine.protocol, engine.FrozenInput,
            engine.run, engine.run_phase, engine.request_job, engine.atomic_write_json,
            engine.atomic_write_jsonl, engine.payload_sha256, dict(engine.DEFAULT_SOURCES))


FROZEN_V13 = runner_state(frozen_v13)
FROZEN_V15 = runner_state(frozen_v15)

import run_abstention_v16 as runner

protocol = runner.protocol


def make_job(qid="fixture", current="CURRENT_SENTINEL"):
    prompt = sort_prompt()
    prompt["question_id"] = qid
    original = record(prompt, "ORIGINAL_SENTINEL", True)
    return protocol.build_generation_job(original, prompt, current, domain="enterprise")


def image_parts(messages):
    return [part for message in messages if isinstance(message["content"], list)
            for part in message["content"] if part.get("type") == "image_url"]


class V16ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))

    def test_program_proposal_is_independent_of_old_answers_grades_and_labels(self):
        prompt = sort_prompt()
        original = record(prompt, "OLD_SENTINEL", True)
        first = protocol.build_generation_job(original, prompt, "CURRENT_SENTINEL", domain="enterprise")
        original.update(response_raw="OTHER_OLD_SENTINEL", response_parsed_boxed="OTHER_OLD_SENTINEL",
                        score_bool=False, answer_gold="RECORD_GOLD_SENTINEL", category="RECORD_CATEGORY")
        prompt.update(answer_gold="PROMPT_GOLD_SENTINEL", is_abstention_problem=True,
                      category="PROMPT_CATEGORY", question_item={"answer": "NESTED_GOLD_SENTINEL"})
        second = protocol.build_generation_job(original, prompt, "OTHER_CURRENT_SENTINEL", domain="enterprise")
        self.assertEqual(first["program_sort_candidate"], second["program_sort_candidate"])
        self.assertEqual(first["source_messages"], second["source_messages"])
        self.assertEqual(second["messages"], [])
        self.assertEqual(second["packet_diagnostics"]["generation_model_calls"], 0)
        proposal = second["program_sort_candidate"]
        self.assertEqual(proposal["proof_sha256"], protocol.base._hash(
            {key: value for key, value in proposal.items() if key != "proof_sha256"}))
        serialized = json.dumps([proposal, second["source_messages"]])
        for sentinel in ("OLD_SENTINEL", "CURRENT_SENTINEL", "GOLD_SENTINEL", "RECORD_CATEGORY", "PROMPT_CATEGORY"):
            self.assertNotIn(sentinel, serialized)
        self.assertNotEqual(first["input_sha256"], second["input_sha256"])

    def test_selector_restores_every_original_part_and_only_current_program_candidate(self):
        job = make_job()
        original = copy.deepcopy(job["source_messages"])
        proposal = job["program_sort_candidate"]["answer"]
        job["v16_generation_result"] = {"status": "proposal", "answer": proposal}
        selected = protocol.build_selection_job(job, ["CURRENT_SENTINEL", "OLDER_POOL_SENTINEL", proposal],
                                                "CURRENT_SENTINEL", domain="enterprise")
        self.assertEqual(selected["messages"][1]["content"][:-1], original[1]["content"])
        self.assertEqual(image_parts(selected["messages"]), image_parts(original))
        self.assertTrue(image_parts(original))
        self.assertEqual(set(selected["gate_answers"].values()), {"CURRENT_SENTINEL", proposal})
        self.assertNotIn("OLDER_POOL_SENTINEL", json.dumps(selected["messages"]))
        self.assertEqual(job["source_messages"], original)
        self.assertEqual(job["messages"], [])
        self.assertTrue(selected["packet_diagnostics"]["full_packet_selection_required"])
        self.assertEqual(protocol.parse_selection("UNRESOLVED", selected)["answer"], "CURRENT_SENTINEL")
        self.assertEqual(protocol.parse_selection("\\boxed{invented answer}", selected)["status"], "invalid")

    def test_skips_and_identical_candidates_do_not_reintroduce_older_answers(self):
        job = make_job()
        skipped = {**copy.deepcopy(job["program_sort_candidate"]), "status": "skip", "answer": None,
                   "skip_reason": "outside_narrow_sort_question_contract"}
        with patch.object(protocol, "build_sort_candidate", return_value=skipped):
            prompt = sort_prompt()
            job = protocol.build_generation_job(record(prompt, "old", True), prompt, "current", domain="enterprise")
        self.assertEqual(job["skip_status"], skipped["skip_reason"])
        job["v16_generation_result"] = {"status": "skipped", "answer": None}
        result = protocol.build_selection_job(job, ["current", "older"], "current", domain="enterprise")
        self.assertEqual(result["messages"], [])
        self.assertEqual(set(result["gate_answers"].values()), {"current"})
        candidate = make_job()["program_sort_candidate"]["answer"]
        same = make_job(current=candidate)
        same["v16_generation_result"] = {"status": "kept", "answer": candidate}
        self.assertEqual(protocol.build_selection_job(same, [candidate, "older"], candidate,
                                                     domain="enterprise")["messages"], [])

    def test_candidate_and_selection_hashes_bind_changed_evidence_and_fixed_answers(self):
        job = make_job()
        changed = copy.deepcopy(job["program_sort_candidate"])
        changed["proof"]["diagnostic_change"] = "different recorded witness"
        changed["proof_sha256"] = protocol.base._hash({k: v for k, v in changed.items() if k != "proof_sha256"})
        with patch.object(protocol, "build_sort_candidate", return_value=changed):
            other = make_job()
        self.assertNotEqual(other["input_sha256"], job["input_sha256"])
        self.assertNotEqual(other["source_input_sha256"], job["source_input_sha256"])
        with self.assertRaisesRegex(ValueError, "missing_frozen_v16"):
            protocol.build_selection_job(job, ["CURRENT_SENTINEL"], "CURRENT_SENTINEL", domain="enterprise")
        prompt = sort_prompt()
        with self.assertRaisesRegex(ValueError, "enterprise_only"):
            protocol.build_generation_job(record(prompt, "old", True), prompt, "current", domain="web")


class V16ProgramRequestTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        for name in ("create_async_client", "load_credentials", "score_prediction"):
            self.enterContext(patch.object(runner.engine, name, side_effect=AssertionError(name + " forbidden")))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.context = SimpleNamespace(domain="enterprise")

    def call(self, job, directory=None):
        return asyncio.run(runner.request_job("generation", self.context, job, directory or self.root, "run", {}))

    def test_fresh_and_resumed_program_generation_never_call_client_parser_or_http(self):
        job = make_job()
        with patch.object(runner, "_base_request_job", side_effect=AssertionError("HTTP generation forbidden")), \
             patch.object(protocol, "parse_generation", side_effect=AssertionError("Model parser forbidden")):
            first = self.call(job)
            self.assertEqual(self.call(copy.deepcopy(job)), first)
        self.assertEqual(first["status"], "proposal")
        self.assertEqual(first["answer"], job["program_sort_candidate"]["answer"])
        self.assertFalse(first["model_request"])
        self.assertEqual(first["program_proof"], job["program_sort_candidate"]["proof"])
        self.assertEqual(first["program_proof_sha256"], job["program_sort_candidate"]["proof_sha256"])
        self.assertFalse(list(self.root.rglob("attempt_*.json")))

    def test_skipped_and_unchanged_program_outcomes_are_deterministic(self):
        candidate = make_job()["program_sort_candidate"]["answer"]
        same = make_job(qid="same", current=candidate)
        self.assertEqual(self.call(same)["status"], "kept")
        skipped = make_job(qid="skip")
        skipped["skip_status"] = "missing_original_source_image"
        skipped["program_sort_candidate"] = None
        outcome = self.call(skipped)
        self.assertEqual(outcome["status"], "skipped")
        self.assertIsNone(outcome["answer"])
        self.assertEqual(outcome["skip_status"], skipped["skip_status"])
        self.assertEqual(self.call(skipped), outcome)

    def test_checkpoint_changed_answer_proof_identity_or_model_flag_is_rejected(self):
        job = make_job()
        for key, replacement in (("answer", "altered"), ("program_proof", {}),
                                 ("program_proof_sha256", "altered"), ("input_sha256", "altered"),
                                 ("run_fingerprint", "altered"), ("model_request", True),
                                 ("status", "kept")):
            with self.subTest(key=key):
                destination = self.root / key
                first = self.call(job, destination)
                path = destination / "generation/enterprise/fixture/result.json"
                path.write_text(json.dumps({**first, key: replacement}))
                with self.assertRaisesRegex(RuntimeError, "Program generation checkpoint differs"):
                    self.call(job, destination)

    def test_http_attempt_is_never_accepted_even_beside_valid_program_checkpoint(self):
        job = make_job()
        self.call(job)
        path = self.root / "generation/enterprise/fixture/attempt_000001.json"
        path.write_text(json.dumps({"status": "interrupted"}))
        with self.assertRaisesRegex(RuntimeError, "must not contain HTTP attempts"):
            self.call(job)

    def test_run_phase_rebuilds_frozen_outcome_for_fresh_and_resumed_jobs(self):
        key = ("enterprise", "fixture")
        original = make_job()
        for _ in range(2):
            jobs = {key: copy.deepcopy(original)}
            with patch.object(runner, "_base_request_job", side_effect=AssertionError("No HTTP generation")), \
                 patch.object(protocol, "parse_generation", side_effect=AssertionError("No model parsing")), \
                 redirect_stdout(io.StringIO()):
                results = asyncio.run(runner.run_phase("generation", {"enterprise": self.context}, jobs, self.root, "run"))
            self.assertEqual(jobs[key]["v16_generation_result"],
                             {"status": "proposal", "answer": original["program_sort_candidate"]["answer"]})
            self.assertNotIn("v13_generation_result", jobs[key])
            self.assertEqual(results[key]["input_sha256"], original["input_sha256"])
        self.assertFalse(list(self.root.rglob("attempt_*.json")))

    def test_selection_still_delegates_to_model_stage_with_full_packet(self):
        job = make_job()
        proposal = self.call(job)
        job["v16_generation_result"] = {"status": proposal["status"], "answer": proposal["answer"]}
        selected = protocol.build_selection_job(job, ["CURRENT_SENTINEL", proposal["answer"]],
                                                "CURRENT_SENTINEL", domain="enterprise")
        expected = {"status": "selected", "answer": proposal["answer"]}
        with patch.object(runner, "_base_request_job", new=AsyncMock(return_value=expected)) as request:
            result = asyncio.run(runner.request_job("selection", self.context, selected, self.root, "run", {}))
        request.assert_awaited_once()
        self.assertEqual(result, expected)
        self.assertEqual(request.await_args.args[2]["messages"][1]["content"][:-1],
                         job["source_messages"][1]["content"])

    def test_inherited_full_run_keeps_normal_selection_diagnostic(self):
        ids = ("abstention", "normal")
        prompts, records, jobs = {}, {}, {}
        for qid in ids:
            prompt = sort_prompt()
            prompt.update(question_id=qid, is_abstention_problem=qid == "abstention")
            prompts[qid] = prompt
            records[qid] = record(prompt, "original " + qid, qid == "normal")
            jobs[qid] = protocol.build_generation_job(records[qid], prompt, "current " + qid, domain="enterprise")
        context = SimpleNamespace(domain="enterprise", jobs=jobs, selected=list(ids),
            groups={"abstention": "abstention", "normal": "normal_control"}, records=records, prompts=prompts,
            predictions={qid: {"answer": "current " + qid, "score_bool": qid == "normal"} for qid in ids},
            frozen_answers={"v6": {}, "v5": {}}, method_hashes={}, identity={"fixture": "v16"}, verify=lambda: None)
        selected_ids = []

        async def model_selection(phase, context, job, destination, fingerprint, clients):
            self.assertEqual(phase, "selection")
            self.assertEqual(job["messages"][1]["content"][:-1], job["source_messages"][1]["content"])
            selected_ids.append(job["question_id"])
            return {"status": "selected", "answer": job["program_sort_candidate"]["answer"]}

        with patch.object(runner.engine, "FrozenInput", return_value=context), \
             patch.object(runner, "_base_request_job", side_effect=model_selection), \
             patch.object(runner.engine, "score_answer", side_effect=lambda ctx, qid, *args: (qid == "abstention", "fixture")), \
             redirect_stdout(io.StringIO()):
            result = runner.run(output_dir=self.root / "output", sources={"enterprise": self.root / "source"},
                baselines={"enterprise": self.root / "baseline"}, controls_per_domain=1,
                expected_counts={"enterprise": {"total": 2, "abstention": 1}})
        self.assertEqual(set(selected_ids), set(ids))
        self.assertEqual(result["transport"]["generation"]["requests"], 0)
        rows = runner.engine.indexed(self.root / "output/candidate_results.jsonl")
        self.assertEqual(rows["normal"]["final_answer"], jobs["normal"]["program_sort_candidate"]["answer"])
        self.assertEqual(rows["normal"]["applied_answer"], "current normal")
        self.assertTrue(rows["normal"]["applied_score"])
        self.assertEqual(rows["abstention"]["applied_answer"], jobs["abstention"]["program_sort_candidate"]["answer"])
        self.assertFalse(list((self.root / "output/generation").rglob("attempt_*.json")))


class V16OverlayTest(unittest.TestCase):
    """Reuse fixture construction, not v15 assertions or its runtime instance."""
    write = staticmethod(overlay_fixtures.V15OverlayTest.write)
    reseal = overlay_fixtures.V15OverlayTest.reseal
    fake_parent = overlay_fixtures.V15OverlayTest.fake_parent
    build = overlay_fixtures.V15OverlayTest.build

    def setUp(self):
        self.enterContext(patch.object(overlay_fixtures, "runner", runner))
        overlay_fixtures.V15OverlayTest.setUp(self)

    def test_import_and_dependencies_are_isolated_and_source_changes_fail_verification(self):
        context = self.build()
        self.assertEqual(runner_state(frozen_v13), FROZEN_V13)
        self.assertEqual(runner_state(frozen_v15), FROZEN_V15)
        self.assertIsNot(runner.engine, frozen_v13.engine)
        self.assertIsNot(runner.engine, frozen_v15.engine)
        self.assertIs(runner.engine.request_job, runner.request_job)
        required = {"run_abstention_v16.py", "memory_modules/abstention_evidence_v16.py",
                    "memory_modules/abstention_sort_candidates.py", "memory_modules/abstention_single_state_index.py"}
        self.assertTrue(required.issubset(context.identity["extension_method_sha256"]))
        self.assertNotIn("run_abstention_v15.py", context.identity["extension_method_sha256"])
        target = runner.ROOT / "memory_modules/abstention_sort_candidates.py"
        real_hash = runner.engine.file_sha256
        with patch.object(runner.engine, "file_sha256", side_effect=lambda path:
                          "changed" if Path(path) == target else real_hash(path)):
            with self.assertRaisesRegex(RuntimeError, "Frozen method changed"):
                context.verify()

    def test_current_baseline_is_completed_v13_and_normal_overlay_is_unapplied(self):
        context = self.build()
        self.assertEqual(context.predictions["abs_gain"]["answer"], "v13 correct")
        self.assertEqual(context.predictions["normal_changed"]["answer"], "v11 normal")
        self.assertEqual(context.jobs["abs_gain"]["candidate_final"], "v13 correct")
        self.assertEqual(context.identity["current_baseline"]["method"], runner.OVERLAY_METHOD)
        self.assertEqual(context.identity["generation_inputs"], {qid: job["input_sha256"] for qid, job in context.jobs.items()})
        self.assertEqual(context.exact_score("abs_gain", "v13 correct")[:2], (True, "v13"))

    def test_metadata_and_domains_keep_program_generation_and_full_selector_explicit(self):
        identity = {"method": runner.METHOD, "inputs": {}, "runtime": {}}
        digest = runner.payload_sha256(identity)
        self.assertEqual(runner.payload_sha256(identity), digest)
        self.assertEqual(identity["current_baseline"], "completed_v13_abs_only")
        self.assertEqual(identity["cache_priority"], list(runner.SCORE_PRIORITY))
        metrics = {"method": runner.METHOD, "notes": [], "transport": {"generation": {"requests": 0}}}
        path = self.root / "new-output/aggregated_metrics.json"
        runner.write_json(path, metrics)
        saved = json.loads(path.read_text())
        self.assertIn("program_sort_candidate_no_model_call", saved["generation_policy"])
        self.assertIn("full_packet_model_selection", saved["generation_policy"])
        self.assertEqual(saved["transport"]["generation"]["requests"], 0)
        with self.assertRaisesRegex(RuntimeError, "only supports Enterprise"):
            runner.run(output_dir=self.root / "out", domains=("web",), dry_run=True)
        with self.assertRaisesRegex(RuntimeError, "overlaps frozen v13"):
            runner.run(output_dir=self.overlay / "nested", dry_run=True)


if __name__ == "__main__":
    unittest.main()
