"""Offline contracts for zero-model proposals and complete-component v20 views."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack, redirect_stdout
import copy
import hashlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run_abstention_v13 as frozen_v13
import run_abstention_v17 as frozen_v17
import run_abstention_v18 as frozen_v18
import run_abstention_v19 as frozen_v19
from tests.test_abstention_retained_field_candidates import fixture as retained_fixture, refresh
from tests.test_abstention_owned_button_candidates import prompt as owned_fixture
from tests.test_review_web_evidence import record
from tests.test_web_review_packet import data_url


def engine_state(module):
    engine = module.engine
    return (engine, engine.METHOD, engine.LAUNCHER, engine.protocol, engine.FrozenInput,
            engine.run, engine.run_phase, engine.request_job, engine.atomic_write_json,
            engine.atomic_write_jsonl, engine.payload_sha256, dict(engine.DEFAULT_SOURCES))


OLD_STATES = [(module, engine_state(module)) for module in (frozen_v13, frozen_v17, frozen_v18, frozen_v19)]

import run_abstention_v20 as runner

protocol = runner.protocol
CURRENT = "CURRENT_V17_SECRET"


def fixture(kind="retained", qid="fixture"):
    prompt = retained_fixture() if kind == "retained" else owned_fixture()
    prompt["question_id"] = qid
    prompt["question_image"] = data_url("question image original")
    prompt["memory_context"].insert(0, {"type": "text", "value": "## Support Analysis\nANALYSIS_SECRET"})
    for part in prompt["memory_context"]:
        if part["type"] == "text" and part["value"].startswith("State "):
            part["value"] += "[9999] StaticText 'OUTSIDE_ORIGINAL_AX_SENTINEL'\n"
    refresh(prompt)
    return prompt


def make_job(kind="retained", qid="fixture", current=CURRENT, prompt=None):
    prompt = fixture(kind, qid) if prompt is None else prompt
    return protocol.build_generation_job(record(prompt, "OLD_ANSWER_SECRET", True), prompt, current,
                                         domain="enterprise")


def freeze(job):
    candidate = job["program_candidate"]
    if job["skip_status"]:
        outcome = {"status": "skipped", "answer": None}
    else:
        outcome = {"status": "kept" if candidate["answer"] == job["candidate_final"] else "proposal",
                   "answer": candidate["answer"]}
    job["v20_generation_result"] = outcome
    return job


def select(job, older=()):
    proposal = job["v20_generation_result"].get("answer")
    answers = [job["candidate_final"], *older] + ([proposal] if proposal is not None else [])
    return protocol.build_selection_job(job, answers, job["candidate_final"], domain="enterprise")


class OfflineTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        for name in ("create_async_client", "load_credentials", "score_prediction"):
            self.enterContext(patch.object(runner.engine, name, side_effect=AssertionError(name + " forbidden")))
        self.enterContext(patch.object(runner.engine.transport, "probe_one", side_effect=AssertionError("HTTP forbidden")))


class V20ProtocolTest(OfflineTest):
    def test_retained_and_owned_proposals_require_selection_and_make_no_generation_prompt(self):
        for kind in ("retained", "owned"):
            with self.subTest(kind=kind):
                job = make_job(kind)
                self.assertIsNone(job["skip_status"])
                self.assertEqual(job["messages"], [])
                self.assertEqual(job["packet_diagnostics"]["generation_model_calls"], 0)
                self.assertEqual(len(job["candidate_receipts"]), 4)
                self.assertEqual(sum(c["status"] == "candidate" for c in job["candidate_receipts"]), 1)
                candidate = job["program_candidate"]
                self.assertTrue(candidate["proof"]["requires_full_packet_selection"])
                self.assertFalse(candidate["proof"]["semantic_answer_correctness_checked"])
                self.assertEqual(candidate["proof_sha256"], protocol.base._hash(
                    {k: v for k, v in candidate.items() if k != "proof_sha256"}))

    def test_candidate_and_raw_evidence_ignore_qid_answers_gold_grades_and_categories(self):
        prompt = fixture()
        source = record(prompt, "OLD_ANSWER_SECRET", False)
        first = protocol.build_generation_job(source, prompt, CURRENT, domain="enterprise")
        original = copy.deepcopy((source, prompt))
        source.update(question_id="different_id", response_raw="CHANGED_OLD_SECRET",
                      response_parsed_boxed="CHANGED_OLD_SECRET", score_bool=True,
                      answer_gold="GOLD_SECRET", category="CATEGORY_SECRET")
        prompt.update(question_id="different_id", answer_gold="GOLD_SECRET", score_bool=True,
                      is_abstention_problem=True, category="CATEGORY_SECRET",
                      question_item={"answer": "NESTED_GOLD_SECRET"})
        second = protocol.build_generation_job(source, prompt, "CHANGED_CURRENT_SECRET", domain="enterprise")
        self.assertEqual(first["candidate_receipts"], second["candidate_receipts"])
        self.assertEqual(first["source_messages"], second["source_messages"])
        self.assertEqual(first["raw_evidence_parts"], second["raw_evidence_parts"])
        # Frozen source identity also binds the original question/comparison
        # record, although none of those private fields enters candidate data.
        self.assertNotEqual(first["input_sha256"], second["input_sha256"])
        self.assertEqual(original[0]["response_parsed_boxed"], "OLD_ANSWER_SECRET")
        encoded = json.dumps(second["raw_evidence_parts"])
        for hidden in ("ANSWER_SECRET", "CURRENT_SECRET", "GOLD_SECRET", "CATEGORY_SECRET", "ANALYSIS_SECRET"):
            self.assertNotIn(hidden, encoded)

    def test_selector_retains_complete_raw_components_tasks_all_images_and_state_identities(self):
        for kind in ("retained", "owned"):
            with self.subTest(kind=kind):
                job = freeze(make_job(kind))
                before = copy.deepcopy(job)
                selection = select(job)
                parts = selection["messages"][1]["content"]
                view, expected_images, expected_bindings = protocol.selection_view(job)
                self.assertEqual(json.loads(parts[1]["text"].split("\n", 1)[1]), view)
                self.assertEqual(parts[2:-1], expected_images)
                self.assertNotIn("OUTSIDE_ORIGINAL_AX_SENTINEL", json.dumps(parts))
                self.assertIn("OUTSIDE_ORIGINAL_AX_SENTINEL", json.dumps(job["raw_evidence_parts"]))
                catalog = job["catalog"]["sources"]
                self.assertEqual({source["source_id"] for source in view["sources"]},
                                 {sid for sid, source in catalog.items() if source["kind"] == "state"})
                self.assertEqual({task["source_id"] for task in view["tasks"]},
                                 {sid for sid, source in catalog.items() if source["kind"] == "task"})
                for task in view["tasks"]:
                    self.assertEqual(task["task"], catalog[task["source_id"]]["task"])
                self.assertEqual({component["source_id"] for component in view["components"]},
                                 {sid for sid, source in catalog.items() if source["kind"] == "state"})
                for component in view["components"]:
                    source = catalog[component["source_id"]]
                    start, end = component["start_line"], component["end_line"]
                    self.assertIs(type(start), int)
                    self.assertIs(type(end), int)
                    self.assertGreaterEqual(start, 1)
                    self.assertGreaterEqual(end, start)
                    raw = "".join(source["observation"].splitlines(keepends=True)[start - 1:end])
                    self.assertEqual(component["raw_text"], raw)
                    self.assertEqual(component["raw_sha256"], hashlib.sha256(raw.encode()).hexdigest())
                    self.assertEqual(component["observation_sha256"], source["observation_sha256"])
                images = {p["image_url"]["url"] for p in parts if p["type"] == "image_url"}
                original_images = {p["image_url"]["url"] for p in job["source_messages"][1]["content"]
                                   if p["type"] == "image_url"}
                self.assertEqual(images, original_images)
                bindings = selection["packet_diagnostics"]["selection_image_bindings"]
                self.assertEqual(bindings, expected_bindings)
                self.assertEqual({b["ref"]: b for b in bindings}, job["image_refs"])
                self.assertEqual(selection["packet_diagnostics"]["raw_evidence"],
                                 job["packet_diagnostics"]["raw_evidence"])
                self.assertTrue(selection["packet_diagnostics"]["outside_component_ax_text_omitted"])
                self.assertTrue(selection["packet_diagnostics"]["original_full_packet_retained_for_audit"])
                self.assertFalse(selection["packet_diagnostics"]["full_original_ax_text_sent"])
                self.assertIn("Other AX text is", selection["messages"][0]["content"])
                self.assertFalse(protocol.VERIFICATION_POLICY["candidate_alone_authorizes_application"])
                self.assertEqual(job, before)

    def test_fixed_pool_contains_current_v17_and_this_proposal_only(self):
        job = freeze(make_job())
        first = select(job, ("OLDER_V18_SECRET", "OLDER_V6_SECRET", "OLDER_V5_SECRET"))
        second = select(job, ("OTHER_HISTORICAL_SECRET",))
        self.assertEqual(set(first["gate_answers"].values()), {CURRENT, job["program_candidate"]["answer"]})
        self.assertEqual(first["messages"], second["messages"])
        self.assertEqual(first["input_sha256"], second["input_sha256"])
        self.assertNotIn("OLDER_", json.dumps(first["messages"]))
        self.assertNotIn("OTHER_HISTORICAL", json.dumps(first["messages"]))
        self.assertNotIn(CURRENT, json.dumps(first["messages"][1]["content"][:-1]))
        for label, answer in first["gate_answers"].items():
            self.assertEqual(protocol.parse_selection("\\boxed{" + label + "}", first)["answer"], answer)
        self.assertEqual(protocol.parse_selection(r"\boxed{UNRESOLVED}", first)["answer"], CURRENT)
        self.assertEqual(protocol.parse_selection(r"\boxed{invented answer}", first)["status"], "invalid")

    def test_selection_requires_frozen_proposal_and_same_current_and_domain(self):
        job = make_job()
        with self.assertRaisesRegex(ValueError, "missing_frozen_v20_generation_result"):
            protocol.build_selection_job(job, [CURRENT], CURRENT, domain="enterprise")
        freeze(job)
        for current, domain in (("changed", "enterprise"), (CURRENT, "web")):
            with self.subTest(current=current, domain=domain), self.assertRaises(ValueError):
                protocol.build_selection_job(job, [CURRENT, job["program_candidate"]["answer"]], current, domain=domain)
        with self.assertRaisesRegex(ValueError, "generation_candidate_not_in_verified_pool"):
            protocol.build_selection_job(job, [CURRENT, "older"], CURRENT, domain="enterprise")

    def test_replaced_frozen_proposal_cannot_select_an_answer_unbound_to_program_witness(self):
        job = freeze(make_job())
        job["v20_generation_result"]["answer"] = "FORGED_NEW_ANSWER"
        with self.assertRaises(ValueError):
            select(job)

    def test_whole_receipt_hash_covers_answer_proof_source_ids_and_skip_reason(self):
        original = make_job()["program_candidate"]
        for field in ("answer", "proof", "source_ids", "skip_reason"):
            with self.subTest(field=field):
                altered = copy.deepcopy(original)
                altered[field] = {"tampered": True} if field == "proof" else "TAMPERED"
                with patch.object(protocol, "CANDIDATE_BUILDERS", (lambda *_: altered,)):
                    with self.assertRaisesRegex(ValueError, "program_candidate_proof_hash_mismatch"):
                        make_job()

    def test_post_generation_proof_mutation_is_rejected_even_if_new_proof_hash_is_valid(self):
        for reseal in (False, True):
            with self.subTest(reseal=reseal):
                job = freeze(make_job())
                candidate = job["program_candidate"]
                candidate["proof"]["unbound_witness"] = "CHANGED_AFTER_GENERATION"
                if reseal:
                    candidate["proof_sha256"] = protocol.base._hash(
                        {k: v for k, v in candidate.items() if k != "proof_sha256"})
                with self.assertRaises(ValueError):
                    select(job)

    def test_post_generation_changed_raw_text_or_image_is_rejected(self):
        for what in ("task", "observation", "image"):
            with self.subTest(what=what):
                job = freeze(make_job())
                if what == "image":
                    part = next(p for p in job["source_messages"][1]["content"] if p["type"] == "image_url")
                    part["image_url"]["url"] = data_url("different pixels")
                else:
                    source = next(s for s in job["catalog"]["sources"].values()
                                  if s["kind"] == ("task" if what == "task" else "state"))
                    source[what] += " altered after generation"
                    if what == "observation":
                        source["observation_sha256"] = hashlib.sha256(source[what].encode()).hexdigest()
                with self.assertRaises(ValueError):
                    select(job)

    def test_retained_adapter_preserves_original_witness_and_requires_image_verification(self):
        prompt = fixture()
        original = record(prompt, "OLD_ANSWER_SECRET", False)
        previous = frozen_v19.protocol.build_generation_job(original, prompt, CURRENT, domain="enterprise")
        current = protocol.build_generation_job(original, prompt, CURRENT, domain="enterprise")
        candidate = current["program_candidate"]
        policy = candidate["proof"]["direct_answer_policy"]
        self.assertEqual(policy["original_receipt"], previous["program_candidate"])
        self.assertEqual(candidate["proof"]["contract"], previous["program_candidate"]["proof"]["contract"])
        self.assertEqual(candidate["proof"]["sources"], previous["program_candidate"]["proof"]["sources"])
        self.assertEqual(policy["scope"], "recorded_post_state_only")
        self.assertTrue(policy["original_image_check_required"])
        for name in ("exact_requested_position_program_verified", "replacement_disproved_by_program",
                     "history_or_continuity_claimed", "candidate_alone_authorizes_application"):
            self.assertFalse(policy[name])
        self.assertIn('saved "Approved" form', candidate["answer"])
        self.assertNotEqual(candidate["answer"], previous["program_candidate"]["answer"])
        self.assertNotEqual(candidate["proof_sha256"], previous["program_candidate"]["proof_sha256"])
        self.assertEqual(current["raw_evidence_parts"], previous["raw_evidence_parts"])

    def test_new_method_changes_input_identity_even_for_unchanged_owned_candidate(self):
        prompt = fixture("owned")
        source = record(prompt, "OLD_ANSWER_SECRET", False)
        before = frozen_v19.protocol.build_generation_job(source, prompt, CURRENT, domain="enterprise")
        after = protocol.build_generation_job(source, prompt, CURRENT, domain="enterprise")
        self.assertEqual(before["candidate_receipts"], after["candidate_receipts"])
        self.assertEqual(before["raw_evidence_parts"], after["raw_evidence_parts"])
        self.assertNotEqual(before["source_input_sha256"], after["source_input_sha256"])
        self.assertNotEqual(before["input_sha256"], after["input_sha256"])
        before["v19_generation_result"] = {"status": "proposal", "answer": before["program_candidate"]["answer"]}
        old_selection = frozen_v19.protocol.build_selection_job(before,
            [CURRENT, before["program_candidate"]["answer"]], CURRENT, domain="enterprise")
        new_selection = select(freeze(after))
        self.assertNotEqual(old_selection["input_sha256"], new_selection["input_sha256"])
        self.assertNotEqual(old_selection["messages"], new_selection["messages"])

    def test_component_helper_rejects_resealed_fabricated_quotes_and_cross_source_references(self):
        def evidence_blocks(value):
            if isinstance(value, dict):
                if value.get("quotes"):
                    yield value
                for nested in value.values():
                    yield from evidence_blocks(nested)
            elif isinstance(value, list):
                for nested in value:
                    yield from evidence_blocks(nested)

        for kind in ("retained", "owned"):
            for change in ("quote", "unknown_ref", "refs_only", "source"):
                with self.subTest(kind=kind, change=change):
                    job = make_job(kind)
                    candidate = job["program_candidate"]
                    first_source = candidate["proof"]["sources"][0]
                    block = next(evidence_blocks(first_source))
                    if change == "quote":
                        block["quotes"][0]["quote"] += " fabricated"
                    elif change == "unknown_ref":
                        block["quotes"][0]["ref"] = "S999.O999"
                    elif change == "refs_only":
                        block["refs"].append("S999.O999")
                    else:
                        first_source["source_id"] = "other-trajectory:99"
                    candidate["proof_sha256"] = protocol.base._hash(
                        {key: value for key, value in candidate.items() if key != "proof_sha256"})
                    with self.assertRaises(ValueError):
                        protocol.selection_view(job)

    def test_no_candidate_overlap_same_answer_and_over_budget_all_skip_selection(self):
        prompt = fixture()
        prompt["question_text"] = "What is the record's title?"
        refresh(prompt)
        no_candidate = make_job(prompt=prompt)
        self.assertEqual(no_candidate["skip_status"], "no_unambiguous_structural_witness_candidate")
        self.assertEqual(select(freeze(no_candidate))["messages"], [])
        candidate = make_job()["program_candidate"]
        with patch.object(protocol, "CANDIDATE_BUILDERS", (lambda *_: candidate, lambda *_: copy.deepcopy(candidate))):
            overlap = make_job()
        self.assertEqual(overlap["skip_status"], "overlapping_structural_candidate_contracts")
        self.assertEqual(select(freeze(overlap))["messages"], [])
        kept = make_job(current=candidate["answer"])
        self.assertEqual(select(freeze(kept))["messages"], [])
        with patch.object(protocol, "MAX_RAW_TEXT_CHARS", 1):
            too_large = make_job()
        self.assertEqual(too_large["skip_status"], "complete_raw_evidence_over_budget")
        self.assertEqual(too_large["raw_evidence_parts"], make_job()["raw_evidence_parts"])
        self.assertEqual(select(freeze(too_large))["messages"], [])


class V20RuntimeTest(OfflineTest):
    def setUp(self):
        super().setUp()
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)

    def test_program_generation_and_resume_have_zero_http_credentials_parser_or_fake_attempts(self):
        context = SimpleNamespace(domain="enterprise")
        first = None
        for _ in range(2):
            job = make_job()
            jobs = {("enterprise", "fixture"): job}
            with patch.object(runner, "_model_request_job", side_effect=AssertionError("Model forbidden")), \
                 patch.object(protocol, "parse_generation", side_effect=AssertionError("Parser forbidden")), \
                 redirect_stdout(io.StringIO()):
                result = asyncio.run(runner.run_phase("generation", {"enterprise": context}, jobs, self.root, "run"))
            value = result["enterprise", "fixture"]
            self.assertFalse(value["model_request"])
            self.assertEqual(value["answer"], job["program_candidate"]["answer"])
            self.assertEqual(value["program_proof_sha256"], job["program_candidate"]["proof_sha256"])
            self.assertEqual(value["program_proof"], job["program_candidate"]["proof"])
            self.assertEqual(job["v20_generation_result"], {"status": "proposal", "answer": value["answer"]})
            self.assertNotIn("v18_generation_result", job)
            self.assertEqual(first or value, value)
            first = value
        self.assertEqual(list(self.root.rglob("attempt_*.json")), [])

    def test_program_checkpoint_rejects_fake_attempts_or_changed_payload(self):
        context = SimpleNamespace(domain="enterprise")
        job = make_job()
        asyncio.run(runner.request_job("generation", context, job, self.root, "run", {}))
        directory = self.root / "generation/enterprise/fixture"
        path = directory / "result.json"
        good = path.read_text()
        for name in ("input_sha256", "answer", "program_proof_sha256", "model_request"):
            with self.subTest(name=name):
                changed = json.loads(good)
                changed[name] = "CHANGED"
                path.write_text(json.dumps(changed))
                with self.assertRaisesRegex(RuntimeError, "Program generation checkpoint differs"):
                    asyncio.run(runner.request_job("generation", context, job, self.root, "run", {}))
        path.write_text(good)
        (directory / "attempt_000001.json").write_text("{}")
        with self.assertRaisesRegex(RuntimeError, "must not contain HTTP attempts"):
            asyncio.run(runner.request_job("generation", context, job, self.root, "run", {}))

    def test_generation_cannot_save_a_mutated_proof_under_the_original_input_digest(self):
        job = make_job()
        job["program_candidate"]["proof"]["unbound_witness"] = "CHANGED_BEFORE_REQUEST"
        with self.assertRaises((RuntimeError, ValueError)):
            asyncio.run(runner.request_job("generation", SimpleNamespace(domain="enterprise"), job, self.root, "run", {}))
        self.assertFalse((self.root / "generation/enterprise/fixture/result.json").exists())

    def test_normal_selected_answer_stays_diagnostic_and_abs_applies_after_selection(self):
        ids = ("abstention", "normal")
        prompts, records, jobs = {}, {}, {}
        for qid in ids:
            prompt = fixture(qid=qid)
            prompt["is_abstention_problem"] = qid == "abstention"
            prompts[qid], records[qid] = prompt, record(prompt, "old " + qid, qid == "normal")
            jobs[qid] = protocol.build_generation_job(records[qid], prompt, "current " + qid, domain="enterprise")
        context = SimpleNamespace(domain="enterprise", jobs=jobs, selected=list(ids),
            groups={"abstention": "abstention", "normal": "normal_control"}, records=records, prompts=prompts,
            predictions={qid: {"answer": "current " + qid, "score_bool": qid == "normal"} for qid in ids},
            frozen_answers={"v6": {qid: "V6_SECRET" for qid in ids}, "v5": {}},
            method_hashes={}, identity={"fixture": "accepted_v17"}, verify=lambda: None)
        calls = []

        async def selection(phase, context, job, destination, fingerprint, clients):
            self.assertEqual(phase, "selection")
            self.assertNotIn("V6_SECRET", json.dumps(job["messages"]))
            self.assertNotIn("OUTSIDE_ORIGINAL_AX_SENTINEL", json.dumps(job["messages"]))
            self.assertIn("OUTSIDE_ORIGINAL_AX_SENTINEL", json.dumps(job["source_messages"]))
            self.assertEqual(set(job["gate_answers"].values()),
                             {job["candidate_final"], job["program_candidate"]["answer"]})
            calls.append(job["question_id"])
            return {"status": "selected", "answer": job["program_candidate"]["answer"]}

        with patch.object(runner.engine, "FrozenInput", return_value=context), \
             patch.object(runner, "_model_request_job", side_effect=selection), \
             patch.object(runner.engine, "score_answer", side_effect=lambda ctx, qid, *args: (qid == "abstention", "fixture")), \
             redirect_stdout(io.StringIO()):
            metrics = runner.run(output_dir=self.root / "output", sources={"enterprise": self.root / "source"},
                baselines={"enterprise": self.root / "baseline"}, controls_per_domain=155,
                expected_counts={"enterprise": {"total": 2, "abstention": 1}})
        self.assertEqual(set(calls), set(ids))
        self.assertEqual(metrics["transport"]["generation"]["requests"], 0)
        self.assertEqual(metrics["current_baseline"], "completed_v17_abs_only")
        rows = runner.engine.indexed(self.root / "output/candidate_results.jsonl")
        self.assertEqual(rows["normal"]["final_answer"], jobs["normal"]["program_candidate"]["answer"])
        self.assertEqual(rows["normal"]["applied_answer"], "current normal")
        self.assertTrue(rows["normal"]["applied_score"])
        self.assertEqual(rows["abstention"]["applied_answer"], jobs["abstention"]["program_candidate"]["answer"])
        self.assertEqual({row["baseline_origin"] for row in rows.values()}, {"v17_applied_predictions"})
        self.assertFalse(list((self.root / "output/generation").rglob("attempt_*.json")))

    def test_old_engines_remain_isolated_and_metadata_names_current_v17(self):
        for old, state in OLD_STATES:
            self.assertEqual(engine_state(old), state)
            self.assertIsNot(old.engine, runner.engine)
        self.assertIs(runner.engine.request_job, runner.request_job)
        self.assertIs(runner._model_request_job, runner._previous._model_request_job)
        identity = {"method": runner.METHOD, "inputs": {}, "runtime": {}}
        before = runner.payload_sha256(identity)
        self.assertEqual(identity["current_baseline"], "completed_v17_abs_only")
        self.assertEqual(identity["cache_priority"], ["v17", "v13", "v11", "source", "v6", "v5"])
        self.assertEqual(runner.payload_sha256(identity), before)
        self.assertEqual(runner._previous._previous.DEFAULT_OVERLAY.name, "abstention_v17_20260922")
        self.assertEqual((runner.engine.CONCURRENCY, runner.engine.MAX_TOKENS, runner.engine.REQUEST_TIMEOUT_SECONDS),
                         (8, 16384, 450))


class V20SavedSourceTest(OfflineTest):
    def test_real_211_question_baseline_remains_v17_and_candidates_have_complete_component_evidence(self):
        with ExitStack() as stack:
            context = runner.FrozenInput("enterprise", runner.engine.DEFAULT_SOURCES["enterprise"],
                runner.engine.DEFAULT_BASELINES["enterprise"], stack,
                runner.engine.EXPECTED_COUNTS["enterprise"], 155)
            self.assertEqual(len(context.selected), 211)
            self.assertEqual(context.current_root.name, "abstention_v17_20260922")
            self.assertEqual(context.identity["current_baseline"]["method"], "abstention_compact_sort_verification_v17")
            self.assertEqual(context.identity["current_baseline"]["correct"], 152)
            self.assertEqual(context.identity["current_baseline"]["abstention_correct"], 26)
            self.assertNotIn("v18", context.identity["current_baseline"]["score_reuse_priority"])
            self.assertEqual(context.identity["generation_inputs"],
                             {qid: job["input_sha256"] for qid, job in context.jobs.items()})
            self.assertTrue(set(runner.EXTENSION_METHOD_FILES).issubset(context.method_hashes))
            eligible = [job for job in context.jobs.values() if not job["skip_status"]]
            self.assertEqual(len(eligible), 4)
            for job in context.jobs.values():
                self.assertEqual(job["messages"], [])
                self.assertEqual(job["candidate_final"], context.predictions[job["question_id"]]["answer"])
            for job in eligible:
                selected = select(freeze(copy.deepcopy(job)))
                view, images, bindings = protocol.selection_view(job)
                parts = selected["messages"][1]["content"]
                self.assertEqual(json.loads(parts[1]["text"].split("\n", 1)[1]), view)
                self.assertEqual(parts[2:-1], images)
                self.assertEqual({b["ref"]: b for b in bindings}, job["image_refs"])
                self.assertEqual(set(selected["gate_answers"].values()),
                                 {job["candidate_final"], job["program_candidate"]["answer"]})
                self.assertTrue(job["program_candidate"]["proof"]["requires_full_packet_selection"])
            context.verify()


if __name__ == "__main__":
    unittest.main()
