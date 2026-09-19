"""No-network confirmation of frozen v10 choices against effective v9 answers."""
from __future__ import annotations

from contextlib import contextmanager, redirect_stderr, redirect_stdout
import fcntl
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from analysis import confirm_enterprise_multi_candidate_scores as confirmation
from evaluation import harness
from evaluation.enterprise_generation_snapshot import MultiGenerationSnapshot
from memory_modules import enterprise_blind_reader_v5 as blind
from memory_modules import enterprise_facts_reader_v6 as facts
from run_enterprise_blind_abs import engine as v5
from run_enterprise_facts_abs import engine as v6
from run_enterprise_pairwise_gate import engine as v9
import run_enterprise_multi_candidate_gate as runner
from tests import test_enterprise_pilot_runner as base
from tests.test_enterprise_blind_runner import response


class MultiCandidateScoreConfirmationTest(unittest.TestCase):
    def setUp(self):
        self.network = self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        fixture = base.EnterprisePilotIntegrationTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        ids = ("changed", "same", "need", "other", "tie")
        fixture.prompts = [fixture.prompt(qid) for qid in ids]
        fixture.records = [base.record(row, "In Stock" if row["question_id"] == "other" else "Out of Stock",
                                       row["question_id"] == "other") for row in fixture.prompts]
        for row in fixture.records:
            row["response_raw"] = "SOURCE_PREAMBLE_" + row["question_id"] + " \\boxed{" + row["response_parsed_boxed"] + "}"
        fixture.save_source()
        self.source = fixture.source
        self.run = fixture.root / "gate_v10"
        self.output = fixture.root / "confirmation_analysis"
        self.folders = {"v5": fixture.root / "generation_v5", "v6": fixture.root / "generation_v6",
                        "v9": fixture.root / "gate_v9"}
        self.records = {row["question_id"]: row for row in fixture.records}
        self.prompts = {row["question_id"]: row for row in fixture.prompts}
        self.generated = {
            "v5": {"changed": "In Stock", "same": "Different wrong answer", "need": "In Stock",
                   "other": "Out of Stock", "tie": "In Stock"},
            "v6": {"changed": "Not Available", "same": "In Stock", "need": "Not Available",
                   "other": "Not Available", "tie": "In Stock"},
        }

        for name, module in (("v5", v5), ("v6", v6)):
            async def generate(request, name=name):
                qid = self.question_id(request)
                return response("UNSCORED_READER_PREAMBLE \\boxed{" + self.generated[name][qid] + "}")

            with self.quiet(), patch.object(module, "create_async_client", return_value=base.client_for(generate)):
                module.run_pilot(run_dir=self.source, output_dir=self.folders[name],
                                 selection={"fixture": tuple(fixture.records)})

        async def select_v9(request):
            qid = self.question_id(request)
            choices = self.choices(request)
            candidate = self.generated["v6"][qid]
            label = next(label for label, answer in choices.items() if answer == candidate)
            return response("TIE" if qid in {"changed", "other"} else label)

        with self.quiet(), patch.object(v9, "create_async_client", return_value=base.client_for(select_v9)):
            v9.run_pilot(run_dir=self.source, generation_dir=self.folders["v6"],
                         output_dir=self.folders["v9"], selection={"fixture": tuple(fixture.records)})

        self.selected_answers = {"changed": "In Stock", "same": "Out of Stock", "need": "In Stock",
                                 "other": "Out of Stock"}

        async def select_v10(request):
            qid = self.question_id(request)
            if qid == "tie":
                return response(r"Equivalent evidence. \boxed{TIE}")
            label = next(label for label, answer in self.choices(request).items()
                         if answer == self.selected_answers[qid])
            return response("Compare the fixed options. \\boxed{" + label + "}")

        with self.bound() as bound, self.quiet(), \
             patch.object(runner, "_active_reference", bound), \
             patch.object(runner, "build_cohorts"), \
             patch.object(runner.engine, "create_async_client", return_value=base.client_for(select_v10)), \
             patch.object(runner.engine, "score_prediction", side_effect=AssertionError("v10 must reuse fixed grades")):
            self.metrics = runner.engine._run_pilot(run_dir=self.source, output_dir=self.run, dry_run=False,
                selection={"fixture": tuple(fixture.records)}, generation=bound)
        self.assertEqual(self.metrics["pilot"]["improved_ids"], ["changed", "need"])
        self.assertEqual(self.metrics["pilot"]["regressed_ids"], ["same", "other"])
        self.protected = (self.source, self.run, *self.folders.values())
        self.originals = {folder: base.snapshot(folder) for folder in self.protected}

    @staticmethod
    @contextmanager
    def quiet():
        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            yield

    @staticmethod
    def question_id(request):
        return re.search(r"CASE_ID=([a-z]+)", json.dumps(json.loads(request.content)["messages"])).group(1)

    @staticmethod
    def choices(request):
        body = json.loads(request.content)
        return json.loads(body["messages"][1]["content"][-1]["text"].split("\n", 1)[1])

    def specs(self):
        return {
            blind.METHOD: (self.folders["v5"], blind, v5.METHOD_FILES,
                           ("run_enterprise_blind_reader.py", "run_enterprise_blind_abs.py")),
            facts.METHOD: (self.folders["v6"], facts, v6.METHOD_FILES,
                           ("run_enterprise_facts_reader.py", "run_enterprise_facts_abs.py")),
        }

    @contextmanager
    def bound(self):
        with MultiGenerationSnapshot(self.specs(), self.source) as generation:
            previous = self.folders["v9"]
            with (previous.parent / (previous.name + ".lock")).open("r") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                yield runner.BoundReferences(generation,
                    [self.folders[name] for name in ("v9", "v6", "v5")], self.source)

    def invoke(self, **kwargs):
        with self.quiet():
            return confirmation.run_confirmation(run_dir=self.run, output_dir=self.output, **kwargs)

    def assert_originals_unchanged(self):
        self.assertEqual({folder: base.snapshot(folder) for folder in self.protected}, self.originals)
        self.network.assert_not_called()

    def test_both_sides_use_effective_v9_baselines_and_independent_scores(self):
        with patch.object(confirmation, "score_prediction", wraps=harness.score_prediction) as judge:
            report = self.invoke()
        self.assertEqual(judge.call_count, 8)
        self.assertEqual(report["selected_ids"], ["changed", "need", "other", "same"])
        calls = [call.args[0] for call in judge.call_args_list]
        by_id = {calls[i]["question_item"]["id"]: (calls[i], calls[i + 1]) for i in range(0, 8, 2)}
        for qid in ("changed", "other"):
            original = self.records[qid]
            for key in ("response_raw", "response_parsed_boxed", "is_unknown"):
                self.assertEqual(by_id[qid][0][key], original[key])
        self.assertEqual(by_id["same"][0]["response_raw"], r"\boxed{In Stock}")
        self.assertEqual(by_id["need"][0]["response_raw"], r"\boxed{Not Available}")
        for qid, (baseline, candidate) in by_id.items():
            self.assertEqual(candidate["response_raw"], "\\boxed{" + self.selected_answers[qid] + "}")
            self.assertEqual(candidate["response_parsed_boxed"], self.selected_answers[qid])
            self.assertEqual(baseline["question_item"], self.prompts[qid]["question_item"])
            self.assertEqual(candidate["eval_function"], self.prompts[qid]["eval_function"])
        self.assertNotIn("UNSCORED_READER_PREAMBLE", json.dumps(calls))
        cases = {row["question_id"]: row for row in report["cases"]}
        self.assertTrue(cases["same"]["initial_baseline_correct"])
        self.assertFalse(cases["same"]["source_original_correct"])
        self.assertEqual(cases["same"]["baseline_origin"], "v9_fixed_candidate")
        self.assertFalse(cases["same"]["baseline_from_source"])
        self.assertEqual(cases["changed"]["baseline_origin"], "source_original")
        self.assertTrue(cases["changed"]["baseline_from_source"])
        self.assertEqual(report["scores_new"], 8)
        self.assertEqual(report["scores_reused"], 0)
        self.assertEqual(report["confirmed_outcomes"], {"improved": 2, "regressed": 2})
        self.assertTrue(all(row["both_scores_agree"] for row in report["cases"]))
        caches = base.snapshot(self.output / "score_checkpoints")
        self.assertEqual(len(caches), 8)
        with patch.object(confirmation, "score_prediction") as judge:
            resumed = self.invoke()
        judge.assert_not_called()
        self.assertEqual(resumed["scores_new"], 0)
        self.assertEqual(resumed["scores_reused"], 8)
        self.assertEqual(resumed["cases"], report["cases"])
        self.assertEqual(base.snapshot(self.output / "score_checkpoints"), caches)
        self.assert_originals_unchanged()

    def test_default_reconstruction_and_explicit_bound_cover_all_four_stages(self):
        self.assertEqual(confirmation.RUN_NAME, runner.OUTPUT_NAME)
        plan = confirmation.prepare_confirmation(self.run)
        with self.bound() as bound:
            explicit = confirmation.prepare_confirmation(self.run, generation=bound)
            self.assertEqual(plan["generation_fingerprint"], bound.fingerprint)
        self.assertEqual(plan["snapshot"], explicit["snapshot"])
        self.assertEqual(plan["cases"], explicit["cases"])
        for folder in (self.run, *self.folders.values()):
            for name in ("pilot_manifest.json", "review_outputs.jsonl", "aggregated_metrics.json",
                         "review_checkpoints/changed/result.json"):
                self.assertIn(str(folder / name), plan["snapshot"])
        self.assertEqual(plan["generation_dir"], self.fixture.root)
        self.assert_originals_unchanged()

    def test_dry_run_and_incomplete_invocations_never_score_or_write(self):
        with patch.object(confirmation, "score_prediction") as judge, \
             patch.object(confirmation, "bootstrap") as bootstrap:
            plan = self.invoke(dry_run=True)
        judge.assert_not_called()
        bootstrap.assert_not_called()
        self.assertEqual(plan["selected_ids"], ["changed", "need", "other", "same"])
        self.assertEqual(plan["max_new_scores"], 8)
        self.assertFalse(self.output.exists())
        for folder in (self.run, *self.folders.values()):
            path = folder / "pilot_manifest.json"
            original = path.read_bytes()
            value = json.loads(original)
            value["invocations"][-1].pop("completed_at_utc")
            value["invocations"][-1]["outcome"] = "interrupted"
            path.write_text(json.dumps(value))
            try:
                with self.subTest(folder=folder.name), patch.object(confirmation, "score_prediction") as judge:
                    with self.assertRaises((RuntimeError, ValueError)):
                        self.invoke()
                judge.assert_not_called()
                self.assertFalse(self.output.exists())
            finally:
                path.write_bytes(original)
        self.assert_originals_unchanged()

    def test_every_disagreement_is_retained_without_changing_initial_scores(self):
        values = iter((True, False, True, False, False, True, False, True))
        with patch.object(confirmation, "score_prediction", side_effect=lambda row, config: (next(values), "fixture", False)):
            report = self.invoke()
        self.assertEqual(report["baseline_score_disagreements"], 4)
        self.assertEqual(report["candidate_score_disagreements"], 4)
        for case in report["cases"]:
            self.assertFalse(case["both_scores_agree"])
            self.assertFalse(case["outcome_agreement"])
            self.assertEqual(case["confirmed_outcome"], "regressed" if case["initial_outcome"] == "improved" else "improved")
            self.assertEqual(case["baseline"]["initial_score"], case["initial_baseline_correct"])
            self.assertEqual(case["candidate"]["initial_score"], case["initial_candidate_grade"])
        self.assertEqual(report["applied_revisions"], 0)
        self.assert_originals_unchanged()

    def test_interrupted_confirmation_resumes_only_missing_sides(self):
        calls = []

        def intermittent(row, config):
            calls.append(row)
            if len(calls) == 2:
                raise RuntimeError("fixture Judge unavailable")
            return harness.score_prediction(row, config)

        with patch.object(confirmation, "score_prediction", side_effect=intermittent):
            with self.assertRaisesRegex(RuntimeError, "fixture Judge unavailable"):
                self.invoke()
        cache = base.snapshot(self.output / "score_checkpoints")
        self.assertEqual(len(cache), 1)
        self.assertFalse((self.output / "confirmation.json").exists())
        with patch.object(confirmation, "score_prediction", wraps=harness.score_prediction) as judge:
            report = self.invoke()
        self.assertEqual(judge.call_count, 7)
        self.assertEqual(report["scores_new"], 7)
        self.assertEqual(report["scores_reused"], 1)
        self.assertEqual(cache, {name: (self.output / "score_checkpoints" / name).read_bytes() for name in cache})
        self.assert_originals_unchanged()

    def test_all_four_locks_exclude_resuming_writers_and_active_runs(self):
        folders = (self.run, *self.folders.values())

        def score_while_locked(row, config):
            for folder in folders:
                with (folder.parent / (folder.name + ".lock")).open("r") as lock:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return harness.score_prediction(row, config)

        with patch.object(confirmation, "score_prediction", side_effect=score_while_locked) as judge:
            self.invoke()
        self.assertEqual(judge.call_count, 8)
        for folder in folders:
            with self.subTest(folder=folder.name), \
                 (folder.parent / (folder.name + ".lock")).open("r") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(confirmation, "score_prediction") as judge:
                    with self.assertRaises((RuntimeError, BlockingIOError)):
                        self.invoke()
                judge.assert_not_called()
        self.assert_originals_unchanged()

    def test_source_reference_and_selected_input_changes_fail_before_scoring(self):
        mutations = (
            (self.source / "run_args.json", lambda value: value.update(temperature=0.1)),
            (self.run / "pilot_manifest.json", lambda value: value.update(fingerprint="wrong")),
            (self.run / "review_checkpoints/changed/result.json", lambda value: value.update(input_sha256="wrong")),
            (self.folders["v5"] / "review_checkpoints/changed/result.json", lambda value: value.update(input_sha256="wrong")),
            (self.folders["v6"] / "aggregated_metrics.json", lambda value: value.update(unexpected_mutation=True)),
            (self.folders["v9"] / "review_checkpoints/same/result.json", lambda value: value.update(input_sha256="wrong")),
            (self.folders["v9"] / "score_checkpoints/same.json", lambda value: value.update(score_bool=False)),
        )
        for path, change in mutations:
            original = path.read_bytes()
            value = json.loads(original)
            change(value)
            path.write_text(json.dumps(value))
            try:
                with self.subTest(path=str(path)), patch.object(confirmation, "score_prediction") as judge:
                    with self.assertRaises((RuntimeError, ValueError)):
                        self.invoke()
                judge.assert_not_called()
                self.assertFalse(self.output.exists())
            finally:
                path.write_bytes(original)
        self.assert_originals_unchanged()

    def test_selected_score_provenance_must_match_fixed_reference_or_original_source(self):
        for qid in ("changed", "same"):
            path = self.run / "score_checkpoints" / (qid + ".json")
            original = path.read_bytes()
            for key, wrong in (("reused_from", str(self.folders["v6"] / "score_checkpoints/other.json")),
                               ("reused_from_sha256", "wrong"), ("output_sha256", "wrong"),
                               ("policy", "choose_the_better_score")):
                value = json.loads(original)
                value[key] = wrong
                path.write_text(json.dumps(value))
                try:
                    with self.subTest(qid=qid, key=key), patch.object(confirmation, "score_prediction") as judge:
                        with self.assertRaises((RuntimeError, ValueError)):
                            self.invoke()
                    judge.assert_not_called()
                    self.assertFalse(self.output.exists())
                finally:
                    path.write_bytes(original)
        self.assert_originals_unchanged()

    def test_self_consistent_third_answer_cannot_escape_the_fixed_pool(self):
        paths = [self.run / name for name in ("candidate_results.jsonl", "review_outputs.jsonl",
                                             "review_checkpoints/changed/result.json")]
        originals = {path: path.read_bytes() for path in paths}
        candidates = [json.loads(line) for line in originals[paths[0]].splitlines()]
        outputs = [json.loads(line) for line in originals[paths[1]].splitlines()]
        checkpoint = json.loads(originals[paths[2]])
        row = next(row for row in candidates if row["question_id"] == "changed")
        review = next(row for row in outputs if row["question_id"] == "changed")["review"]
        for target in (row, review, checkpoint):
            target["candidate_answer"] = "Never generated or supplied"
            if "validation" in target:
                target["validation"]["candidate_answer"] = target["candidate_answer"]
        paths[0].write_text("".join(json.dumps(row) + "\n" for row in candidates))
        paths[1].write_text("".join(json.dumps(row) + "\n" for row in outputs))
        paths[2].write_text(json.dumps(checkpoint))
        try:
            with patch.object(confirmation, "score_prediction") as judge:
                with self.assertRaises((RuntimeError, ValueError)):
                    self.invoke()
            judge.assert_not_called()
            self.assertFalse(self.output.exists())
        finally:
            for path, raw in originals.items():
                path.write_bytes(raw)
        self.assert_originals_unchanged()

    def test_tie_wrong_selection_and_incomplete_transport_cannot_support_a_revision(self):
        path = self.run / "review_outputs.jsonl"
        original = path.read_bytes()
        for change in (lambda event: event.update(response_raw="TIE"),
                       lambda event: event.update(response_raw="A fourth answer"),
                       lambda event: event["transport"].update(done_marker=False),
                       lambda event: event.update(messages_sha256="wrong")):
            rows = [json.loads(line) for line in original.splitlines()]
            event = next(row for row in rows if row["question_id"] == "changed")["attempts"][0]
            change(event)
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            try:
                with patch.object(confirmation, "score_prediction") as judge:
                    with self.assertRaises((RuntimeError, ValueError)):
                        self.invoke()
                judge.assert_not_called()
                self.assertFalse(self.output.exists())
            finally:
                path.write_bytes(original)
        self.assert_originals_unchanged()

    def test_original_judge_dispatch_preserves_source_and_boxed_v9_inputs_including_unknown(self):
        record = {**self.records["same"], "response_raw": "Original reasoning \\boxed{UNKNOWN}",
                  "response_parsed_boxed": "UNKNOWN", "is_unknown": True}
        prompt = {**self.prompts["same"], "eval_name": "llm_gotchas_checker", "eval_function": "llm_gotchas_checker"}
        source_inputs = confirmation.scoring_inputs(record, prompt, "In Stock", baseline_from_source=True)
        v9_inputs = confirmation.scoring_inputs(record, prompt, "UNKNOWN",
                                                baseline_answer="In Stock", baseline_from_source=False)
        for key in ("response_raw", "response_parsed_boxed", "is_unknown"):
            self.assertEqual(source_inputs["baseline"][key], record[key])
        self.assertEqual(v9_inputs["baseline"]["response_raw"], r"\boxed{In Stock}")
        self.assertEqual(v9_inputs["candidate"]["response_raw"], r"\boxed{UNKNOWN}")
        self.assertTrue(v9_inputs["candidate"]["is_unknown"])
        config = {"evaluator_model": "fixture_judge", "evaluator_base_url": "https://judge.test/v1"}
        with patch.object(harness, "eval_from_spec", return_value=True) as evaluator:
            confirmation.score_prediction(source_inputs["baseline"], config)
            confirmation.score_prediction(v9_inputs["baseline"], config)
            confirmation.score_prediction(source_inputs["candidate"], config)
        first, second, third = evaluator.call_args_list
        self.assertEqual(first.kwargs["model_response"], record["response_raw"])
        self.assertEqual(first.kwargs["parsed_prediction"], "UNKNOWN")
        self.assertEqual(second.kwargs["model_response"], r"\boxed{In Stock}")
        self.assertEqual(second.kwargs["parsed_prediction"], "In Stock")
        self.assertEqual(third.kwargs["question_item"], prompt["question_item"])
        self.assertEqual(third.kwargs["evaluator_model"], "fixture_judge")
        self.assert_originals_unchanged()

    def test_corrupt_or_deleted_confirmation_caches_do_not_draw_replacement_scores(self):
        with patch.object(confirmation, "score_prediction", wraps=harness.score_prediction):
            self.invoke()
        path = next((self.output / "score_checkpoints/changed").glob("baseline_*.json"))
        original = path.read_bytes()
        value = json.loads(original)
        value["identity"]["output_sha256"] = "wrong"
        path.write_text(json.dumps(value))
        before = base.snapshot(self.output)
        with patch.object(confirmation, "score_prediction") as judge:
            with self.assertRaisesRegex(RuntimeError, "cache mismatch"):
                self.invoke()
        judge.assert_not_called()
        self.assertEqual(base.snapshot(self.output), before)
        path.write_bytes(original)
        path.unlink()
        before = base.snapshot(self.output)
        with patch.object(confirmation, "score_prediction") as judge:
            with self.assertRaisesRegex(RuntimeError, "Completed confirmation score cache is missing"):
                self.invoke()
        judge.assert_not_called()
        self.assertEqual(base.snapshot(self.output), before)
        self.assert_originals_unchanged()

    def test_output_must_be_separate_from_source_and_every_individual_run(self):
        for folder in self.protected:
            for destination in (folder, folder / "confirmation"):
                with self.subTest(destination=str(destination)), self.quiet(), \
                     patch.object(confirmation, "score_prediction") as judge:
                    with self.assertRaisesRegex(RuntimeError, "must be separate"):
                        confirmation.run_confirmation(run_dir=self.run, output_dir=destination)
                judge.assert_not_called()
        self.assert_originals_unchanged()

    def test_bootstrap_targets_new_script_and_current_checkout_wins(self):
        self.assertEqual(confirmation.RUN_NAME, runner.OUTPUT_NAME)
        key_file = self.fixture.root / "fixture_keys.sh"
        key_file.write_text("# Empty offline fixture; never sourced by a real shell.\n")
        original_file = runner.engine.__file__
        with patch.dict(os.environ, {"KEYS_FILE": str(key_file)}), \
             patch("subprocess.run", return_value=SimpleNamespace(returncode=0)) as process, \
             patch.object(runner.engine, "run_pilot", side_effect=AssertionError("Reader must not run")) as reader:
            with self.assertRaises(SystemExit) as raised:
                confirmation.bootstrap()
        self.assertEqual(raised.exception.code, 0)
        reader.assert_not_called()
        command = process.call_args.args[0]
        self.assertEqual(command[-1], str(Path(confirmation.__file__).resolve()))
        self.assertEqual(command[-3], str(key_file))
        self.assertIn("--bootstrapped", command[2])
        self.assertEqual(runner.engine.__file__, original_file)
        shadow = self.fixture.root / "older_checkout"
        package = shadow / "evaluation"
        package.mkdir(parents=True)
        (package / "__init__.py").write_text("raise RuntimeError('wrong checkout imported')\n")
        env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(shadow), str(confirmation.ROOT))),
                   PYTHONNOUSERSITE="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        completed = subprocess.run([sys.executable, "-c",
            "import runpy, sys; runpy.run_path(sys.argv[1], run_name='confirmation_import_only')",
            str(Path(confirmation.__file__).resolve())], env=env, cwd=self.fixture.root,
            capture_output=True, text=True, timeout=30)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertNotIn("wrong checkout imported", completed.stderr)
        self.assert_originals_unchanged()


if __name__ == "__main__":
    unittest.main()
