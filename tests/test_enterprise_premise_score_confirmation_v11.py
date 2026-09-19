"""Offline v11 confirmation over real saved v5/v6/v9/v10/recovery runs."""
from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import fcntl
import importlib.util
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

from analysis import confirm_enterprise_multi_candidate_scores as v10_confirmation
from analysis import confirm_enterprise_premise_scores_v11 as confirmation
from evaluation import enterprise_abs_selection as selection
from evaluation import harness
from evaluation.enterprise_generation_snapshot import MultiGenerationSnapshot
from memory_modules import enterprise_blind_reader_v5 as blind
from memory_modules import enterprise_facts_reader_v6 as facts
from memory_modules import enterprise_unknown_reader_v11 as recovery_protocol
from run_enterprise_blind_abs import engine as v5
from run_enterprise_facts_abs import engine as v6
from run_enterprise_pairwise_gate import engine as v9
import run_enterprise_multi_candidate_gate as v10
import run_enterprise_premise_enrichment_v11 as runner
from tests import test_enterprise_pilot_runner as base
from tests.test_enterprise_blind_runner import response


class PremiseScoreConfirmationV11Test(unittest.TestCase):
    def setUp(self):
        self.network = self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        fixture = base.EnterprisePilotIntegrationTest()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        self.fixture = fixture
        self.ids = ("bare", "vnine", "boolean", "choice", "sentence", "recovergood", "recoverbad", "recoverpartial")
        self.groups = {"abs_dev24": self.ids[:2], "abs_non_dev24": self.ids[2:4],
                       "normal_dev24": self.ids[4:6], "normal_hash_control": self.ids[6:]}
        self.enterContext(patch.object(selection, "PILOT_QUESTION_IDS", self.ids))
        self.enterContext(patch.object(selection, "GROUP_QUESTION_IDS", self.groups))
        explanation = "There is no stock choice called Description here"
        wrong_explanation = "There is no stock option on this form"
        source_answers = {"bare": "Description", "vnine": "Old value", "boolean": "Yes", "choice": "B",
                          "sentence": "The ticket is already closed", **{qid: "UNKNOWN" for qid in self.ids[5:]}}
        gold = {qid: "In Stock" for qid in self.ids}
        gold.update(bare=explanation, boolean="Yes", choice="B", sentence=source_answers["sentence"])
        fixture.prompts = [fixture.prompt(qid) for qid in self.ids]
        for prompt in fixture.prompts:
            prompt["answer_gold"] = gold[prompt["question_id"]]
        fixture.records = [base.record(prompt, source_answers[prompt["question_id"]],
                                       source_answers[prompt["question_id"]] == gold[prompt["question_id"]])
                           for prompt in fixture.prompts]
        for record in fixture.records:
            record["response_raw"] = "SOURCE_PREAMBLE_" + record["question_id"] + " \\boxed{" + record["response_parsed_boxed"] + "}"
            record["is_unknown"] = record["response_parsed_boxed"] == "UNKNOWN"
        fixture.save_source()
        self.source = fixture.source
        self.run = fixture.root / "premise_v11"
        self.output = fixture.root / "confirmation_analysis"
        self.folders = {"v5": fixture.root / "generation_v5", "v6": fixture.root / "generation_v6",
                        "v9": fixture.root / "gate_v9", "v10": fixture.root / "gate_v10",
                        "recovery": fixture.root / runner.RECOVERY_NAME}
        self.records = {row["question_id"]: row for row in fixture.records}
        self.prompts = {row["question_id"]: row for row in fixture.prompts}
        self.generated = {
            "v5": {qid: "In Stock" if qid.startswith("recover") else wrong_explanation for qid in self.ids},
            "v6": {qid: "Different fixed value" for qid in self.ids},
        }
        self.generated["v5"]["bare"] = explanation
        self.generated["v6"]["vnine"] = "In Stock"
        for name, engine in (("v5", v5), ("v6", v6)):
            async def generate(request, name=name):
                answer = self.generated[name][self.question_id(request)]
                return response("UNSCORED_READER_PREAMBLE \\boxed{" + answer + "}")

            with self.quiet(), patch.object(engine, "create_async_client", return_value=base.client_for(generate)):
                engine.run_pilot(run_dir=self.source, output_dir=self.folders[name], selection=self.selected_records())

        async def select_v9(request):
            if self.question_id(request) != "vnine":
                return response("TIE")
            label = next(label for label, answer in self.choices(request).items() if answer == "In Stock")
            return response(label)

        with self.quiet(), patch.object(v9, "create_async_client", return_value=base.client_for(select_v9)):
            v9.run_pilot(run_dir=self.source, generation_dir=self.folders["v6"], output_dir=self.folders["v9"],
                         selection=self.selected_records())

        async def select_v10(request):
            answer = self.generated["v5"][self.question_id(request)]
            label = next(label for label, candidate in self.choices(request).items() if candidate == answer)
            return response("Compare complete fixed answers. \\boxed{" + label + "}")

        with self.bound() as bound, self.quiet(), patch.object(v10, "_active_reference", bound), \
             patch.object(v10, "build_cohorts"), \
             patch.object(v10.engine, "create_async_client", return_value=base.client_for(select_v10)), \
             patch.object(v10.engine, "score_prediction", side_effect=AssertionError("v10 must reuse fixed grades")):
            self.v10_metrics = v10.engine._run_pilot(run_dir=self.source, output_dir=self.folders["v10"],
                dry_run=False, selection=self.selected_records(), generation=bound)

        async def recover(request):
            qid = self.question_id(request)
            answer = "In Stock" if qid == "recovergood" else "Out of Stock"
            return response("RECOVERY_PREAMBLE \\boxed{" + answer + "}", done=qid != "recoverpartial")

        with v10_confirmation._locked_snapshot(self.folders["v10"]) as bound:
            validated = v10_confirmation.prepare_confirmation(self.folders["v10"], generation=bound)
            self.reference_identity = {"files": validated["snapshot"], "observable_unknown_ids": list(self.ids[5:]),
                "method_sha256": {name: runner.engine.file_sha256(runner.ROOT / name) for name in runner.engine.METHOD_FILES},
                "priority": ["valid_v11_recovery", "accepted_v10_enrichment", "v9_retained"]}
            spec = importlib.util.spec_from_file_location("memory_modules._fixture_unknown_v11",
                                                         runner.ROOT / "memory_modules/enterprise_unknown_reader_v11.py")
            private_protocol = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(private_protocol)
            private_protocol.REFERENCE_SHA256 = runner.engine.payload_sha256(self.reference_identity)
            with self.quiet(), patch.object(runner, "_bound", bound), \
                 patch.object(runner.engine, "protocol", private_protocol), \
                 patch.object(runner.engine, "create_async_client", return_value=base.client_for(recover)):
                recovery_metrics = runner.engine.run_pilot(run_dir=self.source, output_dir=self.folders["recovery"],
                    selection={"observable_v9_unknown": [self.records[qid] for qid in self.ids[5:]]})
            self.previous = self.read_rows(self.folders["v9"] / "candidate_results.jsonl")
            self.comparisons = self.read_rows(self.folders["v10"] / "candidate_results.jsonl")
            self.recovery = self.read_rows(self.folders["recovery"] / "candidate_results.jsonl")
            self.final_rows = runner.combine_rows(self.previous, self.comparisons, self.recovery, self.prompts)
            recovery_manifest = json.loads((self.folders["recovery"] / "pilot_manifest.json").read_text())
            self.identity = {"method": "enterprise_premise_enrichment_v11", "references": self.reference_identity,
                "recovery_fingerprint": recovery_manifest["fingerprint"], "recovery_files": {
                    name: runner.engine.file_sha256(self.folders["recovery"] / name) for name in
                    ("pilot_manifest.json", "review_outputs.jsonl", "candidate_results.jsonl", "aggregated_metrics.json")}}
            self.write_final(self.final_rows, self.identity,
                             {**self.v10_metrics["stage_costs"], "v11_recovery": recovery_metrics["transport"]})
        (self.run.parent / (self.run.name + ".lock")).touch()
        self.assertIsNone(recovery_protocol.REFERENCE_SHA256)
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
        return json.loads(json.loads(request.content)["messages"][1]["content"][-1]["text"].split("\n", 1)[1])

    @staticmethod
    def read_rows(path):
        return {row["question_id"]: row for row in (json.loads(line) for line in path.read_text().splitlines())}

    def selected_records(self):
        return {group: tuple(self.records[qid] for qid in ids) for group, ids in self.groups.items()}

    @contextmanager
    def bound(self):
        specs = {blind.METHOD: (self.folders["v5"], blind, v5.METHOD_FILES,
                                ("run_enterprise_blind_reader.py", "run_enterprise_blind_abs.py")),
                 facts.METHOD: (self.folders["v6"], facts, v6.METHOD_FILES,
                                ("run_enterprise_facts_reader.py", "run_enterprise_facts_abs.py"))}
        with MultiGenerationSnapshot(specs, self.source) as generation:
            previous = self.folders["v9"]
            with (previous.parent / (previous.name + ".lock")).open("r") as lock:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
                yield v10.BoundReferences(generation, [self.folders[name] for name in ("v9", "v6", "v5")], self.source)

    def write_final(self, rows, identity, costs):
        """Exact materialize file schema on a small cohort; no frozen code edits."""
        fingerprint = runner.engine.payload_sha256(identity)
        groups = {**self.groups, "all_abs": self.groups["abs_dev24"] + self.groups["abs_non_dev24"],
                  "normal_controls": self.groups["normal_dev24"] + self.groups["normal_hash_control"],
                  "all_selected": self.ids}
        cohorts = {name: runner.engine.summarize_rows([row for row in rows if row["question_id"] in ids])
                   for name, ids in groups.items()}
        for value in cohorts.values():
            for key in tuple(value):
                if key.startswith("independent_"):
                    del value[key]
        metrics = {"method": "enterprise_premise_enrichment_v11", "run_fingerprint": fingerprint,
            "cohorts": cohorts, "stage_costs": costs, "origin_counts": dict(Counter(row["origin"] for row in rows)),
            "gate_reasons": dict(Counter(row["v10_enrichment_reason"] for row in rows)), "applied_revisions": 0,
            "notes": ["Offline fixture with the production materialize schema."]}
        self.run.mkdir(exist_ok=True)
        runner.engine.atomic_write_jsonl(self.run / "candidate_results.jsonl", rows)
        runner.engine.atomic_write_json(self.run / "cohort_metrics.json", metrics)
        runner.engine.atomic_write_json(self.run / "manifest.json", {"identity": identity, "fingerprint": fingerprint,
                                                                    "completed_at_utc": runner.engine.utc_now_iso()})

    def invoke(self, **kwargs):
        with self.quiet():
            return confirmation.run_confirmation(run_dir=self.run, output_dir=self.output, **kwargs)

    def assert_originals_unchanged(self):
        self.assertEqual({folder: base.snapshot(folder) for folder in self.protected}, self.originals)
        self.network.assert_not_called()

    def test_uniform_guard_and_complete_recovery_priority_are_replayed_without_grades(self):
        plan = confirmation.prepare_confirmation(self.run)
        rows = self.read_rows(self.run / "candidate_results.jsonl")
        self.assertEqual([case["question_id"] for case in plan["cases"]], ["bare", "recovergood", "recoverpartial", "vnine"])
        for qid, reason in (("boolean", "protected_boolean_answer"), ("choice", "protected_choice_answer"),
                            ("sentence", "protected_existing_premise_explanation")):
            self.assertEqual(rows[qid]["origin"], "v9_retained")
            self.assertEqual(rows[qid]["v10_enrichment_reason"], reason)
            self.assertIsNone(rows[qid]["candidate_score"])
        self.assertTrue(self.comparisons["recoverbad"]["candidate_score"])
        self.assertFalse(self.recovery["recoverbad"]["candidate_score"])
        self.assertEqual(rows["recoverbad"]["origin"], "v11_recovery")
        self.assertEqual(rows["recoverbad"]["candidate_answer"], "Out of Stock")
        self.assertFalse(rows["recoverbad"]["candidate_score"])
        self.assertEqual(rows["recoverpartial"]["recovery_status"], "review_failed")
        self.assertEqual(rows["recoverpartial"]["origin"], "v10_enrichment")
        self.assertEqual(rows["recovergood"]["origin"], "v11_recovery")
        for folder in (self.run, *self.folders.values()):
            manifest = "manifest.json" if folder == self.run else "pilot_manifest.json"
            self.assertIn(str(folder / manifest), plan["snapshot"])
        explicit = confirmation.prepare_confirmation(self.run, recovery_dir=self.folders["recovery"])
        self.assertEqual(plan["cases"], explicit["cases"])
        self.assertEqual(plan["snapshot"], explicit["snapshot"])
        self.assert_originals_unchanged()

    def test_baseline_source_raw_and_v9_boxed_answers_use_original_judge_and_own_caches(self):
        with patch.object(confirmation, "score_prediction", wraps=harness.score_prediction) as judge:
            report = self.invoke()
        self.assertEqual(judge.call_count, 8)
        calls = [call.args[0] for call in judge.call_args_list]
        by_id = {calls[index]["question_item"]["id"]: (calls[index], calls[index + 1]) for index in range(0, 8, 2)}
        for qid in ("bare", "recovergood", "recoverpartial"):
            for key in ("response_raw", "response_parsed_boxed", "is_unknown"):
                self.assertEqual(by_id[qid][0][key], self.records[qid][key])
        self.assertEqual(by_id["vnine"][0]["response_raw"], r"\boxed{In Stock}")
        self.assertTrue(by_id["recovergood"][0]["is_unknown"])
        rows = self.read_rows(self.run / "candidate_results.jsonl")
        for qid, (baseline, candidate) in by_id.items():
            self.assertEqual(candidate["response_raw"], "\\boxed{" + rows[qid]["candidate_answer"] + "}")
            self.assertEqual(candidate["response_parsed_boxed"], rows[qid]["candidate_answer"])
            self.assertEqual(baseline["question_item"], self.prompts[qid]["question_item"])
            self.assertEqual(candidate["eval_function"], self.prompts[qid]["eval_function"])
        self.assertNotIn("RECOVERY_PREAMBLE", json.dumps(calls))
        self.assertNotIn("UNSCORED_READER_PREAMBLE", json.dumps(calls))
        self.assertEqual(report["confirmed_outcomes"], {"improved": 3, "regressed": 1})
        self.assertTrue(all(case["both_scores_agree"] for case in report["cases"]))
        cases = {case["question_id"]: case for case in report["cases"]}
        self.assertTrue(cases["vnine"]["initial_baseline_correct"])
        self.assertFalse(cases["vnine"]["source_original_correct"])
        self.assertEqual(cases["recovergood"]["origin"], "v11_recovery")
        self.assertEqual(cases["recoverpartial"]["origin"], "v10_enrichment")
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

    def test_six_run_locks_are_held_through_scoring_and_block_active_writers(self):
        folders = (self.run, *self.folders.values())

        def score_locked(row, config):
            for folder in folders:
                with (folder.parent / (folder.name + ".lock")).open("r") as lock:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return harness.score_prediction(row, config)

        with patch.object(confirmation, "score_prediction", side_effect=score_locked) as judge:
            self.invoke()
        self.assertEqual(judge.call_count, 8)
        for folder in folders:
            with self.subTest(folder=folder.name), (folder.parent / (folder.name + ".lock")).open("r") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with patch.object(confirmation, "score_prediction") as judge:
                    with self.assertRaises((RuntimeError, BlockingIOError)):
                        self.invoke()
                judge.assert_not_called()
        self.assert_originals_unchanged()

    def test_dry_run_is_read_only_and_missing_completion_never_scores(self):
        with patch.object(confirmation, "score_prediction") as judge, patch.object(confirmation, "bootstrap") as boot:
            plan = self.invoke(dry_run=True)
        judge.assert_not_called()
        boot.assert_not_called()
        self.assertEqual(plan["max_new_scores"], 8)
        self.assertFalse(self.output.exists())
        for folder, filename in ((self.run, "manifest.json"), (self.folders["recovery"], "pilot_manifest.json")):
            path = folder / filename
            original = path.read_bytes()
            value = json.loads(original)
            if filename == "manifest.json":
                value.pop("completed_at_utc")
            else:
                value["invocations"][-1]["outcome"] = "interrupted"
            path.write_text(json.dumps(value))
            try:
                with self.subTest(filename=filename), patch.object(confirmation, "score_prediction") as judge:
                    with self.assertRaises((RuntimeError, ValueError)):
                        self.invoke()
                judge.assert_not_called()
                self.assertFalse(self.output.exists())
            finally:
                path.write_bytes(original)
        self.assert_originals_unchanged()

    def test_source_method_v10_and_recovery_binding_hashes_are_checked(self):
        mutations = (
            (self.source / "run_args.json", lambda value: value.update(temperature=0.1)),
            (self.folders["v10"] / "review_checkpoints/bare/result.json", lambda value: value.update(input_sha256="wrong")),
            (self.folders["v9"] / "score_checkpoints/vnine.json", lambda value: value.update(output_sha256="wrong")),
            (self.folders["v5"] / "aggregated_metrics.json", lambda value: value.update(unexpected_mutation=True)),
            (self.folders["recovery"] / "review_checkpoints/recovergood/result.json", lambda value: value.update(input_sha256="wrong")),
            (self.run / "manifest.json", lambda value: value["identity"].update(recovery_fingerprint="wrong")),
            (self.run / "manifest.json", lambda value: value["identity"]["references"]["method_sha256"].update(
                {"memory_modules/enterprise_unknown_reader_v11.py": "wrong"})),
        )
        for path, mutate in mutations:
            original = path.read_bytes()
            value = json.loads(original)
            mutate(value)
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

    def test_final_guard_and_recovery_priority_cannot_be_changed_to_favour_a_score(self):
        path = self.run / "candidate_results.jsonl"
        original = path.read_bytes()
        cases = (("boolean", "v10_enrichment_accepted", True),
                 ("choice", "v10_enrichment_reason", "bare_answer_premise_enrichment"),
                 ("recoverbad", "origin", "v10_enrichment"),
                 ("recoverbad", "candidate_answer", "In Stock"),
                 ("recoverbad", "candidate_score", True),
                 ("recoverpartial", "origin", "v11_recovery"))
        for qid, key, value in cases:
            rows = [json.loads(line) for line in original.splitlines()]
            next(row for row in rows if row["question_id"] == qid)[key] = value
            path.write_text("".join(json.dumps(row) + "\n" for row in rows))
            try:
                with self.subTest(qid=qid, key=key), patch.object(confirmation, "score_prediction") as judge:
                    with self.assertRaises((RuntimeError, ValueError)):
                        self.invoke()
                judge.assert_not_called()
                self.assertFalse(self.output.exists())
            finally:
                path.write_bytes(original)
        self.assert_originals_unchanged()

    def test_recovery_requires_complete_transport_even_with_rebound_summary_hashes(self):
        output_path = self.folders["recovery"] / "review_outputs.jsonl"
        manifest_path, metrics_path = self.run / "manifest.json", self.run / "cohort_metrics.json"
        originals = {path: path.read_bytes() for path in (output_path, manifest_path, metrics_path)}
        rows = [json.loads(line) for line in originals[output_path].splitlines()]
        row = next(row for row in rows if row["question_id"] == "recovergood")
        row["attempts"][0]["transport"]["done_marker"] = False
        output_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        manifest = json.loads(originals[manifest_path])
        manifest["identity"]["recovery_files"]["review_outputs.jsonl"] = runner.engine.file_sha256(output_path)
        manifest["fingerprint"] = runner.engine.payload_sha256(manifest["identity"])
        manifest_path.write_text(json.dumps(manifest))
        metrics = json.loads(originals[metrics_path])
        metrics["run_fingerprint"] = manifest["fingerprint"]
        metrics_path.write_text(json.dumps(metrics))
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

    def test_recovery_score_checkpoint_identity_and_reused_reference_are_validated(self):
        for qid in ("recovergood", "recoverbad"):
            path = self.folders["recovery"] / "score_checkpoints" / (qid + ".json")
            original = path.read_bytes()
            self.assertEqual("reused_from" in json.loads(original), qid == "recovergood")
            mutations = [("output_sha256", "wrong"), ("score_bool", qid == "recoverbad")]
            if qid == "recovergood":
                mutations.extend((("reused_from", str(self.folders["v6"] / "score_checkpoints/recovergood.json")),
                                  ("reused_from_sha256", "wrong")))
            for key, wrong in mutations:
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

    def test_all_confirmation_disagreements_are_retained(self):
        values = iter((True, False, True, False, True, False, False, True))
        with patch.object(confirmation, "score_prediction", side_effect=lambda row, config: (next(values), "fixture", False)):
            report = self.invoke()
        self.assertEqual(report["baseline_score_disagreements"], 4)
        self.assertEqual(report["candidate_score_disagreements"], 4)
        for case in report["cases"]:
            self.assertFalse(case["both_scores_agree"])
            self.assertEqual(case["confirmed_outcome"], "regressed" if case["initial_outcome"] == "improved" else "improved")
            self.assertEqual(case["baseline"]["initial_score"], case["initial_baseline_correct"])
            self.assertEqual(case["candidate"]["initial_score"], case["initial_candidate_grade"])
        self.assertEqual(report["applied_revisions"], 0)
        self.assert_originals_unchanged()

    def test_interrupted_confirmation_resumes_only_missing_scores(self):
        count = 0

        def fail_second(row, config):
            nonlocal count
            count += 1
            if count == 2:
                raise RuntimeError("fixture Judge unavailable")
            return harness.score_prediction(row, config)

        with patch.object(confirmation, "score_prediction", side_effect=fail_second):
            with self.assertRaisesRegex(RuntimeError, "fixture Judge unavailable"):
                self.invoke()
        caches = base.snapshot(self.output / "score_checkpoints")
        self.assertEqual(len(caches), 1)
        self.assertFalse((self.output / "confirmation.json").exists())
        with patch.object(confirmation, "score_prediction", wraps=harness.score_prediction) as judge:
            report = self.invoke()
        self.assertEqual(judge.call_count, 7)
        self.assertEqual(report["scores_new"], 7)
        self.assertEqual(report["scores_reused"], 1)
        self.assertEqual(caches, {name: (self.output / "score_checkpoints" / name).read_bytes() for name in caches})
        self.assert_originals_unchanged()

    def test_private_recovery_reference_reconstruction_preserves_existing_protocol_global(self):
        with patch.object(recovery_protocol, "REFERENCE_SHA256", "existing_in_process_reference"):
            plan = confirmation.prepare_confirmation(self.run)
            self.assertEqual(recovery_protocol.REFERENCE_SHA256, "existing_in_process_reference")
        self.assertEqual(len(plan["cases"]), 4)
        self.assertIsNone(recovery_protocol.REFERENCE_SHA256)
        self.assert_originals_unchanged()

    def test_output_cannot_overlap_any_source_or_run(self):
        for folder in self.protected:
            with self.subTest(folder=folder.name), self.quiet(), patch.object(confirmation, "score_prediction") as judge:
                with self.assertRaisesRegex(RuntimeError, "must be separate"):
                    confirmation.run_confirmation(run_dir=self.run, output_dir=folder / "confirmation")
            judge.assert_not_called()
        self.assert_originals_unchanged()

    def test_bootstrap_runs_new_script_and_import_ignores_stale_checkout(self):
        self.assertEqual(confirmation.RUN_NAME, runner.OUTPUT_NAME)
        key_file = self.fixture.root / "fixture_keys.sh"
        key_file.write_text("# Offline placeholder; never sourced by a shell.\n")
        original_file = runner.engine.__file__
        with patch.dict(os.environ, {"KEYS_FILE": str(key_file)}), \
             patch("subprocess.run", return_value=SimpleNamespace(returncode=0)) as process, \
             patch.object(runner, "run_review", side_effect=AssertionError("Reader must not run")) as reader:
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
