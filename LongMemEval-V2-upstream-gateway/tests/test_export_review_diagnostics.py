from __future__ import annotations

import base64
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import export_abstention_review_cases as exporter


class ReviewDiagnosticExportTest(unittest.TestCase):
    """Exercise saved A2 artifacts without importing the model/evaluator runtime."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.source = self.root / "source with spaces"
        self.review_dir = self.root / "review with spaces"
        self.source.mkdir()
        self.review_dir.mkdir()
        self.script = Path(exporter.__file__).resolve()
        self.fingerprint = "synthetic-a2-fingerprint"
        self.raw_source = "BEGIN ORIGINAL SOURCE\n" + "Observed original control and value.\n" * 1100 + "END ORIGINAL SOURCE"
        self.image_bytes = base64.b64encode(b"synthetic-private-image-bytes").decode()
        self.image_url = "data:image/png;base64," + self.image_bytes
        self.statuses = {
            "wrong_keep": "kept_supported",
            "correct_keep": "kept_supported",
            "rejected_keep": "kept_supported",
            "rejected_failed": "review_failed",
            "rejected_revised": "revised_supported",
            "double_rejected": "invalid_review",
            "invalid_keep": "invalid_review",
            "unparsed": "invalid_review",
            "abs_correct": "kept_supported",
            "abs_wrong": "kept_supported",
        }
        initially_correct = {"correct_keep", "invalid_keep", "abs_correct", "unselected"}
        self.baseline, self.prompts, self.final, self.reviews = [], [], [], []
        for qid in [*self.statuses, "unselected"]:
            is_abs = qid.startswith("abs_")
            row = {
                "question_id": qid,
                "question_text": "Synthetic question for " + qid,
                "question_image": "/saved/images/question.png",
                "answer_gold": "B",
                "category": "static-abs" if is_abs else "static",
                "question_type": "static-environment-abs" if is_abs else "static-environment",
                "eval_function": "llm_abstention_checker" if is_abs else "norm_phrase_set_match",
                "is_abstention_problem": is_abs,
                "response_raw": "B" if qid in initially_correct else "A",
                "response_parsed_boxed": "B" if qid in initially_correct else "A",
                "score_bool": qid in initially_correct,
                "is_unknown": False,
                "run_args": {"api_key": "SOURCE_CONFIG_SECRET"},
            }
            # Deliberately omit per_question.memory_context: only prompt_rows has sources.
            self.baseline.append(row)
            question = {key: row[key] for key in ("question_id", *exporter.QUESTION)}
            prompt = {
                **question,
                "haystack_ids": ["trace"],
                "memory_context": [
                    {"type": "text", "value": self.raw_source},
                    {"type": "image", "value": "/saved/images/state.png"},
                    {"type": "image", "value": self.image_url},
                    {"type": "text", "value": "Extra saved evidence", "api_key": "NESTED_CONFIG_SECRET"},
                ],
                "memory_context_was_truncated": False,
                "memory_context_original_token_count": 18000,
                "memory_context_token_count": 18000,
                "messages": [{"role": "user", "content": "MESSAGE_ONLY_SECRET " + self.image_url}],
                "prompt_messages": [{"role": "user", "content": "PROMPT_ONLY_SECRET"}],
                "run_args": {"api_key": "PROMPT_CONFIG_SECRET"},
            }
            self.prompts.append(prompt)
            final = copy.deepcopy(row)
            if qid == "rejected_revised":
                final.update(response_raw="B", response_parsed_boxed="B", score_bool=True)
            if qid in self.statuses:
                final["answer_review"] = {"status": self.statuses[qid], "run_fingerprint": self.fingerprint}
            self.final.append(final)
            if qid == "unselected":
                continue
            rounds = self.case_rounds(qid)
            review = {
                "run_fingerprint": self.fingerprint,
                "input_sha256": "input-" + qid,
                "status": self.statuses[qid],
                "terminal": qid != "rejected_failed",
                "decision": "REVISE" if qid == "rejected_revised" else "KEEP",
                "revision_answer": "B" if qid == "rejected_revised" else None,
                "assessment": "supported" if self.statuses[qid] == "kept_supported" else "invalid",
                "rounds": rounds,
                "lookup": {
                    "results": [{"target": "S1", "source_id": "trace:7", "field": "observation",
                                 "text": "Unabridged saved lookup text.", "returned_chars": 29,
                                 "source_sha256": "synthetic-source-hash"}],
                    "max_chars": 24000,
                },
                "validation_feedback": {"issues": [{"code": "condition_without_evidence", "path": "/checks/0/refs"}]},
                "followup_kind": "validation_repair" if len(rounds) > 1 else None,
                "route_reasons": ["uniform_all_selection"],
                "run_args": {"api_key": "REVIEW_CONFIG_SECRET"},
            }
            if qid == "rejected_failed":
                review["failure_status"] = "invalid_json_response"
            attempts = [{"question_id": qid, "run_fingerprint": self.fingerprint,
                         "input_sha256": "input-" + qid, "round": r["round"], "attempt": 1,
                         "status": "ok", "usage": {"total_tokens": 5},
                         "headers": {"Authorization": "ATTEMPT_CONFIG_SECRET"}}
                        for r in rounds]
            self.reviews.append({"question_id": qid, "original_response_raw": row["response_raw"],
                                 "review": review, "attempts": attempts})
        self.write_rows(self.source / "per_question.jsonl", self.baseline)
        self.write_rows(self.source / "prompt_rows.jsonl", self.prompts)
        self.write_rows(self.review_dir / "per_question.jsonl", self.final)
        self.write_rows(self.review_dir / "review_outputs.jsonl", self.reviews)
        manifest = {
            "fingerprint": self.fingerprint,
            "source_run_dir": str(self.source),
            "identity": {
                "condition_review_method": "saved_condition_review_a2",
                "selection": "all",
                "selected_inputs": {qid: "input-" + qid for qid in self.statuses},
                "source_files": {name: exporter.sha256(self.source / name)
                                 for name in ("per_question.jsonl", "prompt_rows.jsonl")},
            },
        }
        (self.review_dir / "answer_review_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    @staticmethod
    def write_rows(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    @staticmethod
    def round_record(number, decision="KEEP", valid=True, answer="B"):
        proposal = {"decision": decision, "reason": "Synthetic saved reviewer explanation"}
        if decision == "REVISE":
            proposal["answer"] = answer
        quote = "Observed original control and value."
        return {
            "round": number,
            "purpose": "initial" if number == 1 else "validation_repair",
            "proposal": proposal,
            "response_raw": json.dumps(proposal),
            "validation": {
                "valid": valid,
                "errors": [] if valid else ["condition_without_evidence"],
                "issues": [] if valid else [{"code": "condition_without_evidence", "path": "/checks/0/refs"}],
                "resolved_checks": [{"id": "scope", "evidence": [{"ref": "S1.O1", "source_id": "trace:7",
                    "field": "observation", "quote": quote, "start": 22, "end": 57,
                    "quote_sha256": hashlib.sha256(quote.encode()).hexdigest()}]}],
            },
        }

    def case_rounds(self, qid):
        if qid == "rejected_keep":
            return [self.round_record(1, "REVISE", False), self.round_record(2)]
        if qid == "rejected_failed":
            return [self.round_record(1, "REVISE", False)]
        if qid == "rejected_revised":
            return [self.round_record(1, "REVISE", False), self.round_record(2, "REVISE")]
        if qid == "double_rejected":
            return [self.round_record(1, "REVISE", False), self.round_record(2, "REVISE", False, "C")]
        if qid == "invalid_keep":
            return [self.round_record(1, valid=False), self.round_record(2, valid=False)]
        if qid == "unparsed":
            round_ = self.round_record(1, valid=False)
            round_.update(proposal=None, response_raw='{"decision":"REVISE", broken JSON')
            round_["validation"] = {"valid": False, "errors": ["invalid_review_json"]}
            return [round_]
        return [self.round_record(1)]

    def export(self, **kwargs):
        manifest = json.loads((self.review_dir / "answer_review_manifest.json").read_text(encoding="utf-8"))
        return exporter.export_run(self.review_dir, manifest, self.source, requested=None, **kwargs)

    def input_snapshot(self):
        return {path: path.read_bytes() for directory in (self.source, self.review_dir)
                for path in directory.iterdir() if path.is_file()}

    def cli(self, output, *arguments):
        return subprocess.run([sys.executable, "-S", str(self.script), str(self.review_dir),
                               "--output", str(output), *arguments],
                              cwd=self.script.parent, capture_output=True, text=True, timeout=30)

    def test_default_scope_still_exports_only_abstention_cases_with_correct_controls(self):
        result = self.export()
        self.assertEqual(result["case_scope"], "abstention")
        self.assertEqual({c["question_id"] for c in result["cases"]}, {"abs_correct", "abs_wrong"})
        self.assertEqual(result["exported"]["correct_after"], 1)
        self.assertEqual(result["overall"]["count"], 11)
        self.assertEqual(result["diagnostic_groups"]["correct_kept_supported_control"]["question_ids"], ["abs_correct"])

    def test_all_scope_includes_nonabstention_wrong_keeps_and_correct_controls(self):
        result = self.export(scope="all")
        self.assertEqual(result["exported"]["count"], 11)
        groups = result["diagnostic_groups"]
        self.assertEqual(groups["wrong_kept_supported"]["question_ids"], ["abs_wrong", "rejected_keep", "wrong_keep"])
        self.assertEqual(groups["correct_kept_supported_control"]["question_ids"], ["abs_correct", "correct_keep"])
        self.assertEqual(result["exported"]["correct_before"], 4)
        self.assertEqual(result["exported"]["correct_after"], 5)
        unselected = next(c for c in result["cases"] if c["question_id"] == "unselected")
        self.assertEqual(unselected["review"], {"status": "not_selected"})
        self.assertTrue(unselected["after"]["correct"])
        self.assertFalse(unselected["diagnostics"]["wrong_kept_supported"])

    def test_any_rejected_round_is_retained_across_different_final_statuses(self):
        result = self.export(scope="all")
        groups = result["diagnostic_groups"]
        self.assertEqual(groups["has_rejected_revision_round"], {
            "count": 4, "round_count": 5,
            "question_ids": ["double_rejected", "rejected_failed", "rejected_keep", "rejected_revised"],
        })
        self.assertEqual(groups["rejected_revision_final_unapplied"]["question_ids"],
                         ["double_rejected", "rejected_failed", "rejected_keep"])
        self.assertEqual(groups["rejected_revision_later_applied"]["question_ids"], ["rejected_revised"])
        cases = {c["question_id"]: c for c in result["cases"]}
        self.assertEqual(cases["double_rejected"]["diagnostics"]["rejected_revision_round_count"], 2)
        self.assertEqual(cases["rejected_failed"]["review"]["failure_status"], "invalid_json_response")
        self.assertTrue(cases["rejected_revised"]["diagnostics"]["final_revision_applied"])
        self.assertFalse(cases["rejected_keep"]["diagnostics"]["final_revision_applied"])

    def test_invalid_keep_and_unparsed_revision_text_are_not_rejected_revisions(self):
        cases = {c["question_id"]: c for c in self.export(scope="all")["cases"]}
        for qid in ("invalid_keep", "unparsed"):
            with self.subTest(qid=qid):
                self.assertFalse(cases[qid]["diagnostics"]["revision_proposed"])
                self.assertFalse(cases[qid]["diagnostics"]["has_rejected_revision_round"])
        self.assertIn("REVISE", cases["unparsed"]["review"]["rounds"][0]["response_raw"])
        for case in cases.values():
            for proposal in case["diagnostics"]["revision_proposals"]:
                self.assertIsNone(proposal["candidate_score"])
        # A rejected proposal equals fixture gold; exporting must not score/apply it.
        self.assertEqual(cases["rejected_keep"]["diagnostics"]["revision_proposals"][0]["answer"], "B")
        self.assertFalse(cases["rejected_keep"]["after"]["correct"])

    def test_complete_prompt_sources_rounds_and_lookup_survive_export(self):
        original = self.input_snapshot()
        cases = {c["question_id"]: c for c in self.export(scope="all")["cases"]}
        case = cases["rejected_revised"]
        saved_review = next(r["review"] for r in self.reviews if r["question_id"] == "rejected_revised")
        self.assertEqual(case["saved_prompt"]["memory_context"][0]["value"], self.raw_source)
        self.assertGreater(len(self.raw_source), 24000)
        for key in ("rounds", "lookup", "validation_feedback"):
            self.assertEqual(case["review"][key], saved_review[key])
        self.assertEqual(case["saved_prompt"]["memory_context_token_count"], 18000)
        self.assertFalse(case["saved_prompt"]["memory_context_was_truncated"])
        self.assertEqual(original, self.input_snapshot())

    def test_embedded_images_and_configuration_are_omitted_but_paths_remain(self):
        result = self.export(scope="all")
        serialized = json.dumps(result)
        for private in (self.image_bytes, self.image_url, "SOURCE_CONFIG_SECRET", "PROMPT_CONFIG_SECRET",
                        "NESTED_CONFIG_SECRET", "REVIEW_CONFIG_SECRET", "ATTEMPT_CONFIG_SECRET",
                        "MESSAGE_ONLY_SECRET", "PROMPT_ONLY_SECRET"):
            self.assertNotIn(private, serialized)
        case = result["cases"][0]
        self.assertEqual(case["question_image"], "/saved/images/question.png")
        self.assertEqual(case["saved_prompt"]["memory_context"][1]["value"], "/saved/images/state.png")
        self.assertIn("omitted data URL", case["saved_prompt"]["memory_context"][2]["value"])
        self.assertEqual(case["omitted_message_fields"], ["messages", "prompt_messages"])
        self.assertTrue(any(item["kind"] == "data_url" for item in case["omissions"]))

    def test_changed_source_hashes_are_rejected_without_export_side_effects(self):
        for filename in ("per_question.jsonl", "prompt_rows.jsonl"):
            with self.subTest(filename=filename):
                path = self.source / filename
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b"\n")
                    before = self.input_snapshot()
                    with self.assertRaisesRegex(ValueError, "Source SHA256 mismatch"):
                        self.export(scope="all")
                    self.assertEqual(before, self.input_snapshot())
                finally:
                    path.write_bytes(original)

    def test_mismatched_review_input_hash_is_rejected_at_all_stored_levels(self):
        path = self.review_dir / "review_outputs.jsonl"
        original = path.read_bytes()
        for level in ("row", "review", "attempt"):
            with self.subTest(level=level):
                changed = copy.deepcopy(self.reviews)
                item = changed[0] if level == "row" else (changed[0]["review"] if level == "review" else changed[0]["attempts"][0])
                item["input_sha256"] = "different-input"
                try:
                    self.write_rows(path, changed)
                    before = self.input_snapshot()
                    with self.assertRaisesRegex(ValueError, "Review input hash mismatch"):
                        self.export(scope="all")
                    self.assertEqual(before, self.input_snapshot())
                finally:
                    path.write_bytes(original)

    def test_mismatched_fingerprint_and_manifest_selection_are_rejected(self):
        path = self.review_dir / "review_outputs.jsonl"
        original = path.read_bytes()
        for kind in ("review_fingerprint", "attempt_fingerprint", "selection"):
            with self.subTest(kind=kind):
                changed = copy.deepcopy(self.reviews)
                if kind == "selection":
                    changed.pop()
                elif kind == "review_fingerprint":
                    changed[0]["review"]["run_fingerprint"] = "different-run"
                else:
                    changed[0]["attempts"][0]["run_fingerprint"] = "different-run"
                try:
                    self.write_rows(path, changed)
                    before = self.input_snapshot()
                    with self.assertRaisesRegex(ValueError, "fingerprint mismatch|selection differs"):
                        self.export(scope="all")
                    self.assertEqual(before, self.input_snapshot())
                finally:
                    path.write_bytes(original)

    def test_real_cli_works_without_site_packages_and_refuses_repeated_output(self):
        before = self.input_snapshot()
        output = self.root / "all diagnostics.json"
        process = self.cli(output, "--scope", "all")
        self.assertEqual(process.returncode, 0, process.stderr)
        report = json.loads(output.read_text(encoding="utf-8"))
        self.assertEqual(report["case_scope"], "all")
        self.assertEqual(len(report["runs"][0]["cases"]), 11)
        self.assertEqual(report["runs"][0]["diagnostic_groups"]["has_rejected_revision_round"]["round_count"], 5)
        summary = json.loads(process.stdout)
        self.assertEqual(summary["runs"][0]["diagnostic_counts"]["wrong_kept_supported"], 3)
        self.assertNotIn("Synthetic question", process.stdout)
        self.assertNotIn("ORIGINAL SOURCE", process.stdout)
        self.assertEqual(before, self.input_snapshot())
        first_output = output.read_bytes()
        repeated = self.cli(output, "--scope", "all")
        self.assertNotEqual(repeated.returncode, 0)
        self.assertIn("Output already exists", repeated.stderr)
        self.assertEqual(output.read_bytes(), first_output)
        self.assertEqual(before, self.input_snapshot())

    def test_cli_requested_ids_obey_scope_without_changing_full_run_counts(self):
        rejected_output = self.root / "wrong default scope.json"
        rejected = self.cli(rejected_output, "--question-ids", "wrong_keep")
        self.assertNotEqual(rejected.returncode, 0)
        self.assertIn("outside the selected scope", rejected.stderr)
        self.assertFalse(rejected_output.exists())
        output = self.root / "requested diagnostics.json"
        process = self.cli(output, "--scope", "all", "--question-ids", "wrong_keep,correct_keep")
        self.assertEqual(process.returncode, 0, process.stderr)
        run = json.loads(output.read_text(encoding="utf-8"))["runs"][0]
        self.assertEqual({case["question_id"] for case in run["cases"]}, {"wrong_keep", "correct_keep"})
        self.assertEqual(run["overall"]["count"], 11)
        self.assertEqual(run["exported"]["count"], 2)
        self.assertEqual(run["diagnostic_groups"]["correct_kept_supported_control"]["count"], 1)

    def test_cli_rejects_source_directory_output_and_output_symlinks(self):
        before = self.input_snapshot()
        forbidden = self.cli(self.source / "new diagnostics.json", "--scope", "all")
        self.assertNotEqual(forbidden.returncode, 0)
        self.assertIn("outside every input/source directory", forbidden.stderr)
        alias = self.root / "alias.json"
        alias.symlink_to(self.review_dir / "per_question.jsonl")
        symlinked = self.cli(alias, "--scope", "all")
        self.assertNotEqual(symlinked.returncode, 0)
        self.assertIn("symlink", symlinked.stderr)
        self.assertEqual(before, self.input_snapshot())


if __name__ == "__main__":
    unittest.main()
