"""Bind the verified paired-score confirmation contract to isolated v7 fixtures."""
from __future__ import annotations

import json
from unittest.mock import patch
import unittest

from analysis import confirm_enterprise_candidate_scores as v5_confirmation
from analysis import confirm_enterprise_conservative_candidate_scores as confirmation
from evaluation.prompt_checkpoints import payload_sha256
import run_enterprise_conservative_reader as runner
import run_enterprise_conservative_abs as full80
from tests import test_enterprise_score_confirmation as contract


_plain_response = contract.response


def v7_response(text):
    # This cohort intentionally includes a kept, previously wrong baseline;
    # confirmation must include only its improved/regressed neighbours.
    return _plain_response(text.replace(r"\boxed{UNKNOWN}", r"\boxed{Out of Stock}"))


class ConservativeScoreConfirmationTest(unittest.TestCase):
    def setUp(self):
        for name, value in (("confirm", confirmation), ("runner", runner), ("response", v7_response)):
            patcher = patch.object(contract, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        self.fixture = contract.ScoreConfirmationTest()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)

    def test_v7_both_sides_preserve_original_scoring_inputs_and_reuse_only_own_caches(self):
        self.fixture.test_both_sides_of_every_changed_case_use_original_inputs_and_independent_caches()
        report = json.loads((self.fixture.output / "confirmation.json").read_text())
        self.assertEqual(report["method"], confirmation.METHOD)
        self.assertEqual(report["selected_ids"], ["changed", "same"])
        outputs = [json.loads(line) for line in (self.fixture.run / "review_outputs.jsonl").read_text().splitlines()]
        kept = next(row for row in outputs if row["question_id"] == "need")
        self.assertEqual(kept["review"]["status"], "kept")
        self.assertTrue(kept["review"]["candidate_answer_visible"])
        self.assertNotIn("need", report["selected_ids"])

    def test_unfinished_v7_invocations_refuse_scoring_and_dry_run_is_read_only(self):
        self.fixture.test_running_source_invocation_and_dry_run_never_score_or_create_outputs()

    def test_v7_source_manifest_and_score_checkpoint_mismatches_fail_before_judge(self):
        self.fixture.test_source_manifest_and_candidate_checkpoint_mismatches_fail_before_any_scoring()

    def test_v7_disagreements_are_saved_without_replacing_initial_grades(self):
        self.fixture.test_disagreements_are_recorded_without_choosing_the_better_score()

    def test_v7_bootstrap_runs_the_new_script_and_old_pythonpath_cannot_shadow_it(self):
        self.fixture.test_original_bootstrap_executes_this_script_without_mutating_frozen_driver()
        self.fixture.test_analysis_entrypoint_prioritizes_current_repo_over_old_pythonpath()

    def test_version_defaults_and_protocol_reject_v5_method_without_touching_v5_confirmation(self):
        self.assertEqual(confirmation.RUN_NAME, full80.OUTPUT_NAME)
        self.assertEqual(confirmation.protocol.METHOD, runner.METHOD)
        self.assertNotEqual(confirmation.OUTPUT_NAME, v5_confirmation.OUTPUT_NAME)
        self.assertNotEqual(confirmation.METHOD, v5_confirmation.METHOD)
        self.assertNotEqual(confirmation.protocol.METHOD, v5_confirmation.protocol.METHOD)
        path = self.fixture.run / "pilot_manifest.json"
        original = path.read_bytes()
        manifest = json.loads(original)
        manifest["identity"]["method"] = v5_confirmation.protocol.METHOD
        manifest["fingerprint"] = payload_sha256(manifest["identity"])
        path.write_text(json.dumps(manifest))
        try:
            with patch.object(confirmation, "score_prediction") as judge:
                with self.assertRaisesRegex(RuntimeError, "v7 conservative Reader method"):
                    self.fixture.invoke()
            judge.assert_not_called()
            self.assertFalse(self.fixture.output.exists())
        finally:
            path.write_bytes(original)
        self.fixture.assert_originals_unchanged()

    def test_v7_interrupted_confirmation_resumes_only_unfinished_scoring_sides(self):
        self.fixture.test_interrupted_confirmation_resumes_only_missing_side_scores()


if __name__ == "__main__":
    unittest.main()
