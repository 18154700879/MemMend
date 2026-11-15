"""Registered pairing, standalone cost, expected-budget and bootstrap checks."""

import copy
import importlib.util
import json
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/analyze_evimem_trajectory_transfer.py"
SPEC = importlib.util.spec_from_file_location("trajectory_analysis", SCRIPT)
analysis = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(analysis)


def usage(calls, scale=1):
    return {
        "calls": calls,
        "input_tokens": 100 * calls * scale,
        "output_tokens": 10 * calls * scale,
        "reasoning_tokens": 2 * calls * scale,
        "elapsed_seconds": float(calls),
        "usage_complete": True,
    }


def fixture():
    cases = ["enterprise:a", "enterprise:b", "web:c", "web:d"]
    answers = {
        "BASE": [0, 1, 1, 0],
        "SELECTIVE_PATCH": [1, 0, 1, 0],
        "ALL_PATCH": [1, 0, 0, 1],
        "SELECTIVE_REWRITE": [0, 1, 1, 0],
        "GENERIC_1": [0, 0, 0, 0],
        "GENERIC_2": [1, 1, 1, 1],
        "CRITIQUE_REWRITE": [1, 0, 0, 1],
    }
    rows, targets = [], {}
    for i, case in enumerate(cases):
        routed = i < 2
        base_answer = f"base answer {i}"
        targets[case] = {
            "case_id": case,
            "domain": case.split(":")[0],
            "category": "static" if i % 2 == 0 else "procedure-abs",
            "question_type": "static-environment" if i % 2 == 0 else "procedure-abs",
            "eval_name": "norm_phrase_set_match" if i % 2 == 0 else "llm_abstention_checker",
            "is_abstention_problem": bool(i % 2),
        }
        for arm in analysis.ARMS:
            answer = (
                base_answer
                if arm == "BASE" or (arm in ("SELECTIVE_PATCH", "SELECTIVE_REWRITE") and not routed)
                else f"{arm} answer {i}"
            )
            if arm == "SELECTIVE_PATCH" and routed:
                answer = f"ALL_PATCH answer {i}"
            if arm == "BASE" or (arm in ("SELECTIVE_PATCH", "SELECTIVE_REWRITE") and not routed):
                stages = []
            elif arm in ("ALL_PATCH", "SELECTIVE_PATCH"):
                stages = ["PATCH/1"]
            elif arm == "SELECTIVE_REWRITE":
                stages = ["SELECTIVE_REWRITE/1"]
            elif arm == "GENERIC_1":
                stages = ["GENERIC/1"]
            elif arm == "GENERIC_2":
                stages = ["GENERIC/1", "GENERIC/2"]
            else:
                stages = ["CRITIQUE/1", "CRITIQUE/2"]
            rows.append(
                {
                    "case_id": case,
                    "arm": arm,
                    "status": "complete",
                    "answer": answer,
                    "answer_sha256": analysis.content_hash(answer),
                    "score_key": analysis.content_hash([case, answer]),
                    "correct": bool(answers[arm][i]),
                    "additional_logical_calls": len(stages),
                    "stages": stages,
                    "usage": usage(len(stages)),
                    "baseline_usage": usage(1, 2),
                    "baseline_answer_sha256": analysis.content_hash(base_answer),
                    "routed": routed,
                    "operation_status": "EDIT" if stages else "retained",
                    **{
                        k: targets[case][k]
                        for k in ("domain", "category", "is_abstention_problem", "eval_name")
                    },
                }
            )
    return rows, cases, targets, {case: i == 3 for i, case in enumerate(cases)}


class TrajectoryAnalysisTests(unittest.TestCase):
    def test_paired_counts_and_standalone_shared_costs(self):
        rows, cases, targets, empty = fixture()
        summary = analysis.summarize(rows, cases, targets, empty, smoke=True, draws=500)
        contrast = summary["paired_contrasts"]["BASE"]
        self.assertEqual(
            (contrast["paired_wins"], contrast["paired_losses"], contrast["net_correct"]), (1, 1, 0)
        )
        self.assertEqual(summary["paired_contrasts"]["GENERIC_1"]["paired_wins"], 2)
        self.assertEqual(summary["paired_contrasts"]["GENERIC_2"]["paired_losses"], 2)
        points = summary["operating_points"]
        self.assertEqual(points["SELECTIVE_PATCH"]["cost"]["revision_only"]["calls"], 2)
        self.assertEqual(points["ALL_PATCH"]["cost"]["revision_only"]["calls"], 4)
        self.assertEqual(
            points["SELECTIVE_PATCH"]["cost"]["fresh_reader_plus_revision"]["calls"], 6
        )
        self.assertEqual(
            points["GENERIC_1"]["cost"]["revision_only"]["input_plus_output_tokens"], 440
        )
        self.assertEqual(
            points["GENERIC_2"]["cost"]["revision_only"]["input_plus_output_tokens"], 880
        )
        self.assertEqual(points["BASE"]["splits"]["frozen_evidence"]["empty"]["count"], 1)
        self.assertEqual(
            sum(v["count"] for v in points["BASE"]["splits"]["combined_category"].values()), 4
        )

    def test_reordered_rows_produce_identical_paired_results(self):
        rows, cases, targets, empty = fixture()
        one = analysis.summarize(rows, cases, targets, empty, smoke=True, draws=500)
        two = analysis.summarize(list(reversed(rows)), cases, targets, empty, smoke=True, draws=500)
        self.assertEqual(one, two)

    def test_primary_cannot_silently_accept_a_subset(self):
        rows, cases, targets, _ = fixture()
        with self.assertRaisesRegex(ValueError, "451"):
            analysis.validate_rows(rows, cases, targets)

    def test_missing_duplicate_and_pending_cells_are_rejected(self):
        rows, cases, targets, _ = fixture()
        for broken in (rows[:-1], rows + [rows[0]]):
            with self.assertRaises(ValueError):
                analysis.validate_rows(broken, cases, targets, smoke=True)
        broken = copy.deepcopy(rows)
        broken[0]["status"] = "pending"
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            analysis.validate_rows(broken, cases, targets, smoke=True)

    def test_gate_shared_work_and_target_pairing_mismatch_rejected(self):
        rows, cases, targets, _ = fixture()
        for field, replacement in (
            ("baseline_answer_sha256", "other"),
            ("category", "gotchas"),
            ("baseline_usage", usage(2)),
        ):
            broken = copy.deepcopy(rows)
            broken[1][field] = replacement
            with self.assertRaises(ValueError):
                analysis.validate_rows(broken, cases, targets, smoke=True)

    def test_cost_only_adjacent_bracket_exact_and_unavailable(self):
        points = [("BASE", 1), ("GENERIC_1", 2), ("GENERIC_2", 5)]
        result = analysis.cost_only_mixture(points, 3)
        self.assertAlmostEqual(result["weights"]["GENERIC_1"], 2 / 3)
        self.assertAlmostEqual(result["weights"]["GENERIC_2"], 1 / 3)
        self.assertNotIn("BASE", result["weights"])
        self.assertEqual(analysis.cost_only_mixture(points, 2)["weights"], {"GENERIC_1": 1.0})
        self.assertEqual(analysis.cost_only_mixture(points, 6)["reason"], "target_not_bracketed")
        self.assertEqual(
            analysis.cost_only_mixture([("BASE", 1), ("GENERIC_1", None)], 2)["reason"],
            "unknown_cost",
        )
        self.assertEqual(
            analysis.cost_only_mixture([("first", 2), ("second", 2)], 2)["weights"], {"first": 1.0}
        )

    def test_mixture_weights_and_accuracy_reconstruct_without_quality_selection(self):
        rows, cases, targets, empty = fixture()
        summary = analysis.summarize(rows, cases, targets, empty, smoke=True, draws=500)
        mixture = summary["expected_cost_mixtures"]["generic_calls"]
        self.assertEqual(mixture["weights"], {"BASE": 0.5, "GENERIC_1": 0.5})
        self.assertAlmostEqual(mixture["accuracy"], 0.25)
        self.assertAlmostEqual(mixture["main_minus_mixture"], 0.25)
        self.assertEqual(
            summary["expected_cost_mixtures"]["critique_calls"]["weights"],
            {"BASE": 0.75, "CRITIQUE_REWRITE": 0.25},
        )
        inverted = copy.deepcopy(rows)
        for row in inverted:
            row["correct"] = not row["correct"]
        flipped = analysis.summarize(inverted, cases, targets, empty, smoke=True, draws=500)
        self.assertEqual(
            flipped["expected_cost_mixtures"]["generic_calls"]["weights"], mixture["weights"]
        )

    def test_unknown_token_usage_is_null_with_partial_sums(self):
        unknown = usage(1)
        unknown.update(
            usage_complete=False,
            input_tokens=None,
            output_tokens=None,
            reasoning_tokens=None,
            observed_partial_token_sums={
                "input_tokens": 30,
                "output_tokens": 4,
                "reasoning_tokens": 0,
            },
        )
        total = analysis.sum_usage([usage(1), unknown])
        self.assertIsNone(total["input_tokens"])
        self.assertIsNone(total["input_plus_output_tokens"])
        self.assertEqual(total["calls"], 2)
        self.assertEqual(total["observed_partial_token_sums"]["input_tokens"], 130)

    def test_domain_stratified_bootstrap_retains_each_domain_size(self):
        outcomes = np.array([[1] * 7, [0] * 7, [0] * 7])
        boot = analysis.paired_bootstrap(outcomes, ["enterprise", "web", "web"], draws=1000)
        np.testing.assert_array_equal(boot, np.full((1000, 7), 1 / 3))
        # Arm identity is retained within each sampled question, not resampled separately.
        mixed = np.array([[1, 1, 0, 0, 1, 1, 0], [0, 0, 1, 1, 0, 0, 1]])
        boot = analysis.paired_bootstrap(mixed, ["web", "web"], draws=1000)
        np.testing.assert_array_equal(boot[:, 0], boot[:, 1])
        np.testing.assert_allclose(boot[:, 0] + boot[:, 2], 1)
        np.testing.assert_array_equal(
            boot, analysis.paired_bootstrap(mixed, ["web", "web"], draws=1000)
        )

    def test_svg_is_vector_and_all_registered_arms_are_rendered(self):
        rows, cases, targets, empty = fixture()
        summary = analysis.summarize(rows, cases, targets, empty, smoke=True, draws=100)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "quality_cost.svg"
            analysis.plot_quality_cost(summary, path)
            xml = ET.parse(path).getroot()
            self.assertFalse(any(node.tag.endswith("}image") for node in xml.iter()))
            rendered = path.read_text()
            for arm in analysis.ARMS:
                self.assertIn(arm, rendered)
            for budget in ("calls", "input_plus_output_tokens"):
                positions = {
                    arm: rendered.index(f'id="operating_point_{budget}_{arm}"')
                    for arm in analysis.ARMS
                }
                self.assertGreater(
                    positions[analysis.MAIN],
                    max(value for arm, value in positions.items() if arm != analysis.MAIN),
                )
        markdown = analysis.render_markdown(summary)
        self.assertIn("Exploratory", markdown)
        self.assertIn("historical", markdown)

    def test_artifact_loader_and_complete_report_bind_generation_and_scoring(self):
        rows, cases, targets, empty = fixture()
        protocol = json.loads(
            (
                SCRIPT.parents[1] / "experiments/evimem_lmev2_trajectory_transfer_v1_20261112.json"
            ).read_text()
        )
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run, data = root / "run", root / "data"
            run.mkdir()
            data.mkdir()
            evaluation = run / "evaluation"
            evaluation.mkdir()

            def write(path, value):
                path.write_text(json.dumps(value))

            def write_rows(path, values):
                path.write_text("".join(json.dumps(v) + "\n" for v in values))

            write_rows(data / "targets.jsonl", list(targets.values()))
            write_rows(
                data / "inputs.jsonl",
                [{"case_id": c, "memory_context": [] if empty[c] else [1]} for c in cases],
            )
            dm = {
                k + "_sha256": analysis.file_hash(data / (k + ".jsonl"))
                for k in ("inputs", "targets")
            }
            write(data / "manifest.json", dm)
            identity = {
                "protocol": protocol,
                "case_ids": cases,
                "limit": 4,
                "data_manifest_sha256": analysis.file_hash(data / "manifest.json"),
                "inputs_sha256": dm["inputs_sha256"],
            }
            gm = {
                "identity": identity,
                "identity_sha256": analysis.content_hash(identity),
                "data": str(data),
            }
            write(run / "manifest.json", gm)
            scored_fields = {
                "correct",
                "score_key",
                "category",
                "is_abstention_problem",
                "eval_name",
            }
            generated = [{k: v for k, v in r.items() if k not in scored_fields} for r in rows]
            write_rows(run / "results.jsonl", generated)
            gp = {
                "status": "complete",
                "identity_sha256": gm["identity_sha256"],
                "results_sha256": analysis.file_hash(run / "results.jsonl"),
                "physical_usage": usage(11),
            }
            write(run / "progress.json", gp)
            si = {
                "generation_identity_sha256": gm["identity_sha256"],
                "generation_results_sha256": gp["results_sha256"],
                "targets_sha256": dm["targets_sha256"],
            }
            sm = {
                "identity": si,
                "identity_sha256": analysis.content_hash(si),
                "generation_identity_sha256": gm["identity_sha256"],
            }
            write(evaluation / "manifest.json", sm)
            scored = [{**r, "scoring_identity_sha256": sm["identity_sha256"]} for r in rows]
            write_rows(evaluation / "results_scored.jsonl", scored)
            sp = {
                "status": "complete",
                "complete": True,
                "identity_sha256": sm["identity_sha256"],
                "generation_identity_sha256": gm["identity_sha256"],
                "results_scored_sha256": analysis.file_hash(evaluation / "results_scored.jsonl"),
                "physical_usage": usage(0),
            }
            write(evaluation / "progress.json", sp)
            result = analysis.analyze(run, root / "report", smoke=True)
            self.assertEqual(result["cases"], 4)
            saved = json.loads((root / "report/summary.json").read_text())
            self.assertEqual(saved["bootstrap"]["draws"], 50_000)
            self.assertEqual(saved["provenance"]["scoring_identity_sha256"], sm["identity_sha256"])
            write_rows(evaluation / "results_scored.jsonl", scored[:-1])
            with self.assertRaisesRegex(ValueError, "Scored results changed"):
                analysis.load_complete_run(run, smoke=True)
            sp["results_scored_sha256"] = analysis.file_hash(evaluation / "results_scored.jsonl")
            write(evaluation / "progress.json", sp)
            with self.assertRaisesRegex(ValueError, "Missing registered"):
                analysis.analyze(run, root / "incomplete_report", smoke=True)


if __name__ == "__main__":
    unittest.main()
