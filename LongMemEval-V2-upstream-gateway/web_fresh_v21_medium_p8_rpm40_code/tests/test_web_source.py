"""Offline checks for the fresh Web medium source and final export boundary."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_enterprise_fresh_v21 as driver
from evaluation import fresh_enterprise_reader as reader


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def raw_web_fixture(root: Path) -> list[str]:
    ids = [f"web_{index:03d}" for index in range(240)]
    screenshot = root / "screenshots" / "state.png"
    screenshot.parent.mkdir(parents=True)
    screenshot.write_bytes(b"synthetic screenshot")
    question_image = root / "questions" / "first.png"
    question_image.parent.mkdir(parents=True)
    question_image.write_bytes(b"synthetic question image")
    questions = [{"id": qid, "domain": "web", "question": f"Question {index}",
                  "image": "questions/first.png" if index == 0 else None,
                  "eval_function": "llm_abstention_checker" if index < 72 else "exact_match"}
                 for index, qid in enumerate(ids)]
    trajectories = [{"id": f"trajectory_{index:03d}", "domain": "web",
                     "states": [{"screenshot": "screenshots/state.png"}]}
                    for index in range(240)]
    haystack = {qid: [f"trajectory_{index:03d}"] for index, qid in enumerate(ids)}
    write_jsonl(root / "questions.jsonl", questions)
    write_jsonl(root / "trajectories.jsonl", trajectories)
    write_json(root / "haystacks" / "lme_v2_medium.json", haystack)
    return ids


def completed_source(root: Path, ids: list[str]) -> Path:
    source = root / "00_source"
    records = [{"question_id": qid, "score_bool": False, "is_unknown": False}
               for qid in ids]
    prompts = [{"question_id": qid, "is_abstention_problem": index < 72}
               for index, qid in enumerate(ids)]
    write_jsonl(source / "per_question.jsonl", records)
    write_jsonl(source / "prompt_rows.jsonl", prompts)
    write_json(source / "run_args.json", {"domain": "web"})
    write_json(source / "runtime_inputs" / "run_provenance.json", {
        "invocations": [{"domain": "web", "tier": "medium", "method": "agentrunbook_c_v2"}]})
    return source


class WebSourceTests(unittest.TestCase):
    def test_medium_preflight_covers_full_web_cohort_and_images(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ids = raw_web_fixture(root)
            result = driver.preflight(root)
            self.assertEqual((result["domain"], result["tier"]), ("web", "medium"))
            self.assertEqual((result["questions"], result["abstention"], result["ordinary"]),
                             (240, 72, 168))
            self.assertEqual(result["question_ids"], ids)
            self.assertEqual(result["question_images_checked"], 1)
            self.assertEqual(result["screenshots_checked"], 1)
            self.assertEqual(result["web_trajectories"], 240)
            self.assertIn("haystacks/lme_v2_medium.json", result["metadata_sha256"])

    def test_preflight_rejects_wrong_category_and_cross_domain_pool(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            raw_web_fixture(root)
            questions = [json.loads(line) for line in (root / "questions.jsonl").read_text().splitlines()]
            questions[71]["eval_function"] = "exact_match"
            write_jsonl(root / "questions.jsonl", questions)
            with self.assertRaisesRegex(RuntimeError, "72 abstention"):
                driver.preflight(root)

            questions[71]["eval_function"] = "llm_abstention_checker"
            write_jsonl(root / "questions.jsonl", questions)
            trajectories = [json.loads(line) for line in (root / "trajectories.jsonl").read_text().splitlines()]
            trajectories[0]["domain"] = "enterprise"
            write_jsonl(root / "trajectories.jsonl", trajectories)
            with self.assertRaisesRegex(RuntimeError, "cross-domain trajectory"):
                driver.preflight(root)

    def test_source_options_and_reader_are_web_medium_only(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            argv = driver.source_argv(Path(temporary), Path(temporary) / "output")
            config = driver.validate_source_options(argv)
            params = config["memory_params"]
            self.assertEqual(params["navigation_mode"], "semantic_top10")
            self.assertEqual(params["hybrid_prefilter_params"]["top_k"], 10)
            self.assertTrue(params["focused_search"] and params["memory_output_tool"]
                            and params["query_image_input"])
            self.assertEqual(reader.runtime_policy()["domain"], "web")
            args = SimpleNamespace(domain="web", model=reader.MODEL, reader_enable_thinking=True,
                                   reader_max_concurrent_requests=8, max_completion_tokens=20000,
                                   timeout_seconds=450.0, base_url="https://example.invalid/v1",
                                   resume_prompt_build=False)
            reader.validate_args(args)
            args.domain = "enterprise"
            with self.assertRaisesRegex(RuntimeError, "domain=web"):
                reader.validate_args(args)

    def test_final_export_uses_web_stage_and_stratified_application(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            ids = raw_web_fixture(root / "raw")
            cohort = driver.preflight(root / "raw")
            source = completed_source(root / "result", ids)
            v21 = root / "result" / "04_v21"
            candidates, predictions = [], []
            for index, qid in enumerate(ids):
                baseline_score, final_score = index % 2 == 0, index % 3 == 0
                is_abstention = index < 72
                row = {"question_id": qid, "baseline_answer": f"baseline {qid}",
                       "baseline_score": baseline_score, "final_answer": f"final {qid}",
                       "final_score": final_score,
                       "applied_answer": f"{'final' if is_abstention else 'baseline'} {qid}",
                       "applied_score": final_score if is_abstention else baseline_score}
                candidates.append(row)
                predictions.append({"question_id": qid, "domain": "web",
                                    "answer": row["applied_answer"], "score_bool": row["applied_score"]})
            write_jsonl(v21 / "candidate_results.jsonl", candidates)
            write_jsonl(v21 / "predictions.jsonl", predictions)
            abstention_correct = sum(row["applied_score"] for row in candidates[:72])
            total_correct = sum(row["applied_score"] for row in candidates)
            write_json(v21 / "aggregated_metrics.json", {"cohorts": {"web": {
                "full": {"final": {"count": 240, "correct": total_correct}},
                "abstention": {"final": {"count": 72, "correct": abstention_correct}}}}})
            identity = {"inputs": {"web": {"selected": ids}}}
            write_json(v21 / "v12_manifest.json", {
                "identity": identity, "fingerprint": driver.digest(identity),
                "outcome": "complete", "invocations": [{"outcome": "complete"}],
                "output_files": driver.tree_hashes(v21)})
            paths = {"source": source, "v21": v21}
            result = driver.export_final(paths, cohort, "synthetic-fingerprint")
            self.assertEqual((result["web"]["count"], result["abstention"]["count"],
                              result["ordinary"]["count"]), (240, 72, 168))
            self.assertEqual(result["web"]["correct"], total_correct)
            self.assertEqual(result["abstention"]["correct"], abstention_correct)
            self.assertNotIn("historical_target", result)
            self.assertEqual(len((root / "result" / "predictions.jsonl").read_text().splitlines()), 240)


if __name__ == "__main__":
    unittest.main()
