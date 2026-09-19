"""Read-only Lite diagnostic export using small saved-artifact fixtures."""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import export_web_b1_lite_cases as exporter


METHOD = "saved_web_evidence_review_b1_lite_v1"
IMAGE = "data:image/png;base64,UFJJVkFURV9JTUFHRQ=="


def payload_hash(value):
    canonical = json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def snapshot(folder):
    return {str(path.relative_to(folder)): path.read_bytes()
            for path in folder.rglob("*") if path.is_file()}


class LiteCaseExportTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.source, self.review = self.root / "source with spaces", self.root / "review with spaces"
        self.source.mkdir()
        self.review.mkdir()
        self.output = self.root / "diagnostic.json"
        self.before, self.prompts, self.after, self.reviews = [], [], [], []
        for qid, old_correct, new_correct, status in (
            ("regressed", True, False, "revised_cited"),
            ("improved", False, True, "revised_cited"),
            ("invalid", True, True, "invalid_review"),
        ):
            answer = "In Stock" if old_correct else "Out of Stock"
            original = {
                "question_id": qid, "question_text": "What is the stock status? " + qid,
                "answer_gold": "In Stock", "question_type": "static-environment",
                "category": "static", "eval_function": "norm_phrase_set_match",
                "eval_name": "norm_phrase_set_match", "is_abstention_problem": False,
                "response_raw": "\\boxed{" + answer + "}", "response_parsed_boxed": answer,
                "score_bool": old_correct, "score": float(old_correct), "is_unknown": False,
                "run_args": {"api_key": "SOURCE_CONFIG_SECRET"},
            }
            self.before.append(original)
            self.prompts.append({
                **original, "question_item": {"question": original["question_text"], "answer": "In Stock"},
                "haystack_ids": ["saved-trace"], "question_image": "/saved/question.png",
                "memory_context": [
                    {"type": "text", "value": "Saved stock status: In Stock", "api_key": "NESTED_SECRET"},
                    {"type": "image", "value": "/saved/observation.png"},
                    {"type": "image", "value": IMAGE},
                    {"type": "text", "value": "Screenshot " + IMAGE},
                ],
                "memory_context_was_truncated": False, "memory_context_token_count": 42,
                "memory_context_original_token_count": 42,
                "messages": [{"role": "user", "content": "MESSAGE_SECRET " + IMAGE}],
                "prompt_messages": [{"role": "user", "content": "PROMPT_SECRET"}],
            })
            changed = status == "revised_cited"
            new_answer = ("In Stock" if new_correct else "Out of Stock") if changed else answer
            self.after.append({
                **original, "response_raw": "\\boxed{" + new_answer + "}",
                "response_parsed_boxed": new_answer, "score_bool": new_correct, "score": float(new_correct),
                "answer_review": {"method": METHOD, "status": status, "terminal": True,
                    "baseline_fallback": not changed, "semantic_entailment_checked": False,
                    "original_response_sha256": payload_hash(original["response_raw"])},
            })
            proposal = {"decision": "ANSWER", "answer": new_answer,
                        "refs": ["S2.O3" if changed else "S2.O999"]}
            validation = {"valid": changed, "errors": [] if changed else ["unknown_citation_reference"],
                          "citations": [{"ref": "S2.O3", "quote": "In Stock", "field": "observation"}],
                          "semantic_entailment_checked": False,
                          "credentials": "VALIDATION_SECRET"}
            # Fresh ReviewStore.finish returns the original value, before save adds identity fields.
            review = {"status": status, "terminal": True, "decision": "REVISE" if changed else "KEEP",
                      "revision_answer": new_answer if changed else None,
                      "independent_answer": new_answer if changed else None,
                      "baseline_fallback": not changed, "semantic_entailment_checked": False,
                      "rounds": [{"round": 1, "proposal": proposal, "validation": validation}],
                      "assessment_validation": validation, "api_key": "REVIEW_SECRET"}
            attempt = {"question_id": qid, "input_sha256": "input-" + qid,
                       "round": 1, "attempt": 1, "status": "ok", "duration_seconds": 2.5,
                       "timestamp_utc": "2026-09-17T10:00:00+00:00", "finish_reason": "stop",
                       "response_raw": json.dumps(proposal),
                       "usage": {"prompt_tokens": 42, "completion_tokens": 10, "total_tokens": 52},
                       "transport": {"complete": True, "reasoning_chars": 500},
                       "messages": [{"content": "ATTEMPT_MESSAGE_SECRET"}],
                       "headers": {"Authorization": "HEADER_SECRET"},
                       "request_parameters": {"api_key": "REQUEST_SECRET"},
                       "reasoning_content": "REASONING_SECRET"}
            self.reviews.append({"question_id": qid, "review": review, "attempts": [attempt]})
        self.save_source()
        self.identity = {"method": METHOD,
            "selected_inputs": {row["question_id"]: "input-" + row["question_id"] for row in self.before},
            "source_files": {name: hashlib.sha256((self.source / name).read_bytes()).hexdigest()
                             for name in ("per_question.jsonl", "prompt_rows.jsonl", "run_args.json")}}
        self.fingerprint = payload_hash(self.identity)
        for final, review_row in zip(self.after, self.reviews):
            final["answer_review"]["run_fingerprint"] = self.fingerprint
            review_row["attempts"][0]["run_fingerprint"] = self.fingerprint
        self.manifest = {"fingerprint": self.fingerprint, "identity": self.identity,
                         "source_run_dir": str(self.source), "created_at_utc": "2026-09-17T10:00:00+00:00"}
        self.save_review()

    def save_source(self):
        write_rows(self.source / "per_question.jsonl", self.before)
        write_rows(self.source / "prompt_rows.jsonl", self.prompts)
        write_json(self.source / "run_args.json", {"model": "fixture-reader", "api_key": "RUN_ARGS_SECRET"})

    def save_review(self):
        write_rows(self.review / "per_question.jsonl", self.after)
        write_rows(self.review / "review_outputs.jsonl", self.reviews)
        write_json(self.review / "answer_review_manifest.json", self.manifest)
        before = {row["question_id"]: row for row in self.before}
        improved = [r["question_id"] for r in self.after if r["score_bool"] and not before[r["question_id"]]["score_bool"]]
        regressed = [r["question_id"] for r in self.after if not r["score_bool"] and before[r["question_id"]]["score_bool"]]
        stats = {"method": METHOD, "run_fingerprint": self.fingerprint,
                 "source_run_dir": str(self.source), "source_questions": 3, "selected_questions": 3,
                 "statuses": dict(Counter(r["review"]["status"] for r in self.reviews)),
                 "applied_revisions": sum(r["review"]["status"] == "revised_cited" for r in self.reviews),
                 "improved": len(improved), "regressed": len(regressed),
                 "net_correct_change": len(improved) - len(regressed),
                 "improved_ids": improved, "regressed_ids": regressed,
                 "selected_sample": {"count": 3, "correct_before": sum(r["score_bool"] for r in self.before),
                                     "correct_after": sum(r["score_bool"] for r in self.after)}}
        write_json(self.review / "aggregated_metrics.json", {"answer_review": stats,
                   "overall": {"count_all_questions": 3, "overall_full_set": sum(r["score"] for r in self.after) / 3},
                   "completed_at_utc": "2026-09-17T10:00:30+00:00"})

    def invoke(self):
        with patch("socket.socket", side_effect=AssertionError("Diagnostic export must not use the network")):
            path = exporter.export_cases(self.review, self.output)
        self.assertEqual(path, self.output)
        return json.loads(path.read_text(encoding="utf-8"))

    def test_groups_preserve_before_after_gold_citations_and_inputs(self):
        source_before, review_before = snapshot(self.source), snapshot(self.review)
        exported = self.invoke()
        self.assertEqual(exported["method"], METHOD)
        self.assertEqual(exported["groups"]["regressed"], ["regressed"])
        self.assertEqual(exported["groups"]["improved"], ["improved"])
        self.assertEqual(set(exported["groups"]["revised"]), {"regressed", "improved"})
        self.assertEqual(exported["groups"]["invalid_review"], ["invalid"])
        self.assertEqual(exported["groups"]["review_failed"], [])
        self.assertEqual(exported["groups"]["unchanged_wrong"], [])
        cases = {case["question_id"]: case for case in exported["cases"]}
        regressed = cases["regressed"]
        self.assertTrue(regressed["before"]["score_bool"])
        self.assertFalse(regressed["after"]["score_bool"])
        self.assertEqual(regressed["question"]["answer_gold"], "In Stock")
        self.assertEqual(regressed["question"]["eval_function"], "norm_phrase_set_match")
        self.assertEqual(regressed["review"]["rounds"][0]["validation"]["citations"][0]["quote"], "In Stock")
        self.assertEqual(cases["invalid"]["review"]["rounds"][0]["validation"]["errors"], ["unknown_citation_reference"])
        self.assertEqual(regressed["attempts"][0]["duration_seconds"], 2.5)
        self.assertIn('"answer": "Out of Stock"', regressed["attempts"][0]["response_raw"])
        self.assertIn("/saved/observation.png", json.dumps(regressed["saved_evidence"]))
        self.assertEqual(snapshot(self.source), source_before)
        self.assertEqual(snapshot(self.review), review_before)

    def test_private_fields_data_urls_and_reasoning_are_omitted(self):
        exported = self.invoke()
        serialized = json.dumps(exported)
        for secret in ("SOURCE_CONFIG_SECRET", "NESTED_SECRET", "MESSAGE_SECRET", "PROMPT_SECRET",
                       "VALIDATION_SECRET", "REVIEW_SECRET", "ATTEMPT_MESSAGE_SECRET", "HEADER_SECRET",
                       "REQUEST_SECRET", "REASONING_SECRET", "RUN_ARGS_SECRET", IMAGE, "UFJJVkFURV9JTUFHRQ=="):
            with self.subTest(secret=secret):
                self.assertNotIn(secret, serialized)
        self.assertNotIn("data:image", serialized)
        attempt = exported["cases"][0]["attempts"][0]
        for key in ("request_parameters", "messages", "headers", "reasoning_content"):
            self.assertNotIn(key, attempt)
        self.assertIn("Saved stock status: In Stock", serialized)

    def test_failed_and_unchanged_wrong_groups_do_not_become_regressions(self):
        unchanged = self.after[1]
        unchanged.update(response_raw=self.before[1]["response_raw"],
                         response_parsed_boxed=self.before[1]["response_parsed_boxed"],
                         score_bool=False, score=0.0)
        unchanged["answer_review"].update(status="unchanged_cited", baseline_fallback=False)
        result = self.reviews[1]["review"]
        result.update(status="unchanged_cited", decision="KEEP", revision_answer=None,
                      independent_answer="Out of Stock", baseline_fallback=False)
        result["rounds"][0]["proposal"]["answer"] = "Out of Stock"
        self.reviews[1]["attempts"][0]["response_raw"] = json.dumps(result["rounds"][0]["proposal"])
        self.after[2]["answer_review"].update(status="review_failed", terminal=False)
        self.reviews[2]["review"].update(status="review_failed", terminal=False,
                                         failure_status="client_timeout", rounds=[])
        self.reviews[2]["attempts"][0].update(status="client_timeout", response_raw="",
                                             usage=None, finish_reason=None)
        self.save_review()
        exported = self.invoke()
        self.assertEqual(exported["groups"]["unchanged_wrong"], ["improved"])
        self.assertEqual(exported["groups"]["review_failed"], ["invalid"])
        self.assertEqual(exported["groups"]["invalid_review"], [])
        self.assertEqual(exported["groups"]["improved"], [])
        self.assertEqual(exported["groups"]["regressed"], ["regressed"])

    def test_matching_fingerprints_are_required_before_output_creation(self):
        for location in ("metrics", "final", "attempt"):
            with self.subTest(location=location):
                self.save_review()
                if location == "metrics":
                    path = self.review / "aggregated_metrics.json"
                    value = json.loads(path.read_text())
                    value["answer_review"]["run_fingerprint"] = "mismatch"
                    write_json(path, value)
                elif location == "final":
                    rows = copy.deepcopy(self.after)
                    rows[0]["answer_review"]["run_fingerprint"] = "mismatch"
                    write_rows(self.review / "per_question.jsonl", rows)
                else:
                    rows = copy.deepcopy(self.reviews)
                    rows[0]["attempts"][0]["run_fingerprint"] = "mismatch"
                    write_rows(self.review / "review_outputs.jsonl", rows)
                with self.assertRaises((ValueError, RuntimeError)):
                    self.invoke()
                self.assertFalse(self.output.exists())

    def test_original_response_hash_and_attempt_selected_input_must_match(self):
        for kind in ("original_response", "selected_input"):
            with self.subTest(kind=kind):
                self.save_review()
                if kind == "original_response":
                    rows = copy.deepcopy(self.after)
                    rows[0]["answer_review"]["original_response_sha256"] = "mismatch"
                    write_rows(self.review / "per_question.jsonl", rows)
                else:
                    rows = copy.deepcopy(self.reviews)
                    rows[0]["attempts"][0]["input_sha256"] = "mismatch"
                    write_rows(self.review / "review_outputs.jsonl", rows)
                with self.assertRaises((ValueError, RuntimeError)):
                    self.invoke()
                self.assertFalse(self.output.exists())

    def test_source_content_must_match_manifest_hashes(self):
        path = self.source / "prompt_rows.jsonl"
        path.write_bytes(path.read_bytes() + b"\n")
        with self.assertRaises((ValueError, RuntimeError)):
            self.invoke()
        self.assertFalse(self.output.exists())

    def test_refuses_input_directory_outputs_and_existing_files(self):
        for output in (self.source / "export.json", self.review / "export.json"):
            with self.subTest(output=output):
                with self.assertRaises((ValueError, RuntimeError)):
                    exporter.export_cases(self.review, output)
                self.assertFalse(output.exists())
        self.output.write_text("existing artifact", encoding="utf-8")
        with self.assertRaises((ValueError, RuntimeError, FileExistsError)):
            exporter.export_cases(self.review, self.output)
        self.assertEqual(self.output.read_text(), "existing artifact")


if __name__ == "__main__":
    unittest.main()
