"""Diagnostic classifications use synthetic content and no model/API calls."""
from __future__ import annotations

import hashlib
import json
import unittest
from unittest.mock import patch

from evaluation import web_review_output_diagnostics as diagnostics


class WebReviewOutputDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.job = {"catalog": {"sources": {}, "context_truncated": False},
                    "question": "What label is shown?",
                    "reference_index": {"sources": {}, "aliases": {}, "units": {}}}
        self.value = {"decision": "INSUFFICIENT", "checks": [
            {"id": cid, "status": "unresolved", "refs": [], "reason": "Missing saved evidence."}
            for cid in ("scope", "premise", "answer")]}
        self.text = json.dumps(self.value)

    def diagnose(self, text):
        return diagnostics.diagnose_review_output(text, self.job)

    def test_valid_json_reaches_validation_with_content_hash_only(self):
        result = self.diagnose(self.text)
        self.assertTrue(result["valid"])
        self.assertEqual(result["stage"], "validation")
        self.assertEqual(result["errors"], [])
        self.assertIsNone(result["exception_type"])
        self.assertTrue(result["parsed_json_object"])
        self.assertEqual(result["content_chars"], len(self.text))
        self.assertEqual(result["content_sha256"], hashlib.sha256(self.text.encode()).hexdigest())
        self.assertEqual(result["prefix_kind"], "object")
        self.assertNotIn("Missing saved evidence", json.dumps(result))

    def test_invalid_json_has_decoder_position_and_standard_message(self):
        result = self.diagnose('{"decision":}')
        self.assertFalse(result["valid"])
        self.assertEqual(result["stage"], "parse")
        self.assertEqual(result["exception_type"], "JSONDecodeError")
        self.assertEqual(result["errors"], ["invalid_review_json"])
        self.assertEqual(result["json_error"]["msg"], "Expecting value")
        self.assertEqual(result["json_error"]["pos"], 12)
        self.assertEqual(result["json_error"]["lineno"], 1)
        self.assertEqual(result["json_error"]["colno"], 13)
        self.assertIn("not raw response offsets", result["json_error"]["position_basis"])
        self.assertNotIn("doc", result["json_error"])

    def test_positions_use_fence_unwrapped_stripped_parser_input(self):
        text = '\n  ```json\n{"decision":}\n```\n  '
        result = self.diagnose(text)
        self.assertTrue(result["starts_fence"])
        self.assertEqual(result["json_error"]["pos"], 12)
        self.assertEqual(result["json_error"]["parser_input_chars"], len('{"decision":}'))
        self.assertEqual(result["content_chars"], len(text))
        self.assertTrue(self.diagnose("```json\n" + self.text + "\n```")["valid"])

    def test_array_is_parse_rejection_even_though_json_syntax_is_valid(self):
        result = self.diagnose("[]")
        self.assertEqual(result["stage"], "parse")
        self.assertEqual(result["exception_type"], "ValueError")
        self.assertEqual(result["errors"], ["invalid_review_json"])
        self.assertEqual(result["prefix_kind"], "array")
        self.assertNotIn("json_error", result)

    def test_duplicate_fields_preserve_specific_parser_code(self):
        for text in ('{"decision":"ANSWER","decision":"INSUFFICIENT"}', '{"x":{"a":1,"a":2}}'):
            with self.subTest(text=text):
                result = self.diagnose(text)
                self.assertEqual(result["errors"], ["duplicate_review_field"])
                self.assertEqual(result["stage"], "parse")
                self.assertEqual(result["exception_type"], "ValueError")

    def test_nan_and_infinity_preserve_specific_parser_code(self):
        for constant in ("NaN", "Infinity", "-Infinity"):
            result = self.diagnose('{"x":' + constant + '}')
            self.assertEqual(result["errors"], ["invalid_json_constant"])
            self.assertEqual(result["stage"], "parse")

    def test_extra_top_level_field_keeps_normal_validator_error(self):
        result = self.diagnose(json.dumps({**self.value, "extra": "private output value"}))
        self.assertFalse(result["valid"])
        self.assertEqual(result["stage"], "validation")
        self.assertEqual(result["errors"], ["invalid_review_fields"])
        self.assertIsNone(result["exception_type"])
        self.assertEqual(result["issue_paths"], [{"code": "invalid_review_fields", "path": "/"}])
        self.assertNotIn("private output value", json.dumps(result))

    def test_validator_exception_is_not_reported_as_json_failure(self):
        with patch.object(diagnostics, "validate_assessment", side_effect=TypeError("secret model content")):
            result = self.diagnose(self.text)
        self.assertFalse(result["valid"])
        self.assertEqual(result["stage"], "validation_exception")
        self.assertEqual(result["exception_type"], "TypeError")
        self.assertEqual(result["errors"], ["review_validation_exception"])
        self.assertTrue(result["parsed_json_object"])
        self.assertNotIn("secret model content", json.dumps(result))

    def test_arbitrary_parser_exception_message_is_not_saved(self):
        with patch.object(diagnostics, "parse_review", side_effect=ValueError("private source excerpt")):
            result = self.diagnose(self.text)
        self.assertEqual(result["errors"], ["invalid_review_json"])
        self.assertNotIn("private source excerpt", json.dumps(result))

    def test_nonstandard_json_exception_message_is_not_saved(self):
        error = json.JSONDecodeError("private content in a nonstandard message", "private doc", 0)
        with patch.object(diagnostics, "parse_review", side_effect=error):
            result = self.diagnose(self.text)
        self.assertEqual(result["json_error"]["msg"], "JSON decoding failed")
        self.assertNotIn("private content", json.dumps(result))
        self.assertNotIn("private doc", json.dumps(result))

    def test_trailing_prose_and_inline_fence_are_diagnosed_without_repair(self):
        result = self.diagnose(self.text + "\nprivate trailing explanation")
        self.assertEqual(result["json_error"]["msg"], "Extra data")
        self.assertNotIn("private trailing explanation", json.dumps(result))
        self.assertEqual(self.diagnose("```json " + self.text + " ```")["stage"], "parse")

    def test_nonstring_and_oversize_inputs_are_classified_safely(self):
        self.assertEqual(self.diagnose(None)["prefix_kind"], "non_string")
        result = self.diagnose(" " * 100001)
        self.assertEqual(result["errors"], ["invalid_review_json"])
        self.assertEqual(result["content_chars"], 100001)
        self.assertEqual(result["exception_type"], "ValueError")


if __name__ == "__main__":
    unittest.main()
