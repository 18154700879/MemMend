"""Native evidence fidelity, label isolation and source-coordinate checks."""

import base64
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[1] / "scripts/prepare_evimem_lmev2_revision_20261112.py"
SPEC = importlib.util.spec_from_file_location("prepare_lmev2_revision", SCRIPT)
data = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(data)
PNG = "data:image/png;base64," + base64.b64encode(b"\x89PNG\r\n\x1a\nfixture-png-bytes").decode()


def fixture(domain="enterprise", empty=False):
    memory = [] if empty else [
        {"type": "text", "value": "## Support Analysis\nThis is retrieval-agent interpretation, not a source.\n"},
        {"type": "text", "value": "## Trajectory State Spans\n- abc12345: states 1-1\n"},
        {"type": "text", "value": "## Linked Evidence\n"},
        {"type": "text", "value": "### Trajectory span 1: abc12345 states 1-1\n\nGoal\n- Visit a page.\nActions\n1. click('1')\n\nLinked state evidence\n"},
        {"type": "text", "value": "State 1 (step 2)\n- URL: https://example.test\n- Action: click('1')\n- AXTree:\nA visible button\n"},
        {"type": "image", "value": "/old/screenshots/abc12345/2.png"},
        {"type": "text", "value": "## Unverified Retrieval-Agent Analysis\nState 88 (step 88)\nNot original observation.\n"},
    ]
    question = "What was visible?"
    blocks = [{"type": "text", "text": "### Memory context:\n" + ("(empty)" if empty else "")}]
    blocks.extend({"type": "text", "text": x["value"]} if x["type"] == "text" else {"type": "image_url", "image_url": {"url": PNG}} for x in memory)
    blocks.append({"type": "text", "text": "\n\n### Question to answer:\n" + question})
    if not empty:
        blocks.append({"type": "image_url", "image_url": {"url": PNG}})
    return {
        "question_id": "q1", "question_text": question,
        "question_item": {"id": "q1", "domain": domain, "question": question, "question_type": "static-environment", "answer": "reference sentinel", "eval_function": "norm_phrase_set_match"},
        "question_type": "static-environment", "category": "static", "eval_function": "norm_phrase_set_match", "is_abstention_problem": False,
        "answer_gold": "reference sentinel", "score": 1, "response_raw": "historical answer sentinel", "arbitrary_oracle_field": "oracle sentinel",
        "memory_context": memory, "memory_context_token_count": 0 if empty else 1000, "memory_context_was_truncated": False,
        "question_image": None if empty else "/old/question.png",
        "haystack_ids": ["abc12345"] + [f"distractor_{i}" for i in range(99)],
        "messages": [{"role": "system", "content": "Read native evidence."}, {"role": "user", "content": blocks}],
    }


class NativeExportTests(unittest.TestCase):
    def test_exact_messages_and_label_isolation(self):
        row = fixture()
        inference, target, assets = data.export_row(row, "enterprise", {})
        self.assertEqual(inference["messages"], row["messages"])
        self.assertEqual(set(inference), data.INFERENCE_KEYS)
        serialized = data.canonical(inference)
        for sentinel in ("reference sentinel", "historical answer sentinel", "oracle sentinel"):
            self.assertNotIn(sentinel, serialized)
        self.assertEqual(target["answer_gold"], "reference sentinel")
        self.assertEqual(len(assets), 2)
        self.assertEqual(inference["native_messages_sha256"], data.content_hash(row["messages"]))
        # No second copy of embedded bytes in memory/source/catalog metadata.
        self.assertEqual(serialized.count("data:image/"), 2)

    def test_reference_and_category_changes_do_not_change_inference(self):
        original = fixture()
        modified = copy.deepcopy(original)
        modified["answer_gold"] = modified["question_item"]["answer"] = "changed reference"
        modified["question_type"] = modified["question_item"]["question_type"] = "procedure-abs"
        modified["category"] = "procedure-abs"
        modified["eval_function"] = modified["question_item"]["eval_function"] = "llm_abstention_checker"
        modified["is_abstention_problem"] = True
        self.assertEqual(data.export_row(original, "enterprise", {})[0], data.export_row(modified, "enterprise", {})[0])

    def test_catalog_preserves_original_span_and_state_but_excludes_analysis(self):
        inference, _, _ = data.export_row(fixture(), "enterprise", {})
        catalog = inference["source_catalog"]
        self.assertEqual(set(catalog), {"trajectory:abc12345:span=1-1", "trajectory:abc12345:state=1"})
        state = catalog["trajectory:abc12345:state=1"]
        self.assertEqual(state["content_indices"], [5, 6])
        self.assertEqual(state["state_index"], 1)
        self.assertEqual(state["step_index"], 2)
        self.assertEqual(state["text"], inference["messages"][1]["content"][5]["text"])
        self.assertEqual(len(state["image_sha256s"]), 1)
        self.assertNotIn(inference["question_image"]["content_index"], state["content_indices"])
        for source in catalog.values():
            self.assertNotIn("retrieval-agent interpretation", source["text"])
            self.assertNotIn("Not original observation", source["text"])

    def test_empty_native_packet_stays_in_cohort(self):
        inference, _, assets = data.export_row(fixture(empty=True), "enterprise", {})
        self.assertEqual(inference["source_catalog"], {})
        self.assertEqual(inference["memory_context"], [])
        self.assertEqual(assets, [])

    def test_rejects_native_text_or_question_mismatch(self):
        for content_index in (5, 8):
            row = fixture()
            row["messages"][1]["content"][content_index]["text"] = "tampered"
            with self.assertRaises(ValueError):
                data.export_row(row, "enterprise", {})

    def test_rejects_external_or_corrupt_image(self):
        for replacement in ("https://example.test/a.png", "data:image/png;base64,AAAA"):
            row = fixture()
            row["messages"][1]["content"][6]["image_url"]["url"] = replacement
            with self.assertRaises(ValueError):
                data.export_row(row, "enterprise", {})

    def test_rejects_state_outside_range_or_haystack(self):
        row = fixture()
        changed = row["memory_context"][4]["value"].replace("State 1 ", "State 8 ")
        row["memory_context"][4]["value"] = row["messages"][1]["content"][5]["text"] = changed
        with self.assertRaisesRegex(ValueError, "outside"):
            data.export_row(row, "enterprise", {})
        row = fixture()
        row["haystack_ids"][0] = "other"
        with self.assertRaisesRegex(ValueError, "outside"):
            data.export_row(row, "enterprise", {})

    def test_rejects_domain_identity_mismatch(self):
        with self.assertRaisesRegex(ValueError, "identity mismatch"):
            data.export_row(fixture(), "web", {})

    def test_complete_bundle_hashes_and_safe_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for domain in ("enterprise", "web"):
                (root / domain).mkdir()
                row = fixture(domain, empty=domain == "web")
                (root / domain / "prompt_rows.jsonl").write_text(json.dumps(row) + "\n")
                (root / domain / "run_args.json").write_text(json.dumps({"model": "historical_reader_alias", "api_key": "credential sentinel"}))
            output = root / "bundle"
            manifest = data.prepare(root / "enterprise", root / "web", output, expected_counts={"enterprise": 1, "web": 1})
            self.assertEqual(manifest["input_count"], 2)
            self.assertEqual(manifest["unique_image_count"], 1)
            self.assertEqual(manifest["inputs_sha256"], data.file_hash(output / "inputs.jsonl"))
            self.assertEqual(manifest["targets_sha256"], data.file_hash(output / "targets.jsonl"))
            saved = json.loads((output / "manifest.json").read_text())
            identity = saved.pop("manifest_sha256")
            self.assertEqual(identity, data.content_hash(saved))
            self.assertNotIn("credential sentinel", (output / "manifest.json").read_text())
            with self.assertRaisesRegex(ValueError, "never overwritten"):
                data.prepare(root / "enterprise", root / "web", output)


if __name__ == "__main__":
    unittest.main()
