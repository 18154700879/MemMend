"""B1 input-boundary tests with synthetic saved prompts; no model calls."""
from __future__ import annotations

import base64
import copy
import unittest

from memory_modules.answer_verification import build_source_catalog
from memory_modules.condition_evidence import build_index
from memory_modules.web_review_packet import ANALYSIS_HEADERS, build_packet, is_web_prompt


def data_url(value: str) -> str:
    return "data:image/png;base64," + base64.b64encode(value.encode()).decode()


def messages_for(memory, question, question_image):
    parts = [{"type": "text", "text": "### Memory context:\n"}]
    logged = copy.deepcopy(parts)
    for number, item in enumerate(memory):
        if item["type"] == "text":
            part = {"type": "text", "text": item["value"]}
            parts.append(part)
            logged.append(copy.deepcopy(part))
        else:
            encoded = item["value"] if item["value"].startswith("data:") else data_url(f"source-{number}")
            parts.append({"type": "image_url", "image_url": {"url": encoded, "detail": "high"}})
            logged.append({"type": "image_path", "image_path": item["value"]})
    part = {"type": "text", "text": "\n\n### Question to answer:\n" + question}
    parts.append(part)
    logged.append(copy.deepcopy(part))
    if question_image is not None:
        encoded = question_image if question_image.startswith("data:") else data_url("question")
        parts.append({"type": "image_url", "image_url": {"url": encoded, "detail": "low"}})
        logged.append({"type": "image_path", "image_path": question_image})
    return ([{"role": "system", "content": "OLD_SYSTEM_SECRET"}, {"role": "user", "content": parts}],
            [{"role": "system", "content": "OLD_SYSTEM_SECRET"}, {"role": "user", "content": logged}])


def fixture():
    question = "On our magento-based website, what does the saved address form show?"
    memory = [{"type": "text", "value": heading + "\nGENERATED_ANALYSIS_SECRET_" + str(i)}
              for i, heading in enumerate(ANALYSIS_HEADERS)]
    memory.append({"type": "text", "value":
        "### Trajectory span 1: recorded states 3-4\n\nGoal\n- Update the saved billing address.\n\n"
        "Start URL\n- http://localhost:9082/\n\nActions\n1. GLOBAL_ACTION_SECRET()\n"
        "2. send_msg_to_user('GLOBAL_FINAL_ANSWER_SECRET')\n\nLinked state evidence\n"})
    for canonical, displayed in ((3, 20), (4, 21)):
        memory.extend([
            {"type": "text", "value": f"State {displayed} (step {displayed})\n"
                "- URL: http://localhost:9082/customer/address/\n- Action: click('7')\n- AXTree:\n"
                f"RootWebArea 'Address Book {canonical}'\n  [7] link 'Change Billing Address', clickable\n"
                "  [8] textbox 'Street' value='Original street'\n"},
            {"type": "image", "value": f"/archive/screenshots/recorded/{displayed}.png"},
        ])
    row = {"question_text": question, "question_image": "/archive/question_screenshots/example.png",
        "memory_context": memory, "haystack_ids": ["recorded"], "memory_context_was_truncated": False,
        "question_id": "QID_SECRET", "category": "CATEGORY_SECRET", "is_abstention_problem": True,
        "answer_gold": "GOLD_SECRET", "candidate": "CANDIDATE_SECRET",
        "response_raw": "OLD_ANSWER_SECRET", "question_item": {"answer": "NESTED_GOLD_SECRET"}}
    row["messages"], row["prompt_messages"] = messages_for(memory, question, row["question_image"])
    return row


def catalog_index(row):
    catalog = build_source_catalog(row["memory_context"], haystack_ids=row["haystack_ids"],
        context_truncated=row.get("memory_context_was_truncated", False))
    return catalog, build_index(catalog)


def packet(row):
    return build_packet(row, *catalog_index(row))


def refresh_messages(row):
    row["messages"], row["prompt_messages"] = messages_for(
        row["memory_context"], row["question_text"], row["question_image"])


class WebReviewPacketTests(unittest.TestCase):
    def test_answer_blind_whitelist_and_original_unchanged(self):
        row = fixture()
        row["messages"].insert(1, {"role": "assistant", "content": "ASSISTANT_ANSWER_SECRET"})
        row["messages"].append({"role": "user", "content": "EXTRA_CANDIDATE_SECRET"})
        old = copy.deepcopy(row)
        result = packet(row)
        text = "\n".join(part["text"] for part in result["content"] if part["type"] == "text")
        self.assertNotIn("SECRET", text)
        self.assertNotIn("question_item", text)
        self.assertIn(row["question_text"], text)
        self.assertIn("Update the saved billing address.", text)
        self.assertIn("ALIGNMENT UNKNOWN", text)
        self.assertEqual(row, old)

    def test_all_analysis_generations_removed_and_counted(self):
        row = fixture()
        result = packet(row)
        diag = result["diagnostics"]
        self.assertEqual(diag["removed_analysis_count"], 3)
        self.assertEqual(diag["removed_analysis_headers"], {heading: 1 for heading in ANALYSIS_HEADERS})
        self.assertEqual(diag["removed_analysis_chars"], sum(len(item["value"]) for item in row["memory_context"][:3]))

    def test_complete_sources_refs_and_raw_heading_are_preserved(self):
        row = fixture()
        row["memory_context"][4]["value"] += "\n## Support Analysis\nThis heading belongs to the raw page.\n" + "x" * 3400
        refresh_messages(row)
        catalog, index = catalog_index(row)
        result = build_packet(row, catalog, index)
        text = "\n".join(part.get("text", "") for part in result["content"])
        for ref, unit in index["units"].items():
            self.assertIn(f"[{ref}] {unit['text']}", text)
        self.assertIn("This heading belongs to the raw page.", text)
        self.assertEqual(result["diagnostics"]["removed_analysis_count"], 3)
        self.assertEqual(result["diagnostics"]["source_count"], 3)

    def test_image_order_ownership_detail_and_copy_isolation(self):
        row = fixture()
        expected = [p for p in row["messages"][1]["content"] if p["type"] == "image_url"]
        result = packet(row)
        actual = [p for p in result["content"] if p["type"] == "image_url"]
        self.assertEqual(actual, expected)
        self.assertEqual([x["source_id"] for x in result["diagnostics"]["image_bindings"]],
                         ["recorded:3", "recorded:4", None])
        self.assertEqual(result["diagnostics"]["memory_image_count"], 2)
        self.assertEqual(result["diagnostics"]["question_image_count"], 1)
        actual[0]["image_url"]["url"] = "changed"
        self.assertNotEqual(actual[0], expected[0])

    def test_only_image_whitelist_fields_forwarded(self):
        row = fixture()
        image = next(p for p in row["messages"][1]["content"] if p["type"] == "image_url")
        image["candidate"] = "CANDIDATE_SECRET"
        image["image_url"]["answer_gold"] = "GOLD_SECRET"
        actual = next(p for p in packet(row)["content"] if p["type"] == "image_url")
        self.assertEqual(set(actual), {"type", "image_url"})
        self.assertEqual(set(actual["image_url"]), {"url", "detail"})

    def test_missing_messages_export_cannot_create_online_images(self):
        row = fixture()
        del row["messages"]
        with self.assertRaisesRegex(ValueError, "missing_original_model_messages"):
            packet(row)

    def test_missing_or_changed_source_text_rejected(self):
        for operation in ("remove", "change", "reorder"):
            with self.subTest(operation=operation):
                row = fixture()
                parts = row["messages"][1]["content"]
                positions = [i for i, p in enumerate(parts) if p.get("text", "").startswith("State ")]
                if operation == "remove":
                    parts.pop(positions[0])
                elif operation == "change":
                    parts[positions[0]]["text"] += "changed"
                else:
                    parts[positions[0]], parts[positions[1]] = parts[positions[1]], parts[positions[0]]
                with self.assertRaises(ValueError):
                    packet(row)

    def test_missing_extra_or_reordered_image_rejected(self):
        for operation in ("remove", "extra", "move_before_source"):
            with self.subTest(operation=operation):
                row = fixture()
                parts = row["messages"][1]["content"]
                at = next(i for i, p in enumerate(parts) if p["type"] == "image_url")
                if operation == "remove":
                    parts.pop(at)
                elif operation == "extra":
                    parts.append(copy.deepcopy(parts[at]))
                else:
                    parts[at - 1], parts[at] = parts[at], parts[at - 1]
                with self.assertRaises(ValueError):
                    packet(row)

    def test_bad_image_data_cannot_fall_back_to_paths(self):
        for value in ("", "data:image/png;base64,", "data:image/png;base64,broken!", "/archive/file.png", "https://image.test/a.png"):
            with self.subTest(value=value):
                row = fixture()
                image = next(p for p in row["messages"][1]["content"] if p["type"] == "image_url")
                image["image_url"]["url"] = value
                with self.assertRaises(ValueError):
                    packet(row)

    def test_logged_wrong_path_and_bytes_are_rejected(self):
        row = fixture()
        image = next(p for p in row["prompt_messages"][1]["content"] if p["type"] == "image_path")
        image["image_path"] = "/wrong-source.png"
        with self.assertRaisesRegex(ValueError, "logged_image_identity_mismatch"):
            packet(row)
        row = fixture()
        row["prompt_messages"] = copy.deepcopy(row["messages"])
        images = [p for p in row["messages"][1]["content"] if p["type"] == "image_url"]
        images[0]["image_url"], images[1]["image_url"] = images[1]["image_url"], images[0]["image_url"]
        with self.assertRaisesRegex(ValueError, "logged_image_bytes_or_detail_mismatch"):
            packet(row)

    def test_known_screenshot_path_must_match_state_owner(self):
        row = fixture()
        row["memory_context"][5]["value"] = "/archive/screenshots/other/20.png"
        refresh_messages(row)
        with self.assertRaisesRegex(ValueError, "saved_image_path_source_mismatch"):
            packet(row)

    def test_source_data_url_identity_and_orphan_image(self):
        row = fixture()
        row["memory_context"][5]["value"] = data_url("known image")
        refresh_messages(row)
        next(p for p in row["messages"][1]["content"] if p["type"] == "image_url")["image_url"]["url"] = data_url("wrong image")
        with self.assertRaisesRegex(ValueError, "saved_image_data_mismatch"):
            packet(row)
        row = fixture()
        row["memory_context"].insert(0, {"type": "image", "value": "/orphan.png"})
        refresh_messages(row)
        with self.assertRaisesRegex(ValueError, "saved_image_has_no_original_source_owner"):
            packet(row)

    def test_missing_question_image_and_question_mismatch(self):
        row = fixture()
        row["messages"][1]["content"].pop()
        with self.assertRaisesRegex(ValueError, "missing_saved_question_image"):
            packet(row)
        row = fixture()
        row["question_text"] = "A different question"
        with self.assertRaises(ValueError):
            packet(row)

    def test_catalog_injection_and_ref_omission_rejected(self):
        row = fixture()
        catalog, index = catalog_index(row)
        catalog["sources"]["recorded:3"]["observation"] += "INJECTED_GOLD_SECRET"
        with self.assertRaisesRegex(ValueError, "catalog_does_not_match_saved_sources"):
            build_packet(row, catalog, index)
        catalog, index = catalog_index(row)
        index["units"].pop(next(iter(index["units"])))
        with self.assertRaisesRegex(ValueError, "reference_index_does_not_match_sources"):
            build_packet(row, catalog, index)

    def test_text_only_sources_and_alternate_ref_prefix(self):
        row = fixture()
        row["memory_context"] = [item for item in row["memory_context"] if item["type"] == "text"]
        row["question_image"] = None
        refresh_messages(row)
        catalog, _ = catalog_index(row)
        result = build_packet(row, catalog, build_index(catalog, prefix="W"))
        self.assertEqual(result["diagnostics"]["image_count"], 0)
        self.assertIn("[W1.T1]", str(result["content"]))

    def test_web_routing_never_uses_labels_or_task_claims(self):
        row = {"question_text": "What is the value?", "answer_gold": "magento", "category": "web",
               "question_id": "reddit", "is_abstention_problem": True, "question_item": {"question": "postmill"}}
        catalog = {"sources": {"t:task": {"kind": "task", "task": "Use Magento"}}}
        self.assertFalse(is_web_prompt(row, catalog))
        for port in (9080, 9082, 9083):
            self.assertTrue(is_web_prompt(row, {"sources": {"s": {"kind": "state", "url": f"http://localhost:{port}/"}}}))
        for value in ("http://localhost:9081/", "http://evil.test/localhost:9080", "https://enterprise.test/"):
            self.assertFalse(is_web_prompt(row, {"sources": {"s": {"kind": "state", "url": value}}}))
        for brand in ("magento-based", "reddit-based", "Postmill"):
            self.assertTrue(is_web_prompt({"question_text": f"I use {brand}."}, {"sources": {}}))


if __name__ == "__main__":
    unittest.main()
