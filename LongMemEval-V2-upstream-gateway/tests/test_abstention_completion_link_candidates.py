"""Offline safety boundaries for completion-frame link proposals."""
from __future__ import annotations

from collections import Counter
import copy
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from memory_modules.abstention_completion_link_candidates import build_completion_link_candidate, question_contract
from memory_modules.abstention_state_index import _hash
from memory_modules.answer_verification import SPAN_RE, build_source_catalog
from memory_modules.condition_evidence import build_index, resolve
from tests.test_web_review_packet import data_url, messages_for


QUESTION = ("I am working with our ServiceNow portal. When you delete multiple records using Data Management "
            "Deletion Jobs and the job completes successfully, what is the third hyperlink that appears "
            "for reopening the deletion job?")
STATUS_URL = "https://instance.test/dm_delete_status.do?sysparm_sys_id=record0001&sysparm_pworker_sysid=worker0001"
LIST_URL = "https://instance.test/now/nav/ui/classic/params/target/sys_dm_delete_list.do"


def completion_body(*, links=("Inspect output", "Return to all jobs"), state="Complete", code="Success"):
    lines = ["RootWebArea 'ServiceNow'",
             "\t[1] navigation 'Global navigation', visible",
             "\t\t[2] link 'GLOBAL CHROME LINK', visible",
             "\t[3] main '', visible",
             "\t\t[4] Iframe 'Main Content', visible",
             "\t\t\tRootWebArea 'ServiceNow', focused",
             "\t\t\t\t[5] region '', visible, live='polite'",
             "\t\t\t\t[6] Section '', visible",
             "\t\t\t\t\t[7] textbox 'Name' value='Arbitrary worker name', visible",
             f"\t\t\t\t\t[8] textbox 'State' value='{state}', visible",
             f"\t\t\t\t\t[9] textbox 'Completion code' value='{code}', visible"]
    for n, name in enumerate(links, 20):
        lines.append(f"\t\t\t\t\t[{n}] link '{name}', clickable, visible")
    lines.extend(["\t\t\t\t[40] status '', live='polite'",
                  "\t\t\t\t[41] generic, live='polite', relevant='additions text'",
                  "\t\t\t\t[42] complementary 'Timing details', visible",
                  "\t\t\t\t\t[43] button 'Response Time', visible"])
    return "\n".join(lines) + "\n"


def list_body():
    return ("RootWebArea 'Data Management Delete Jobs | ServiceNow'\n"
            "\t[1] main '', visible\n\t\t[2] Iframe 'Main Content', visible\n"
            "\t\t\tRootWebArea 'Data Management Delete Jobs | ServiceNow'\n"
            "\t\t\t\t[3] link 'Open record: JOB: AnyWorker', clickable, visible\n")


def prompt(*, bodies=None, urls=None, images=True, question=QUESTION):
    bodies = [completion_body(), list_body()] if bodies is None else bodies
    urls = [STATUS_URL, LIST_URL][:len(bodies)] if urls is None else urls
    actions = "\n".join(f"{i+1}. noop()" for i in range(len(bodies)))
    memory = [{"type": "text", "value": f"### Trajectory span 1: trace states 0-{len(bodies)-1}\n\n"
        f"Goal\n- Inspect a deletion job.\n\nStart URL\n- {STATUS_URL}\n\nActions\n{actions}\n\nLinked state evidence\n"}]
    for i, (body, url) in enumerate(zip(bodies, urls)):
        memory.append({"type": "text", "value": f"State {i} (step {i})\n- URL: {url}\n- Action: noop()\n- AXTree:\n{body}"})
        if images:
            memory.append({"type": "image", "value": data_url(f"ORIGINAL_STATE_{i}")})
    row = {"question_id": "synthetic", "question_text": question, "question_image": data_url("QUESTION_IMAGE"),
           "memory_context": memory, "memory_context_was_truncated": False}
    refresh(row)
    return row


def refresh(row):
    row["messages"], row["prompt_messages"] = messages_for(row["memory_context"], row["question_text"], row["question_image"])


class CompletionLinkCandidateTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))

    def build(self, row=None, record=None):
        row = prompt() if row is None else row
        record = {"question_id": row["question_id"]} if record is None else record
        original = copy.deepcopy((record, row))
        result = build_completion_link_candidate(record, row)
        self.assertEqual((record, row), original)
        self.assertEqual(result, build_completion_link_candidate(record, row))
        self.assertEqual(result["proof_sha256"], _hash({k: v for k, v in result.items() if k != "proof_sha256"}))
        self.assertTrue(result["proof"]["requires_full_packet_selection"])
        for key in ("candidate_alone_authorizes_application", "global_absence_inferred", "task_rules_used",
                    "semantic_answer_correctness_checked", "tree_order_is_visual_order", "action_execution_inferred"):
            self.assertFalse(result["proof"][key])
        if result["status"] == "skip":
            self.assertIsNone(result["answer"])
            self.assertTrue(result["skip_reason"])
        return result

    def test_whole_question_contract_preserves_ordinal_and_purpose(self):
        self.assertEqual(question_contract(QUESTION)["ordinal"], 3)
        self.assertEqual(question_contract(QUESTION)["requested_purpose"], "for reopening the deletion job")
        self.assertIsNotNone(question_contract(QUESTION.replace("third hyperlink", "4th link")))
        self.assertEqual(question_contract(QUESTION), question_contract(QUESTION +
            "\n\nMark your final answer (should be one or more short phrases) in \\boxed{}."))
        for text in (QUESTION + " Also identify its icon.", QUESTION.replace("successfully", "unsuccessfully"),
                     QUESTION.replace("completes successfully", "fails or completes successfully"),
                     QUESTION.replace("third", "11st"), QUESTION.replace("hyperlink", "button"),
                     QUESTION.replace("for reopening the deletion job", "for cancelling the job")):
            with self.subTest(question=text):
                self.assertIsNone(question_contract(text))
                self.assertEqual(self.build(prompt(question=text))["status"], "skip")

    def test_inventory_uses_only_successful_content_frame_and_source_names(self):
        row = prompt(); result = self.build(row)
        self.assertEqual(result["status"], "candidate")
        source = result["proof"]["sources"][0]
        self.assertEqual(source["source_id"], "trace:0")
        self.assertEqual([link["name"] for link in source["links"]], ["Inspect output", "Return to all jobs"])
        self.assertEqual(source["recorded_link_count"], 2)
        self.assertNotIn("GLOBAL CHROME", result["answer"])
        self.assertNotIn("JOB:", result["answer"])
        self.assertNotIn("selector", result["answer"].lower())
        self.assertEqual(result["proof"]["excluded_sources"][0]["source_id"], "trace:1")
        self.assertEqual({b["source_id"] for b in result["proof"]["image_bindings"]}, {"trace:0", "trace:1", None})
        memory = row["memory_context"]
        tids = list(dict.fromkeys(m[1] for x in memory if x["type"] == "text" and (m := SPAN_RE.match(x["value"]))))
        catalog = build_source_catalog(memory, haystack_ids=tids, context_truncated=False)
        index = build_index(catalog)

        def verify(value):
            if isinstance(value, dict):
                if "quotes" in value:
                    self.assertEqual(value["refs"], [q["ref"] for q in value["quotes"]])
                    for quote in value["quotes"]:
                        original = resolve(quote["ref"], catalog, index)
                        self.assertEqual(original["source_id"], "trace:0")
                        self.assertEqual(original["quote"], quote["quote"])
                for part in value.values(): verify(part)
            elif isinstance(value, list):
                for part in value: verify(part)
        verify(source)
        span = source["recorded_content"]
        lines = catalog["sources"]["trace:0"]["observation"].splitlines(keepends=True)
        self.assertEqual(span["raw_text"], "".join(lines[span["start_line"]-1:span["end_line"]]))

    def test_actual_requested_ordinal_cannot_generate_denial(self):
        for question, body in ((QUESTION.replace("third", "second"), completion_body()),
                               (QUESTION, completion_body(links=("One", "Two", "Three"))),
                               (QUESTION, completion_body(links=("Same label", "Same label", "Same label")))):
            self.assertEqual(self.build(prompt(bodies=[body], question=question))["skip_reason"], "requested_ordinal_may_exist")
        self.assertEqual(self.build(prompt(bodies=[completion_body(links=())]))["skip_reason"], "no_positive_link_inventory")

    def test_all_links_in_the_frame_count_even_outside_status_section(self):
        body = completion_body().replace("\t\t\t\t[40] status", "\t\t\t\t[39] link 'Another content link', visible\n\t\t\t\t[40] status")
        self.assertEqual(self.build(prompt(bodies=[body]))["skip_reason"], "requested_ordinal_may_exist")

    def test_success_requires_explicit_unique_values_in_one_form(self):
        self.assertEqual(self.build(prompt(bodies=[completion_body(state="Running")]))["skip_reason"],
                         "requires_unique_successful_completion_state")
        self.assertEqual(self.build(prompt(bodies=[completion_body(code="Failure")]))["skip_reason"],
                         "requires_unique_successful_completion_state")
        for body in (completion_body().replace(" value='Success'", ""),
                     completion_body().replace("textbox 'Completion code'", "textbox 'Other code'"),
                     completion_body().replace("\t\t\t\t[40] status", "\t\t\t\t\t[39] textbox 'State' value='Complete', visible\n\t\t\t\t[40] status"),
                     completion_body().replace("\t\t\t\t\t[9] textbox", "\t\t\t\t[50] Section '', visible\n\t\t\t\t\t[9] textbox")):
            self.assertEqual(self.build(prompt(bodies=[body]))["status"], "skip")
        self.assertEqual(self.build(prompt(bodies=[completion_body(), completion_body()], urls=[STATUS_URL, STATUS_URL]))["skip_reason"],
                         "requires_unique_successful_completion_state")

    def test_unknown_hidden_or_malformed_controls_are_not_silently_omitted(self):
        changes = [completion_body().replace("[20] link 'Inspect output', clickable, visible", "[20] link 'Inspect output', clickable"),
                   completion_body().replace("[20] link 'Inspect output', clickable, visible", "[20] link 'Inspect output', visible=False"),
                   completion_body().replace("[20] link", "[20] CustomLink"),
                   completion_body().replace("link 'Inspect output'", "link Inspect output"),
                   completion_body().replace("[41] generic,", "[41] generic, clickable,"),
                   completion_body().replace("[41] generic,", "[41] generic, href='/unknown',"),
                   completion_body().replace("[41] generic, live='polite', relevant='additions text'", "[41] generic 'Custom widget', visible"),
                   completion_body().replace("\t\t\t\t[40] status", "\t\t\t\t[39] StaticText 'untyped link', clickable\n\t\t\t\t[40] status"),
                   completion_body().replace("[21] link", "[20] link")]
        for body in changes:
            self.assertEqual(self.build(prompt(bodies=[body]))["status"], "skip")

    def test_dialog_frame_and_identity_ambiguities_skip(self):
        for body in (completion_body() + "\t[90] dialog 'Overlay', visible\n",
                     completion_body() + "\t[90] Iframe 'Main Content', visible\n",
                     completion_body() + "\t[90] Iframe 'Another record', visible\n",
                     completion_body().replace("[40] status", "[40] Iframe"),
                     completion_body().replace("Iframe 'Main Content', visible", "Iframe 'Main Content', visible=False")):
            self.assertEqual(self.build(prompt(bodies=[body]))["status"], "skip")
        for url in ("https://instance.test/dm_delete_status.do", STATUS_URL + "&sysparm_sys_id=other0001"):
            self.assertEqual(self.build(prompt(bodies=[completion_body()], urls=[url]))["status"], "skip")
        self.assertEqual(self.build(prompt(urls=[STATUS_URL, LIST_URL.replace("instance.test", "other.test")]))["skip_reason"],
                         "cross_instance_or_trajectory_sources")
        self.assertEqual(self.build(prompt(urls=[STATUS_URL, "https://instance.test/other.do"]))["skip_reason"],
                         "unsupported_or_unresolved_saved_page")

    def test_missing_images_include_excluded_list_and_question_association(self):
        self.assertEqual(self.build(prompt(images=False))["skip_reason"], "missing_original_source_image")
        row = prompt(); row["memory_context"].pop(); refresh(row)
        self.assertEqual(self.build(row)["skip_reason"], "missing_original_source_image")
        row = prompt(); row["memory_context_was_truncated"] = True
        self.assertEqual(self.build(row)["skip_reason"], "untrusted_or_truncated_catalog")
        row = prompt(); row.pop("messages")
        self.assertEqual(self.build(row)["skip_reason"], "invalid_original_packet")
        row = prompt()
        next(p for p in row["messages"][1]["content"] if p["type"] == "image_url")["image_url"]["url"] = data_url("ALTERED")
        self.assertEqual(self.build(row)["skip_reason"], "invalid_original_packet")

    def test_ids_old_answers_grades_and_categories_do_not_route_or_generate(self):
        first = self.build()
        row = prompt(); row.update(question_id="unrelated", answer_gold="GOLD_SECRET", category="CATEGORY_SECRET",
                                   is_abstention_problem=False, question_item={"answer": "NESTED_GOLD_SECRET"})
        record = {"question_id": "unrelated", "response_raw": "OLD_ANSWER_SECRET", "score_bool": True,
                  "response_parsed_boxed": "CURRENT_SECRET", "category": "CATEGORY_SECRET"}
        self.assertEqual(self.build(row, record), first)
        self.assertNotIn("SECRET", json.dumps(first))

    def test_uniform_original_cohort_routing_without_answers_or_grades(self):
        path = Path(__file__).resolve().parents[1] / "runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050/prompt_rows.jsonl"
        if not path.is_file():
            self.skipTest("Optional original saved evidence is unavailable")
        cases = {}; counts = Counter()
        with path.open() as handle:
            for line in handle:
                row = json.loads(line)
                result = build_completion_link_candidate({"question_id": row["question_id"]}, row)
                counts[result["status"]] += 1
                if row["question_id"] in {"9ff0ffff", "dd53ab77"}:
                    cases[row["question_id"]] = result
        self.assertEqual(sum(counts.values()), 211)
        self.assertEqual(cases["9ff0ffff"]["status"], "candidate")
        self.assertEqual([link["name"] for link in cases["9ff0ffff"]["proof"]["sources"][0]["links"]],
                         ["Check execution results", "Go back to list view"])
        self.assertNotIn("JOB:", cases["9ff0ffff"]["answer"])
        self.assertEqual(cases["dd53ab77"]["status"], "skip")


if __name__ == "__main__":
    unittest.main()
