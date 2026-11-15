"""Offline v17 evidence-view boundaries, exact program reuse and frozen isolation."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tests import test_abstention_v15 as overlay_fixtures
from tests.test_abstention_v16 import runner_state
from tests.test_abstention_sort_candidates import observation, SECOND
from tests.test_review_web_evidence import record
from tests.test_web_review_packet import data_url, messages_for
from memory_modules.condition_evidence import resolve
import run_abstention_v16 as frozen_v16

FROZEN_V16 = runner_state(frozen_v16)

import run_abstention_v17 as runner

protocol = runner.protocol


def two_state_prompt(qid="fixture"):
    memory = [{"type": "text", "value":
        "### Trajectory span 1: trace states 0-1\n\nGoal\n- TASK_SENTINEL Read sort controls.\n\n"
        "Start URL\n- https://instance.test/list.do\n\nActions\n1. noop()\n2. noop()\n\nLinked state evidence\n"}]
    for position in (0, 1):
        memory.append({"type": "text", "value":
            f"State {position} (step {position})\n- URL: https://instance.test/list.do\n- Action: noop()\n- AXTree:\n"
            + observation() + "\n\t[90] StaticText 'OUTSIDE_AX_SENTINEL'\n"})
        memory.append({"type": "image", "value": data_url("same-source-image")})
    question_image = data_url("question-image")
    messages, logged = messages_for(memory, SECOND, question_image)
    return {"question_id": qid, "question_text": SECOND, "question_image": question_image,
            "memory_context": memory, "memory_context_was_truncated": False,
            "messages": messages, "prompt_messages": logged}


def make_job(qid="fixture", current="CURRENT_SENTINEL", prompt=None):
    prompt = two_state_prompt(qid) if prompt is None else prompt
    return protocol.build_generation_job(record(prompt, "OLD_SENTINEL", True), prompt, current, domain="enterprise")


def select(job):
    answer = job["program_sort_candidate"]["answer"]
    job["v17_generation_result"] = {"status": "proposal", "answer": answer}
    return protocol.build_selection_job(job, [job["candidate_final"], "OLDER_POOL_SENTINEL", answer],
                                        job["candidate_final"], domain="enterprise")


def reseal_proposal(job):
    proposal = job["program_sort_candidate"]
    proposal["proof_sha256"] = protocol.base._hash({key: value for key, value in proposal.items()
                                                   if key != "proof_sha256"})


class V17ViewTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))

    def test_candidate_matches_v16_and_ignores_answers_grades_and_category(self):
        prompt = two_state_prompt()
        original = record(prompt, "OLD_SENTINEL", True)
        first = protocol.build_generation_job(original, prompt, "CURRENT_SENTINEL", domain="enterprise")
        previous = frozen_v16.protocol.build_generation_job(original, prompt, "CURRENT_SENTINEL", domain="enterprise")
        self.assertEqual(first["program_sort_candidate"], previous["program_sort_candidate"])
        self.assertEqual(first["messages"], [])
        self.assertEqual(first["packet_diagnostics"]["generation_model_calls"], 0)
        original.update(response_raw="CHANGED_OLD_SENTINEL", response_parsed_boxed="CHANGED_OLD_SENTINEL",
                        answer_gold="RECORD_GOLD_SENTINEL", score_bool=False, category="RECORD_CATEGORY")
        prompt.update(answer_gold="PROMPT_GOLD_SENTINEL", is_abstention_problem=True,
                      category="PROMPT_CATEGORY", question_item={"answer": "NESTED_GOLD_SENTINEL"})
        other = protocol.build_generation_job(original, prompt, "CHANGED_CURRENT_SENTINEL", domain="enterprise")
        self.assertEqual(first["program_sort_candidate"], other["program_sort_candidate"])
        self.assertEqual(first["source_messages"], other["source_messages"])
        evidence, _, _ = protocol.selection_view(other)
        encoded = json.dumps(evidence)
        for secret in ("OLD_SENTINEL", "CURRENT_SENTINEL", "GOLD_SENTINEL", "RECORD_CATEGORY", "PROMPT_CATEGORY"):
            self.assertNotIn(secret, encoded)

    def test_complete_components_all_states_original_tasks_and_images_are_bound(self):
        job = make_job()
        original = copy.deepcopy(job)
        view, images, bindings = protocol.selection_view(job)
        self.assertEqual(job, original)
        sources = job["catalog"]["sources"]
        states = {sid for sid, source in sources.items() if source["kind"] == "state"}
        self.assertEqual(states, {"trace:0", "trace:1"})
        self.assertEqual({s["source_id"] for s in view["sources"]}, states)
        self.assertEqual({s["source_id"] for s in view["sort_components"]}, states)
        self.assertEqual(view["tasks"], [{"source_id": sid, "complete_saved_text": s["complete_saved_text"], "task": s["task"]}
            for sid, s in sources.items() if s["kind"] == "task"])
        self.assertIn("TASK_SENTINEL", json.dumps(view["tasks"]))
        for source in view["sources"]:
            for name in ("url", "position", "action", "action_timing", "observation_sha256"):
                self.assertEqual(source[name], sources[source["source_id"]][name])
        for component in view["sort_components"]:
            start, end = component["component"]["start_line"], component["component"]["end_line"]
            raw_lines = sources[component["source_id"]]["observation"].splitlines(keepends=True)[start - 1:end]
            self.assertEqual(component["recorded_component_raw_text"], "".join(raw_lines))
            self.assertEqual(component["recorded_component_sha256"], protocol.base._hash(raw_lines))
            expected = {ref for ref, unit in job["reference_index"]["units"].items()
                        if unit["source_id"] == component["source_id"] and unit["field"] == "observation"
                        and start <= unit["line"] <= end}
            self.assertEqual(set(component["recorded_component"]["refs"]), expected)
            self.check_quotes(component, component["source_id"], job)
        expected_bindings = sorted(job["image_refs"].values(), key=lambda b: b["ref"])
        self.assertEqual(sorted(bindings, key=lambda b: b["ref"]), expected_bindings)
        self.assertEqual(len(bindings), 3)  # Both state identities and the question image.
        self.assertEqual(len([part for part in images if part["type"] == "image_url"]), 2)
        self.assertEqual({b["source_id"] for b in bindings if b["kind"] == "source"}, states)
        self.assertEqual(sum(b["kind"] == "question" for b in bindings), 1)

    def check_quotes(self, value, source_id, job):
        if isinstance(value, list):
            for part in value:
                self.check_quotes(part, source_id, job)
        elif isinstance(value, dict):
            if "quotes" in value:
                self.assertEqual(set(value["refs"]), {q["ref"] for q in value["quotes"]})
                for quote in value["quotes"]:
                    original = resolve(quote["ref"], job["catalog"], job["reference_index"])
                    self.assertEqual(original["source_id"], source_id)
                    self.assertEqual(original["quote"], quote["quote"])
            for part in value.values():
                self.check_quotes(part, source_id, job)

    def test_selector_exposes_only_component_ax_and_current_new_labels(self):
        job = make_job()
        full = copy.deepcopy(job["source_messages"])
        self.assertIn("OUTSIDE_AX_SENTINEL", json.dumps(full))
        result = select(job)
        self.assertEqual(job["source_messages"], full)
        self.assertEqual(result["source_messages"], full)
        self.assertNotIn("OUTSIDE_AX_SENTINEL", json.dumps(result["messages"]))
        self.assertNotIn("OLDER_POOL_SENTINEL", json.dumps(result["messages"]))
        self.assertEqual(set(result["gate_answers"].values()),
                         {"CURRENT_SENTINEL", job["program_sort_candidate"]["answer"]})
        user_parts = result["messages"][1]["content"]
        self.assertNotIn("CURRENT_SENTINEL", json.dumps(user_parts[:-1]))
        self.assertIn("CURRENT_SENTINEL", user_parts[-1]["text"])
        self.assertFalse(result["packet_diagnostics"]["full_packet_selection_required"])
        self.assertTrue(result["packet_diagnostics"]["outside_component_ax_text_omitted"])
        self.assertTrue(result["packet_diagnostics"]["original_full_packet_retained_for_audit"])
        self.assertIn("Other AXTree text is omitted", result["messages"][0]["content"])
        self.assertFalse(protocol.VERIFICATION_POLICY["full_original_ax_text_sent"])
        self.assertEqual(protocol.VERIFICATION_POLICY["target_or_default_timing_uncertain"], "UNRESOLVED")
        self.assertFalse(protocol.VERIFICATION_POLICY["candidate_alone_authorizes_application"])
        for label, answer in result["gate_answers"].items():
            self.assertEqual(protocol.parse_selection("\\boxed{" + label + "}", result)["answer"], answer)
        self.assertEqual(protocol.parse_selection("\\boxed{invented answer}", result)["status"], "invalid")
        self.assertEqual(protocol.parse_selection("UNRESOLVED", result)["answer"], "CURRENT_SENTINEL")

    def test_unknown_changed_cross_source_and_refs_only_tampering_is_rejected_recursively(self):
        for part in ("picker", "operator", "recorded_component", "row_evidence", "component_path", "excluded_filter_pairs"):
            for mutation in ("quote", "unknown", "other_source", "refs_only"):
                with self.subTest(part=part, mutation=mutation):
                    job = make_job()
                    block = job["program_sort_candidate"]["proof"]["sources"][0][part]
                    block = block[0] if isinstance(block, list) else block
                    if mutation == "quote":
                        block["quotes"][0]["quote"] += " ALTERED"
                    elif mutation == "unknown":
                        block["quotes"][0]["ref"] = "S999.O999"
                    elif mutation == "other_source":
                        other = job["program_sort_candidate"]["proof"]["sources"][1]["picker"]["quotes"][0]
                        block["quotes"][0] = copy.deepcopy(other)
                    else:
                        block["refs"].append("S999.O999")
                    reseal_proposal(job)  # Require source verification, not just stale-hash detection.
                    with self.assertRaises(ValueError):
                        protocol.selection_view(job)

    def test_changed_component_raw_span_or_digest_is_rejected(self):
        for change in ("start", "end", "digest", "boolean_line"):
            with self.subTest(change=change):
                job = make_job()
                component = job["program_sort_candidate"]["proof"]["sources"][0]
                if change == "start":
                    component["component"]["start_line"] += 1
                elif change == "end":
                    component["component"]["end_line"] -= 1
                elif change == "digest":
                    component["recorded_component_sha256"] = "0" * 64
                else:
                    component["component"]["start_line"] = True
                reseal_proposal(job)
                with self.assertRaisesRegex(ValueError, "raw_span_mismatch"):
                    protocol.selection_view(job)

    def test_missing_or_duplicate_state_and_changed_image_bytes_are_rejected(self):
        for action in ("remove", "duplicate"):
            with self.subTest(action=action):
                job = make_job()
                components = job["program_sort_candidate"]["proof"]["sources"]
                if action == "remove":
                    components.pop()
                else:
                    components.append(copy.deepcopy(components[0]))
                reseal_proposal(job)
                with self.assertRaises(ValueError):
                    protocol.selection_view(job)
        for action in ("bytes", "remove"):
            with self.subTest(image=action):
                job = make_job()
                parts = job["source_messages"][1]["content"]
                at = next(i for i, part in enumerate(parts) if part["type"] == "image_url")
                if action == "bytes":
                    parts[at]["image_url"]["url"] = data_url("wrong-image")
                else:
                    parts.pop(at)
                with self.assertRaises(ValueError):
                    protocol.selection_view(job)


class V17RuntimeTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        for name in ("create_async_client", "load_credentials", "score_prediction"):
            self.enterContext(patch.object(runner.engine, name, side_effect=AssertionError(name + " forbidden")))
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def test_generation_has_zero_requests_and_exact_resume_without_model_parser(self):
        key = ("enterprise", "fixture")
        saved = None
        for _ in range(2):
            jobs = {key: make_job()}
            with patch.object(runner, "_base_request_job", side_effect=AssertionError("No generation HTTP")), \
                 patch.object(protocol, "parse_generation", side_effect=AssertionError("No model parser")), \
                 redirect_stdout(io.StringIO()):
                results = asyncio.run(runner.run_phase("generation", {"enterprise": SimpleNamespace(domain="enterprise")},
                                                       jobs, self.root, "run"))
            self.assertFalse(results[key]["model_request"])
            self.assertEqual(jobs[key]["v17_generation_result"],
                             {"status": "proposal", "answer": jobs[key]["program_sort_candidate"]["answer"]})
            self.assertNotIn("v16_generation_result", jobs[key])
            self.assertEqual(saved or results[key], results[key])
            saved = results[key]
        self.assertFalse(list(self.root.rglob("attempt_*.json")))

    def test_v17_pipeline_keeps_normal_selection_diagnostic_with_compact_evidence(self):
        ids = ("abstention", "normal")
        prompts, records, jobs = {}, {}, {}
        for qid in ids:
            prompt = two_state_prompt(qid)
            prompt["is_abstention_problem"] = qid == "abstention"
            prompts[qid], records[qid] = prompt, record(prompt, "old " + qid, qid == "normal")
            jobs[qid] = protocol.build_generation_job(records[qid], prompt, "current " + qid, domain="enterprise")
        context = SimpleNamespace(domain="enterprise", jobs=jobs, selected=list(ids),
            groups={"abstention": "abstention", "normal": "normal_control"}, records=records, prompts=prompts,
            predictions={qid: {"answer": "current " + qid, "score_bool": qid == "normal"} for qid in ids},
            frozen_answers={"v6": {}, "v5": {}}, method_hashes={}, identity={"fixture": "v17"}, verify=lambda: None)
        calls = []

        async def selection(phase, context, job, destination, fingerprint, clients):
            self.assertEqual(phase, "selection")
            self.assertNotIn("OUTSIDE_AX_SENTINEL", json.dumps(job["messages"]))
            self.assertIn("OUTSIDE_AX_SENTINEL", json.dumps(job["source_messages"]))
            self.assertEqual(len(job["packet_diagnostics"]["selection_image_bindings"]), 3)
            calls.append(job["question_id"])
            return {"status": "selected", "answer": job["program_sort_candidate"]["answer"]}

        with patch.object(runner.engine, "FrozenInput", return_value=context), \
             patch.object(runner, "_base_request_job", side_effect=selection), \
             patch.object(runner.engine, "score_answer", side_effect=lambda ctx, qid, *args: (qid == "abstention", "fixture")), \
             redirect_stdout(io.StringIO()):
            metrics = runner.run(output_dir=self.root / "output", sources={"enterprise": self.root / "source"},
                baselines={"enterprise": self.root / "baseline"}, controls_per_domain=1,
                expected_counts={"enterprise": {"total": 2, "abstention": 1}})
        self.assertEqual(set(calls), set(ids))
        self.assertEqual(metrics["transport"]["generation"]["requests"], 0)
        rows = runner.engine.indexed(self.root / "output/candidate_results.jsonl")
        self.assertEqual(rows["normal"]["final_answer"], jobs["normal"]["program_sort_candidate"]["answer"])
        self.assertEqual(rows["normal"]["applied_answer"], "current normal")
        self.assertTrue(rows["normal"]["applied_score"])
        self.assertEqual(rows["abstention"]["applied_answer"], jobs["abstention"]["program_sort_candidate"]["answer"])


class V17IsolationTest(unittest.TestCase):
    write = staticmethod(overlay_fixtures.V15OverlayTest.write)
    reseal = overlay_fixtures.V15OverlayTest.reseal
    fake_parent = overlay_fixtures.V15OverlayTest.fake_parent
    build = overlay_fixtures.V15OverlayTest.build

    def setUp(self):
        self.enterContext(patch.object(overlay_fixtures, "runner", runner))
        overlay_fixtures.V15OverlayTest.setUp(self)

    def test_v16_remains_frozen_and_new_guard_and_view_are_dependency_bound(self):
        context = self.build()
        self.assertEqual(runner_state(frozen_v16), FROZEN_V16)
        self.assertIsNot(runner.engine, frozen_v16.engine)
        files = context.identity["extension_method_sha256"]
        self.assertTrue({"run_abstention_v17.py", "memory_modules/abstention_evidence_v17.py",
                         "memory_modules/abstention_sort_candidates_v2.py"}.issubset(files))
        self.assertNotIn("run_abstention_v16.py", files)
        self.assertEqual(context.identity["current_baseline"]["method"], "abstention_state_comparison_v13")
        target = runner.ROOT / "memory_modules/abstention_sort_candidates_v2.py"
        real_hash = runner.engine.file_sha256
        with patch.object(runner.engine, "file_sha256", side_effect=lambda path:
                          "changed" if Path(path) == target else real_hash(path)):
            with self.assertRaisesRegex(RuntimeError, "Frozen method changed"):
                context.verify()


if __name__ == "__main__":
    unittest.main()
