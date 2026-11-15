"""Offline Web stage contracts for the independent medium pipeline."""
from __future__ import annotations

import base64
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evaluation import fresh_enterprise_stages as stages
from memory_modules import abstention_evidence_v13 as v13_protocol
from memory_modules import abstention_evidence_v17 as v17_protocol
from memory_modules import abstention_evidence_v21 as v21_protocol


def web_example():
    question = "On the Magento product page, what stock status is selected?"
    span = ("### Trajectory span 1: inventory states 0-0\n\nGoal\n- Read stock status.\n\n"
            "Start URL\n- http://localhost:9083/admin/catalog/product/\n\nActions\n1. noop()\n\n"
            "Linked state evidence\n")
    state = ("State 0 (step 0)\n- URL: http://localhost:9083/admin/catalog/product/\n"
             "- Action: noop()\n- AXTree:\n[1] RootWebArea 'Inventory'\n"
             "  [2] main 'Inventory panel'\n"
             "    [3] combobox 'Stock Status' value='In Stock', expanded=True, 2 items\n"
             "      [4] option 'In Stock', selected=True\n"
             "      [5] option 'Out of Stock', selected=False\n")
    image = "data:image/png;base64," + base64.b64encode(b"synthetic-pixel-bytes").decode()
    memory = [{"type": "text", "value": span}, {"type": "text", "value": state},
              {"type": "image", "value": "/archive/inventory.png"}]
    parts = [{"type": "text", "text": "### Memory context:\n"},
             {"type": "text", "text": span}, {"type": "text", "text": state},
             {"type": "image_url", "image_url": {"url": image, "detail": "high"}},
             {"type": "text", "text": "\n\n### Question to answer:\n" + question}]
    logged = [dict(part) if part["type"] != "image_url" else
              {"type": "image_path", "image_path": "/archive/inventory.png"} for part in parts]
    prompt = {"question_id": "webq", "question_text": question, "memory_context": memory,
              "memory_context_was_truncated": False,
              "messages": [{"role": "system", "content": "original"},
                           {"role": "user", "content": parts}],
              "prompt_messages": [{"role": "system", "content": "original"},
                                  {"role": "user", "content": logged}]}
    record = {"question_id": "webq", "response_raw": "\\boxed{In Stock}",
              "response_parsed_boxed": "In Stock"}
    return record, prompt, image


class WebStageTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name).resolve()
        self.paths = {name: self.root / name for name in ("source", "v11", "v13", "v17", "v21")}

    def test_real_private_stage_chain_binds_web_ancestors(self):
        expected = {"v11": "web_full_saved_evidence_v11_v5_128k_c8",
                    "v13": "abstention_state_comparison_v13",
                    "v17": "web_abstention_compact_sort_verification_v17",
                    "v21": "web_abstention_focused_component_selection_v21"}
        self.assertEqual(stages.EXPECTED_COUNTS, {"web": {"total": 240, "abstention": 72}})
        for name, method in expected.items():
            with self.subTest(stage=name), stages._private_runner(name) as runner:
                self.assertEqual(runner.METHOD, method)
                if name == "v11":
                    self.assertEqual(set(stages._check_full_runtime(runner.make_stages())),
                                     {"v5", "v6", "v9", "v10", "recovery"})
                    continue
                paths = stages._paths(name, self.paths["source"], self.paths[name],
                                      v11=self.paths["v11"], v13=self.paths["v13"], v17=self.paths["v17"])
                stages._bind_abstention_inputs(runner, name, paths)
                self.assertEqual(runner.engine.DEFAULT_SOURCES, {"web": self.paths["source"]})
                self.assertEqual(runner.engine.DEFAULT_BASELINES, {"web": self.paths["v11"]})
                modules = stages._wrapper_modules(runner)
                overlays = {Path(module.__file__).name: module.DEFAULT_OVERLAY
                            for module in modules if hasattr(module, "DEFAULT_OVERLAY")}
                self.assertEqual(overlays.get("run_abstention_v17.py"),
                                 self.paths["v13"] if name in {"v17", "v21"} else None)
                self.assertEqual(overlays.get("run_abstention_v18.py"),
                                 self.paths["v17"] if name == "v21" else None)

    def test_adapter_routes_web_v11_and_all_corrections(self):
        for name in ("v11", "v13", "v17", "v21"):
            with self.subTest(stage=name), stages._private_runner(name) as runner:
                target = "run_full" if name == "v11" else "run"
                with patch.object(stages, "_private_runner", return_value=nullcontext(runner)), \
                     patch.object(runner, target, return_value={"stage": name}) as call:
                    result = stages.run_stage(name, source=self.paths["source"],
                        destination=self.paths[name], v11=self.paths["v11"],
                        v13=self.paths["v13"], v17=self.paths["v17"], dry_run=True)
                self.assertEqual(result, {"stage": name})
                if name == "v11":
                    call.assert_called_once_with(source_run=self.paths["source"],
                        output_dir=self.paths["v11"], expected_questions=240, dry_run=True)
                else:
                    self.assertEqual(call.call_args.kwargs, {
                        "output_dir": self.paths[name], "domains": ("web",),
                        "sources": {"web": self.paths["source"]},
                        "baselines": {"web": self.paths["v11"]},
                        "controls_per_domain": 168,
                        "expected_counts": {"web": {"total": 240, "abstention": 72}},
                        "dry_run": True})

    def test_web_evidence_skips_inapplicable_mechanisms_with_original_image_bound(self):
        record, prompt, image = web_example()
        for protocol, reason in ((v13_protocol, "no_reliable_same_object_comparison"),
                                 (v17_protocol, "outside_narrow_sort_question_contract"),
                                 (v21_protocol, "no_unambiguous_structural_witness_candidate")):
            with self.subTest(method=protocol.METHOD):
                job = protocol.build_generation_job(record, prompt, "In Stock", domain="web")
                self.assertEqual(job["skip_status"], reason)
                self.assertEqual(job["messages"], [])
                self.assertEqual(len(job["image_refs"]), 1)
                self.assertEqual(job["image_refs"]["I1"]["data_url_sha256"],
                                 hashlib.sha256(image.encode()).hexdigest())
                if protocol is not v13_protocol:
                    original_images = [part["image_url"]["url"]
                        for part in job["source_messages"][1]["content"]
                        if part["type"] == "image_url"]
                    self.assertEqual(original_images, [image])
                if protocol is not v13_protocol:
                    with self.assertRaises(ValueError):
                        protocol.build_generation_job(record, prompt, "In Stock", domain="enterprise")
        self.assertEqual(v21_protocol.validate_program_job(
            v21_protocol.build_generation_job(record, prompt, "In Stock", domain="web")),
            {"status": "skipped", "answer": None})

    def test_web_full_set_applies_only_abstention_choice(self):
        """Exercise the inherited stage scorer with both kinds of selected row."""
        with stages._private_runner("v21") as runner:
            paths = stages._paths("v21", self.paths["source"], self.paths["v21"],
                                  v11=self.paths["v11"], v13=self.paths["v13"], v17=self.paths["v17"])
            stages._bind_abstention_inputs(runner, "v21", paths)
            engine = runner.engine
            groups = {"abs": "abstention", "normal": "normal_control"}
            records = {qid: {"question_id": qid, "response_parsed_boxed": "old_" + qid,
                             "response_raw": "\\boxed{old_" + qid + "}",
                             "score_bool": False, "is_unknown": False} for qid in groups}
            prompts = {qid: {"is_abstention_problem": qid == "abs"} for qid in groups}
            predictions = {qid: {"answer": "old_" + qid, "score_bool": False} for qid in groups}
            jobs = {qid: {"question_id": qid, "input_sha256": qid, "skip_status": None} for qid in groups}
            context = SimpleNamespace(records=records, prompts=prompts, predictions=predictions,
                groups=groups, selected=list(groups), jobs=jobs, frozen_answers={"v6": {}, "v5": {}},
                method_hashes={}, identity={"selected": groups}, verify=lambda: None)

            async def phase_result(phase, inputs, phase_jobs, destination, fingerprint):
                self.assertEqual(set(inputs), {"web"})
                return {key: {"status": "proposal" if phase == "generation" else "selected",
                              "answer": "new_" + key[1]} for key in phase_jobs}

            fake_protocol = SimpleNamespace(build_selection_job=lambda source_job, answers, current, domain: {
                "question_id": source_job["question_id"], "input_sha256": source_job["input_sha256"],
                "skip_status": None})
            with patch.object(engine, "FrozenInput", return_value=context), \
                 patch.object(engine, "run_phase", side_effect=phase_result), \
                 patch.object(engine, "protocol", fake_protocol), \
                 patch.object(engine, "score_answer", return_value=(True, "fixture")), \
                 patch.object(engine, "print", Mock(), create=True):
                metrics = runner.run(output_dir=self.paths["v21"], domains=("web",),
                    sources={"web": self.paths["source"]}, baselines={"web": self.paths["v11"]},
                    controls_per_domain=168, expected_counts=stages.EXPECTED_COUNTS)
            rows = [json.loads(line) for line in (self.paths["v21"] / "predictions.jsonl").read_text().splitlines()]
            by_id = {row["question_id"]: row for row in rows}
            self.assertEqual(by_id["abs"]["answer"], "new_abs")
            self.assertEqual(by_id["normal"]["answer"], "old_normal")
            self.assertEqual(metrics["cohorts"]["web"]["full"]["final"]["correct"], 1)
            self.assertEqual(metrics["cohorts"]["web"]["normal_controls"]["final"]["correct"], 1)


if __name__ == "__main__":
    unittest.main()
