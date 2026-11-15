"""Offline contracts for the isolated v13 wrapper, dependency binding and resume."""
from __future__ import annotations

import asyncio
from contextlib import redirect_stdout
import copy
import io
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

import run_abstention_v12 as frozen


def frozen_state():
    return (frozen.METHOD, frozen.LAUNCHER, frozen.protocol, frozen.FrozenInput, frozen.run_phase,
            frozen.transport, frozen.transport.MAX_BODY_BYTES, frozen.transport.build_reader_request,
            frozen.CONCURRENCY, frozen.MAX_TOKENS, frozen.REQUEST_TIMEOUT_SECONDS)


FROZEN_STATE = frozen_state()

import run_abstention_v13 as runner
from tests import test_enterprise_pilot_runner as fixtures
from tests.test_review_web_evidence import record


def paired_prompt(*, pair=True):
    prompt = fixtures.EnterprisePilotIntegrationTest.prompt("state_pair")
    url = "https://instance.test/item.do?sys_id=record0001"
    memory = [{"type": "text", "value": "## Support Analysis\nANALYSIS_SENTINEL"},
              {"type": "text", "value": "### Trajectory span 1: trace states 0-" + ("1" if pair else "0") + "\n"}]
    images = {}
    for position, value in enumerate(("Starting", "Complete") if pair else ("Starting",)):
        memory.append({"type": "text", "value": f"State {position} (step {position})\n- URL: {url}\n- Action: noop()\n- AXTree:\n"
            + f"RootWebArea 'Item form'\n\t[1] textbox 'State' value='{value}'\n\t[2] textbox 'Owner' value='Alice'\n"})
        image_path = f"/fixture/saved_{position}.png"
        memory.append({"type": "image", "value": image_path})
        images[image_path] = "data:image/png;base64," + ("YmVmb3Jl" if position == 0 else "YWZ0ZXI=")
    prompt["memory_context"] = memory
    prompt["answer_gold"] = "GOLD_SENTINEL"
    prompt["messages"][1]["content"] = ([{"type": "text", "text": "### Memory context:\n"}]
        + [{"type": "text", "text": item["value"]} if item["type"] == "text" else
           {"type": "image_url", "image_url": {"url": images[item["value"]]}} for item in memory]
        + [{"type": "text", "text": "\n\n### Question to answer:\n" + prompt["question_text"]}])
    prompt["prompt_messages"] = copy.deepcopy(prompt["messages"])
    return prompt


def image_parts(messages):
    return [part for message in messages if isinstance(message["content"], list)
            for part in message["content"] if part.get("type") == "image_url"]


class V13WrapperTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.enterContext(patch.object(runner.engine, "create_async_client", side_effect=AssertionError("Model client forbidden")))
        self.enterContext(patch.object(runner.engine, "load_credentials", side_effect=AssertionError("Credential loading forbidden")))
        self.enterContext(patch.object(runner.engine, "score_prediction", side_effect=AssertionError("Judge forbidden")))

    def context(self):
        def initialize(context, *args, **kwargs):
            context.source, context.source_files, context.bound = self.root, {}, {}
            name = "memory_modules/abstention_evidence_v12.py"
            context.method_hashes = {name: runner.engine.file_sha256(runner.ROOT / name)}
            context.identity = {"fixture": "frozen-input"}
            context.groups = {"one": "abstention", "two": "normal_control"}
            context.selected = list(context.groups)
        with patch.object(runner._BaseFrozenInput, "__init__", initialize):
            return runner.FrozenInput("enterprise", "source", "baseline", None, {}, 12)

    def test_private_engine_preserves_v12_state_and_runtime_defaults(self):
        self.assertIsNot(runner.engine, frozen)
        self.assertEqual(frozen_state(), FROZEN_STATE)
        self.assertEqual(runner.engine.METHOD, runner.protocol.METHOD)
        self.assertNotEqual(runner.engine.METHOD, frozen.METHOD)
        self.assertEqual(runner.engine.LAUNCHER, "run_abstention_v13.py")
        self.assertIs(runner.engine.protocol, runner.protocol)
        self.assertIs(runner.engine.FrozenInput, runner.FrozenInput)
        self.assertIs(runner.engine.run_phase, runner.run_phase)
        self.assertEqual((runner.engine.CONCURRENCY, runner.engine.MAX_TOKENS,
                          runner.engine.REQUEST_TIMEOUT_SECONDS, runner.engine.MAX_RESPONSE_BYTES),
                         (8, 16384, 450, 32 * 1024 * 1024))
        self.assertEqual(runner.engine.DEFAULT_SOURCES, frozen.DEFAULT_SOURCES)
        self.assertEqual(runner.engine.DEFAULT_BASELINES, frozen.DEFAULT_BASELINES)

    def test_every_new_dependency_is_bound_and_verified_without_editing_old_files(self):
        context = self.context()
        expected = {name: runner.engine.file_sha256(runner.ROOT / name) for name in (
            "run_abstention_v12.py", "run_abstention_v13.py",
            "memory_modules/abstention_evidence_v13.py", "memory_modules/abstention_state_index.py")}
        self.assertEqual(context.identity["extension_method_sha256"], expected)
        self.assertEqual({name: context.method_hashes[name] for name in expected}, expected)
        self.assertIn("memory_modules/abstention_evidence_v12.py", context.method_hashes)
        context.verify()
        real_digest = runner.engine.file_sha256
        for changed in expected:
            with self.subTest(changed=changed):
                def changed_digest(path):
                    return "0" * 64 if Path(path) == runner.ROOT / changed else real_digest(path)
                with patch.object(runner.engine, "file_sha256", side_effect=changed_digest):
                    with self.assertRaisesRegex(RuntimeError, "Frozen method changed"):
                        context.verify()

    def test_dry_run_identity_includes_extension_files_and_creates_no_output(self):
        context, identities = self.context(), []
        original_hash = runner.engine.payload_sha256
        def capture(value):
            if isinstance(value, dict) and value.get("method") == runner.METHOD:
                identities.append(copy.deepcopy(value))
            return original_hash(value)
        output = self.root / "dry-run"
        with patch.object(runner.engine, "FrozenInput", return_value=context), \
             patch.object(runner.engine, "payload_sha256", side_effect=capture), redirect_stdout(io.StringIO()):
            plan = runner.run(output_dir=output, domains=("enterprise",), dry_run=True)
        self.assertEqual(len(identities), 1)
        identity = identities[0]
        self.assertTrue(set(runner.EXTENSION_METHOD_FILES).issubset(identity["method_sha256"]))
        self.assertEqual(identity["inputs"]["enterprise"]["extension_method_sha256"], context.identity["extension_method_sha256"])
        self.assertEqual(plan["run_fingerprint"], original_hash(identity))
        self.assertEqual(plan["model_requests"], 0)
        self.assertFalse(output.exists())

    def test_cli_forwards_full_enterprise_scope_and_bootstrapped_flag(self):
        args = [str(runner.ROOT / runner.LAUNCHER), "--output-dir", str(self.root / "run"),
                "--domains", "enterprise", "--controls-per-domain", "155"]
        for mode in ("--dry-run", "--bootstrapped"):
            with self.subTest(mode=mode), patch.object(sys, "argv", args + [mode]), \
                 patch.object(runner.engine, "bootstrap", side_effect=AssertionError("Unexpected bootstrap")), \
                 patch.object(runner.engine, "run", return_value={}) as run:
                runner.main()
                self.assertEqual(run.call_args.kwargs["domains"], ["enterprise"])
                self.assertEqual(run.call_args.kwargs["controls_per_domain"], 155)
                self.assertEqual(run.call_args.kwargs["dry_run"], mode == "--dry-run")
                self.assertEqual(set(run.call_args.kwargs["sources"]), {"enterprise"})

    def test_bootstrap_reenters_v13_and_preserves_arguments_without_executing_shell(self):
        keys = self.root / "existing keys.sh"
        keys.write_text(": # fixture only; never executed\n")
        args = ["--output-dir", str(self.root / "output with spaces"), "--domains", "enterprise", "--controls-per-domain", "155"]
        with patch.dict(runner.engine.os.environ, {"KEYS_FILE": str(keys)}), \
             patch.object(runner.engine.subprocess, "run", return_value=SimpleNamespace(returncode=7)) as launch:
            with self.assertRaises(SystemExit) as stop:
                runner.bootstrap(args)
        self.assertEqual(stop.exception.code, 7)
        command = launch.call_args.args[0]
        self.assertEqual(command[:2], ["bash", "-c"])
        self.assertEqual(command[4], str(keys))
        self.assertEqual(command[5], sys.executable)
        self.assertEqual(command[6], str(runner.ROOT / "run_abstention_v13.py"))
        self.assertEqual(command[7:], args)
        self.assertIn('exec "$2" "$3" --bootstrapped "${@:4}"', command[2])

    def test_generation_hook_only_copies_result_status_and_answer_for_every_return(self):
        template = {("enterprise", "q"): {"messages": [{"role": "user", "content": "saved evidence"}], "input_sha256": "stable"}}
        result = {("enterprise", "q"): {"status": "proposal", "answer": "new bounded answer", "score_bool": True}}
        observed = copy.deepcopy(result)
        with patch.object(runner, "_base_run_phase", new=AsyncMock(return_value=result)) as phase:
            for execution in ("fresh", "resumed"):
                with self.subTest(execution=execution):
                    jobs = copy.deepcopy(template)
                    returned = asyncio.run(runner.run_phase("generation", {}, jobs, self.root, "fingerprint"))
                    self.assertEqual(returned, observed)
                    self.assertEqual(jobs["enterprise", "q"].pop("v13_generation_result"),
                                     {"status": "proposal", "answer": "new bounded answer"})
                    self.assertEqual(jobs, template)
            jobs = copy.deepcopy(template)
            asyncio.run(runner.run_phase("selection", {}, jobs, self.root, "fingerprint"))
            self.assertEqual(jobs, template)
            self.assertEqual(phase.await_count, 3)
        self.assertEqual(result, observed)

    def test_real_cached_phase_populates_hook_without_parser_or_model_call(self):
        key = "enterprise", "cached"
        job = {"question_id": key[1], "input_sha256": "saved-input", "messages": []}
        saved = {"run_fingerprint": "saved-run", "input_sha256": job["input_sha256"],
                 "question_id": key[1], "domain": key[0], "phase": "generation", "status": "proposal", "answer": "cached answer"}
        path = self.root / "generation" / key[0] / key[1] / "result.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(saved))
        before = path.read_bytes()
        jobs = {key: copy.deepcopy(job)}
        with patch.object(runner.protocol, "parse_generation", side_effect=AssertionError("Cached output reparsed")), redirect_stdout(io.StringIO()):
            returned = asyncio.run(runner.run_phase("generation", {key[0]: SimpleNamespace(domain=key[0])},
                                                    jobs, self.root, "saved-run"))
        self.assertEqual(returned[key], saved)
        self.assertEqual(jobs[key]["v13_generation_result"], {"status": "proposal", "answer": "cached answer"})
        self.assertEqual(path.read_bytes(), before)
        self.assertEqual(list(path.parent.glob("attempt_*.json")), [])


class V13ProtocolTest(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("Network forbidden")))

    def job(self, *, pair=True):
        prompt = paired_prompt(pair=pair)
        original = record(prompt, "ORIGINAL_ANSWER_SENTINEL", True)
        job = runner.protocol.build_generation_job(original, prompt, "V11_CURRENT_SENTINEL", domain="enterprise")
        return original, prompt, job

    def test_generation_retains_original_images_but_excludes_current_answers_and_grades(self):
        original, prompt, job = self.job()
        self.assertIsNone(job["skip_status"])
        self.assertEqual(job["comparison_coverage"]["pairs_emitted"], 1)
        self.assertEqual(image_parts(job["messages"]), image_parts(prompt["messages"]))
        self.assertEqual(len(image_parts(job["messages"])), 2)
        before = copy.deepcopy((original, prompt))
        body = json.dumps(job["messages"])
        for forbidden in ("V11_CURRENT_SENTINEL", "ORIGINAL_ANSWER_SENTINEL", "GOLD_SENTINEL",
                          "NESTED_GOLD_SENTINEL", "ANALYSIS_SENTINEL", "LABEL_SENTINEL",
                          '"score_bool"', '"is_abstention_problem"'):
            self.assertNotIn(forbidden, body)
        self.assertIn("changed_values_of_retained_fields", body)
        self.assertIn("Starting", body)
        self.assertIn("Complete", body)
        changed = runner.protocol.build_generation_job(original, prompt, "OTHER_CURRENT_SENTINEL", domain="enterprise")
        self.assertEqual(changed["messages"], job["messages"])
        self.assertEqual((original, prompt), before)
        original.update(score_bool=False, answer_gold="CHANGED_GOLD", category="CHANGED_CATEGORY")
        prompt.update(answer_gold="CHANGED_GOLD", category="CHANGED_CATEGORY", is_abstention_problem=True)
        prompt["question_item"]["answer"] = "CHANGED_NESTED_GOLD"
        regraded = runner.protocol.build_generation_job(original, prompt, "V11_CURRENT_SENTINEL", domain="enterprise")
        self.assertEqual(regraded["messages"], job["messages"])
        self.assertEqual(regraded["input_sha256"], job["input_sha256"])

    def test_selector_only_compares_current_with_the_verified_new_proposal(self):
        _, _, job = self.job()
        job["v13_generation_result"] = {"status": "proposal", "answer": "NEW_PROPOSAL_SENTINEL"}
        pool = ["V11_CURRENT_SENTINEL", "ORIGINAL_ANSWER_SENTINEL", "V6_ANSWER_SENTINEL",
                "V5_ANSWER_SENTINEL", "NEW_PROPOSAL_SENTINEL"]
        before = copy.deepcopy(job)
        gate = runner.protocol.build_selection_job(job, pool, "V11_CURRENT_SENTINEL", domain="enterprise")
        self.assertEqual(set(gate["gate_answers"].values()), {"V11_CURRENT_SENTINEL", "NEW_PROPOSAL_SENTINEL"})
        self.assertEqual(image_parts(gate["messages"]), image_parts(job["messages"]))
        for forbidden in pool[1:4]:
            self.assertNotIn(forbidden, json.dumps(gate["messages"]))
        label = next(key for key, value in gate["gate_answers"].items() if value == "NEW_PROPOSAL_SENTINEL")
        self.assertEqual(runner.protocol.parse_selection("\\boxed{" + label + "}", gate)["answer"], "NEW_PROPOSAL_SENTINEL")
        self.assertEqual(job, before)
        with self.assertRaisesRegex(ValueError, "not_in_verified_pool"):
            runner.protocol.build_selection_job(job, pool[:-1], "V11_CURRENT_SENTINEL", domain="enterprise")
        del job["v13_generation_result"]
        with self.assertRaisesRegex(ValueError, "missing_frozen_generation_result"):
            runner.protocol.build_selection_job(job, pool, "V11_CURRENT_SENTINEL", domain="enterprise")

    def test_missing_comparison_or_proposal_skips_without_reopening_old_candidates(self):
        _, _, absent = self.job(pair=False)
        self.assertEqual(absent["skip_status"], "no_reliable_same_object_comparison")
        self.assertEqual(absent["messages"], [])
        for status in ("kept", "insufficient", "invalid", "failed", "skipped"):
            with self.subTest(status=status):
                _, _, job = self.job()
                job["v13_generation_result"] = {"status": status, "answer": "UNACCEPTED_TEXT"}
                gate = runner.protocol.build_selection_job(job,
                    ["V11_CURRENT_SENTINEL", "OLDER_CANDIDATE"], "V11_CURRENT_SENTINEL", domain="enterprise")
                self.assertTrue(gate["skip_status"])
                self.assertEqual(gate["messages"], [])
                self.assertEqual(list(gate["gate_answers"].values()), ["V11_CURRENT_SENTINEL"])
        _, _, job = self.job()
        for invalid in ("KEEP_CURRENT", "ANSWER_1", "UNRESOLVED"):
            self.assertEqual(runner.protocol.parse_generation("\\boxed{" + invalid + "}", job)["status"], "invalid")
        self.assertEqual(runner.protocol.parse_generation(r"\boxed{UNKNOWN}", job)["status"], "insufficient")


if __name__ == "__main__":
    unittest.main()
