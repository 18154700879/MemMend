"""Generic generation identity checks over real v5/v6 offline SDK fixtures."""
from __future__ import annotations

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import re
import unittest
from unittest.mock import patch

from evaluation.enterprise_generation_snapshot import GenerationSnapshot, MultiGenerationSnapshot
from evaluation.prompt_checkpoints import payload_sha256
from memory_modules import enterprise_blind_reader_v5 as v5_protocol
from memory_modules import enterprise_facts_reader_v6 as v6_protocol
import run_enterprise_blind_reader as v5_runner
from run_enterprise_facts_reader import engine as v6_runner
from tests import test_enterprise_pilot_runner as base
from tests.test_enterprise_blind_runner import response


class GenerationSnapshotTest(unittest.TestCase):
    def setUp(self):
        self.fixture = base.EnterprisePilotIntegrationTest()
        self.fixture.setUp()
        self.addCleanup(self.fixture.doCleanups)
        ids = ("changed", "same", "need", "incomplete", "empty")
        self.fixture.prompts = [self.fixture.prompt(qid) for qid in ids]
        self.fixture.prompts[-1]["memory_context"] = []
        self.fixture.records = [base.record(row, "In Stock" if row["question_id"] == "same" else "Out of Stock",
                                           row["question_id"] == "same") for row in self.fixture.prompts]
        self.fixture.save_source()
        self.source = self.fixture.source
        self.folders = {"v5": self.fixture.root / "generation_v5", "v6": self.fixture.root / "generation_v6"}
        self.metrics = {name: self.generate(name, folder) for name, folder in self.folders.items()}
        self.source_bytes = base.snapshot(self.source)
        self.member_bytes = {name: base.snapshot(folder) for name, folder in self.folders.items()}
        self.records = {row["question_id"]: row for row in self.fixture.records}
        self.prompts = {row["question_id"]: row for row in self.fixture.prompts}

    def generate(self, name, folder, records=None):
        runner = v5_runner if name == "v5" else v6_runner

        async def reply(request):
            qid = re.search(r"CASE_ID=([a-z]+)", json.dumps(json.loads(request.content)["messages"])).group(1)
            answer = ({"changed": "In Stock", "same": "In Stock", "need": "UNKNOWN"} if name == "v5" else
                      {"changed": "A different fixed answer", "same": "UNKNOWN", "need": "In Stock"}).get(qid, "In Stock")
            return response({"answer": answer}, done=qid != "incomplete")

        with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             patch.object(runner, "create_async_client", return_value=base.client_for(reply)):
            return runner.run_pilot(run_dir=self.source, output_dir=folder,
                selection={"fixture": tuple(self.fixture.records if records is None else records)})

    def specs(self):
        return {
            v5_protocol.METHOD: (self.folders["v5"], v5_protocol, v5_runner.METHOD_FILES,
                                 ("run_enterprise_blind_reader.py", "run_enterprise_blind_abs.py")),
            v6_protocol.METHOD: (self.folders["v6"], v6_protocol, v6_runner.METHOD_FILES,
                                 ("run_enterprise_facts_reader.py", "run_enterprise_facts_abs.py")),
        }

    def one(self, name):
        spec = self.specs()[v5_protocol.METHOD if name == "v5" else v6_protocol.METHOD]
        return GenerationSnapshot(spec[0], self.source, protocol=spec[1],
            required_method_files=spec[2], allowed_launchers=spec[3])

    def unchanged(self):
        self.assertEqual(base.snapshot(self.source), self.source_bytes)
        self.assertEqual({name: base.snapshot(folder) for name, folder in self.folders.items()}, self.member_bytes)

    def test_generic_protocols_validate_changed_unchanged_and_keep_failed_generations_unavailable(self):
        for name in ("v5", "v6"):
            with self.subTest(name=name), self.one(name) as snapshot:
                snapshot.validate_inputs(self.records, self.prompts, self.records)
                self.assertEqual(set(snapshot.reviews), set(self.records))
                self.assertEqual(snapshot.reviews["incomplete"]["status"], "review_failed")
                self.assertFalse(snapshot.reviews["incomplete"]["terminal"])
                self.assertEqual(snapshot.reviews["empty"]["status"], "no_saved_sources")
                self.assertEqual(snapshot.transport_cost, self.metrics[name]["transport"])
                self.assertFalse(snapshot.report["selection_uses_generation_grades"])
        self.unchanged()

    def test_multi_join_has_composite_identity_and_all_member_costs_without_reading_grades(self):
        accessed = []
        original = GenerationSnapshot._bytes

        def guarded(snapshot, relative):
            accessed.append(relative)
            self.assertNotIn("candidate_results", relative)
            self.assertNotIn("score_checkpoints", relative)
            return original(snapshot, relative)

        with patch.object(GenerationSnapshot, "_bytes", guarded), \
             MultiGenerationSnapshot(self.specs(), self.source) as joined:
            joined.validate_inputs(self.records, self.prompts, self.records)
            self.assertEqual(joined.directory, self.fixture.root)
            self.assertEqual(set(joined.member_directories), set(self.folders.values()))
            self.assertEqual(set(joined.reviews), set(self.records))
            self.assertEqual(set(joined.reviews["changed"]), {"members"})
            self.assertEqual(set(joined.reviews["changed"]["members"]), set(self.specs()))
            self.assertEqual(joined.report["kind"], "multi_generation_snapshot_v1")
            self.assertEqual(joined.fingerprint, payload_sha256(joined.identity))
            self.assertNotIn(joined.fingerprint, {member.fingerprint for member in joined.member_snapshots.values()})
            self.assertEqual(joined.transport_cost["requests_started"], 8)
            for method, member in joined.member_snapshots.items():
                self.assertEqual(joined.transport_cost["members"][method], member.transport_cost)
                relative = str(member.directory.relative_to(joined.directory) / "pilot_manifest.json")
                self.assertIn(relative, joined.file_hashes)
            first_fingerprint = joined.fingerprint
            self.assertTrue(accessed)
        with MultiGenerationSnapshot(dict(reversed(tuple(self.specs().items()))), self.source) as joined:
            self.assertEqual(joined.fingerprint, first_fingerprint)
        self.unchanged()

    def test_protocol_dependency_and_launcher_constraints_are_not_guessed(self):
        for kwargs in (
            {"protocol": v6_protocol, "required_method_files": v5_runner.METHOD_FILES,
             "allowed_launchers": ("run_enterprise_blind_reader.py",)},
            {"protocol": v5_protocol, "required_method_files": (*v5_runner.METHOD_FILES, "missing_method.py"),
             "allowed_launchers": ("run_enterprise_blind_reader.py",)},
            {"protocol": v5_protocol, "required_method_files": v5_runner.METHOD_FILES,
             "allowed_launchers": ("run_enterprise_facts_reader.py",)},
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(RuntimeError):
                with GenerationSnapshot(self.folders["v5"], self.source, **kwargs):
                    pass
        self.unchanged()

    def test_incomplete_manifest_checkpoint_or_source_changes_are_rejected(self):
        cases = (
            (self.folders["v5"] / "pilot_manifest.json", lambda value: value["invocations"][-1].update(outcome="interrupted")),
            (self.folders["v6"] / "review_checkpoints/changed/result.json", lambda value: value.update(input_sha256="wrong")),
            (self.source / "run_args.json", lambda value: value.update(temperature=0.2)),
        )
        for path, change in cases:
            raw = path.read_bytes()
            value = json.loads(raw)
            change(value)
            path.write_text(json.dumps(value))
            try:
                with self.subTest(path=path), self.assertRaises(RuntimeError):
                    with MultiGenerationSnapshot(self.specs(), self.source):
                        pass
            finally:
                path.write_bytes(raw)
        self.unchanged()

    def test_even_unchanged_candidate_requires_a_matching_complete_generator_final(self):
        path = self.folders["v5"] / "review_outputs.jsonl"
        original = path.read_bytes()
        rows = [json.loads(line) for line in original.splitlines()]
        row = next(row for row in rows if row["question_id"] == "same")
        self.assertEqual(row["review"]["status"], "unchanged_proposal")
        row["attempts"][0]["transport"]["done_marker"] = False
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        try:
            with self.one("v5") as snapshot:
                with self.assertRaisesRegex(RuntimeError, "matching complete final response"):
                    snapshot.validate_inputs(self.records, self.prompts, self.records)
        finally:
            path.write_bytes(original)
        self.unchanged()

    def test_different_member_cohort_or_gate_subset_is_rejected(self):
        subset_dir = self.fixture.root / "generation_v6_subset"
        self.generate("v6", subset_dir, self.fixture.records[:-1])
        specs = self.specs()
        spec = specs[v6_protocol.METHOD]
        specs[v6_protocol.METHOD] = (subset_dir, *spec[1:])
        with self.assertRaisesRegex(RuntimeError, "different cohorts"):
            with MultiGenerationSnapshot(specs, self.source):
                pass
        with MultiGenerationSnapshot(self.specs(), self.source) as snapshot:
            with self.assertRaisesRegex(RuntimeError, "match all generation members"):
                snapshot.validate_inputs(self.records, self.prompts, ["changed"])
        self.unchanged()

    def test_all_shared_locks_are_held_and_changed_member_files_are_detected(self):
        import fcntl
        with MultiGenerationSnapshot(self.specs(), self.source) as joined:
            for folder in self.folders.values():
                with (folder.parent / (folder.name + ".lock")).open("r") as lock:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            path = self.folders["v6"] / "aggregated_metrics.json"
            raw = path.read_bytes()
            path.write_bytes(raw + b"\n")
            try:
                with self.assertRaisesRegex(RuntimeError, "Generation inputs changed"):
                    joined.assert_unchanged()
            finally:
                path.write_bytes(raw)
        self.unchanged()


if __name__ == "__main__":
    unittest.main()
