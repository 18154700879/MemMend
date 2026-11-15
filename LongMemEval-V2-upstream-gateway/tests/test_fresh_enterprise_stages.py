"""Offline checks for fresh-run ancestry; no model or historical data calls."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
import sys
import tempfile
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from evaluation import fresh_enterprise_stages as adapter


def module(filename, **values):
    result = ModuleType(filename.removesuffix(".py"))
    result.__file__ = str(adapter.ROOT / filename)
    result.__dict__.update(values)
    return result


def fake_abstention(stage):
    engine = module("run_abstention_v12.py", DEFAULT_SOURCES={"enterprise": Path("HISTORICAL_SOURCE"), "web": Path("HISTORICAL_WEB")},
                    DEFAULT_BASELINES={"enterprise": Path("HISTORICAL_V11")},
                    CONCURRENCY=8, MAX_TOKENS=16384, REQUEST_TIMEOUT_SECONDS=450,
                    MAX_RESPONSE_BYTES=32 * 1024 * 1024)
    previous = module("run_abstention_v13.py", engine=engine)
    if stage in {"v17", "v21"}:
        previous = module("run_abstention_v17.py", _previous=previous, engine=engine,
                          DEFAULT_OVERLAY=Path("HISTORICAL_V13"))
    if stage == "v21":
        previous = module("run_abstention_v18.py", _previous=previous, engine=engine,
                          DEFAULT_OVERLAY=Path("HISTORICAL_V17"))
        for version in (19, 20, 21):
            previous = module(f"run_abstention_v{version}.py", _previous=previous, engine=engine)
    previous.run = Mock(return_value={"complete": True})
    return previous


class FreshStageTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(tempfile.TemporaryDirectory())
        self.root = Path(self.temp).resolve()
        self.paths = {name: self.root / name for name in ("source", "v11", "v13", "v17", "v21")}
        self.enterContext(patch("socket.socket.connect", side_effect=AssertionError("network forbidden")))

    def call(self, stage, **overrides):
        kwargs = dict(source=self.paths["source"], destination=self.paths[stage],
                      v11=self.paths["v11"], v13=self.paths["v13"], v17=self.paths["v17"], dry_run=True)
        kwargs.update(overrides)
        return adapter.run_stage(stage, **kwargs)

    @contextmanager
    def provide(self, runner):
        @contextmanager
        def load(stage):
            yield runner
        with patch.object(adapter, "_private_runner", load):
            yield runner

    def test_every_abstention_stage_uses_explicit_full_cohort_fresh_paths(self):
        for stage in ("v13", "v17", "v21"):
            with self.subTest(stage=stage), self.provide(fake_abstention(stage)) as runner:
                self.assertEqual(self.call(stage), {"complete": True})
                runner.run.assert_called_once_with(output_dir=self.paths[stage], domains=("enterprise",),
                    sources={"enterprise": self.paths["source"]}, baselines={"enterprise": self.paths["v11"]},
                    controls_per_domain=155, expected_counts={"enterprise": {"total": 211, "abstention": 56}}, dry_run=True)
                self.assertEqual(runner.engine.DEFAULT_SOURCES, {"enterprise": self.paths["source"]})
                self.assertEqual(runner.engine.DEFAULT_BASELINES, {"enterprise": self.paths["v11"]})
                overlays = {Path(item.__file__).name: item.DEFAULT_OVERLAY
                            for item in adapter._wrapper_modules(runner) if hasattr(item, "DEFAULT_OVERLAY")}
                expected = {} if stage == "v13" else {"run_abstention_v17.py": self.paths["v13"]}
                if stage == "v21":
                    expected["run_abstention_v18.py"] = self.paths["v17"]
                self.assertEqual(overlays, expected)

    def test_v11_requires_all_211_and_preserves_the_frozen_runtime(self):
        stages = {name: SimpleNamespace(engine=SimpleNamespace(CONCURRENCY=8, REQUEST_TIMEOUT_SECONDS=450,
                    MAX_TOKENS=131072 if name == "v5" else 16384,
                    MAX_RESPONSE_BYTES=(128 if name == "v5" else 32) * 1024 * 1024))
                  for name in ("v5", "v6", "v9", "v10", "recovery")}
        engine = SimpleNamespace(make_stages=Mock(return_value=stages))
        runner = SimpleNamespace(engine=engine, run_full=Mock(return_value={"fresh": True}))
        with self.provide(runner):
            self.assertEqual(self.call("v11"), {"fresh": True})
        runner.run_full.assert_called_once_with(source_run=self.paths["source"], output_dir=self.paths["v11"],
                                               expected_questions=211, dry_run=True)
        self.assertIs(engine.make_stages(), stages)
        stages["v6"].engine.CONCURRENCY = 4
        with self.assertRaisesRegex(ValueError, "runtime changed"):
            engine.make_stages()

    def test_omitted_ancestor_is_rejected_before_any_launcher_import(self):
        with patch.object(adapter, "_private_runner", side_effect=AssertionError("must not import")):
            for stage, missing in (("v13", "v11"), ("v17", "v13"), ("v21", "v17")):
                with self.subTest(stage=stage), self.assertRaisesRegex(ValueError, "explicit fresh"):
                    self.call(stage, **{missing: None})

    def test_output_and_all_required_inputs_must_be_disjoint(self):
        for first, second in (("destination", "source"), ("destination", "v17"), ("v11", "v13"), ("source", "v17")):
            with self.subTest(first=first, second=second):
                for child in (False, True):
                    target = self.paths[second] / "child" if child else self.paths[second]
                    with self.assertRaisesRegex(ValueError, "overlap"):
                        self.call("v21", **{first: target})

    def test_symlink_alias_does_not_bypass_overlap_check(self):
        self.paths["source"].mkdir()
        alias = self.root / "alias"
        alias.symlink_to(self.paths["source"], target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "overlap"):
            self.call("v21", destination=alias / "nested")

    def test_invalid_stage_or_dry_run_type_fails_without_import(self):
        with self.assertRaisesRegex(ValueError, "Stage must"):
            adapter.run_stage("old", source=self.paths["source"], destination=self.paths["v21"])
        with self.assertRaisesRegex(ValueError, "boolean"):
            self.call("v21", dry_run="true")

    def test_changed_overlay_chain_or_reader_budget_fails_closed(self):
        with self.provide(fake_abstention("v21")) as runner:
            runner._previous.DEFAULT_OVERLAY = Path("UNEXPECTED_HISTORICAL")
            with self.assertRaisesRegex(ValueError, "Unexpected historical overlay"):
                self.call("v21")
            runner.run.assert_not_called()
        with self.provide(fake_abstention("v17")) as runner:
            runner.engine.MAX_TOKENS = 32768
            with self.assertRaisesRegex(ValueError, "runtime changed"):
                self.call("v17")
            runner.run.assert_not_called()

    def test_real_private_import_rebinds_deep_v21_without_mutating_old_wrapper(self):
        import run_abstention_v21 as original
        old_engine, old_sources = original.engine, dict(original.engine.DEFAULT_SOURCES)
        old_overlays = {id(item): item.DEFAULT_OVERLAY for item in adapter._wrapper_modules(original)
                        if hasattr(item, "DEFAULT_OVERLAY")}
        before = {name: value for name, value in sys.modules.items() if name.startswith(adapter._PRIVATE_PREFIXES)}
        with adapter._private_runner("v21") as fresh:
            self.assertIsNot(fresh.engine, original.engine)
            paths = adapter._paths("v21", self.paths["source"], self.paths["v21"],
                                  v11=self.paths["v11"], v13=self.paths["v13"], v17=self.paths["v17"])
            adapter._bind_abstention_inputs(fresh, "v21", paths)
            self.assertEqual(fresh.engine.DEFAULT_SOURCES, {"enterprise": self.paths["source"]})
            self.assertEqual(fresh.engine.DEFAULT_BASELINES, {"enterprise": self.paths["v11"]})
            for item in adapter._wrapper_modules(fresh):
                if hasattr(item, "DEFAULT_OVERLAY"):
                    expected = self.paths["v13"] if Path(item.__file__).name == "run_abstention_v17.py" else self.paths["v17"]
                    self.assertEqual(item.DEFAULT_OVERLAY, expected)
            with self.assertRaisesRegex(ValueError, "sequentially"):
                with adapter._private_runner("v13"):
                    pass
        self.assertIs(original.engine, old_engine)
        self.assertEqual(original.engine.DEFAULT_SOURCES, old_sources)
        self.assertEqual({id(item): item.DEFAULT_OVERLAY for item in adapter._wrapper_modules(original)
                          if hasattr(item, "DEFAULT_OVERLAY")}, old_overlays)
        self.assertEqual({name: value for name, value in sys.modules.items() if name.startswith(adapter._PRIVATE_PREFIXES)}, before)

    def test_real_v11_stage_engines_stay_private_and_c8(self):
        import run_enterprise_full_v11_128k_c8 as original
        with adapter._private_runner("v11") as fresh:
            self.assertIsNot(fresh.engine, original.engine)
            actual = fresh.engine.make_stages()
            self.assertIs(adapter._check_full_runtime(actual), actual)
        self.assertEqual(original.engine.METHOD, "enterprise_full_saved_evidence_v11_v5_128k_c8")

    def test_private_registry_and_stage_lock_restore_after_exception(self):
        before = {name: value for name, value in sys.modules.items() if name.startswith(adapter._PRIVATE_PREFIXES)}
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with adapter._private_runner("v13"):
                raise RuntimeError("abort")
        self.assertEqual({name: value for name, value in sys.modules.items() if name.startswith(adapter._PRIVATE_PREFIXES)}, before)
        with adapter._private_runner("v13") as runner:
            self.assertEqual(runner.engine.CONCURRENCY, 8)


if __name__ == "__main__":
    unittest.main()
