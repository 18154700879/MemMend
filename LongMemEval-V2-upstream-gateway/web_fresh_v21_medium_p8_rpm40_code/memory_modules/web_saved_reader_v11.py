"""Web adaptation of the frozen five-stage saved-evidence Reader recipe.

Keep packet construction, answer parsing, candidate selection and premise guards
unchanged. Only the application-domain wording and protocol identities change.
Every module is private to its pipeline instance; Enterprise globals stay intact.
"""
from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _private(stem):
    spec = importlib.util.spec_from_file_location(
        "memory_modules._web_full_" + stem, ROOT / "memory_modules" / (stem + ".py"))
    if spec is None or spec.loader is None:
        raise RuntimeError("Missing frozen Reader protocol: " + stem)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.METHOD = module.METHOD.replace("enterprise_", "web_", 1)
    module.INSTRUCTIONS = module.INSTRUCTIONS.replace("ServiceNow", "Web application")
    return module


def make_protocols():
    blind = _private("enterprise_blind_reader_v5")
    facts = _private("enterprise_facts_reader_v6")
    facts.base = blind
    facts.parse_assessment = blind.parse_assessment
    facts.validate_assessment = blind.validate_assessment

    validation = _private("enterprise_candidate_gate_v8")
    validation.generator = facts
    pairwise = _private("enterprise_pairwise_gate_v9")
    pairwise.base = validation

    multiple = _private("enterprise_multi_candidate_gate_v10")
    multiple.blind, multiple.facts = blind, facts
    multiple.validation_base = validation
    multiple.GENERATORS = {blind.METHOD: blind, facts.METHOD: facts}

    recovery = _private("enterprise_unknown_reader_v11")
    recovery.base = facts
    recovery.parse_assessment = facts.parse_assessment
    recovery.validate_assessment = facts.validate_assessment
    recovery.REFERENCE_SHA256 = None

    return {"v5": blind, "v6": facts, "v9": pairwise,
            "v10": multiple, "recovery": recovery}
