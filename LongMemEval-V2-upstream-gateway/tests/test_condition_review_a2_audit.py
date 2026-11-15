"""Optional replay of the user's diagnostic export; never a new model/score run.

Set QUOTE_MISMATCH_CASES to the unmodified quote_mismatch_cases.json. The export
contains only cited saved sources and prior reviewer responses, not full prompts.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import unittest

from memory_modules import answer_conditions as frozen
from memory_modules.answer_conditions_v2 import (_properties, _same_subject, normative_question,
    parse_review, required_facets, validate_review)
from memory_modules.condition_evidence import build_index, lookup_evidence, resolve
from tests.condition_review_v2_fixtures import find_ref, source_catalog


EXPORT = Path(os.environ.get("QUOTE_MISMATCH_CASES", Path(__file__).resolve().parents[2] / "quote_mismatch_cases.json"))
EXPECTED_SHA256 = "26d46d1aa9077e3a3fb4d8a550ff5ab5293fe7e90421dca3901df39d1f670d88"


@unittest.skipUnless(EXPORT.is_file(), "Optional diagnostic export is not installed")
class ConditionV2ActualSourceAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        raw = EXPORT.read_bytes()
        if hashlib.sha256(raw).hexdigest() != EXPECTED_SHA256:
            raise AssertionError("This regression expects the audited, unmodified 16-case export")
        cls.cases = {case["question_id"]: case for case in json.loads(raw)["cases"]}

    def evidence(self, qid):
        case = self.cases[qid]
        source = source_catalog(*case["cited_original_sources"].values())
        source["warnings"] = case["catalog_warnings"]
        return case, source, build_index(source)

    def test_all_32_actual_responses_parse_and_frozen_final_errors_still_reproduce(self):
        rounds = 0
        for qid in self.cases:
            case, source, _ = self.evidence(qid)
            for response in case["rounds"]:
                self.assertEqual(parse_review(response["response_raw"]), response["proposal"])
                rounds += 1
            last = case["rounds"][-1]
            result = frozen.validate_review(last["proposal"], source, case["question"], case["original_answer"])
            self.assertEqual(result["errors"], last["validation"]["errors"], qid)
        self.assertEqual((len(self.cases), rounds), (16, 32))

    def test_every_reference_restores_the_exact_actual_source_slice(self):
        count = 0
        for qid in self.cases:
            _, source, index = self.evidence(qid)
            for sid, item in source["sources"].items():
                if item["kind"] == "state":
                    self.assertEqual(hashlib.sha256(item["observation"].encode()).hexdigest(), item["observation_sha256"])
            for ref in index["units"]:
                citation = resolve(ref, source, index)
                text = source["sources"][citation["source_id"]][citation["field"]]
                self.assertEqual(citation["quote"], text[citation["start"]:citation["end"]])
                self.assertTrue(citation["quote"].strip())
                count += 1
        self.assertGreater(count, 5000)

    def test_real_four_form_lookup_no_longer_starves_incident_and_hardware(self):
        _, source, index = self.evidence("679111c6")
        ids = ["6cd3cdc4:0", "13083bae:0", "1d1cac57:0", "054c4ed2:0"]
        aliases = [index["sources"][sid]["alias"] for sid in ids]
        result = lookup_evidence(aliases, source, index, question=self.cases["679111c6"]["question"])
        self.assertEqual([r["original_chars"] for r in result["results"]], [12800, 13481, 13248, 10997])
        self.assertTrue(all(r["returned_chars"] == 6000 and r["source_nonempty"] for r in result["results"]))
        self.assertTrue(all(r["truncated_for_budget"] for r in result["results"]))

    def test_actual_revision_responses_missing_answer_get_explicit_answer_error(self):
        count = 0
        for qid in ("18b91103", "ee5252a3"):
            case, source, index = self.evidence(qid)
            for response in case["rounds"]:
                old = response["proposal"]
                if old["decision"] != "REVISE" or "answer" in old:
                    continue
                value = {"decision": "REVISE", "reason": old["reason"], "checks": []}
                result = validate_review(value, source, case["question"], case["original_answer"], index)
                self.assertTrue(any(i["code"] == "invalid_answer_fields" and i["path"] == "/answer" for i in result["issues"]))
                count += 1
        self.assertEqual(count, 3)

    def test_real_enter_example_is_not_certified_from_range_filtered_row_count(self):
        case, source, index = self.evidence("fa504f5e")
        sid = "170f5570:8"
        default = find_ref(index, "searchbox 'Search'", sid=sid)
        value = {"decision": "KEEP", "reason": "Replay the old Enter-only assertion with valid source references.",
                 "checks": [{"id": cid, "status": "supported", "refs": [default], "reason": "Inspect the saved list search."}
                            for cid in required_facets(case["question"])]}
        for check in value["checks"]:
            if check["id"] == "search_comparator":
                check["refs"] = [find_ref(index, "sysparm_query", sid=sid, field="url")]
            if check["id"] == "search_results":
                check["refs"] = [find_ref(index, "Showing rows", sid=sid)]
        result = validate_review(value, source, case["question"], case["original_answer"], index)
        self.assertEqual(result["errors"], ["enter_does_not_resolve_observed_range_search"])

    def test_actual_nonadjacent_change_matches_record_and_workflow_rule_is_not_ui(self):
        case, source, _ = self.evidence("aa64a8bd")
        states = sorted(source["sources"].values(), key=lambda s: s["position"])
        self.assertEqual([s["position"] for s in states], [20, 47])
        self.assertTrue(_same_subject(*states))
        self.assertFalse(_same_subject(*reversed(states)))
        self.assertTrue(normative_question(self.cases["059974dd"]["question"]))

    def test_actual_duplicate_control_ids_do_not_transfer_problem_role_to_change(self):
        _, source, index = self.evidence("adddeaa5")
        change = resolve(find_ref(index, "[a538]", sid="6cd3cdc4:0"), source, index)
        problem = resolve(find_ref(index, "[a538]", sid="13083bae:0"), source, index)
        self.assertEqual(_properties([change], source, ("role",)), [])
        self.assertEqual(_properties([problem], source, ("role",))[0]["value"], "combobox")


if __name__ == "__main__":
    unittest.main()
