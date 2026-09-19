"""Reproduce local B1-Lite validation and deterministic grading; no API calls."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import run_web_b1_lite as lite
from evaluation.qa_eval_metrics import eval_from_spec, extract_boxed_answer
from memory_modules.answer_verification import build_source_catalog
from memory_modules.condition_evidence import build_index, resolve

SOURCE = ROOT.parent / "web_b1_lite_diagnostic_cases_20260917T095945_229329Z.json"
OUT = Path(__file__).resolve().parent
LOCAL_EVALUATORS = {"norm_phrase_set_match", "norm_phrase_set_match_ordered",
                    "mc_choice_match", "mc_choice_set_match"}


def main():
    content = SOURCE.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    data = json.loads(content)
    cases = data["cases"]
    by_id = {c["question_id"]: c for c in cases}
    validation_reproduced, citation_matches, local_grade_checks = 0, 0, 0
    mismatches, format_repairs = [], []
    status_counts = Counter()
    requests = []
    field_errors = Counter()
    for case in cases:
        qid, review = case["question_id"], case["review"]
        status_counts[review["status"]] += 1
        requests.extend(case["attempts"])
        evidence = case["saved_evidence"]
        catalog = build_source_catalog(evidence["memory_context"], haystack_ids=evidence["haystack_ids"],
            context_truncated=bool(evidence.get("memory_context_was_truncated")))
        index = build_index(catalog)
        if review.get("rounds"):
            event = next(e for e in case["attempts"] if e["status"] == "ok")
            try:
                proposal = lite.parse_assessment(event["response_raw"])
                actual = lite.validate_assessment(proposal, catalog, case["question"]["question_text"], index)
            except (ValueError, TypeError, RecursionError):
                actual = {"valid": False, "errors": ["invalid_review_json"]}
            expected = review["assessment_validation"]
            if (actual["valid"], sorted(actual["errors"])) != (expected["valid"], sorted(expected["errors"])):
                mismatches.append({"qid": qid, "kind": "validation", "expected": expected["errors"],
                                   "actual": actual["errors"]})
            else:
                validation_reproduced += 1
            field_errors.update(set(actual["errors"]))
            for citation in expected.get("citations", []):
                if resolve(citation["ref"], catalog, index) != citation:
                    mismatches.append({"qid": qid, "kind": "citation", "ref": citation["ref"]})
                else:
                    citation_matches += 1
        spec = case["question"]["eval_function"]
        if spec.split("|")[0] in LOCAL_EVALUATORS:
            for phase in ("before", "after"):
                answer = case[phase]
                score = bool(eval_from_spec(spec, answer["response_parsed_boxed"],
                                           case["question"]["answer_gold"])) and not answer["is_unknown"]
                local_grade_checks += 1
                if score != answer["score_bool"]:
                    mismatches.append({"qid": qid, "kind": "local_grade", "phase": phase})
        # These two cases were individually audited for unchanged False meaning.
        # This is a diagnostic counterfactual, not a production QID-based rule.
        if qid in {"63a1b94b", "abadf765"}:
            score = bool(eval_from_spec(spec, "False", case["question"]["answer_gold"]))
            format_repairs.append({"qid": qid, "original_new_answer": case["after"]["response_parsed_boxed"],
                                   "diagnostic_formatted_answer": "False", "deterministic_grade": score,
                                   "applied_to_experiment": False})
    request_groups = defaultdict(list)
    for event in requests:
        request_groups[event["status"]].append(event)
    request_stats = {status: {
        "count": len(items),
        "seconds": sum(e["duration_seconds"] for e in items),
        "known_completion_tokens": sum((e.get("usage") or {}).get("completion_tokens", 0) for e in items),
        "final_content_empty": sum((e.get("transport") or {}).get("content_chars") == 0 for e in items),
    } for status, items in request_groups.items()}
    total_seconds = sum(e["duration_seconds"] for e in requests)
    failed_seconds = sum(e["duration_seconds"] for e in requests if e["status"] != "ok")
    result = {
        "input_sha256": digest, "cases": len(cases), "statuses": dict(status_counts),
        "validation_rounds_reproduced": validation_reproduced,
        "citation_quotes_offsets_hashes_verified": citation_matches,
        "deterministic_grade_checks": local_grade_checks,
        "validation_error_question_counts": dict(field_errors),
        "mismatches": mismatches, "requests": request_stats,
        "total_request_seconds": total_seconds, "ideal_wall_seconds_at_concurrency_4": total_seconds / 4,
        "failed_request_seconds": failed_seconds, "failed_request_seconds_fraction": failed_seconds / total_seconds,
        "two_confirmed_format_counterfactuals": format_repairs,
        "format_counterfactual_correct_after": data["summary"]["correct_after"] + sum(r["deterministic_grade"] for r in format_repairs),
        "format_counterfactual_accuracy": (data["summary"]["correct_after"] + sum(r["deterministic_grade"] for r in format_repairs)) / len(cases),
        "llm_judge_calls": 0, "reader_calls": 0, "official_answers_or_scores_changed": False,
        "note": "Gold is used only for saved/local grading comparisons, not as source evidence. "
                "No LLM evaluator is executed. Format-only counterfactuals are not new model outcomes.",
    }
    assert SOURCE.read_bytes() == content
    assert not mismatches, mismatches
    (OUT / "checks.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("cases", "validation_rounds_reproduced",
        "citation_quotes_offsets_hashes_verified", "deterministic_grade_checks", "mismatches",
        "failed_request_seconds_fraction", "format_counterfactual_accuracy")}, indent=2))


if __name__ == "__main__":
    main()
