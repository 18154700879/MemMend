"""Independent point/denominator/cost reconstruction; no production analyzer import."""

import hashlib
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
AUDIT = ROOT / "artifacts/evimem_edit_blind_audit_v2_20261111"
SUMMARY = ROOT / "artifacts/evimem_edit_blind_factorial_v2_recovered_20261111/summary.json"
OUTPUT = Path(__file__).resolve().parent
ARMS = ("SOURCE_PATCH", "NO_SOURCE_PATCH", "SOURCE_REWRITE", "NO_SOURCE_REWRITE")
BASE = "AR_BASELINE"
files = {}
checks = 0


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    files[str(path)] = sha(path)
    return json.loads(path.read_text())


def require(ok):
    global checks
    checks += 1
    assert ok


def equal(a, b):
    require(a is b if a is None or b is None else math.isclose(a, b, abs_tol=1e-9))


def status(a):
    if a["factual_support"] == "unsupported" or a["answer_sufficiency"] == "insufficient":
        return "inadequate"
    if a["answer_sufficiency"] == "sufficient" and a["factual_support"] in {
        "supported", "no_factual_claim",
    }:
        return "adequate"
    return "uncertain"


report = read(SUMMARY)
require(report["status"] == "complete")
for name, expected in report["integrity"]["file_sha256"].items():
    require(sha(Path(name)) == expected)
sample = read(AUDIT / "sample.json")
selected = {row["case_id"]: row for row in sample["cases"]}
require(len(selected) == 250)
require(set(Counter(row["group_id"] for row in selected.values()).values()) == {25})
mappings = [json.loads(line) for line in (AUDIT / "private_mapping.jsonl").read_text().splitlines()]
files[str(AUDIT / "private_mapping.jsonl")] = sha(AUDIT / "private_mapping.jsonl")
require(Counter(m["pass_name"] for m in mappings) == {"primary": 250, "reverse": 50})
rows, schema_attempts = {}, Counter()
for mapping in mappings:
    checkpoint = read(AUDIT / "judge_checkpoints" / f"{mapping['packet_id']}.json")
    schema_attempts[checkpoint["schema_attempt"]] += 1
    key = (mapping["case_id"], mapping["pass_name"])
    require(key not in rows)
    a = {mapping["letter_to_arm"][r["label"]]: r for r in checkpoint["judgment"]["assessments"]}
    h = {arm: mapping["answer_sha256"][label] for label, arm in mapping["letter_to_arm"].items()}
    rows[key] = {"a": a, "h": h, "w": selected[mapping["case_id"]]["inverse_probability_weight"]}
primary = [row for (cid, passed), row in rows.items() if passed == "primary"]
equal(math.fsum(r["w"] for r in primary), 1986)
points, edits = {}, {}
for arm in ARMS:
    totals = {name: [0, 0, 0.0, 0.0] for name in report["estimates"]["endpoints"]}
    edited, edited_adequate = 0, 0
    for row in primary:
        before, after = status(row["a"][BASE]), status(row["a"][arm])
        changed = row["h"][BASE] != row["h"][arm]
        edited += changed
        edited_adequate += changed and before == "adequate"
        harmful = changed and before == "adequate" and after == "inadequate"
        repaired = changed and before == "inadequate" and after == "adequate"
        values = {
            "adequate": (after == "adequate", True),
            "changed_with_unsupported_new_claim": (changed and any(
                x["verdict"] == "unsupported" for x in row["a"][arm]["new_or_changed_claims"]
            ), True),
            "changed_adequate_to_inadequate": (harmful, True),
            "changed_inadequate_to_adequate": (repaired, True),
            "changed_adequate_to_inadequate_given_ar_adequate": (harmful, before == "adequate"),
            "changed_inadequate_to_adequate_given_ar_inadequate": (repaired, before == "inadequate"),
        }
        for name, (numerator, denominator) in values.items():
            for index, value in enumerate((numerator, denominator,
                                           row["w"] * numerator, row["w"] * denominator)):
                totals[name][index] += value
    edits[arm] = {"text_changed": edited, "ar_adequate_and_changed": edited_adequate}
    points[arm] = {}
    for name, (rn, rd, wn, wd) in totals.items():
        expected = report["estimates"]["endpoints"][name]["arms"][arm]
        for field, actual in zip(("raw_numerator", "raw_denominator", "weighted_numerator",
                                  "weighted_denominator", "rate"),
                                 (rn, rd, wn, wd, wn / wd if wd else None)):
            equal(actual, expected[field])
        points[arm][name] = wn / wd if wd else None
for name, data in report["estimates"]["endpoints"].items():
    require(len(data["contrasts"]) == 7)
    for contrast in data["contrasts"].values():
        equal(100 * math.fsum(c * points[a][name] for a, c in contrast["coefficients"].items()),
              contrast["delta_pp"])
        require(contrast["valid_draws"] == 50000 and contrast["invalid_draws"] == 0)
same_pairs, agreements = 0, Counter()
for row in primary:
    for left, right in combinations((BASE, *ARMS), 2):
        if row["h"][left] == row["h"][right]:
            same_pairs += 1
            for field in ("factual_support", "answer_sufficiency"):
                agreements[field] += row["a"][left][field] == row["a"][right][field]
            agreements["adequacy"] += status(row["a"][left]) == status(row["a"][right])
require(same_pairs == 2320 and set(agreements.values()) == {2320})
reverse = {}
for arm in (BASE, *ARMS):
    counts = Counter()
    for (cid, passed), row in rows.items():
        if passed == "reverse":
            require(row["h"] == rows[(cid, "primary")]["h"])
            for field in ("factual_support", "answer_sufficiency"):
                counts[field] += row["a"][arm][field] == rows[(cid, "primary")]["a"][arm][field]
    reverse[arm] = dict(counts)
    expected = report["diagnostics"]["reverse_order_position_diagnostic"]["arms"][arm]
    require(expected["same_factual_support"] == counts["factual_support"])
    require(expected["same_answer_sufficiency"] == counts["answer_sufficiency"])
physical = [read(p) for p in sorted((AUDIT / "physical_traces").rglob("*.json"))]
require(len(physical) == 306 and all(r["status"] == "complete" for r in physical))
require(len({r["attempt_id"] for r in physical}) == 306)
require(all(r["usage"]["usage_complete"] for r in physical))
tokens = {field: sum(r["usage"][field] for r in physical)
          for field in ("input_tokens", "output_tokens", "reasoning_tokens")}
for field, actual in tokens.items():
    equal(actual, report["usage"]["physical_all_attempts"][field])
require(schema_attempts == {1: 295, 2: 5})
for name, expected in files.items():
    require(sha(Path(name)) == expected)
result = {"status": "independently_verified", "source_summary_sha256": sha(SUMMARY),
          "checks": checks, "primary_questions": 250, "reverse_diagnostics": 50,
          "ipw_population": 1986, "edits": edits, "points": points,
          "same_answer_pairs": same_pairs, "same_answer_agreements": dict(agreements),
          "reverse_agreements_out_of_50": reverse, "physical_calls": 306,
          "physical_tokens": tokens, "schema_attempt_counts": dict(schema_attempts),
          "scope": "Reconstruct all point estimates, denominators, contrasts, consistency and physical costs from frozen records without importing a production analyzer. Original bootstrap intervals are preserved, not re-estimated or selected.",
          "files_sha256": files}
(OUTPUT / "independent_review.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps({key: result[key] for key in ("status", "checks", "edits", "physical_calls",
                                             "physical_tokens", "same_answer_pairs")}))
