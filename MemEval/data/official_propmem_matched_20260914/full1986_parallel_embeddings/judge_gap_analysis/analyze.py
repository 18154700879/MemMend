"""Read-only analysis of frozen official PropMem and A3/A16/A18 results.

Run with python3; writes only derived files beside this script. No model calls.
"""

import ast
import collections
import gzip
import hashlib
import json
import re
import statistics
from pathlib import Path


OUT = Path(__file__).resolve().parent
OFF = OUT.parent
REPO = OUT.parents[3]
OURS = REPO / "data/a18_reuse_a16_20260913/full1986"
PATHS = {
    "official": OFF / "official_propmem_results.json",
    "a3": OURS / "a3_raw_sessions_adjacent_results.json",
    "a16": OURS / "a16_source_list_review_results.json",
    "a18": OURS / "a18_a16_scope_review_results.json",
}
DIMS = ("judge_relevant", "judge_complete", "judge_accurate")
CASE_IDS = (
    "conv-26:154", "conv-41:179", "conv-26:13", "conv-41:26",
    "conv-49:49", "conv-30:7", "conv-41:58", "conv-26:29", "conv-26:42",
)


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def short(qid):
    return ":".join(qid.split(":")[:2])


def scores(row):
    return [row[d] for d in DIMS]


def answer_record(row):
    return {k: row.get(k) for k in (
        "predicted", "f1", *DIMS, "judge_explanation", "answer_diagnostics",
        "shared_baseline_result", "historical_anchor_reused",
    )}


def direction(value):
    return "up" if value > 1e-12 else "down" if value < -1e-12 else "tie"


data = {}
for name, path in PATHS.items():
    rows = read(path)["results"]
    data[name] = {r["question_id"]: r for r in rows}
    assert len(rows) == len(data[name]) == 1986
    assert all(r["answer_status"] == r["judge_status"] == "ok" for r in rows)
    assert all(r[d] in (0, 1) for r in rows for d in DIMS)
    assert set(data[name]) == set(data["official"])

raw_path = REPO / "data/locomo10.json"
raw = {sample["sample_id"]: sample for sample in read(raw_path)}
eval_paths = [root / "runtime_code/src/agents_memory/evaluation.py" for root in (OFF, OURS)]
assert digest(eval_paths[0]) == digest(eval_paths[1])
tree = ast.parse(eval_paths[0].read_text())
markers = next(ast.literal_eval(node.value) for node in tree.body
               if isinstance(node, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "REFUSAL_MARKERS" for t in node.targets))


def refusal(row):
    return any(marker in str(row["predicted"]).lower() for marker in markers)


def group_stats(qids, old="official", new="a18"):
    qids = list(qids)
    dims = {}
    for d in DIMS:
        before = sum(data[old][q][d] for q in qids)
        after = sum(data[new][q][d] for q in qids)
        dims[d] = {
            "official_passes" if old == "official" else "before_passes": before,
            "a18_passes" if new == "a18" else "after_passes": after,
            "pass_to_fail": sum(data[old][q][d] > data[new][q][d] for q in qids),
            "fail_to_pass": sum(data[old][q][d] < data[new][q][d] for q in qids),
            "net_passes": after - before,
        }
    net = sum(v["net_passes"] for v in dims.values())
    return {
        "n": len(qids), "dimensions": dims, "net_dimension_passes": net,
        "within_group_delta_pp": net / (len(qids) * 3) * 100 if qids else 0,
        "contribution_to_full_score_pp": net / (1986 * 3) * 100,
        "question_score_changes": dict(collections.Counter(
            direction(sum(scores(data[new][q])) - sum(scores(data[old][q]))) for q in qids)),
    }


paired = []
groups = {"category": collections.defaultdict(list), "conversation": collections.defaultdict(list)}
empty_cross = collections.defaultdict(list)
same = []
same_scores_differ = []
joint = collections.Counter()
coverage = collections.defaultdict(collections.Counter)
for qid, o in data["official"].items():
    a = data["a18"][qid]
    for name in data:
        assert all(data[name][qid][k] == o[k] for k in ("question", "ground_truth", "sample_id", "category"))
    sample = raw[o["sample_id"]]
    qa = sample["qa"][int(qid.split(":")[1])]
    assert qa["question"] == o["question"]
    refs = qa.get("evidence", [])
    required_sessions = sorted({f"session_{n}" for ref in refs for n in re.findall(r"D(\d+):", ref)})
    retrieved_sessions = a.get("answer_diagnostics", {}).get("raw_session_ids", [])
    missing = sorted(set(required_sessions) - set(retrieved_sessions))
    net = sum(scores(a)) - sum(scores(o))
    item = {
        "question_id": qid, "short_id": short(qid), "sample_id": o["sample_id"],
        "category": o["category_name"], "question": o["question"], "ground_truth": o["ground_truth"],
        "annotated_evidence": refs, "annotated_sessions_missing_from_a18_raw_session_ids": missing,
        "answers": {name: answer_record(rows[qid]) for name, rows in data.items()},
        "net_dimension_passes_a18_minus_official": net,
        "dimension_deltas": {d: a[d] - o[d] for d in DIMS},
        "f1_delta": a["f1"] - o["f1"], "same_answer": a["predicted"] == o["predicted"],
    }
    paired.append(item)
    groups["category"][o["category_name"]].append(qid)
    groups["conversation"][o["sample_id"]].append(qid)
    joint[f"judge_{direction(net)}__f1_{direction(item['f1_delta'])}"] += 1
    if item["same_answer"]:
        same.append(qid)
        if scores(o) != scores(a):
            same_scores_differ.append(qid)
    if not str(o["ground_truth"]).strip():
        empty_cross[f"official_refusal_{refusal(o)}__a18_refusal_{refusal(a)}"].append(qid)
        assert o["f1"] == int(refusal(o)) and a["f1"] == int(refusal(a))
    elif o["judge_complete"] == 1 and a["judge_complete"] == 0:
        for key in ("ALL", o["category_name"]):
            coverage[key]["n"] += 1
            coverage[key]["all_annotated_sessions_in_raw_list"] += bool(required_sessions) and not missing
            coverage[key]["some_annotated_sessions_missing"] += bool(missing)

metrics = {}
for name, rows in data.items():
    by_sample = collections.defaultdict(list)
    lengths = []
    for row in rows.values():
        by_sample[row["sample_id"]].append(row["f1"])
        if row["category_name"] != "Adversarial":
            lengths.append(len(re.findall(r"\w+", str(row["predicted"]))))
    metrics[name] = {
        "f1_macro_pct": statistics.mean(statistics.mean(v) for v in by_sample.values()) * 100,
        "f1_micro_pct": statistics.mean(r["f1"] for r in rows.values()) * 100,
        "judge_pct": sum(sum(scores(r)) for r in rows.values()) / (len(rows) * 3) * 100,
        "judge_dimensions_pct": {d: statistics.mean(r[d] for r in rows.values()) * 100 for d in DIMS},
        "non_adversarial_answer_words": {"mean": statistics.mean(lengths), "median": statistics.median(lengths)},
    }

summary = {
    "comparison": "A18 minus this run of official PropMem; no answers or grades changed",
    "inputs_sha256": {str(p.relative_to(REPO)): digest(p) for p in [*PATHS.values(), raw_path, *eval_paths]},
    "metrics": metrics, "all": group_stats(data["official"]),
    "by_expected_answer": {
        "empty": group_stats(q for q, r in data["official"].items() if not str(r["ground_truth"]).strip()),
        "nonempty": group_stats(q for q, r in data["official"].items() if str(r["ground_truth"]).strip()),
    },
    "empty_gold_auto_refusal_counts": {
        name: sum(not str(r["ground_truth"]).strip() and refusal(r) for r in rows.values())
        for name, rows in data.items()
    },
    "by_category": {k: group_stats(v) for k, v in groups["category"].items()},
    "by_conversation": {k: group_stats(v) for k, v in groups["conversation"].items()},
    "empty_gold_refusal_transitions": {k: group_stats(v) for k, v in empty_cross.items()},
    "nonempty_adversarial_ids": [q for q in groups["category"]["Adversarial"] if str(data["official"][q]["ground_truth"]).strip()],
    "identical_answers": {**group_stats(same), "different_grade_n": len(same_scores_differ), "different_grade_ids": same_scores_differ},
    "judge_f1_joint_changes": dict(joint),
    "nonempty_gold_completeness_regression_session_coverage": dict(coverage),
    "coverage_caution": "Gold evidence can include redundant or alternative turns. These are source-session coverage diagnostics, not a causal classification; review traces may use additional evidence.",
    "baseline_changes": {
        name + "_to_a18": {**group_stats(data[name], name, "a18"),
                           "changed_answers": sum(r["predicted"] != data["a18"][q]["predicted"] for q, r in data[name].items())}
        for name in ("a3", "a16")
    },
    "existing_paired_bootstrap": read(OFF / "paired_comparison.json")["comparisons"]["A18"],
}
assert summary["all"]["net_dimension_passes"] == -59
assert sum(v["net_dimension_passes"] for v in summary["by_category"].values()) == -59
assert summary["by_expected_answer"]["empty"]["net_dimension_passes"] == -61
assert summary["by_expected_answer"]["nonempty"]["net_dimension_passes"] == 2
write(OUT / "summary.json", summary)
write(OUT / "paired_questions.json", paired)

# Preserve actual source evidence and Reader traces for each discussed case.
cases = {item["short_id"]: dict(item, reader_traces=[]) for item in paired if item["short_id"] in CASE_IDS}
assert len(cases) == len(CASE_IDS)
for sid, case in cases.items():
    conversation = raw[case["sample_id"]]["conversation"]
    evidence = []
    context = {}
    for session, turns in conversation.items():
        if not isinstance(turns, list):
            continue
        for index, turn in enumerate(turns):
            if turn["dia_id"] in case["annotated_evidence"]:
                evidence.append({"session": session, "timestamp": conversation.get(session + "_date_time"), **turn})
                for neighbor in turns[max(0, index - 2):index + 3]:
                    context[neighbor["dia_id"]] = {"session": session, "timestamp": conversation.get(session + "_date_time"), **neighbor}
    case["raw_evidence"] = evidence
    case["raw_evidence_with_neighbors"] = list(context.values())

for label, root in (("official", OFF), ("a18", OURS)):
    for path in sorted((root / "reader_traces").glob("*.json.gz")):
        trace = json.loads(gzip.decompress(path.read_bytes()))
        sid = short(trace.get("metadata", {}).get("question_id", ""))
        if sid not in cases:
            continue
        case = cases[sid]
        body = trace["response"]["choices"][0]["message"]["content"]
        parsed = json.loads(body)
        messages = trace["request"]["messages"]
        prompt = "\n\n".join(str(m.get("content", "")) for m in messages)
        stem = label + "_" + trace["metadata"].get("variant", "reader")
        case_dir = OUT / "cases" / sid.replace(":", "_")
        case_dir.mkdir(parents=True, exist_ok=True)
        prompt_path = case_dir / (stem + ".txt")
        assert not any(t["prompt_file"] == str(prompt_path.relative_to(OUT)) for t in case["reader_traces"])
        prompt_path.write_text(prompt + "\n\n--- CAPTURED READER RESPONSE ---\n" + body + "\n")
        case["reader_traces"].append({
            "system": label, "source_path": str(path.relative_to(REPO)), "source_sha256": digest(path),
            "metadata": trace["metadata"], "request_model": trace["request"]["model"],
            "response_model": trace["response"].get("model"), "reader_output": parsed,
            "answer_matches_final_result": str(parsed.get("answer")) == str(case["answers"][label]["predicted"]),
            "prompt_chars": len(prompt), "prompt_file": str(prompt_path.relative_to(OUT)),
            "annotated_raw_turn_verbatim_in_prompt": {turn["dia_id"]: turn["text"] in prompt for turn in case["raw_evidence"]},
        })
for sid, case in cases.items():
    for label in ("official", "a18"):
        assert any(t["system"] == label and t["answer_matches_final_result"] for t in case["reader_traces"]), (sid, label)
    write(OUT / "cases" / sid.replace(":", "_") / "case.json", case)
write(OUT / "case_index.json", {sid: str((Path("cases") / sid.replace(":", "_") / "case.json")) for sid in CASE_IDS})
print(json.dumps({"n_pairs": len(paired), "n_cases": len(cases), "net_dimension_passes": -59,
                  "judge_delta_pp": summary["all"]["within_group_delta_pp"],
                  "written_to": str(OUT)}, ensure_ascii=False))
