"""Local annotation coverage and deterministic lexical-F1 example audit."""
import ast
import collections
import gzip
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUN = ROOT / "data/cross_model_gpt51_20260918/gpt51_none_r1"
PATHS = {
    "gpt51": RUN / "analysis/per_question_metrics.json",
    "mini": ROOT / "data/mechanism_extension_20260916/final_analysis/per_question_metrics.json",
    "dataset": ROOT / "data/locomo10.json",
    "navigation": ROOT / "data/a3_improvement_20260910/verified_navigation_replay.json",
    "metric_code": ROOT / "src/agents_memory/evaluation.py",
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lexical(answer, reference):
    words = re.findall(r"\w+", str(answer).lower())
    pred, truth = set(words), set(re.findall(r"\w+", str(reference).lower()))
    common = pred & truth
    precision = len(common) / len(pred) if pred else 0.0
    recall = len(common) / len(truth) if truth else 0.0
    return {
        "precision": precision, "recall": recall,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "regex_word_count": len(words), "unique_word_count": len(pred),
        "reference_unique_word_count": len(truth), "character_count": len(str(answer)),
        "shared_words": sorted(common), "prediction_only_words": sorted(pred - truth), "reference_only_words": sorted(truth - pred),
    }


def main():
    gpt = {r["question_id"]: r for r in json.loads(PATHS["gpt51"].read_text())["Full_VAR"]}
    mini = {r["question_id"]: r for r in json.loads(PATHS["mini"].read_text())["P1"]}
    assert gpt.keys() == mini.keys()
    dataset = {s["sample_id"]: s for s in json.loads(PATHS["dataset"].read_text())}
    navigation = json.loads(PATHS["navigation"].read_text())["questions"]
    tree = ast.parse(PATHS["metric_code"].read_text())
    markers = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "REFUSAL_MARKERS" for t in n.targets))
    checkpoints, checkpoint_paths = {}, {}
    for path in (RUN / "stage_checkpoints/RSR").glob("*.json"):
        data = json.loads(path.read_text())
        checkpoints[data["question_id"]] = data["value"]
        checkpoint_paths[data["question_id"]] = path
    rsr_false = {q for q, r in gpt.items() if not r["empty_reference"] and any(m in checkpoints[q]["answer"].lower() for m in markers)}
    only_gpt = {q for q, r in gpt.items() if not r["empty_reference"] and r["refusal"] and not mini[q]["refusal"]}
    intersection = rsr_false & only_gpt
    later_only = only_gpt - rsr_false
    lexical_population = [q for q, r in gpt.items() if r["category"] < 5 and r["judge_all_pass"] == mini[q]["judge_all_pass"] == 1 and r["memeval_f1"] < mini[q]["memeval_f1"] - 1e-12]
    selected = sorted(lexical_population, key=lambda q: hashlib.sha256(q.encode()).hexdigest())[:10]
    targets = rsr_false | only_gpt | set(selected)
    source_turns = {}
    for sample_id, sample in dataset.items():
        lookup = {}
        for session_id, turns in sample["conversation"].items():
            if not re.fullmatch(r"session_\d+", session_id):
                continue
            for turn_index, turn in enumerate(turns):
                if not isinstance(turn, dict) or not turn.get("dia_id"):
                    continue
                ref = turn["dia_id"]
                assert ref not in lookup
                lookup[ref] = {
                    "reference": ref, "session_id": session_id, "turn_index": turn_index,
                    "timestamp": sample["conversation"].get(session_id + "_date_time", ""),
                    "speaker": turn.get("speaker", ""), "text": turn.get("text", ""),
                }
        source_turns[sample_id] = lookup
    rsr_traces = collections.defaultdict(list)
    for path in sorted((RUN / "reader_traces").glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            prefix = handle.read(4096)
            match = re.search(r'"question_id"\s*:\s*"([^"]+)"', prefix)
            if not match or match.group(1) not in targets or not re.search(r'"stage"\s*:\s*"RSR"', prefix):
                continue
            record = json.loads(prefix + handle.read())
        qid = record["metadata"]["question_id"]
        raw = record["response"]["choices"][0]["message"]["content"]
        try:
            response = json.loads(raw)
        except ValueError:
            continue
        if response.get("answer") != checkpoints[qid]["answer"]:
            continue
        prompt = "\n".join(m["content"] for m in record["request"]["messages"])
        evidence = prompt.split("\n\n", 1)[1].rsplit("\n\nQuestion:", 1)[0]
        rsr_traces[qid].append({
            "path": str(path.relative_to(ROOT)), "sha256": file_sha(path), "prompt": prompt,
            "evidence_sha256_matches_checkpoint": hashlib.sha256(evidence.encode()).hexdigest() == checkpoints[qid]["diagnostics"]["evidence_sha256"],
        })
    rows = []
    for qid in sorted(targets):
        row, old = gpt[qid], mini[qid]
        sample_id, ordinal, qa_sha = qid.split(":")
        qa = dataset[sample_id]["qa"][int(ordinal)]
        assert digest(qa) == qa_sha
        assert qa["question"] == row["question"] == old["question"]
        assert str(qa.get("answer", "")) == str(row["ground_truth"]) == str(old["ground_truth"])
        session_ids = checkpoints[qid]["session_ids"]
        assert session_ids == navigation[qid]["selected_session_ids"]
        matching_traces = rsr_traces[qid]
        assert matching_traces and all(t["evidence_sha256_matches_checkpoint"] for t in matching_traces), qid
        prompt = matching_traces[0]["prompt"]
        resolved, unresolved, packed = [], [], []
        for ref in qa["evidence"]:
            found = re.findall(r"D\d+:\d+", ref)
            residue = re.sub(r"D\d+:\d+", "", ref).strip(" ;,\t\n")
            if not found or residue:
                unresolved.append({"raw": ref, "reason": "noncanonical_reference_syntax"})
                continue
            if len(found) > 1:
                packed.append(ref)
            for atom in found:
                if atom not in source_turns[sample_id]:
                    unresolved.append({"raw": atom, "reason": "turn_not_found"})
                    continue
                turn = dict(source_turns[sample_id][atom])
                turn["in_selected_session"] = turn["session_id"] in session_ids
                text = f'[turn={turn["turn_index"]} dia_id={atom}] {turn["speaker"]}:\n{turn["text"]}'
                turn["exact_coordinate_speaker_and_text_in_original_rsr_request"] = text in prompt
                assert turn["in_selected_session"] == turn["exact_coordinate_speaker_and_text_in_original_rsr_request"]
                resolved.append(turn)
        present = sum(t["in_selected_session"] for t in resolved)
        if not qa["evidence"]:
            coverage = "annotation_empty"
        elif unresolved:
            coverage = "annotation_unresolved"
        elif present == len(resolved):
            coverage = "all_annotated_turns_present"
        elif present:
            coverage = "some_annotated_turns_present"
        else:
            coverage = "no_annotated_turns_present"
        rows.append({
            "question_id": qid, "question": row["question"], "reference": row["ground_truth"], "category": row["category"],
            "gpt51_final_answer": row["predicted"], "mini_final_answer": old["predicted"], "rsr_answer": checkpoints[qid]["answer"],
            "gpt51_final_refusal": row["refusal"], "mini_final_refusal": old["refusal"],
            "rsr_false_refusal": qid in rsr_false, "only_gpt51_final_refusal": qid in only_gpt,
            "selected_session_ids": session_ids, "navigation_selection_matches_checkpoint": True,
            "annotation": qa["evidence"], "coverage": coverage, "resolved_turns": resolved,
            "unresolved_references": unresolved, "packed_reference_strings_split": packed,
            "traces": [{k: v for k, v in trace.items() if k != "prompt"} for trace in matching_traces],
            "rsr_checkpoint_sha256": file_sha(checkpoint_paths[qid]),
        })
    by_qid = {r["question_id"]: r for r in rows}
    cohorts = {"rsr_false_refusals": rsr_false, "only_gpt51_final_refusals": only_gpt, "intersection": intersection, "only_gpt51_final_refusal_after_rsr": later_only, "rsr_false_refusals_outside_only_gpt51_final": rsr_false - only_gpt}
    summary = {name: {"count": len(qids), "coverage": dict(collections.Counter(by_qid[q]["coverage"] for q in qids))} for name, qids in cohorts.items()}
    summary["rsr_false_refusals_outside_only_gpt51_final"]["final_refusal_pairs_gpt51_mini"] = dict(collections.Counter(f'{bool(gpt[q]["refusal"])}/{bool(mini[q]["refusal"])}' for q in rsr_false - only_gpt))
    sources = [{"path": str(path.relative_to(ROOT)), "sha256": file_sha(path)} for path in [*PATHS.values(), Path(__file__)]]
    report = {"method": "Pure local audit. Annotation refs resolved to actual source turns; packed refs split; malformed or missing refs and empty annotations are reported separately. Full coverage is not proof of sufficient evidence or a correct gold annotation.", "sources": sources, "summary": summary, "cohort_question_ids": {name: sorted(qids) for name, qids in cohorts.items()}, "questions": rows}
    (OUT / "refusal_annotation_coverage.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    examples = []
    for rank, qid in enumerate(selected, 1):
        row, old = gpt[qid], mini[qid]
        new_stats, old_stats = lexical(row["predicted"], row["ground_truth"]), lexical(old["predicted"], row["ground_truth"])
        assert abs(new_stats["f1"] - row["memeval_f1"]) < 1e-12
        assert abs(old_stats["f1"] - old["memeval_f1"]) < 1e-12
        examples.append({"rank": rank, **by_qid[qid], "gpt51_lexical": new_stats, "mini_lexical": old_stats, "reference_regex_word_count": len(re.findall(r"\w+", str(row["ground_truth"]))), "both_judge_all_pass": True})
    (OUT / "joint_judge_f1_examples.json").write_text(json.dumps({"selection_rule": "Categories 1–4, both Judge3/3, GPT51 MemEval F1 strictly lower than mini by more than 1e-12; sort sha256(qid), take first ten. No answer-length or example-quality filtering.", "candidate_count": len(lexical_population), "sources": sources, "metric": "lowercase regex \\w+ set overlap; no stemming/article deletion. Regex word counts are NOT tokenizer/API tokens. Prediction-only words are lexical mismatches, not automatically factual errors.", "examples": examples}, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("lexical_example_count", len(examples), "candidate_count", len(lexical_population))


if __name__ == "__main__":
    main()
