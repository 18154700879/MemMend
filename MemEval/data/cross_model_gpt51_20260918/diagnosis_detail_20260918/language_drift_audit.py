"""Read-only audit of a fixed Spanish-marker screen; no model or network calls."""
import collections
import gzip
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
RUN = ROOT / "data/cross_model_gpt51_20260918/gpt51_none_r1"
GPT = RUN / "analysis/per_question_metrics.json"
MINI = ROOT / "data/mechanism_extension_20260916/final_analysis/per_question_metrics.json"
PATTERN = r"(?i)\b(?:porque|para|sus|su|ella|el|los|las|por|con|que|una|está|más|años|le|y)\b"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    gpt = json.loads(GPT.read_text())["Full_VAR"]
    mini = {r["question_id"]: r for r in json.loads(MINI.read_text())["P1"]}
    size = collections.Counter(r["sample_id"] for r in gpt)
    selected = [r for r in gpt if re.search(PATTERN, r["predicted"])]
    targets = {r["question_id"] for r in selected}
    traces = collections.defaultdict(list)
    for path in sorted((RUN / "reader_traces").glob("*.json.gz")):
        with gzip.open(path, "rt") as handle:
            prefix = handle.read(4096)
            match = re.search(r'"question_id"\s*:\s*"([^"]+)"', prefix)
            if not match or match.group(1) not in targets:
                continue
            record = json.loads(prefix + handle.read())
        question_id = record["metadata"]["question_id"]
        stage = record["metadata"]["stage"]
        messages = record["request"]["messages"]
        prompt = "\n".join(m["content"] for m in messages)
        raw = record["response"]["choices"][0]["message"]["content"]
        try:
            response_json = json.loads(raw)
        except (ValueError, TypeError):
            response_json = None
        traces[question_id].append({
            "path": str(path.relative_to(ROOT)), "sha256": sha(path),
            "stage": stage, "recorded_at": record["recorded_at"],
            "response_model": record["response"].get("model"),
            "response_content": raw, "response_json": response_json,
            "rsr_same_language_rule_present": "Answer in the SAME LANGUAGE as the question." in prompt if stage == "RSR" else None,
            "rsr_question_and_rules": prompt[prompt.rfind("\nQuestion:"):] if stage == "RSR" else None,
            "rsr_language_switch_keyword_hits": re.findall(r"Spanish|Español|translate|traduce", prompt, re.I) if stage == "RSR" else None,
        })
    cases = []
    for row in selected:
        question_id = row["question_id"]
        checkpoint = RUN / "stage_checkpoints/RSR" / (hashlib.sha256(question_id.encode()).hexdigest() + ".json")
        checkpoint_value = json.loads(checkpoint.read_text())["value"]
        old = mini[question_id]
        rsr_traces = [t for t in traces[question_id] if t["stage"] == "RSR"]
        matches = [t for t in rsr_traces if isinstance(t["response_json"], dict) and t["response_json"].get("answer") == checkpoint_value["answer"]]
        assert matches, question_id
        cases.append({
            "question_id": question_id, "sample_id": row["sample_id"], "category": row["category"],
            "question": row["question"], "reference": row["ground_truth"],
            "gpt51_answer": row["predicted"], "mini_answer": old["predicted"],
            "gpt51_f1": row["memeval_f1"], "mini_f1": old["memeval_f1"],
            "gpt51_judge_all_pass": row["judge_all_pass"], "mini_judge_all_pass": old["judge_all_pass"],
            "macro_delta_percentage_points": 100 * (row["memeval_f1"] - old["memeval_f1"]) / (10 * size[row["sample_id"]]),
            "rsr_answer": checkpoint_value["answer"], "final_equals_rsr_answer": row["predicted"] == checkpoint_value["answer"],
            "manual_reading": "Spanish or mixed English-Spanish response to an English question; manually confirmed for this screened set.",
            "original_rsr_trace_matches_checkpoint": True,
            "traces": sorted(traces[question_id], key=lambda t: t["recorded_at"]),
        })
    summary = {
        "count": len(cases),
        "gpt51_judge_all_pass": sum(c["gpt51_judge_all_pass"] == 1 for c in cases),
        "both_judge_all_pass": sum(c["gpt51_judge_all_pass"] == c["mini_judge_all_pass"] == 1 for c in cases),
        "gpt51_f1_zero": sum(c["gpt51_f1"] == 0 for c in cases),
        "answerable_count": sum(bool(str(c["reference"]).strip()) for c in cases),
        "final_equals_rsr_answer": sum(c["final_equals_rsr_answer"] for c in cases),
        "macro_delta_percentage_points": sum(c["macro_delta_percentage_points"] for c in cases),
        "gpt51_mean_f1": sum(c["gpt51_f1"] for c in cases) / len(cases),
        "mini_mean_f1": sum(c["mini_f1"] for c in cases) / len(cases),
        "count_by_conversation": dict(collections.Counter(c["sample_id"] for c in cases)),
        "rsr_same_language_rule_present": sum(any(t["stage"] == "RSR" and t["rsr_same_language_rule_present"] for t in c["traces"]) for c in cases),
    }
    report = {
        "method": "Fixed lexical screen followed by manual reading of all 34 candidates; lower bound, not an exhaustive language classification. No new API calls or translated rescoring.",
        "pattern": PATTERN,
        "metric": "Frozen MemEval F1; ten-conversation macro delta uses each conversation's full original question denominator.",
        "interpretation": "Observed deficit on this subset, not the causal language-switch cost or an estimate that translation recovers every point. Some cases also have factual or completeness problems.",
        "sources": [{"path": str(p.relative_to(ROOT)), "sha256": sha(p)} for p in (GPT, MINI, Path(__file__))],
        "conversation_sizes": dict(size), "summary": summary, "cases": cases,
    }
    (OUT / "language_drift_audit.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
