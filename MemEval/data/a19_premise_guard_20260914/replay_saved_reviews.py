"""Validate the final parser against the same captured canary responses, offline."""

import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_propmem_a19_reuse as runner
from agents_memory.propmem_premise import VERSION, review_answer

BASE = Path(__file__).resolve().parent
SOURCE = BASE / "canary24_v3"
OUT = BASE / f"canary24_v{VERSION}_replay"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


class NoNewModelCalls:
    def __init__(self):
        self.calls = 0
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.calls += 1
        raise AssertionError("This verification must use captured responses only")


def main():
    args = SimpleNamespace(
        source_dir=runner.DEFAULT_SOURCE, data_file=ROOT / "data/locomo10.json",
        question_ids_file=BASE / "canary24_ids.json", sample_size=None, sample_seed=20260914,
    )
    anchors, expected, systems, profile, provenance = runner.prepare(args)
    source_path = SOURCE / f"{runner.A19_NAME}_results.json"
    source = {r["question_id"]: r for r in json.loads(source_path.read_text())["results"]}
    assert set(source) == {r["question_id"] for r in anchors}
    caller = NoNewModelCalls()
    rows = []
    for anchor in anchors:
        qid = anchor["question_id"]
        saved = source[qid]["answer_diagnostics"]["premise_guard"]["rounds"]
        system = systems[anchor["sample_id"]]
        answer, diagnostic = review_answer(
            system, anchor["question"], anchor["predicted"],
            [system.raw_sessions[s] for s in anchor["answer_diagnostics"]["raw_session_ids"]],
            caller, profile.reader_model, profile.answer, prior_rounds=saved,
        )
        assert diagnostic["review_status"] != "request_error", qid
        if answer != anchor["predicted"]:
            # These known false-premise cases use the frozen local refusal rule.
            # A new nonempty-gold change would require a real Judge run instead.
            assert not str(anchor["ground_truth"]).strip() and answer == "None", qid
        rows.append(runner.score_result(anchor, answer, diagnostic))
    assert caller.calls == 0
    report = runner.summarize(anchors, rows, expected)
    changed = [r for r in rows if not r["judge_reused"]]
    assert len(rows) == 24 and len(changed) == 2
    assert report["judge_regressed"] == 0
    assert report["net_judge_dimension_passes"] == 5
    OUT.mkdir(exist_ok=True)
    save(OUT / f"{runner.A19_NAME}_results.json", {"mode": "captured_response_replay",
         "summary": report["candidate"], "results": rows})
    save(OUT / "comparison_summary.json", report)
    source_rounds = [t for r in source.values() for t in r["answer_diagnostics"]["premise_guard"]["rounds"]]
    save(OUT / "verification.json", {
        "mode": "offline replay of the same captured model responses, not a new sampled run",
        "protocol_version": VERSION, "source_results_sha256": sha(source_path),
        "anchor_provenance": provenance, "source_model_rounds": len(source_rounds),
        "source_models": sorted({t["model"] for t in source_rounds}),
        "replayed_rounds": report["review_rounds"], "new_model_calls": caller.calls,
        "new_judge_model_calls": 0, "n_pairs": 24,
        "changed_ids": [r["question_id"] for r in changed],
        "prompt_hash_validation": "all consumed requests matched captured prompt hashes",
        "implementation_sha256": {p: sha(ROOT / p) for p in runner.DEPENDENCIES},
    })
    print(json.dumps({"n_pairs": 24, "changed_answers": 2, "judge_improved": report["judge_improved"],
                      "judge_regressed": report["judge_regressed"],
                      "baseline_judge": report["baseline"]["failure_zero_judge_mean"],
                      "candidate_judge": report["candidate"]["failure_zero_judge_mean"],
                      "new_model_calls": 0, "output": str(OUT)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
