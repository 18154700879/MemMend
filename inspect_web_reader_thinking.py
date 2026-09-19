"""Print saved Web Reader thinking settings; no arguments, API calls, or writes."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SOURCE_NAME = "upstream_gateway_web_prefilter_top10_20260901_130444"
REVIEW_NAME = SOURCE_NAME + "_review_web_evidence_b1_sse_100k_20260917"
FIELDS = ("model", "reader_model", "reader_enable_thinking", "reader_disable_thinking",
          "enable_thinking", "chat_template_kwargs", "reasoning_effort", "reader_reasoning_effort")
REQUEST_FIELDS = ("model", "max_tokens", "stream", "chat_template_kwargs", "enable_thinking",
                  "reasoning_effort")


def selected_fields(value):
    return {key: value[key] for key in FIELDS if key in value}


def inspect(root):
    review = root / "runs" / REVIEW_NAME
    manifest = json.loads((review / "answer_review_manifest.json").read_text(encoding="utf-8"))
    identity = manifest["identity"]
    source = Path(manifest["source_run_dir"])
    if not source.is_dir():
        source = root / "runs" / SOURCE_NAME
    saved_bytes = (source / "run_args.json").read_bytes()
    saved = json.loads(saved_bytes)
    variants = Counter()
    skipped, mismatches = 0, 0
    for path in sorted((review / "review_checkpoints").glob("*/round_*/attempt_*.json")):
        event = json.loads(path.read_text(encoding="utf-8"))
        qid = event.get("question_id")
        if (event.get("run_fingerprint") != manifest["fingerprint"]
                or qid not in identity["selected_inputs"]
                or event.get("input_sha256") != identity["selected_inputs"][qid]):
            mismatches += 1
            continue
        parameters = event.get("request_parameters")
        if not isinstance(parameters, dict) or not parameters:
            skipped += 1
            continue
        row = {key: parameters[key] for key in REQUEST_FIELDS if key in parameters}
        variants[json.dumps(row, sort_keys=True, ensure_ascii=False)] += 1
    prior_probes = []
    pattern = SOURCE_NAME + "*no_thinking*/report.json"
    for path in sorted((root / "runs").glob(pattern))[-3:]:
        report = json.loads(path.read_text(encoding="utf-8"))
        prior_probes.append({
            "report_dir": path.parent.name, "created_at_utc": report.get("created_at_utc"),
            "probes": [{**{key: probe.get(key) for key in
                ("name", "status", "complete", "elapsed_seconds", "content_chars", "reasoning_chars",
                 "wire_request_matches_expected_json")},
                 "request_parameters": {key: probe.get("request_parameters", {})[key]
                    for key in REQUEST_FIELDS if key in (probe.get("request_parameters") or {})}}
                for probe in report.get("probes", [])],
        })
    return {
        "source_run_dir": str(source), "source_run_args": selected_fields(saved),
        "source_run_args_match_manifest": hashlib.sha256(saved_bytes).hexdigest()
            == identity.get("source_files", {}).get("run_args.json"),
        "source_thinking_field_present": "reader_enable_thinking" in saved,
        "sse_review_settings": selected_fields(identity["settings"]),
        "saved_attempt_request_variants": [dict(json.loads(row), attempts=count)
                                            for row, count in sorted(variants.items())],
        "attempts_without_request_parameters": skipped,
        "ignored_identity_mismatches": mismatches,
        "prior_no_thinking_probes_found": prior_probes,
        "notes": [
            "源码在 reader_enable_thinking=false 时发送 chat_template_kwargs.enable_thinking=false。",
            "reader_enable_thinking=true 时源码不显式发送 true；实际行为取决于服务端默认。",
            "原始 run_args 缺少该字段时，当前复核读取器默认按 true 处理，需进一步核对历史配置。",
            "检查点请求字段是客户端构造记录，不是抓包；显式关闭是否被服务端执行仍需响应验证。",
            "脚本不打印提示词、答案或凭证，不调用模型，不修改实验。",
        ],
    }


if __name__ == "__main__":
    try:
        print(json.dumps(inspect(ROOT), ensure_ascii=False, indent=2))
    except (OSError, ValueError, KeyError) as exc:
        raise SystemExit("读取失败（" + type(exc).__name__ + "）。请把此文件放在远端项目根目录。") from None
