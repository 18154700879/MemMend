"""Read the saved 40,000-token Web B1 probe; no arguments or API calls."""
import json
from pathlib import Path

PROBE_TIME = "2026-09-16T161455_759987+0000_846781"
root = Path(__file__).resolve().parent
pattern = f"*_http_comparison_{PROBE_TIME}/report.json"
reports = sorted((root / "runs").glob(pattern))

if len(reports) != 1:
    raise SystemExit(
        "未找到唯一的诊断报告。请把此脚本放在远端项目根目录，"
        "与 runs 文件夹同级。"
    )

report_path = reports[0]
report = json.loads(report_path.read_text(encoding="utf-8"))
probes = [p for p in report["probes"] if p.get("name") == "b1_sdk_sse"]
if len(probes) != 1:
    raise SystemExit("报告中没有唯一的 b1_sdk_sse 结果。")

p = probes[0]
keys = (
    "status", "request_parameters", "finish_reason", "usage",
    "content_chars", "reasoning_chars", "first_content_seconds",
    "elapsed_seconds", "complete", "response_envelope_valid",
    "wire_request_matches_expected_json", "review_validation",
)
print("Report:", report_path)
print(json.dumps({k: p.get(k) for k in keys}, indent=2, ensure_ascii=False))

saved = report_path.parent / p.get(
    "final_content_file", "b1_sdk_sse.final_content.json"
)
if saved.is_file():
    value = json.loads(saved.read_text(encoding="utf-8"))
    text = value.get("final_content", "")
    print("Final content chars:", len(text))
    print("Final content HEAD:", text[:1000] or "<EMPTY>")
    print("Final content TAIL:", text[-1000:] or "<EMPTY>")
else:
    print("Final content file missing:", saved)
