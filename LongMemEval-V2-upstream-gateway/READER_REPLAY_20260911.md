# Reader 空回复补跑与 sources_only 对照

新包：`semantic_top10_reader_replay_update_20260911.tar.gz`。
适用于已有数据、接口凭据和完成结果的远端项目。包内包含此前超时补丁的配套依赖，
本次新增 Reader 补跑、失败诊断和证据呈现对照；不含数据集、密钥、原始运行结果。

本次核心更新：

```text
evaluation/harness.py
evaluation/replay_reader.py
evaluation/analyze_evidence_results.py
run_reader_replay_foreground.sh
tests/test_reader_replay.py
tests/test_evidence_result_analysis.py
```

## 更新与输入检查

在没有正在使用该源码的评测进程时，进入远端项目根目录，激活原 Python 环境。
`python` 和脚本使用的 `python3` 应指向同一环境。没有新增第三方依赖。

```bash
tar -xzf /path/to/semantic_top10_reader_replay_update_20260911.tar.gz
sha256sum -c READER_REPLAY_UPDATE_SHA256SUMS
python -m unittest tests.test_reader_replay tests.test_evidence_result_analysis -q

# 替换为原来 211 题、132 题正确的实际目录
export RUN_DIR=/absolute/path/to/completed/evidence_first_run
export REPAIR_DIR="${RUN_DIR:?请先设置原运行目录}_reader_empty_repair_20260911"

python evaluation/replay_reader.py "$RUN_DIR" \
  --output-dir "$REPAIR_DIR" --selection empty --evidence-policy original \
  --concurrency 4 --dry-run
```

dry-run 不写文件、不调用模型、不加载凭据。它会核对结果与 prompt 的问题身份和证据一致性，
打印题数、实际读取的 Reader 名称和预算。这份 132/211 结果应显示 211 题中选择 25 题。
若不是这个数字，先核对 RUN_DIR。源目录必须含：

```text
per_question.jsonl
prompt_rows.jsonl
run_args.json
```

`prompt_rows.jsonl` 已保存发给 Reader 的完整 messages，包括图片 data URL；
脚本直接重用它们，不从本地路径重新加载截图，不重建检索，也不修改原运行。

可先用新版离线审计导出原来遗漏的模型配置和空回复题号：

```bash
python evaluation/analyze_evidence_results.py "$RUN_DIR" \
  --output evidence_result_audit_20260911_v2.json
```

该输出不含凭据、接口地址、原始 API 错误正文。旧结果未保存的失败原因仍会标成 unrecorded。
已有输出文件不会被覆盖，重复执行时使用新名字。

## 先补空回复

```bash
bash run_reader_replay_foreground.sh "$RUN_DIR" \
  --output-dir "$REPAIR_DIR" --selection empty --evidence-policy original \
  --concurrency 4
```

脚本沿用 `keys_pool/set_keys.sh`；如原来设置过 `KEYS_FILE`，继续使用原路径。
默认保留源 `run_args.json` 的 Reader、Judge、采样参数、thinking 设置和完成 token 预算。
上面只显式把并发设为 4。Reader 仍按现有逻辑对可重试错误重试，对 BadRequest 不重复同一请求。

每个输出的 `reader_diagnostics` 记录错误类型、HTTP 状态、finish reason、尝试次数及已知 usage。
`context_length_exceeded`、`bad_request`、`empty_response` 与普通请求失败分别记录。
空输出遇到 `finish_reason=length` 和上下文请求遭拒是两种不同问题；
在确认错误之前，不自动删证据、关闭 thinking、缩减预算或切换模型。

中断后使用完全相同的参数加 `--resume`：

```bash
bash run_reader_replay_foreground.sh "$RUN_DIR" \
  --output-dir "$REPAIR_DIR" --selection empty --evidence-policy original \
  --concurrency 4 --resume
```

已完成的非空输出（包括答错和 UNKNOWN）不会重采样；已完成的 Judge 评分不会重做。
此前仍为空的输出可以再次尝试，历史 attempt 文件保留。
选择依据仅是原结果是否空回复，不按正确性挑题；输出目录必须独立，首次启动时必须为空。

产物包括 `per_question.jsonl`、`aggregated_metrics.json`、`reader_outputs.jsonl`、
`reader_replay_manifest.json`、`reader_checkpoints/` 和 `score_checkpoints/`。
它是引用原运行的派生结果，不复制原来的大体积 prompt、run_args 或 query traces；
保留原 RUN_DIR，后续实验仍从原目录读取。

比较补跑前后，并导出失败诊断：

```bash
python evaluation/analyze_evidence_results.py "$REPAIR_DIR" \
  --baseline-run "$RUN_DIR" --output reader_empty_repair_audit_20260911.json
```

这个分数应注明“空回复补跑”，不能当成独立完整评测成绩。

## 验证 Agent 结论是否干扰 Reader

在空回复原因明确后，用同一源目录做两组完整 Reader 对照。两组都只运行 Reader/Judge，
省去再次检索的成本，但会产生相应的模型请求费用。

```bash
export CONTROL_DIR="${RUN_DIR:?}_reader_original_all_20260911"
export SOURCES_DIR="${RUN_DIR:?}_reader_sources_only_all_20260911"

bash run_reader_replay_foreground.sh "$RUN_DIR" \
  --output-dir "$CONTROL_DIR" --selection all --evidence-policy original --concurrency 4

bash run_reader_replay_foreground.sh "$RUN_DIR" \
  --output-dir "$SOURCES_DIR" --selection all --evidence-policy sources_only --concurrency 4

python evaluation/analyze_evidence_results.py "$SOURCES_DIR" \
  --baseline-run "$CONTROL_DIR" --include-cases \
  --output reader_sources_only_comparison_20260911.json
```

sources_only 只移除以下固定标题的 renderer 分析项：

```text
## Retrieval analysis to check against the source observations
```

保留所有原始 source observations、任务说明、动作、图片、题目和 system prompt。
没有该分析项的 prompt 原样传入；其全量对照的回答仍可能因采样而变化。
不按 question_id、类别、gold 或原评分改变 Reader 输入。
两组报告应同时展示正确率和空回复率；单次对照仍有采样波动。

如果要单独研究模型或预算，CLI 支持 `--reader-model`、`--max-completion-tokens`。
这些覆盖会记入 manifest，必须使用新的输出目录；做证据对照时两组参数应一致。

本地验证通过的是恢复、诊断、评分兼容和证据保留逻辑。尚未实测新版准确率，不能承诺达到 80%。
