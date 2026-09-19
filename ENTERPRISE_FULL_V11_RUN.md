# 全量 Enterprise v11：远端运行

入口 `run_enterprise_full_v11.py` 覆盖原始保存源的全部 **211 题（56 拒答类 + 155 普通题）**。原来的 `run_enterprise_premise_enrichment_v11.py` 是固定 80 题诊断入口，不能用来跑全量。

本入口复用保存的检索证据，依次执行 v5/v6 候选生成、v9/v10 比较、UNKNOWN 恢复和 v11 固定规则合并。每个阶段都是本次全量实验新生成的结果，不依赖本地旧 80 题输出，也不把开发成绩直接拼到全量里。

## 远端命令

在远端仓库根目录、原来能运行 Reader/Judge 的 conda 环境（此前为 `tool_rubrics`）执行。先把代码包放到当前目录：

```bash
tar -xzf enterprise_full_v11_update_20260918.tar.gz
sha256sum -c ENTERPRISE_FULL_V11_SHA256SUMS

export KEYS_FILE="$PWD/keys_pool/set_keys.sh"

python run_enterprise_full_v11.py \
  --source-run runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050 \
  --output-dir runs/enterprise_full_v11_20260918 \
  --expected-questions 211 \
  --dry-run
```

`KEYS_FILE` 指向远端原有凭证脚本；如果放在别处，改为该实际路径。预检不加载凭证、不调用模型、不新建运行目录。应看到 `selected_questions: 211`、`all_abs: 56`、`all_normal: 155`；v5/v6 各有 7 道 `no_saved_sources`，其余 204 题可请求 Reader。

正式运行：

```bash
set -o pipefail
python -u run_enterprise_full_v11.py \
  --source-run runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050 \
  --output-dir runs/enterprise_full_v11_20260918 \
  --expected-questions 211 \
  2>&1 | tee enterprise_full_v11_20260918.log
```

中断后使用相同命令和输出目录继续。已完成阶段原样保留，包括其中达到 token 上限或超时的失败；不会回头重跑导致下游引用失效。尚未完成的阶段沿用原检查点恢复逻辑：复用完整题目，继续未完成请求。全部完成后重复命令仅核验并返回，不重新调用 Reader 或 Judge。不要在阶段之间改动代码或源文件；不同方法必须使用新输出目录。

## 需要的文件

此次新增全量入口：[run_enterprise_full_v11.py](run_enterprise_full_v11.py)。模型协议继续使用已有文件：

- `memory_modules/enterprise_blind_reader_v5.py`
- `memory_modules/enterprise_facts_reader_v6.py`
- `memory_modules/enterprise_ui_facts.py`
- `memory_modules/enterprise_pairwise_gate_v9.py`
- `memory_modules/enterprise_multi_candidate_gate_v10.py`
- `memory_modules/enterprise_unknown_reader_v11.py`
- `memory_modules/enterprise_premise_enrichment_v11.py`

它们还依赖已有引擎、快照校验及评分代码。完整运行清单共 53 个 Python 文件，见 `analysis/enterprise_full_v11_runtime_files.txt`；代码包按此清单生成，同时附本说明和 SHA256 校验。同步整个代码包即可，不需要手工修改冻结的旧入口或模型提示词。包内不含凭证、数据集或历史实验输出。

远端源目录只需以下三个既有文件：

```text
per_question.jsonl
prompt_rows.jsonl
run_args.json
```

它们必须对应同一完整源实验。图片已嵌入保存消息，本入口不读取完整数据集，也不访问旧 trajectory 路径。默认数量检查会拒绝不满 211 题的部分导出。

## 参数与结果

沿用已验证方案的设置：thinking 显式开启、Reader 并发 4、450 秒截止、SSE 正常结束检查、每题每阶段一次请求、无自动连续重试。v5 上限 32768 tokens；v6/v9/v10/UNKNOWN 恢复上限 16384。模型、端点和 Judge 设置继承源实验 `run_args.json`，没有换模型。

这次是完整链路，仅 v5/v6 就最多有 204 × 2 次 Reader 请求，后续次数由完整候选及 UNKNOWN 数量决定。因此本地上次“7 次恢复、约 3 分钟”的增量成本不能作为全量耗时预期。

输出目录为 `runs/enterprise_full_v11_20260918/`：

| 文件 | 内容 |
| --- | --- |
| `aggregated_metrics.json` | 全 211 题、拒答类、普通类、各 category 得分；同时比较原始源与本次有效 v9；完整阶段成本 |
| `predictions.jsonl` | 每题最终组合答案、对应分数及来源 |
| `candidate_results.jsonl` | 每题相对本次 v9 的候选、得分变化和合并原因 |
| `full_manifest.json` | 方法、源文件、各完成阶段及最终产物的校验值 |
| `01_blind_v5/` 至 `05_unknown_v11/` | 每阶段请求、检查点、评分及缺证据记录 |

所有 211 题始终计入分母；无来源、无效或不完整输出按固定策略保留基线。分类标签只用于报表，不用于选择生成题目或模型提示。结果写入新目录，原始源答案和检索不被覆盖。

现有 80 题净增 4 题的成绩不能保证在其余普通题上重现，文本规则也不构成语义证据校验。全量入口已做本地离线预检和集成验证，正式全量模型成绩需要运行以上命令后取得。
