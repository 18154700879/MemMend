# Evidence-first 超时与输出恢复补丁

适用于已上传 `semantic_top10_evidence_first_update_20260910.tar.gz` 的运行。
新包名：`semantic_top10_evidence_first_timeout_hotfix_20260910.tar.gz`。
补丁没有新增第三方依赖，也没有实测新版准确率或远端超时率。

## 日志应如何理解

`attempt_timeout ... 1800.0s` 表示一次完整 Agent 检索确实用尽了 30 分钟；
`attempt=1/1` 表示这一题没有第二次检索机会。它不是单次 HTTP 请求的 timeout。
`missing_output_file` 表示此次运行没有写出约定的输出文件，不一定是模型没有生成内容。

旧父类先打印 `returning empty memory context`，随后 evidence-first 子类才执行候选证据回退。
因此那条旧日志不能证明 Reader 最终收到了空 memory；必须检查完成的 prompt checkpoint。
候选回退只说明还有来源可读，不证明这些来源足够相关或答案正确。

代码中还存在提示与工具不一致：SDK 的旧系统提示要求用 `apply_patch` 写文件，
但实际只提供 `shell`。若远端没有该命令，Agent 可能无法按提示保存输出。
这可以解释部分 missing-output 情况；没有具体题目的工具日志，不能断定所有超时都由它引起。

## 修复内容

- 仅 evidence-first 启用专门的检索系统提示和 `save_memory` 工具。发现有用来源就先保存；
  工具校验当前题轨迹、状态范围及 20-state 预算后原子写入，错误提交不会覆盖上一份有效输出。
- 如果没有输出文件，但最终回复是完整、合法的 JSON，可直接恢复；不从自由文本猜测字段。
  保存后发生 timeout 仍可读取证据，原 Agent 的失败状态保留在 summary 中。
- 最终日志明确记录 `evidence_first_agent`、`evidence_first_fallback` 或 `evidence_first_empty`，
  同时打印题号、memory 项数、源状态数与 Agent 状态。
- 增加只读诊断脚本，以及 4 并发、1200 秒/次、最多 2 次检索、HTTP 重试 1 次的恢复配置。
  两次检索的外层预算合计 2400 秒，准备和清理另计；不能理解为单题最多 20 分钟。
- 每次恢复在 `run_provenance.json` 的 invocation 中记录源码摘要，保留首次运行的源码身份。
  本次续跑包含补丁前后代码，应标明是恢复实验。

## 远端更新

先在原评测终端按一次 **Ctrl+C**，等待进程正常退出，再覆盖源码。
保留原来的整个 `RUN_DIR`。不要删除 manifest、checkpoint 或手工改动恢复指纹。

在远端项目根目录执行（压缩包路径按实际上传位置修改）：

```bash
tar -xzf /path/to/semantic_top10_evidence_first_timeout_hotfix_20260910.tar.gz
sha256sum -c EVIDENCE_FIRST_HOTFIX_SHA256SUMS
python -m unittest tests.test_evidence_first tests.test_complete_evidence tests.test_evidence_recovery -q
```

完整包包含匹配的运行依赖和说明；不含数据、密钥、运行结果及 `.git`。
相对上一份 v1 包，本次运行相关的文件为：

```text
memory_modules/memory_output.py
memory_modules/oai_agents_sdk.py
memory_modules/evidence_first.py
memory_modules/agentrunbook_c_v2.py
memory_modules/codex.py
evaluation/run_eval.py
evaluation/diagnose_evidence_run.py
run_evidence_first_recovery_foreground.sh
```

## 诊断并续跑

激活原 Python 环境；`python` 和 launcher 使用的 `python3` 应指向同一个环境。
设置实际运行目录后，先查看完成的 checkpoint：

```bash
export RUN_DIR=/absolute/path/to/current/evidence_first_run
python evaluation/diagnose_evidence_run.py "$RUN_DIR" --inspect-events

# 可选：保存不含题目、答案、原始工具日志的结构化统计
python evaluation/diagnose_evidence_run.py "$RUN_DIR" --json > "$RUN_DIR/retrieval_diagnosis.json"
```

诊断脚本也可单独上传并在原进程运行时执行，无需加载模型或调用接口。
读取到未完成 JSON 时会记为 unreadable/in-progress；没有 prompt checkpoint 的题不会被判定为最终空。

重点看 `completed_empty_question_ids` 和 `timeout_with_completed_memory`：
前者确实有完成但为空的 prompt，后者虽然 Agent 超时，最终 checkpoint 中仍有 memory。
`--inspect-events` 只汇总工具保存/命令缺失次数，不打印原始命令、环境或输出。

恢复同一轮 Enterprise，保留原模型、证据参数、问题范围、数据路径和 Reader/Judge 配置：

```bash
DOMAIN=enterprise RESUME=1 RUN_DIR="$RUN_DIR" \
PROMPT_WORKERS=4 RETRIEVAL_TIMEOUT_SECONDS=1200 \
RETRIEVAL_MAX_ATTEMPTS=2 RETRIEVAL_API_MAX_RETRIES=1 \
bash run_evidence_first_recovery_foreground.sh
```

若原来用了自定义 `DATA_ROOT`、`KEYS_FILE` 或其他环境参数，请继续使用原值。
恢复脚本的四项默认值允许环境变量覆盖；上面的命令显式固定了本次建议值。
只调整并发、timeout、检索 attempts 和 HTTP retries 不会改变恢复指纹；
不要同时改 model、max_turns 或 evidence 配置。

**正常续跑只重做未完成 checkpoint 的题。** 已完成的空 checkpoint 也会保留，
这份补丁不会自动补跑它们；诊断中若出现这些题，需要单独安排检索修复。
不要把删除整个运行目录当作重试方式。

## 验证记录

本地相关测试 **59/59 通过**，其中新增 14 项恢复测试，使用实际安装的 SDK FunctionTool
验证工具注册、原子保存和模拟 timeout。API/model 调用由测试替身提供，没有远端调用。
全套回归 **205 项，197 项通过**；另外 8 项与修改前相同，没有新增失败。
旧 v1 包与补丁的 CLI memory 配置也已按恢复规则比较，身份一致。
详细记录见 `evidence_first_recovery_validation_20260910.json`。

这些检查验证恢复逻辑及配置兼容性。当前仍需远端运行确认超时率、召回质量和最终分数。
