# 保存答案核验 V2：协议修复与一次验证反馈

首轮40题实验实际修改0题，样本仍为25/40，完整结果仍为144/211。用户提供的
`review_outputs.jsonl` 已完成分析，详见 [40题结果](ANSWER_REVIEW_DEV40_RESULT_20260914.md)。
V2已通过离线回归检查，尚未调用远端模型，不能据此报告新的准确率。

## 本次修改

- KEEP允许附带协议内的其他字段，全部记为 `ignored_fields`。即使附带不同的 `answer`，
  也逐字保留原答案、复用原评分；这些附加引用不会被记为已经验证。
- 独立的核验 system 指令规定只返回JSON。原Reader指令作为归档数据保留；问题、原始来源、
  检索总结及图片保持原有内容和顺序，候选答案仍完整提供。
- 来源目录明确列出 `observation/url/action/task`。`AXTree`、`URL` 可按对应字段识别，
  仍须通过原文匹配。`page_titles` 是派生元数据，不能代替观测引用；无效字段与不存在的来源
  分开报错。针对控件或操作的问题，只有页面标题的引用不足以通过。
- 首轮JSON、答案字段、引用或范围校验失败时，反馈具体错误并使用第二轮修正。
  可附带最多4个已引用的保存状态，总观测文本预算24,000字符；缺失来源不会被补造。
  这与原有 `NEED_EVIDENCE` 共用最多两轮、一次本地补证的预算，不启动第三轮。
- 指令区分工作流的手动输入要求与HTML必填属性，核对搜索组件、比较运算符及已有结果，
  并明确“一条实际走过的路径”不能否定其他路径。正向修正候选答案可以是 `direct`；
  `premise_correction` 用于否定问题前提，仍需矛盾证据和完整性依据。
- 超时保留已完成轮次、校验错误和补证记录。恢复时重用首轮结果和本地读取，只补后续请求。
  控制台及汇总增加验证失败原因、修正轮次、样本得失与HTTP空响应计数。

这次没有降低引用、原文连续性、完整控件或前后状态的检查要求。首轮3个REVISE的原始
验证输入在V2中仍全部被拒绝。Mac案例只有补上真实标题、Optional Software和Photoshop
复选框引用，才能通过结构检查。这个手工构造的正例没有交给Judge，不算新增正确题。

检查通过只说明来源与输出结构符合约束，不能保证引用在语义上足以支持答案。对象错配、
流程理解和原记忆缺少关键页面的问题仍可能让Reviewer继续保留错误答案。

## 增量文件

运行代码只更新两个同名文件：

```text
memory_modules/answer_verification.py
evaluation/review_reader.py
```

沿用首版已有的 `run_reader_review_foreground.sh`、focused/replay依赖及凭据配置。
Reviewer继续继承基线保存的Reader 2配置，默认8并发，每题300秒、每次请求180秒；
每轮最多2次传输尝试，SDK内部重试为0。两轮合计每题每次启动最多4次请求，仍受整题期限约束。

增量包还包含本说明、更新后的实验分析/设计状态、离线验证报告、案例结构复核和文件校验表。
旧增量包、校验表及历史JSON结果保留。

## 在原40题上复跑

将以下两个文件上传到远端仓库根目录：

```text
semantic_top10_answer_review_v2_update_20260914.tar.gz
semantic_top10_answer_review_v2_update_20260914.tar.gz.sha256
```

在该目录执行：

```bash
sha256sum -c semantic_top10_answer_review_v2_update_20260914.tar.gz.sha256
tar -xzf semantic_top10_answer_review_v2_update_20260914.tar.gz
sha256sum -c SEMANTIC_TOP10_REVIEW_V2_UPDATE_SHA256SUMS

RUN_DIR="$PWD/runs/upstream_gateway_enterprise_semantic_top10"
RUN_DIR+="_saved_focused_vision_20260912_081115_3186050"

bash run_reader_review_foreground.sh "$RUN_DIR" \
  --output-dir "${RUN_DIR}_review_dev40_v2_20260914" \
  --selection auto --sample-size 40 --sample-seed 20260914 \
  --concurrency 8
```

输入路由、样本哈希和seed保持不变，因此复用原基线会选择同一批40题。V2协议和实现哈希
已改变，必须使用上面的新输出目录；首版的 `_review_dev40_20260914` 留作对照。
需要预检时可在命令末尾加 `--dry-run`，不会调用API。V2运行中断后，在同一条V2命令
末尾加 `--resume`，继续使用V2输出目录。

首轮9次HTTP故障均为200、application/json、正文0字节，耗时约50–54秒。这与模型返回
非JSON文字是两类问题。现有证据不能确定上游原因；V2保留计数、耗时及恢复情况供下一轮核对，
没有据此更换模型、key、8并发设置或回答token上限。

## 查看哪些数字

`aggregated_metrics.json` 的 `answer_review` 及最后的控制台汇总包含：

| 字段 | 含义 |
|---|---|
| `selected_sample` / `unselected` | 40题开发样本与其余题的分母、原/新正确数、增益和退步 |
| `applied_revisions` / `improved` / `regressed` | 真正替换的答案数、评分改善和误改 |
| `keep_metadata_ignored_questions` | 兼容了额外字段的KEEP；不算答案修改 |
| `validation_error_question_counts` | 曾遇到各类校验失败的题数，包括后来修好的题 |
| `terminal_validation_error_question_counts` | 最终仍因校验无效而保留原答案的题数 |
| `validation_repairs_resolved` | 第二轮形成有效决定的题数；其中KEEP仍不改变答案 |
| `revisions_after_validation_repair` | 修正反馈后实际替换答案的题数 |
| `http_200_empty_body_attempts` | 从HTTP元数据确认的空正文次数，不从缺失usage推算 |
| `questions_with_response_after_empty_http` | 遇到空正文后获得完整核验输出的题数 |

具体两轮输出、错误、忽略字段、补证及请求原始记录仍写入 `review_outputs.jsonl`。
KEEP或失败沿用原评分，有效修改使用原Judge重评；不按新评分高低撤销修改。
先看净正确数变化，再看协议修复率，不能把更少的 `invalid_review` 当成提分。

## 离线验证

154项相关测试通过，包含17项新增V2测试；真实启动脚本的离线预检也通过。
使用Python 3.11、unittest与模拟HTTP传输，未请求真实模型。报告
`semantic_top10_answer_review_v2_validation_20260914.json` 记录测试数量、范围和代码哈希。
测试覆盖KEEP字段兼容、原文引用、标题与控件证据、两轮共用预算、8并发、超时恢复、
取消清理、空HTTP计数、输入隔离、评分恢复与保留退步等行为，并运行focused/replay相关回归。

40题逐题审计记录在 `semantic_top10_answer_review_dev40_audit_20260914.json`。这是基于用户
粘贴明细和已有本地审计的人工整理，包含来源说明，不冒充原始JSONL文件或独立准确率实验。
