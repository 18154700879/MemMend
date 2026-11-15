# EviMem 选定修订链（2026-11-09）

本轮把开发集选出的修订链落实为可独立运行的方法：

**PG → AR → 生成编辑提案 → 来源与编辑合法性检查 → 接受合法修改。**

AR 仍按原规则核验是否恢复 SC 答案。后续提案不再调用额外的 semantic verifier；只有通过原有提案格式、来源定位、编辑应用、问题类型和答案精度检查的有效 EDIT 才被接受。KEEP、非法提案或没有完成的阶段保留最后一个已完成答案；请求失败仍记为未完成并恢复，不能冒充成功的 KEEP。

## 正式入口与冻结配置

- 入口：`agents_memory.evimem_selected_revision.run_selected_revision`。
- 六臂入口：`agents_memory.evimem_selected_revision.run_selected_arms`。
- 配置：`experiments/evimem_selected_revision_sol_v1.json`，SHA256 `5695c1f6e8031c1eeca705796f199d4b0e48fe0c8580b98ce71f02674c364ef0`。
- 开发集选型依据：`experiments/evimem_final_revision_20261109.json` 和 `EVIMEM_MECHANISM_RUN_20261109.md`。
- Reader：`gpt-5.6-sol`，快照 `gpt-5.6-sol-2026-07-09`，reasoning `low`，每次输出上限 2,400 tokens。
- Judge：`gpt-5.2`，快照 `gpt-5.2-2025-12-11`，reasoning `none`，输出上限 512 tokens。
- 共享 SC/PG 之后，各修订方法最多追加 3 次 Reader 调用；100 RPM，12 workers。追加调用上限相同，实际消耗仍需逐项报告。

| 名称 | 用途 |
|---|---|
| SC | 未执行 PG 的共享答案 |
| PG | 新链的共同起点 |
| NO_VAR_DIRECT | 本轮选定链 |
| VAR_AR_VCR | 原完整链 |
| GENERIC_REVISION | 相同调用上限的普通证据修订 |
| CRITIQUE_REWRITE | 相同调用上限的批评后重写 |

新入口使用独立的请求与 checkpoint 命名空间。SC/PG、AR、编辑提案和两个通用对照均从输入重新生成；不使用开发集历史模型响应来模拟新运行。通用对照是明确实现的预算对照，并非某篇已发表系统的官方复现。

## 已完成验证

六臂真实 API smoke：`data/evimem_selected_runs/sol_20261109_smoke`。2 道开发题共 12/12 个生成、评分和分析单元已完成，冻结的 129 个源码文件及协议、输入和标签哈希一致，Reader 成本记录齐全。23 次实际请求全部成功（18 Reader、5 Judge）。这两题未触发选定链的追加修订，因此此检查验证的是端到端编排，不能单独证明真实 API 的直接 EDIT 分支。

活跃路径补充检查：`data/evimem_selected_runs/sol_20261109_active_smoke`。按历史推理路径选择 4 道开发题，清空 upstream 后重新执行六臂；历史路径仅用于选择测试样例，不提供旧答案或提案。**24/24 个生成与评分单元完成，69 次实际请求全部成功（54 Reader、15 Judge）**。选定链实际执行 3 次 AR 核验（2 次接受恢复、1 次否决）和 4 次提案（3 个合法 EDIT 直接接受、1 次 KEEP），没有额外 VCR 语义核验请求。模型快照与完整 token 记录均符合冻结配置。此测试按路径选择开发题，仅验证实现。

离线测试已覆盖直接 EDIT、AR 保留核验、非法提案拦截、标签隔离、预算上限、六臂协议隔离、断点恢复及调用量核对。

## 外部数据范围

旧 LoCoMo 已用于开发集选型。原 LongMemEval-S 的旧排除集加上 11 月 5 日实际运行的 106 题后，500 题均不再可用作本项目的新验证题。不能把重新绑定协议或重跑旧题算作新数据。

新来源固定为 [PerLTQA](https://github.com/Elvin-Yiming-Du/PerLTQA) 的英文修订版 en_v2，commit `8d9e19868e239740ef701e603ec205cd581f221b`。原始数据、CC BY-NC 4.0 许可和获取清单位于 `data/evimem_selected_validation_20261109/sources/perltqa_8d9e198/`。

在五个项目的 3,050 个源码、文档、配置及 manifest 文件中未发现 PerLTQA 既往使用记录，检查范围和局限保存在 `perltqa_local_use_audit.json`。更新的 `exposure_ledger_observed.json` 包含 2,392 个 ID、2,605 个问句和 5,570 个 session 哈希；不是完整的跨机器使用历史声明。

预先固定范围为 **200 道 dialogue QA**，按确定性哈希及角色轮转选择，覆盖所有准确匹配的 31 个角色；首先排除已知问句和源会话重叠，再选样。每题提供所属角色的全部原始对话供检索，不使用题目给出的 Reference Memory、Memory Anchors、事件概述或人物档案。角色名称翻译无法精确对应的部分按结构排除，不凭答案推断映射。

本轮称为 **PerLTQA-en-v2 dialogue subset**。统一 F1 和 GPT-5.2 三维 Judge 是自定义共同评价口径，不是官方完整榜单分数或原生 GPT-3.5 Correctness/Coherence 与 Memory Anchors MAP 的复现。

实际数据准备：2,838 道 dialogue QA 中，94 题因角色名称无法精确对应而排除，另排除 2 个重复 native ID 和 2 个重复问句，剩余 **2,740** 个候选与已有账本零重叠。固定选择 **200 题、31 个来源组**，涉及 713 个不同原始 session、10,857 条发言；156 条缺失说话人标记的发言均保留，不猜测人物身份。QA 无查询时点字段，因此这是静态完整记忆问答，不声称模拟只看过去信息的在线评估。

数据包：`data/evimem_selected_validation_20261109/perltqa_dialogue_200`。推理输入 SHA256 为 `e9dcbb714debc779131b5852fe4f794c1fef985c8c39ba8238b9b2f8598efce4`。将 QA 的答案、参考片段及 anchors 全部替换后，选样与推理字段完全不变；正式数据包与冻结源码的哈希和字段核对通过。选定链、runner 与数据适配联合测试 **72 项通过**。

正式运行：`data/evimem_selected_runs/sol_20261109_perltqa200`，**200 题 × 六臂 = 1,200 个结果单元全部生成、评分及分析完成**，北京时间 2026-11-09 14:48 完成并提交 Mac 通知。推理全部重新调用，先前的开发集响应不用于重放。142 项运行及源码哈希检查通过，独立重算的 105 个统计值和置信区间端点与报告一致。

仅基于可观察的本地记录报告新来源；不代替研究者声明完整的项目使用历史，也不宣称模型训练数据无污染。外部数据 manifest 保留 `candidate`/`freshness_gate_passed=false`，无需伪造首次使用声明即可运行明确标识的外部测试。

## 外部验证结果与方法判断

F1 是对 31 个来源组等权的组内题均值；Judge 是 accuracy、relevance、completeness 三项的题均值。分数以百分数表示。每个修订方法的追加调用上限均为每题 3 次；下表列的是实际成功的逻辑调用量。

| 方法 | Group-macro F1 | Judge 三项均值 | 追加 Reader 调用 |
|---|---:|---:|---:|
| SC | 19.89 | 44.17 | 0 |
| PG | 18.54 | 41.50 | 0 |
| 选定链 NO_VAR_DIRECT | 20.65 | 46.83 | 133 |
| 原完整链 VAR_AR_VCR | 20.07 | 44.67 | 286 |
| 普通迭代修订 GENERIC_REVISION | 25.92 | 51.50 | 600 |
| 批评后重写 CRITIQUE_REWRITE | 21.21 | 45.50 | 600 |

以下为选定链减基线，单位为百分点；方括号为 50,000 次配对来源组 bootstrap 的 95% 区间。

| 基线 | F1 差值 [95% CI] | Judge 差值 [95% CI] |
|---|---:|---:|
| SC | +0.77 [+0.32, +1.28] | +2.67 [+1.15, +4.42] |
| PG | +2.11 [+1.24, +3.09] | +5.33 [+3.32, +7.48] |
| 原完整链 | +0.58 [−0.25, +1.42] | +2.17 [+0.66, +3.82] |
| 普通迭代修订 | −5.27 [−7.69, −3.09] | −4.67 [−7.55, −1.81] |
| 批评后重写 | −0.56 [−2.03, +0.86] | +1.33 [−1.15, +3.78] |

**结果支持将选定链作为节省调用的版本，但不能认定它是精度最优的最终方案。** 相对原完整链，Judge 提升、追加调用减少；F1 差值的区间仍跨零。普通迭代修订的 F1 和 Judge 均更高，不能删去该基线或声称选定链胜过所有相同预算对照。置信区间是逐比较的组抽样区间，不包含重复模型生成或多重比较的额外不确定性。

完整性是值得优先检查的差距：选定链的 Judge accuracy/relevance/completeness 分别为 **44.0 / 74.5 / 22.0**，普通迭代修订为 **45.5 / 78.5 / 30.5**。这是观察到的评分分布，不足以单独证明差距由某个模块导致。下一步应针对完整性进行单独的机制诊断，再另取新来源做确认；当前测试不能继续作为调参后的未见测试集。

共享 SC/PG 上游为 436 次 Reader 调用。计入它后，选定链为 **569** 次、原完整链 **722** 次、普通迭代修订 **1,036** 次。选定链相对原完整链的追加调用减少 **53.50%**，完整流程减少 **21.19%**；相对普通迭代修订的完整流程减少 **45.08%**。不能把追加阶段的 53.50% 说成整个流程的节省。

执行路径核对：选定链实际运行 11 次 AR 核验（8 接受、2 否决、1 核验格式/约束无效后保留答案），122 次提案，产生 **21 个有效的直接 EDIT**，没有后续 VCR semantic verifier 请求。全部 133 次选定链请求均成功，输入/输出/其中推理 tokens 为 2,468,959 / 17,930 / 8,783。

本轮物理请求共 2,582 次：成功 Reader 2,055 次、Judge 512 次，另有 15 次 Reader 失败尝试。第一轮 7 个未完成问题通过断点补跑全部补齐，Judge 无失败，最终没有缺失的生成或评分单元。14 次连接错误没有完整用量返回，因此 `physical_usage.usage_complete=false`，物理 token 总数只代表已记录部分；成功逻辑步骤的独立部署成本均可核对。两个响应模型快照均与冻结配置一致。

完整表格与配对统计：`data/evimem_selected_runs/sol_20261109_perltqa200/evaluation/RESULTS.md`；机器可读结果：同目录 `report.json`、`results.jsonl`、`scores.jsonl`、`physical_usage.json`。

运行后另存 `exposure_ledger_after_perltqa200.json`，累计 2,592 个 ID、2,805 个问句、6,283 个 session 哈希；原实验绑定的账本保持不变。其余未抽中的 PerLTQA 问题仍共享已使用的角色对话，因此也不能按严格的来源排重规则重新声称为独立新来源。

## 运行方式

先准备与协议绑定的、推理输入和标签分离的数据目录，再执行：

```sh
.venv/bin/python scripts/evimem_selected_campaign.py prepare \
  --directory data/evimem_selected_runs/<new_run> \
  --data data/evimem_selected_validation_20261109/<prepared_bundle> \
  --kind full --workers 12 --rpm 100

.venv/bin/python scripts/evimem_gateway_runtime.py selected launch \
  --directory data/evimem_selected_runs/<new_run>
```

准备阶段冻结源码、配置和数据。后台监督生成、评分、配对统计，保存逐题结果、请求用量与源码哈希。完整运行完成后提交 Mac 通知。旧实验及其冻结目录保持不变。本任务不更新论文和 Overleaf。
