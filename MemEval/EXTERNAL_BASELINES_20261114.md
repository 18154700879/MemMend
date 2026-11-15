# 开源记忆方法对照与历史结果复用（2026-11-14）

本文件记录已完成的结果和全量运行入口。PropMem 的 1,986 题四组答案已生成并通过独立核查，全量 F1 已计算；其 Judge 当前仍只覆盖前 100 题。Mem0 与 SimpleMem 尚在运行，三系统完整比较未完成。题目顺序在评分前冻结：10 个 conversation 轮流取题，各组按不含标签的 case ID 哈希排序，前 100 题每组恰好 10 题。后续保留所有结果，不按输赢选题。

最近进度快照（2026-11-14 23:38，北京时间）：Mem0 的 5,882 条原始记录及 SimpleMem 的 10 组记忆库均已完成建库，两者的 100 题阶段均已通过并进入全量问答。四臂全部完成的题数分别为 PropMem 1,986／1,986、Mem0 631／1,986、SimpleMem 588／1,986。统一 Judge 尚未开始补评；后台调度和完成提醒均在运行。最新动态计数以运行目录的 `campaign_supervisor/state.json` 为准。

## 新完成：PropMem 全量答案与 F1

以下各行均覆盖同一批 1,986 题、10 组对话。F1 按 conversation 等权平均；不需要新增 Judge 调用。表内尚不列全量 Judge。

| 方法 | F1 | 本次编辑调用 |
|---|---:|---:|
| PropMem 原生检索与 Reader | 62.13 | 0 |
| PropMem 来源展开 + 统一 Reader | 51.06 | 0 |
| 上一行 + EviMem 选择性最小编辑 | 51.64 | 872 |
| 相同候选答案 + 不做选择的最小编辑 | 51.51 | 1,985 |
| 历史 EviMem 完整链（同题复用） | 67.17 | — |

选择性编辑比全量编辑少用 **56.07%** 编辑调用，F1 高 **0.13** 个百分点；相较不编辑的统一 Reader，F1 高 **0.59** 个百分点。它修改了 83 个答案，全量编辑修改了 189 个；全量编辑中的 1 题命中保护规则，不调用编辑模型。这些是调用量与 F1 的点估计，完整 Judge 尚待评分。

按 10 组对话配对 bootstrap（50,000 次，seed 20261114），选择性编辑相对统一 Reader 的 F1 差值为 **+0.5854**，95% 区间 **[+0.2215, +0.9812]**；相对全量编辑为 **+0.1301**，区间 **[−0.2430, +0.4901]**。后者不能据此认定质量胜出，明确的优势是少用 1,113 次编辑调用。872 与 1,985 是各实验臂的逻辑调用量，872 个选择性请求均与全量编辑共享响应，不能将两者相加当作新增物理调用。完整对比见 `artifacts/external_baselines_propmem_edit_contrasts_20261114T161956679606Z.json`。

历史 EviMem 比原生 PropMem 高 **5.0450 F1** 个百分点；按整组对话配对 bootstrap 的 95% 区间为 **[3.1889, 6.6140]**（50,000 次，seed 20261114）。这是不同完整流程在同一批题上的比较，差异包含记忆构建、检索、来源范围及修订策略；不能归结为单独编辑模块的效果，也不是新增一次独立 EviMem 重跑。PropMem 原文展开对照未超过原生方法，这一结果保留。

全量独立核查已重放 3,972 个 baseline 答案、1,986 个原文 Reader 请求、2,857 个编辑请求引用和全部 272 次输出改动，引用坐标与适用字数约束均通过。生成账目保留 6,476 次物理尝试，包括 519 次连接失败；失败尝试的未知用量不作为零成本。正式核查：`artifacts/external_baselines_propmem_full_audit_20261114/20261114T131608508738Z_n1986/AUDIT.md`。

## 已完成：PropMem 的 100 题先导实验

Reader / editor 均为 `gpt-5.6-sol-2026-07-09`，reasoning `low`，输出上限 2,400；Judge 为 `gpt-5.2-2025-12-11`，`none`，上限 512，使用既有三项二值评分。F1 为 conversation-macro，Judge 为三项 question-mean 的平均，均以百分数表示。

| 方法 | 题数 | F1 | Judge | 额外编辑调用 |
|---|---:|---:|---:|---:|
| PropMem 原生检索与 Reader | 100 | 63.53 | 84.67 | 0 |
| 相同检索结果展开为原始来源，再由统一 Reader 回答 | 100 | 46.54 | 83.00 | 0 |
| 上一行 + EviMem 选择性最小编辑 | 100 | 47.23 | 83.67 | 40 |
| 上一行的候选答案 + 不做选择的最小编辑 | 100 | 46.41 | 84.00 | 100 |

选择性编辑与全量编辑使用同一个候选答案、同一组原始记录和相同编辑约束；相同请求共享同一响应，但各自保留逻辑调用成本。选择性编辑修改了 3 个答案，全量编辑修改了 8 个。选择性编辑相较全量编辑少用 60% 编辑调用，F1 高 0.83 个百分点，Judge 低 0.33 个百分点。

相较不编辑的统一 Reader，选择性编辑的变化为 F1 +0.70、Judge +0.67 个百分点。conversation cluster bootstrap 的 95% 区间分别为 [0.00, 2.03]、[-1.00, 3.00]；样本较小，不能据此宣称稳定显著提升。原文展开和统一 Reader 没有超过原生 PropMem；这一负向结果同样保留。

此前完整 EviMem 链在**同一批 100 题**上的既有结果为 **66.90 F1 / 93.33 Judge**，189 次 upstream 调用加 42 次修订调用。它与原生 PropMem 构成初步端到端方法对比，但两者记忆表示、来源范围及调用量不同，不能解释成只改变编辑模块的消融。原始 EviMem 的同题参考见 `experiments/external_baselines_original_evimem_prefix100_20261114.json`。

PropMem 在本次实验中使用经过哈希核验的旧 GPT-4.1-mini 记忆构建结果和 embedding cache，只重新调用 Sol Reader；**不能称为全部组件都由 Sol 构建的 PropMem**。逻辑建库成本保留 272 次旧提取调用、589,657 input+output tokens；新建库调用为零。历史 embedding 成本单列，未认证部分不视为零。

## 可以复用的结果

| 历史资产 | 复用方式 |
|---|---|
| 当前 EviMem LoCoMo 1,986 题答案、评分及消融 | 保留原始模型与流程归属；主结果 67.17 F1 / 88.35 Judge，938 次修订调用。加上共享 upstream 后为 4,802 次调用。不能改名成 Mem0 / SimpleMem 的答案。 |
| PropMem 的 10 个完整记忆快照 | 当前已经实际复用；不重新提取记忆或计算已缓存的查询向量。旧 GPT-4.1-mini Reader 答案不能改标为当前 Sol 成绩。 |
| 旧 Judge 结果 | 仅在题目、完整 target、答案、rubric、模型快照及设置逐项相同时导入。已认证 4,158 个唯一分数。 |
| LongMemV2 Small 451 题的最新 transfer | 可保留作跨任务质量／调用量证据；其 native rubric 和 Judge 设置不同，不能并入本次 LoCoMo 三维平均。 |
| PerLTQA 200 题、31 个角色的结果 | 可保留为外部数据边界证据，包括 EviMem 精度不及 generic revision 的结果；不能代替新开源 baseline。 |

本次 400 个先导 arm-answer 记录共有 194 个唯一待计分答案：已导入 48 个既有分数，其中 25 个是已调用 Judge 的历史判断，23 个是确定性拒答规则分数；新调用 Judge 146 次。共享答案与历史分数分别记录来源，重复使用不算独立复现实验。

独立检查已逐项重建 100 个原文 Reader 请求、140 个编辑请求引用（对应 100 次独立调用），重放全部 11 个修改，验证引用坐标、实际修改及适用词数限制。检查记录见 `artifacts/external_baselines_propmem100_audit_20261114/AUDIT.md`；此检查没有额外调用模型。

## 全量运行与文件

- 自动流程已恢复：逐系统完成固定队列，再统一评分、导出和分析。运行状态见 `data/external_baselines_runs/sol_20261114_locomo1986/campaign_supervisor/state.json`；可执行 `.venv/bin/python scripts/external_baselines_campaign_20261114.py status` 查看。已运行的 PropMem、Mem0 进程由同一 supervisor 接管，未重复启动。
- 固定队列：`data/external_baselines_runs/sol_20261114_locomo1986/protocol.json`，每个系统 1,986 题。
- 系统：PropMem、Mem0 1.0.11、SimpleMem 0.1.0；Mem0 与 SimpleMem 使用 Sol 新建记忆，建库输出上限 8,192。
- 所有实际 completion / Judge / embedding 请求共享一个 100 RPM 上限。故障和重试成本保留；失败不会计为正确拒答或正常 KEEP。
- 原生方法只看到自身检索出的记忆。原文对照仅展开其计算来源，不使用 QA evidence、答案标签或旧得分选证据。压缩记忆的计算来源不等于逐句蕴含证明。
- 每个 case、来源包、模型请求及评分独立存档。`analysis/SUMMARY.md` 和 `analysis/summary.json` 给出当前完成数量、分数和成本；未完成系统不得当作零分或纳入完整比较。

SimpleMem 初始建库的数百条 embedding 合并请求反复失败。已在其完成任何建库或问答之前记录 adapter v2 修订：仅将 HTTP embedding 请求按原顺序拆为每批最多 16 条；保留原生算法、提示词、模型、失败检查和完整建库提交条件。新建库、记忆及 embedding 使用新身份，旧中间数据库不转为完成结果。未改变的 152 个记忆提取请求经 10 组真实缓存回放全部精确匹配，可继续复用原始响应及其成本来源。修复通过 29 项测试。在线运行已有 20 个小批次成功、320 个向量通过检查，但随后遭遇跨系统连接故障，尚无完整建库结果。修订凭证及旧失败记录哈希清单见 `runtime_diagnostics/simplemem_batching_amendment_20261114/`，离线核查见 `experiments/external_simplemem_adapter_v2_offline_20261114.json`，首次在线核查见 `artifacts/external_baselines_simplemem_v2_transport_audit_20261114.json`。

运行中断记录：UTC 09:33 后，PropMem、Mem0 与 SimpleMem 同时大量出现 APIConnectionError；Mem0 和 SimpleMem 用尽当时的阶段重试次数。Mem0 已提交 1,940／5,882 条原始记录，完整断点保留。UTC 12:48 后 PropMem 恢复成功调用，12:56 的独立 16 条 embedding 检查也成功。恢复使用原断点及有限额的新操作重试，不删除历史失败、未知用量或旧尝试记录；该连接故障不计为模型答错。

UTC 13:04 已重新启动自动流程。恢复凭证 `campaign_supervisor/recovery/allowance.json` 仅给 Mem0 100 题、SimpleMem 10 题两个初始阶段各增加两次运行机会，原三次尝试完整保留；其余阶段维持原限额。Mem0 已确认从十组各自的原断点继续，首轮恢复检查已提交 2,040 条记录；SimpleMem 的部分 HTTP 500 请求在相同 payload 下重试成功，继续保留原批量设置。上述原始操作核查凭证已固定哈希，后续检查另写新文件。

UTC 13:16，PropMem 全量四组答案已完成；SimpleMem 已提交第一组完整记忆库（conv-30）并产生首个原生答案，其余题目由自动流程继续执行。本机完成提醒也已启动：仅当三种方法各 1,986 题、4 个实验臂的生成、评分及分析全部核验完成，才提交一次 macOS 通知，并生成运行目录中的 `COMPLETION.md`。通知状态见 `completion_notifier/state.json`。

SimpleMem 首组真实建库及首题四臂已独立核验：369 条原始记录、10 个窗口、265 条实际 LanceDB 记忆与 lineage 一一对应，每条 1,536 维向量均与对应文本的成功缓存精确一致。正式核查见 `artifacts/external_baselines_simplemem_v2_live_audit_20261114_131907.json`；此前报告的 JSON seal 序列化问题及替代关系另记录于 `artifacts/external_baselines_simplemem_v2_audit_correction_20261114_131925.json`，没有改动实验数据。

复用的完整依据见 `experiments/external_baselines_reuse_audit_20261114.md` 与 `experiments/external_baselines_cross_task_reuse_addendum_20261114.md`。本轮未修改论文或同步 Overleaf。
