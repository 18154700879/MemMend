# A16 全量对照结果（2026-09-12）

**A16 已完成 LoCoMo 全部 1,986 题、10 个会话。总 F1 为 62.0568，同轮 A3 为 62.0247，提升 0.0321 个百分点；Reader tokens 增加 9.24%。本轮观察到小幅正增益，稳定性尚未确认。** 两组全部回答和评分有效，没有回答失败、Judge 失败或内部 Reader 回退。

**采用标准更新：** 用户明确要求在相同模型条件下优先提高分数，不考虑额外成本。因此后续以 A16 为实验基线，成本和增益区间单独报告，不作为采用更高观测分数的否决条件。原始实验数据与旧门槛记录保持不变。下一版的同模型复核方案见 [A18 分数优先实验](A18_SCORE_FIRST_20260912.md)。

运行耗时约 **48 分 42 秒**，北京时间约 15:50:11–16:38:53，与此前预计的 45–55 分钟一致。时间来自 execution usage 文件名中的执行起始时间和完成 manifest 的修改时间；30 个顺序执行阶段合计 48 分 41 秒，互相吻合。该耗时不含启动前的连通性探针。

**总分和各类别。** 主指标为失败记零的会话宏平均 Token F1；类别内按题平均。分数为百分制，差值为百分点，类别名称沿用仓库映射。

| 类别 / 指标 | 题数 | 同轮 A3 | A16 | 差值（pp） |
|---|---:|---:|---:|---:|
| Factual | 282 | 43.7298 | 44.4477 | **+0.7180** |
| Inferential | 96 | 38.6394 | 38.6061 | −0.0333 |
| Temporal | 321 | 62.4446 | 62.4446 | 0 |
| Multi-hop | 841 | 63.7449 | 63.6342 | −0.1106 |
| Adversarial | 446 | 74.4395 | 74.4395 | 0 |
| **会话宏平均 F1** | **1,986** | **62.0247** | **62.0568** | **+0.0321** |
| 逐题微平均 F1 | 1,986 | 61.8808 | 61.9343 | +0.0535 |
| Judge 三维均值 | 1,986 | 80.4968 | 80.5304 | +0.0336 |

按 10 个会话等权计算差值，并做 50,000 次配对 bootstrap，总 F1 差的描述性 95% 区间为 **[−0.1139, +0.2045] pp**，包含零。逐题为 **19 胜、1,939 平、28 负**，5 个会话提高、5 个会话下降。这里只评估一轮模型输出和 10 个会话簇，区间不衡量重新运行模型的随机性或未见会话上的泛化。

Factual 有一定补漏收益，两个低分类别的平均增益为 +0.3423 pp；原先规定的平均至少 +2 pp、至少一个类别 +3 pp 均未达到。用户明确要求全量，因此仍完整执行并报告本轮；没有修改旧门槛。Temporal、Adversarial 的 F1 保持，Multi-hop 有小幅下降，不能声称所有优势类别都完全保持。

**与官方公布值及历史记录的关系。** MemEval [README](README.md) 中排名第一的 PropMem 公布 Token F1 60.50、Judge 82.30。A16 本轮 F1 在数值上高 **1.5568 pp**，相对提高 **2.5732%**；Judge 低 **1.7696 pp**。本轮同一导航下的 A3 已达到 62.0247，因此 A16 的额外贡献是上表的 +0.0321 pp。

历史 A3 的全量最高记录仍为成功题会话宏平均 62.3742；两道失败题计零后为 62.3210。它与本轮使用的实际导航及 Reader 采样不同，这些绝对记录不能当作配对因果对照。历史分母复核见 [消融方案中的纠正记录](../LongMemEval-V2-upstream-gateway/ABLATION_PLAN_20260910.md)。

**本轮比较范围。** 使用此前验证的 A3 兼容导航回放，重新生成同轮 A3，再执行未修改的 A16。导航来自历史 A5 中与 A3 同配置的来源集合，不是历史 A3 那次执行的实际 shortlist；没有重新执行抽取或 embedding。完整 1,986 题包含已用于开发和验证的问题。因此这是固定导航下的探索性全量对照，不能直接作为新的端到端 SOTA 或完全未见测试集证据。

**A16 实际改动了什么。** 147 题触发列表复核，51 题接受修改，96 题保留原答案；其余 1,839 题直接共享同轮 A3 的答案和评分。51 次修改中，19 次 F1 提高、28 次降低、4 次持平。A16 保留全部 A3 起始来源，合计补入 395 个会话引用；没有读取 gold 答案、类别或 Judge 来选择方法。

| 问题例子 | A3 → A16 的变化 | F1 |
|---|---|---:|
| Melanie 会哪些乐器 | clarinet → clarinet and violin | 0.5000 → 1.0000 |
| Tim 读过哪些作者 | Patrick Rothfuss → 补入 Rowling、Martin、Coelho | 0.3077 → 0.8571 |
| Maria 去哪些州度假 | Oregon、Florida → 额外增加 California、Spain | 1.0000 → 0.6667 |
| 甜点的两个主要原料 | blueberries、coconut milk → 额外增加 gluten-free crust | 1.0000 → 0.6667 |

来源可引用并不保证新增内容满足题目要求：例如把国家加入“州”的列表，或对“两个主要原料”继续扩列。与前一轮观察一致，补漏收益被范围不符和冗余扩展抵消。全部 51 个改动保存在 [changed_answers.json](data/a16_full_20260912/full1986_paced90/changed_answers.json)。

Judge 的小幅变化也需分开解释。Relevance / Completeness / Accuracy 分别为 **93.4542 / 70.7956 / 77.2407 → 93.3535 / 71.3494 / 76.8882**。96 个保留原答案但重新评分的问题中，有 4 个 Judge 结果发生变化，对全量均值贡献 +0.0671 pp，超过观察到的总 Judge 增益 +0.0336 pp。因此不能把总 Judge 微升解释成已确认的答案质量提高。

**Reader 成本。** 按独立部署口径，A16 包含每题第一次 A3 回答及 147 次额外复核。

| 项目 | A3 | A16 |
|---|---:|---:|
| Reader 调用数 | 1,986 | 2,133 |
| Prompt tokens | 23,023,506 | 25,154,403 |
| Completion tokens | 146,927 | 157,563 |
| Reader 总 tokens | 23,170,433 | 25,311,966 |
| 相对 A3 | — | **+9.24%** |

额外复核消耗 2,141,533 tokens。以上来自逐题实际 trace，不含 Judge、启动探针、抽取或 embedding，不是网关账单。整个配对运行物理执行了 2,133 次 Reader 和 1,803 次 Judge API 调用；部分不可回答问题按仓库规则直接判分，因此有效 Judge 评分题数不等于 API 调用数。

**运行与离线核验。** 仍为 MABench Python 3.10.16，Reader `gpt-4.1-mini`、Judge `gpt-5.2`，Reader temperature 0.1、max tokens 500，并发各 10、每模型 90 RPM、timeout 90 秒、SDK retries 1。2,133 条 Reader 响应均报告 `gpt-4.1-mini-2025-04-14`，全部 `finish_reason=stop`。

本次只做结果分析，没有新增模型调用或修改候选代码。数据、导航、代码快照与冻结协议一致；全部 1,986 个 source occurrence ID 唯一且保留重复问题的原序号；两组共 3,972 个 F1 已从保存的答案重新计算，全部与原记录一致。每个实际执行的 Reader 问题恰有一条 trace，费用与 execution usage 对齐；分析器校验起始来源一致，未删除 A3 来源，未触发分支保持同轮结果。完整核验见 [full_run_validation.json](data/a16_full_20260912/full1986_paced90/full_run_validation.json)。

最初当前会话的 DNS 失败记录已保留为历史启动记录；用户随后完成了本次全量。当前状态以 [完成 manifest](data/a16_full_20260912/full1986_paced90/manifest.json) 和 [更新后的运行状态](data/a16_full_20260912/execution_status.json) 为准，旧的 `run.log` 仍对应第一次失败探针。

结果与复现入口：

- [原始总分](data/a16_full_20260912/full1986_paced90/comparison_summary.json)
- [各域、路由和成本审计](data/a16_full_20260912/full1986_paced90/targeted_audit.json)
- [配对区间、胜平负审计](data/a16_full_20260912/full1986_paced90/paired_audit.json)
- [全量运行协议](data/a16_full_20260912/full_run_protocol.json)
- [先前子集实验](A13_A16_FOLLOWUP_RESULTS_20260911.md)

在 MemEval 目录可离线复算；不调用模型：

```bash
PYTHONNOUSERSITE=1 PYTHONPATH=src \
  /opt/anaconda3/envs/MABench/bin/python scripts/analyze_propmem_targeted.py \
  data/a16_full_20260912/full1986_paced90 \
  --protocol data/a16_full_20260912/full_run_protocol.json

PYTHONNOUSERSITE=1 PYTHONPATH=src \
  /opt/anaconda3/envs/MABench/bin/python scripts/analyze_propmem_paired.py \
  data/a16_full_20260912/full1986_paced90 \
  --candidate a16_source_list_review
```
