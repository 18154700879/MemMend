# Enterprise v4：原 dev24 重叠题的证据审查

快照：2026-09-18 03:33:06 UTC。仅审查原 dev24 已有题目；没有读取新增 44 题的 v4 答案。v4 仍在运行，本文不修改冻结代码、提示、检查点或分数。

共同源目录：`runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`。

- v3：上述目录名加 `_evidence_pilot_v3_dev24_20260917`。
- v4：上述目录名加 `_evidence_review_v4_abs56_control24_20260918`。
- 对照材料：源题面、旧最终答案、剔除检索分析后的 task/observation、既有截图，以及 v3/v4 最终 proposal 和 validation。不读取模型 reasoning。原评分/标准答案只用于离线核对，没有进入 Reader 请求。

## 当前覆盖

原 dev24 中已落盘 13 题：`kept=7`、`needs_evidence=2`、`correction_proposed=1`、`invalid_review=1`、`review_failed=1`、`no_saved_sources=1`；另 11 题未完成。7 个 KEEP 中有 3 个保留了原评分为错的答案。候选评分尚未齐备，不据此计算完整 dev24 准确率。

| 题号 | 原答案评分 | v3 | v4 | 已核对的意义 |
|---|---|---|---|---|
| `99bc5d0d` | 错 | kept | kept | 将选择记录等同于独立 merge-review 步骤，仍缺关键业务关系证据 |
| `dbe1a814` | 错 | kept | kept | 用未选 Windows 的前态回答切换后的文本，scope 判断漏掉时序 |
| `d1f82e80` | 错 | kept | kept | 菜单入口存在被当作指定创建流程的入口证明 |
| `823d133a` | 错 | invalid_review | correction_proposed | 引用格式恢复，但固定技术规格仍被当作可选配置 |
| `bf4f8b37` | 错 | correction_proposed；候选评分对 | needs_evidence | 同一完整可见 SSD 选项组，v4 没有执行 v3 曾成功的前提纠错 |
| `2fab8b79` | 错 | needs_evidence | needs_evidence | 缺订单阶段定义的诊断与保存证据相符 |
| `7df9e2ff` | 对 | review_failed | invalid_review | task-only 规则可能误拒绝规范性问句，见下文 |
| `191184f3` | 错 | invalid_review | review_failed | 没有可审查的完整 v4 最终 proposal |
| `f9c65fe6` | 错 | no_saved_sources | no_saved_sources | 没有保存来源，不能据此评价新 Reader |
| `ee5252a3` | 对 | kept | kept | 此快照保留原答案；未进一步重判全部语义 |
| `5849c18b` | 对 | kept | kept | 同上 |
| `247bf724` | 对 | kept | kept | 同上 |
| `2ad054b5` | 对 | invalid_review | kept | 格式/引用障碍减少；此快照保留原正确答案 |

未完成：`5b249b5c`、`14a823df`、`fb56a896`、`07ffeedf`、`ff311d07`、`c0593d69`、`aa4a4b7b`、`106c321b`、`302bf60e`、`c35bfeed`、`679111c6`。这里的未完成表示快照时没有落盘结果，不等于失败。

## 关键证据与决策

**`99bc5d0d`：真实 checkbox 不能证明 merge-review 业务步骤。**

问题问在删除之前，如何把重复费用记录标记给 merge review。旧答案仅为“点击表格第一列复选框”，v3/v4 都 KEEP。`S2.O187` 确实是 `checkbox 'Select record for action…'`；`S2.O73–O79` 是批量操作下拉框，列有 Delete、Delete with preview 等。`S1.T1` 只引用公司协议“Managing Your Existing Expenses”，并未给出该协议正文；本题已保存 task/observation 中也没有 merge-review 定义。v4 finding 只证明可选择记录做批量操作，未证明问题要求的专门步骤。KEEP 缺少决定性支持；也不能仅凭未找到字符串就进一步宣称全业务流程绝无此步骤。

**`dbe1a814`：引用的状态明确在切换之前。**

问题问从 Ubuntu 切换到 Windows 8 后的括号文字。唯一保存的状态是 `096432bf:24`：`S2.O135` 为 Windows 8 `[add $100.00]` 且 `checked='false'`，`S2.O139` 为 Ubuntu 且 `checked='true'`；截图 `I1` 与这些选择状态一致。v4 把 scope 判 matched，并据此前态 KEEP `add $100.00`。没有保存 Windows 已选中的后态，也不能从此前态证明切换后标签保持不变。标准答案描述的是另一选择状态；它不是当前保存证据里的后态。这里首先缺后态证据，不应把旧答案局部文本匹配当作支持。

**`d1f82e80`：菜单存在与流程入口不是同一件事。**

`S1.T5` 规定按 incident-report 条件选 agent 并创建 item requests；`S2.O19` 展开 Self-Service，`S2.O80–O81` 显示 Requested Items。截图 `I1` 是 dashboard 上的导航菜单，保存状态只有 `0b072635:1`。这些证据可证明任务目标及菜单文字，不能证明该入口能按所述流程创建记录。原标准答案指出 traced workflow 走 `Open Records > Items`，但该路径没有出现在本题保存的单个菜单状态里，不能把标准答案当作已检索到的证据。v4 沿用 v3 的词面关联而 KEEP；保存证据仍缺创建入口/执行轨迹的关联。

**`823d133a`：引用问题消失，关系判断问题还在。**

v3 因使用 native source ID 而 invalid；v4 对同一源 `787ceaeb:14` 使用 `S2`，通过来源检查并提出 `512GB`。`S2.O104` 的确写着 `512GB PCIe-based flash storage`，但这是 Technical Specs 的条目。截图 `I1` 显示 Macbook Pro 规格、Optional Software、软件需求输入框和数量控件，没有 SSD 尺寸选择器。题目要求“可以选择哪些 SSD 尺寸”，因此仅给固定规格仍未纠正“存在尺寸选择器”的前提。该候选尚待本次评分；来源引用 valid 本身不能证明回答符合问题。

**`bf4f8b37`：把可见完整选项组当成缺失证据。**

同一 Dell 配置页在 `S2.O100` 写明 `250 GB or 500GB Solid State Drive`；`S2.O123–O131` 是完整可见的 SSD radiogroup，只有 250 GB 和 500 GB。截图 `I1` 也展示该组全貌，没有隐藏或折叠的选择器。v3 依据这些证据明确纠正“有 1TB 选项”的前提，其候选历史评分为对；v4 finding 同样读到两个尺寸，却输出 EVIDENCE_GAP，保留 UNKNOWN。这里至少说明 v4 没有保留 v3 这次已成功的纠错能力。尚未应用任何候选，不把这称作已发生的正式分数回退。

**`2fab8b79`：missing scope 的使用合理，但不会自动修正旧答案。**

题目问 MacBook 订单在 delivery 前新增阶段的名字。保存源 `2ebe08f4:task` / `2ebe08f4:0` 是 Onboard user / Private Task：`S1.T2` 创建用户，`S1.T19` 下单 MacBook，`S1.T22` 创建硬件资产。它没有订单 request 的阶段状态或完整订单流程定义。v3/v4 均记录缺证据；v4 的 `scope=missing` 与证据范围吻合。原 UNKNOWN 虽被原评分判错，当前证据仍不足以无依据补出阶段名。

**`7df9e2ff`：规范规则与执行后态的边界仍有误拒绝风险。**

题目问排期 workflow 的额外 mandatory cooling-off rule，“after every high-risk change”在这里是规则条件。`S1` 是 682 字符的排期 task 定义，明确给出不重叠、间隔不超过一小时、higher-impact-first、按 risk 决定 duration 和整体时间窗口。原答案完整说明没有单独新增 cooling-off 规则，原评分为对。v4 模型输出 SUPPORTED，仅引用 `S1`，程序以 `relevant_observation_or_normative_task_required` 拒绝。该问句在问规范规则，不是询问某次历史执行是否成功，因此这个拒绝值得记录为潜在类型误判。此观察不等于自动证明“没有额外规则”的语义完备性；本次仍保留原正确答案，未产生实际损伤。

## 结论边界

本快照可区分三件事：引用格式障碍减少、模型仍会漏掉决定性关系/时序、以及部分缺证据判断确实反映保存检索不完整。整源引用没有修复前两类语义问题；scope 字段也只有在模型识别正确时才触发程序保守处理。

这是已暴露 dev24 的运行中定性审查，不是新 44 题评估或完整分数报告。v4 输出预算也由 v3 的 20000 变为 32768，不能把差异全部归因于提示或协议。继续等待冻结运行与评分完成；本文没有触发检索、修复轮次或任何候选应用。

## 追加：完整 dev24 对照，评分尚未落盘

追加快照：2026-09-18 03:42:42 UTC。保留上面的早期快照；此时原 dev24 的 24 题结果已全部落盘。全运行仍未结束，v4 的 `candidate_results.jsonl` 尚不存在，本节没有任何已保存的 v4 dev24 候选分数。

| 状态 | v3 | v4 |
|---|---:|---:|
| kept | 10 | 17 |
| needs_evidence | 1 | 3 |
| correction_proposed | 2 | 1 |
| invalid_review | 6 | 1 |
| review_failed | 4 | 1 |
| no_saved_sources | 1 | 1 |
| 合计 | 24 | 24 |

v4 有效评估为 21/24，v3 为 13/24；这是协议/调用可用性对照，不是答案准确率。v4 的 17 个 KEEP 中，13 个原评分为对，4 个原评分为错。没有对任何原评分为对的 dev24 题提出修改；另一个原正确题 `7df9e2ff` 因 invalid_review 保留原答案。

表中“—”表示没有可评分的修改候选；“待评分”表示已有修改候选，但该快照没有评分记录。

| 题号 | 原评分 | v3 状态 | v3 候选分数 | v4 状态 | v4 候选分数 |
|---|---|---|---|---|---|
| `bf4f8b37` | 错 | correction_proposed | 对 | needs_evidence | — |
| `823d133a` | 错 | invalid_review | — | correction_proposed | **待评分** |
| `191184f3` | 错 | invalid_review | — | review_failed | — |
| `99bc5d0d` | 错 | kept | — | kept | — |
| `2fab8b79` | 错 | needs_evidence | — | needs_evidence | — |
| `5b249b5c` | 错 | correction_proposed | 错 | needs_evidence | — |
| `dbe1a814` | 错 | kept | — | kept | — |
| `f9c65fe6` | 错 | no_saved_sources | — | no_saved_sources | — |
| `14a823df` | 对 | invalid_review | — | kept | — |
| `ee5252a3` | 对 | kept | — | kept | — |
| `fb56a896` | 对 | review_failed | — | kept | — |
| `07ffeedf` | 对 | invalid_review | — | kept | — |
| `7df9e2ff` | 对 | review_failed | — | invalid_review | — |
| `ff311d07` | 对 | review_failed | — | kept | — |
| `5849c18b` | 对 | kept | — | kept | — |
| `c0593d69` | 对 | kept | — | kept | — |
| `aa4a4b7b` | 对 | invalid_review | — | kept | — |
| `106c321b` | 对 | kept | — | kept | — |
| `302bf60e` | 对 | review_failed | — | kept | — |
| `c35bfeed` | 错 | kept | — | kept | — |
| `d1f82e80` | 错 | kept | — | kept | — |
| `247bf724` | 对 | kept | — | kept | — |
| `2ad054b5` | 对 | invalid_review | — | kept | — |
| `679111c6` | 对 | kept | — | kept | — |

**新增确认的第四个错误 KEEP：`c35bfeed`。** 问题明确要求在搜索失败的当前状态下，给出一项“instead of ordering a default standard laptop”的补救操作。旧答案却是直接订购 Development Laptop (PC)。v4 finding 援引 `S3.O106/O108` 的 Requested-for 姓名过滤，以及 `S3.O160/O161` 的 Development Laptop (PC) 记录，因而 KEEP。记录确实可支持商品身份，但这回答了“最终是哪种商品”，没有回答当前卡住时应该采取哪项操作，也没有遵守题面明确排除直接订购的条件。此例与前三个错误 KEEP 一样，v3/v4 都保留了真实但不满足决定性问题条件的近邻事实。

**新增确认的合理 missing scope：`5b249b5c`。** 问题要求 Private Task 表单的必填字段，保存的 `S2.O1` 是 `Create PRB0044589 | Problem | ServiceNow`，`S2.O24/O47` 也明确为 Problem 新建页。v3 根据错误页面提出过前提纠错，候选评分为错；v4 改为 missing/EVIDENCE_GAP，避免再次把检索到另一张表单当作题目前提错误。这改善了诊断边界，但保留的旧答案仍是原错误答案，不能记作净答对数提升。

**v4 没有复现 v3 在 `bf4f8b37` 上的增益。** v3 的明确“无 1TB 选项”纠错已有正确评分；v4 输出缺证据并保留 UNKNOWN。v4 唯一 dev24 修改候选是 `823d133a` 的 `512GB`，此快照尚无分数；前文对其“固定规格不等于可选尺寸”的证据审查不能冒充本次 Judge 评分，也不能据此填写最终增益。

本节仍只读取原 dev24。新增 44 题未进入本文分析；冻结代码、提示和运行目录均未修改。

## 最终评分补记

2026-09-18 03:48:02 UTC 核对已落盘的 `candidate_results.jsonl` 与 `cohort_metrics.json`：`823d133a` 的 `candidate_score=false`，结果为 `both_wrong`，候选未应用。原 dev24 的配对计分为 **14/24 → 14/24（58.33%）**，`improved=0`、`regressed=0`、`scored_candidates=1`、`applied_revisions=0`。v4 没有复现 v3 在 `bf4f8b37` 上已有正确评分的纠错增益。前面“待评分”均保留为各历史快照当时的状态。

本次 manifest fingerprint：`83609c70944a419e2a1909a7780e83f154c47bd1c2a9701bb7d5a1ed95650e46`。

## 2026-09-18 06:55 UTC 勘误：99bc5d0d 的协议正文已在保存来源中

保留以上历史快照、原判断和评分记录。本次重新核对整题 catalog 后，对前文 `99bc5d0d` 段落的证据描述作以下更正。

原文称“`S1.T1` 只引用公司协议……并未给出该协议正文”。这对 **S1 这个 task 单独而言**成立，但原审查只讨论 S1/S2，遗漏了 `S8 = 435237ce:3`；若据此理解为整题未保存协议正文，则不正确。S8 实际包含 KB0010109、Managing Your Existing Expenses 的正文，包含 Introduction、步骤、规则、Conclusion 及文末说明。

`S8.O53` 明确要求保留与任务关联的重复项并删除其他项；`S8.O56` 规定在所有重复项均关联任务或均未关联任务时保留最旧项；`O59/O62` 规定同日期、同金额时的后续处理。因此，“本题已保存 task/observation 中也没有 merge-review 定义”应被理解为**实际保存的相关协议没有规定该步骤**，不能以“协议正文缺失”来支撑这句话。原文“普通选择记录的复选框不能证明专门 merge-review 步骤”的结论保留；现有正文还提供了真正应执行的保留／删除流程。这是已检索证据未被充分使用的案例，不应归为缺少该协议正文。

已分别重建 v4 与 v5 同题请求，输入 hash 均与各自检查点一致；同题的完整 catalog 及图片绑定相等，均含 `1cf3ac18:task`、`1cf3ac18:17–21`、`435237ce:task`、`435237ce:3` 八项，故 S8 不是 v5 新增的检索内容。

- v4 input hash：`922183006903390f087b458189a1bc08013ffdaee1df3bf4f94beec87f7ebd90`。
- v5 input hash：`fa94acef3c5de53b07d59c9d2deeb03313857914d27570ec7f28bac222c8d727`。
- 共同 catalog SHA256：`5f9c0786463e42a297fc6fbd41131fc666026123c5b98957530eb071ca22c8df`。
- S8 observation SHA256：`235eef8aa58d1ccf0b5677954679717b5f4a0343e24a3c6b39638e7331eaac1c`。

完整核查与限定条件见 [v5 两题来源审查](enterprise_blind_v5_grounding_audit_20260918.md)。本勘误只更新分析文档，没有修改任何 run、checkpoint、代码或评分；也不将此次语义核查冒充候选评分。
