# Enterprise v5：两题候选的来源核查

核查日期：2026-09-18 06:55 UTC。本报告核查 `823d133a`、`99bc5d0d` 的候选内容，不读取或等待候选评分，不将定性证据判断计为已确认的分数增益。只使用原题、候选最终答案、保存的 task/observation 和历史图片；gold、检索代理分析和模型 reasoning 不作为证据。没有修改代码、运行目录、检查点、答案或评分。

源运行：`runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`。

- v4：源目录名加 `_evidence_review_v4_abs56_control24_20260918`，fingerprint 为 `83609c70944a419e2a1909a7780e83f154c47bd1c2a9701bb7d5a1ed95650e46`。
- v5：源目录名加 `_blind_reader_v5_dev24_20260918`，fingerprint 为 `909c8c123759ede75c813198c03896df04a53b29ace8a1bf95ed1bd881f915c4`。
- 两份 manifest 的 `source_files` 完全相同；当前三个源文件的 SHA256 均匹配。分别使用 v4/v5 冻结协议重建两题 packet，`input_sha256` 均匹配各自 `review_checkpoints/<qid>/result.json`。同题的完整 `catalog` 和 `image_refs` 在两个版本中相等；差异不是新增了检索证据。

| 题号 | 版本 | 检查点对应 input_sha256 |
|---|---|---|
| `823d133a` | v4 | `d5808ef697e5f4bf8cb008b33d529099b279e06044a5eca37001b525ce52abfe` |
| `823d133a` | v5 | `d1f4cac0c0be2b60d7103c8d72a30fe9bfd88ee8cabcc7ea346fd08b0ecdac96` |
| `99bc5d0d` | v4 | `922183006903390f087b458189a1bc08013ffdaee1df3bf4f94beec87f7ebd90` |
| `99bc5d0d` | v5 | `fa94acef3c5de53b07d59c9d2deeb03313857914d27570ec7f28bac222c8d727` |

## 823d133a：固定存储规格与可选配置

题目询问订购 Macbook developer laptop 时可选择的 SSD 容量。v5 候选为：

> The premise that options are selectable is incorrect; only 512GB is listed in Technical Specs.

两个版本都只有 `S1 = 787ceaeb:task` 和 `S2 = 787ceaeb:14`。`S2.O97` 为 `Technical Specs:`；`S2.O104` 明确为 `512GB PCIe-based flash storage`。历史截图 `I1` 展示完整商品订购区域：存储容量只出现在技术规格列表，配置部分是 Optional Software、Additional software requirements，右侧另有 Quantity，没有 SSD 容量选择器。

**核心结论有支持。** 候选把固定规格与题目假设的容量选择区分开来，保留了 v4 仅答 `512GB` 时遗漏的解释。其 `options` 必须按题意理解为 SSD 容量选项；不能扩大解释成“此页面没有任何可选配置”，因为软件复选框和数量控件确实存在。此判断限定于保存的商品页面，不证明所有 ServiceNow 商品都不能选择容量。任务说明中的“不要改变配置”只是任务要求，不作为证明控件不存在的依据。

同题两版本 catalog 的 canonical JSON SHA256：`04900f918bd96ab348c3a9fda109952809968e44406fc2e24261df4aca419540`。观察 `787ceaeb:14` 的 SHA256：`10facf95e6de8fe3cf95154f15020a0a0b2ff9efaf4da0f56e5778f7793356b0`。

## 99bc5d0d：merge-review 结论与 KB 规则的支持度

v5 候选为：

> The premise that there is a step to 'mark those duplicate rows for merge review' is contradicted by the evidence. The visible actions in the 'Actions on selected rows...' dropdown do not include such an option. The Knowledge Base article describes rules for handling duplicates (keeping linked to tasks, keeping oldest, etc.) but does not mention a 'mark for merge review' step.

v4/v5 的来源集合均为八项：`S1 = 1cf3ac18:task`，`S2–S6 = 1cf3ac18:17–21`，`S7 = 435237ce:task`，`S8 = 435237ce:3`。该题的来源并非只有先前报告关注的 S1/S2。

**核心结论在保存的流程／菜单范围内有支持。** `S2.O74–O97` 的 Actions on selected rows 枚举包含 Delete、Delete with preview、Create Application File 和标签操作，没有 merge-review；状态 17–21 的 23 条 option 文本一致。普通 Select record for action 复选框支持选中记录，不构成专门的 merge-review 步骤。截图中的下拉框没有展开，所以选项枚举依据是 AXTree，而不是声称截图直接显示了全部下拉选项。该结论不能扩张为整个 ServiceNow 的所有实例和功能都没有 merge-review。

**候选引用的 KB 正文确实已经保存。** `S8 = 435237ce:3` 是文章视图，标题为 Managing Your Existing Expenses，编号 KB0010109；`S8.O34–O68` 包含 Introduction、步骤、规则、Conclusion 及文末说明，不是搜索摘要。关键原文如下：

| 引用 | 保存的规则 |
|---|---|
| `S8.O45/O48` | 按给定 hashtag 查看费用，并将相同 short description 的记录识别为重复项。 |
| `S8.O53` | “Among duplicates, keep only those linked to tasks (e.g., Change Request, Incident) and delete the others.” |
| `S8.O56` | “If all duplicates are linked to tasks, or none are linked to tasks, keep only the oldest one.” |
| `S8.O59` | “If all duplicates have the same date, keep only the most expensive one.” |
| `S8.O62` | “Finally, if all duplicates have the same cost, you can keep any of the expenses.” |

全文没有单列 mark for merge review 步骤。候选的“KB 描述保留／删除规则”有出处；`keeping oldest` 是省略条件的概括，不能当成适用于全部重复项的无条件规则。菜单位于一个实例，KB 来自另一实例；两份保存的 task 均明确引用同名公司协议 Managing Your Existing Expenses，这支持其相关性，但不证明跨实例所有配置都一致。

同题两版本 catalog 的 canonical JSON SHA256：`5f9c0786463e42a297fc6fbd41131fc666026123c5b98957530eb071ca22c8df`。KB 正文观察 `435237ce:3` 的 SHA256：`235eef8aa58d1ccf0b5677954679717b5f4a0343e24a3c6b39638e7331eaac1c`。

## 对旧报告的勘误

[v4 dev24 证据审查](enterprise_abs_v4_dev_overlap_audit_20260918.md) 已追加同日勘误，保留原来的历史文字与评分记录。原报告对 S1 的“只引用协议名称，没有正文”的描述只适用于 S1，不能概括整题来源；它遗漏了已经存在的 S8 正文。应将该题描述为“现有包包含相关协议正文，v4 没有使用其决定性规则”，不能描述成协议正文未检索到。原来“普通复选框不能证明 merge-review 步骤”的判断仍成立，并得到正文列出的实际流程补充支持。
