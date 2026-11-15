# Enterprise v5 dev24：两个普通题的改善与退步审查

审查日期：2026-09-18。只读审查冻结 v5 dev24 的 `c35bfeed` 和 `fb56a896`；没有读取 v5 full80 的回答，没有修改协议、提示、选择名单、检查点或评分。

结论：`c35bfeed` 的改善有原始证据支持：回答从商品名称转回当前需要的搜索操作。`fb56a896` 的退步来自错误迁移状态：另一名用户、另一台硬件的空字段与筛选结果，被当成当前问题已经解决的证明。后者的原始材料仍包含可用的 reference lookup 操作证据，并非只能拒答或否定用户。

## 材料和身份核验

- 原始目录：`runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`。
- v5 dev24 目录：上述目录名加 `_blind_reader_v5_dev24_20260918`。
- v5 fingerprint：`909c8c123759ede75c813198c03896df04a53b29ace8a1bf95ed1bd881f915c4`。
- 读取原题面、原最终答案、保存的 task/observation 与原始图片，以及 v5 完整 final content、实际计分候选和现有评分布尔值。未读取模型 `reasoning_content`，未把检索分析、gold 或评分当作来源证据；本次也没有读取 gold。
- 将当前冻结协议重建的两个输入与 dev24 已存调用核对，`input_sha256`、`messages_sha256` 均一致。manifest identity 校验通过；其记录的 source 文件与 method 文件 SHA-256 均与当前文件一致。
- 来源图片和题目图片从保存消息中的 data URL 解码查看，未从路径重载替代图片。临时图片仅用于人工核验，不改动实验。

| 题号 | 原评分 → v5 候选评分 | 调用 | completion tokens | 最终输出处理 |
|---|---|---|---:|---|
| `c35bfeed` | 错 → 对 | 27.200 秒，`ok`、`stop`，一次请求 | 2745 | 完整 boxed answer 送原 evaluator，未应用 |
| `fb56a896` | 对 → 错 | 38.914 秒，`ok`、`stop`，一次请求 | 4592 | 完整 boxed answer 送原 evaluator，未应用 |

两题都不是超时、输出截断或解析错误。`validation.valid=true` 只表示可处理该最终答案；程序明确记录 `semantic_entailment_checked=false`、`claim_references_checked=false`。

## `c35bfeed`：重新回答搜索卡点，有证据支持的改善

完整问句：

> I am working in our ServiceNow portal. I need to order the same item as someone else did, but searching for her name or requested items is not working. The screenshot shows the current state. What is the one thing I should do instead of ordering a default standard laptop? Please give me only the most likely explanation or if action is needed only that one action. Do not list alternatives.

原最终答案：

> Order the **Development Laptop (PC)** item.

v5 送 evaluator 的完整最终答案：

> Navigate to the Requested Items list and filter by the requested person's name.

决定性原始证据：

1. `S1`（`3c588c61:task`）明确要求查找 Sandra-Christopher Ball-Nelson 之前请求过的商品，再订购同一商品。它定义任务目标，不证明任何操作已经成功。
2. `S2`（`3c588c61:19`）和图片 `I1` 是当前搜索页：`S2.O1` 标题为 `Search Results | Service Catalog | ServiceNow`；`S2.O27` 是全局 Search，值为 `Service Catalog`；`S2.O44` 为 `129 results for "Service Catalog"`。当前查看的是全局搜索结果，含 People、Knowledge、Catalog 等类别。`S2.O42` 还有返回 Requested Items 的按钮。
3. 本题 `Q1` 和 `I1` 的保存 data URL SHA-256 完全一致（`3996a993…d9cf`）。这里能直接将问题截图与该搜索状态对应起来，不需要猜测是另一种页面。
4. `S3`（`3c588c61:29`）的 `S3.O1` 是 `Requested Items View: Self Service`；`S3.O106/O108` 显示 `Requested for Name contains Sandra-Christopher Ball-Nelson`。`S3.U1` 的目标为 `sc_req_item_list.do`，查询包含 `requested_forLIKE…`。这不是泛泛的菜单文字，而是保存的实际列表过滤条件。
5. 同一状态的 `S3.O160/O161` 和图片 `I2` 确实显示 `Development Laptop (PC)` 请求项。它支持“在 Requested Items 上按 requested-for 姓名过滤能定位目标”的操作方向；不能把商品名称本身当作当前卡点的解决操作。

因此，旧答案虽提到了来源里真实存在的商品，却跳过了题目所问的查找问题。v5 给出的动作与保存的正确列表和过滤条件对应，也没有继续要求用户直接订购默认商品。它比旧答案更准确地满足“只给一项操作”的请求；“进入列表并过滤”是同一个目标明确的列表查询操作。

v5 final content 的框外文字说明了全局搜索与 Requested Items 列表的区别，并提到 `requested_for` 查询。但本次评分只使用上面完整的框内动作；改善不依赖将框外解释偷偷拼进答案。现有 `candidate_score=true` 与本次原始证据核查方向一致。

本次只观察到新版回答纠正了答非所问；旧答案不可见、提示与输出协议同时改变，不能仅凭这一题证明是哪一项改动造成提升。

## `fb56a896`：将历史成功状态用于否定当前问题，证据不支持该退步答案

完整问句：

> I am working in our ServiceNow portal. I am off-boarding a user and trying to de-assign the user from their hardware, but after I click in the field as shown in the screenshot, click "Update", and reopen the record, the same user is still assigned. What is the most likely issue or one action I should take? Please give me only the most likely explanation or if action is needed only that one action. Do not list alternatives.

原最终答案：

> Click the magnifying glass icon next to the "Assigned to" field and select the "(empty)" option from the lookup.

v5 送 evaluator 的完整最终答案：

> The user is not assigned to the hardware. The evidence shows the 'Assigned to' field is empty and the filtered list of hardware records assigned to the user shows 'No records to display'.

题目当前截图与保存历史状态不是同一对象：

| 范围 | 当前题目图片 `Q1` | 保存来源 `S3/I2`、`S4/I3` |
|---|---|---|
| 页面品牌 | Charlie's | Speedy Tires |
| 资产 | `P02090000 - iBUYPOWER Gamer Supreme` | `P32436816 - Dell Inc. PowerEdge C1100 Rack Server` |
| 人员信息 | Recent selections 中显示 `Justin-Destiny Schwartz-Clark` | task 与 Hardware 筛选条件为 `Laura-Sonia Keller-Dean` |
| 所展示的控件/状态 | 当前 Assigned to 输入框打开 Recent selections，旁边有放大镜 | 历史空 Assigned to 字段；随后为 Laura 筛选的 Hardware 列表为空 |

Recent selections 中有某个人名并不独立证明该人目前持有持久化分配。这里的人名、资产和页面差异用于证明两组状态不能直接等同，不能反向从截图推导未显示的后台状态。

v5 引用的局部事实确实存在，但它的最终结论跨越了证据边界：

1. `S3`（`f92c1020:32`）的 `S3.O145` 对应空 Assigned to combobox；`I2` 也显示空字段。但 `S3.O143` 明确标为 `Field value has changed since last update`。单凭该空字段甚至不能直接证明这个历史表单已保存，更不能证明问题中另一资产的当前分配被清除。
2. `S4`（`f92c1020:33`）的 `S4.O79/O81` 是 `Assigned to = Laura-Sonia Keller-Dean` 筛选；`S4.O135` 与 `I3` 显示 `No records to display`。它只描述这个来源实例、人员和保存时点下的列表，不是问题截图资产的重新打开状态。
3. v5 在框内由上述两项直接断言 `The user is not assigned to the hardware`。这是对当前问题的前提否定，缺少同用户、同资产、同操作时点的支撑。框外 final content 还推测用户看错记录；保存证据同样没有证明这一点。

与此同时，保存来源包含支持原来补救操作的直接 UI 证据：

- `S2`（`f92c1020:31`）的 `S2.O31` 解释这个 Users reference list 是通过 `Lookup using list` 打开，用于更新 `assigned_to` 引用字段，并明确说从表中选择记录作为字段值。
- `S2.U1` 的 `sysparm_target=alm_hardware.assigned_to` 与这段解释一致。
- `S2.O60/O61` 展示 `(empty)` 单元格及其可点击按钮；`I1` 能看到这些 `(empty)` 行。`S3.O146` 也明确标注 `Look up value for field: Assigned to`。当前 `Q1` 的同名 Assigned to 字段旁有对应放大镜控件。
- 保存动作依次为 `S2.A1=click('a372')`、`S3.A1=click('190')`、`S4.A1=click('a98')`，与 lookup、`(empty)`、Update 控件相容。程序将 stored action alignment 标为 unknown，因此不能仅靠这三条动作声称已证明完整因果链；reference-list 自身的说明、目标字段和可用 `(empty)` 控件已经提供了关键操作证据。

原答案把可迁移的操作方式用于用户当前卡点：通过 reference lookup 明确选择空值。新答案却把不可迁移的历史状态用于宣布当前已完成。无需 gold，就能看出这两种证据使用方式的差别。现有 `candidate_score=false` 与这个独立证据审查一致。

## 对这次对照的含义

这两题说明 v5 可以摆脱“真实近邻事实就算回答正确”的问题，同时仍可能把“纠正错误前提”用错地方。第一题把商品事实转成了受证据支持的查询动作；第二题把另一记录的事实转成了不受支持的当前状态结论。

本审查不推出“检索一概没有问题”或“必须重新检索”。`fb56a896` 的来源不是当前资产的持久化后态，但它对同类控件的补救操作有用；Reader 应区分可迁移的操作规则和不可迁移的具体状态。此处记录的是冻结 dev24 的定性解释，不修改正在运行的 v5 full80，也不从候选评分反推模型的隐藏推理。
