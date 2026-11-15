# Enterprise v18：workflow 原始证据审计

日期：2026-09-22。目的：从已有来源中寻找可泛化的 Reader 修正机制，区分证据足够与需要追加检索的情况。本报告不预测增分，也不按正确答案反推规则。

审计输入：

- `runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050/prompt_rows.jsonl` 中的题目、原始 `memory_context` task/AX，以及 `messages` 中按原始图片顺序匹配的 `image_url` 字节。
- `runs/abstention_v17_20260922/predictions.jsonl` 中的当前 `answer`。
- 未使用 gold、评分、模型既有分析或评审结论；未调用模型、网络，未修改运行结果。图片仅解码到 `/private/tmp/enterprise_v18_audit/`。

以下 `Sx.Oy` / `Sx.Ty` 引用由 `build_source_catalog` 和 `build_index` 从各题原始上下文生成；编号仅在对应题内有效。`轨迹:状态` 是跨题稳定的来源标识。

## 优先级与可复用机制

| 优先级 | 案例 | 已有来源支持的改进 | 限制 |
|---|---|---|---|
| 高 | `99bc5d0d`, `f02bec54` | 完整费用协议约束流程回答：不能从勾选框创造 merge review 阶段，不能从可见字段创造第五个优先条件 | 应说“该保存协议未要求/未定义”，不能宣称整个系统不存在相关能力 |
| 高 | `12f8cfd2` | 区分任务规定的变更与记录已有状态；清空 Assigned to 不推出必须设置某个 State | 图片只证明编辑界面显示的值，未证明已成功提交或普遍离职政策 |
| 中 | `dc41b134` | 区分 History 最近访问链接、当前列表过滤条件与已保存 smart filter | 当前答案描述的点击对象确实存在；主要缺陷是未纠正题目对对象类型的假设 |
| 中 | `bdfef1b9`（补充） | 标签计数以具体 tablist 与表单区域为单位，避免跨组、跨状态相加 | “subform tabs”范围需解释清楚；不能仅凭两个组分别为 5/7 就把所有措辞都回答成 None |
| 中低 | `d72fb64d` | 区分共享平台名称与任务完成页面的模块；保留 Problem / Service Catalog 的不同来源身份 | 当前来源不足以证明不存在更高层的共同模块家族，不应强制生成否定答案 |

优先实现可以覆盖前四个 workflow 案例，但这不是“四题必然改善”的承诺。`7351cbcc` 有菜单归属错误可修，`d1f82e80` 目前没有足够依据强改。`b82d0dd6` 和 `cbcd74ae` 首先缺少目标来源。

## 九个 workflow 案例

### `99bc5d0d`：勾选行不等于标记为 merge review

题目问：筛选 hashtag 费用后，如何把重复行标记为 merge review 再删除。当前答案：`Click the checkboxes in the first column of the table`。

原始任务 `1cf3ac18:task`（`S1.T1`）明确要求遵循 **Managing Your Existing Expenses**。该协议全文保存于 `435237ce:3`，在本题是 `S8`：

- `S8.O40–O48`：先检查带给定 hashtag 的费用，再把 **相同 short description** 的费用识别为重复；同一 hashtag 本身不等于重复。
- `S8.O53`：保留与 task 关联的重复费用，删除其他费用。
- `S8.O56`：若全部或均未关联 task，只保留最旧的一条。
- `S8.O59`：若日期相同，只保留最贵的一条。
- `S8.O62`：若成本也相同，**“you can keep any of the expenses”**；随后是 Conclusion (`S8.O63–O68`)。

原始 Expense Lines 列表 `1cf3ac18:17` 中，`S2.O74–O77` 是 **Actions on selected rows**，包含 **Delete** 和 **Delete with preview...**。这是批量操作控制；它没有为勾选操作赋予“merge review”语义。

可依据现有来源纠正为：保存协议没有要求 merge review 标记；应先按相同 short description 和协议的保留规则判断，再选择待删除记录。不能把所有匹配 hashtag 的行直接当作应该删除的重复记录。

协议原图 `435237ce/3.png` 已检查，能确认知识文章身份和标题；详细规则位于首屏下方，规则内容的依据是完整 AX，不能写成“截图逐条显示全部规则”。

### `f02bec54`：协议结束条件不支持再补一个 Source ID 排名

题目问：除了 Amount、Task、Short description、Date，还有哪个字段是下一重要条件。当前答案：`Source ID`。

同一协议 `435237ce:3` 在本题是 `S2`，关键引用为 `S2.O48/O53/O56/O59/O62`。最后的“同成本可以任意保留”是正面的流程终止依据，支持“该流程没有再定义一个第五优先字段”，不仅是关键词搜索未找到字段。

`Source ID` 确实出现在表单中，但这不等于它是额外排名条件：

- `435237ce:24` 的 `S4.O88`：Source ID 为 `User: John Lopez`；`S4.O167` 的 Task 输入为空。
- `435237ce:25` 的 `S5.O88`：Source ID 为 `Change Request: CHG0031080`；`S5.O167` 的 Task 为 `CHG0031080`。
- 原图 `435237ce/24.png` 已确认上述 Source ID 和空 Task；该图不包含字段重要性排序。

通用机制：把协议的条件链和最终 tie-break 保留在 Reader 输入中，禁止把邻近字段的存在、相关性或显示顺序升级为新的业务规则。

### `12f8cfd2`：已有 State 值不是任务规定的状态变更

题目问：清空离职用户硬件记录的 Assigned to 后，点 Update 前应把 State 设为什么。当前答案：`In use`。

`f92c1020:task` 的完整任务只规定筛选用户资产、清空 Assigned to、删除 Users 记录；其中 `S1.T4` 原文是：

> Edit the hardware asset record by replacing the value of field "Assigned to" with value "".

同一硬件记录的保存表单：

- `f92c1020:24`：`S5.O122` 为 State = In use；`S5.O145` 为 Assigned to = Laura-Sonia Keller-Dean。
- `f92c1020:28`：`S9.O122` 仍为 State = In use；`S9.O145` 为未带 value 的 Assigned to 输入。原始图片明确显示负责人为空、State 为 In use，以及 Update 按钮。
- `f92c1020:30`：`S11.O122` 仍为 In use，但 `S11.O145` 又显示该用户；所以不能把这些截图直接叙述成一次已成功提交的单向状态迁移。

有界回答可以说明：保存任务未指定 State 变更，只要求清空 Assigned to；被检查的编辑表单中 State 仍显示 In use。不要把现有值解释成 offboarding 必须主动设置的值，也不要未经证据改成 In stock / Retired 等常识选项。

### `dc41b134`：History 链接不是已证实的 saved smart filter

题目问：通过打开某 hashtag 的 saved smart filter 找费用。当前答案：点击 History 中 `Expense Lines, Short description contains #SERIES-df9c3c1e-3`。

唯一保存页面 `1cf3ac18:43` 的证据：

- `S2.O13` 是 **Unpinned History menu**；`S2.O18` 是 **filter History menu** 输入。
- `S2.O23` 的链接完整名称还包含 **last visited 1 min ago**。
- `S2.O82` 是展开的 History 按钮。
- 底层列表有 `S2.O160` 的 Filter 区域、`S2.O165` 的 Short description contains 条件、`S2.O235` 的列搜索值 `*#SERIES-df9c3c1e-3`。

原图已确认 History 最近访问菜单和底层条件过滤。可以回答“这是重新打开最近访问的已过滤 Expense Lines 页面”，并说明该证据没有把它标识成 saved smart filter。当前答案的点击对象本身存在，因此这是对象类型和前提校验改进，不能宣称操作必然错误，也不能宣称系统没有保存过滤器功能。

### `d72fb64d`：实际完成页面不同，共同平台不等于共同模块

题目已排除共同的 report/chart 阶段，要求比较问题工作量均衡与库存补货的任务完成页面所属共同应用/模块家族。当前答案：`ServiceNow`。

- `12457787:task`（`S1.T1`）要求按 Agent Workload Balancing 重新分配 hashtag 问题。`12457787:41` 的 `S2.O1/O49` 是 **Problem / PRB0042854**，URL 为 `problem.do`。原图显示 Problem 表单与 Assigned to。
- `013696c4:task`（`S3.T5–T7`）要求为最低库存商品下单补足数量，且不修改其他配置。`013696c4:42` 的 `S4.O55/O61/O136` 是 **Service Catalog / Loaner Laptop / Order Now**；原图面包屑是 **Service Catalog > Hardware > Loaner Laptop**。

这些来源足以说明任务完成页面分别是什么，并识别 `ServiceNow` 只是共享平台层面的回答；但没有完整的模块分类定义，不能据此断言两者绝无共同上层家族。建议输出有来源的页面对比或保留不确定性，不要把“不同页面”机械映射为“没有共同模块”。

### `7351cbcc`：Reports 菜单 sibling 被错当 descendant

题目问：为最大化回报进行投资分配，应先进入 Reports 下哪个模块。当前答案已是否定前提，但把 **On-Call Scheduling** 和 **System Security** 也列为 Reports 内模块。

`1c29cf20:2` 的 All 菜单按 Reports 搜索（`S2.O16`），AX 明确保留层级：

- Reports 应用从 `S2.O55` 开始；其直接模块有 Getting Started (`O62`)、View / Run (`O68`)、Create New (`O74`)、Scheduled Reports (`O80`)、Import Tables (`O88`)、Header Footer Templates (`O94`)、Administration 分支 (`O100`)、Summary Sets (`O170`)。
- `S2.O175` 的 **On-Call Scheduling** 回到应用级同层，下面另有自己的 Reports (`O181`)。
- `S2.O209` 的 **System Security** 也是独立应用，下面另有 Reports (`O215`)。
- 原图确认多个应用分支和独立缩进；首屏只显示 Reports 分支的开头，更多菜单项依据 AX。

因此菜单归属可以在 Reader 侧修正。当前来源只有菜单和事件报告任务，没有投资分配业务说明；菜单没有相应名称不等于证明平台永远不具备该能力。这一例不应作为必然增益案例，也不应让模型编造投资模块。

### `d1f82e80`：现有 Requested Items 答案有直接的任务与菜单支撑

题目问：根据事件报告筛选代理人后，创建额外 device item requests，应去 Self Service 下哪个模块。当前答案：`Requested Items`。

- `0b072635:task` 的 `S1.T5` 明确要求创建 item requests，填写 Item = Galaxy Note 20、Quantity = 1、Requested For，并覆盖 RITM 号码；`S1.T6–T7` 解释按代理人数创建对应数量的记录。
- `0b072635:1` 的 `S2.O19` 为 Self-Service，`S2.O80` 的 **Requested Items** 是其子模块。原图直接确认这个归属。
- 同一菜单也有 Service Catalog (`S2.O37`) 和 My Requests (`S2.O74`)；不能仅凭“device”把答案改成 Service Catalog。

这是应保护的对照例。已存页面没有展示下一步实际创建动作，故不能证明唯一导航路线；但任务中的 RITM 记录创建需求与 Requested Items 标签相符，没有依据把当前答案硬改成否定答案。若要求确认具体导航过程，再检索 Requested Items 列表/New 表单状态。

### `b82d0dd6`：只有匹配规则文章的搜索摘要，缺少声称的 lookup table

题目问：应用预定义匹配规则前，打开哪个页面查看驱动规则的 category-to-priority lookup table。当前答案：`Work Assignment: Assign Incidents to Relevant Agents`。

唯一页面 `96131e7b:3` 是全局搜索结果，不是文章正文：

- `S2.O464–O465` 是该知识文章结果和标题，KB0010138。
- `S2.O481` 摘要说按 **both the category and the priority of the incident** 分配，结尾是 **Follow...**。
- 原图是 Incidents 搜索结果列表；文章结果在首屏以下，标题与摘要依据 AX。

摘要支持该文章与分配问题相关；它既不能证明存在 category→priority 表，也不能证明该表不存在。正确下一步是检索该文章正文和具体映射规则。不要用截断摘要编造完整逻辑，也不要因未找到表就判为假前提。

### `cbcd74ae`：缺失 Reports > View/Run 页面

题目问：与 Incidents with hashtag 相对，财务/费用 dashboard report 链接的前缀是什么。当前答案：`UNKNOWN`。

全部状态 `435237ce:84–90` 是 Expense Lines、History、Managing Your Existing Expenses 私有任务；没有 Reports/ViewRun：

- `S2.O1/S3.O1/S5.O1–S8.O1` 对应 Expense Lines 页面。
- `S4.O1` 对应 Private Task。
- `435237ce:85` 的 `S3.O23/O33` 是带 **last visited** 的 Expense Lines History 链接，不是 dashboard report 链接。

应保留未知并检索目标报表页面或具体报表记录。不能把 History 的 `Expense Lines, Short description contains...` 搬成报表前缀，也不能根据缺页面断言费用报表不存在。

## 补充表单案例

### `bdfef1b9`：独立 tablist 被合并计数的风险

当前答案：Change Request（题目问五种表单中哪种有超过七个 subform tabs）。原始 AX 中的各组计数：

| 来源 | 具体组 | 引用 | 计数 |
|---|---|---|---:|
| `16eb5333:5` Change 创建表单 | Planning / Schedule / Conflicts / Notes / Closure Information | `S2.O189–O198`，tablist a565 | 5 |
| `fc0e8ec3:12` Change 记录表单 | 同上五个主表单 section | `S4.O211–O220`，tablist a599 | 5 |
| 同一 Change 页面 | Affected CIs / Impacted Services/CIs / Approvers / Change Tasks / Problems / Incidents Fixed By Change / Incidents Caused By Change | `S4.O254–O267`，**另一个** tablist a1493 | 7 |
| `054c4ed2:0` Hardware | General / Financial / Disposal / Depreciation / Contracts / Entitlements / Activities | `S6.O88–O101`，tablist a240 | 7 |
| `13083bae:0` Problem | Notes / Analysis Information / Resolution Information / Other Information | `S8.O205–O212`，tablist a558 | 4 |
| `1d1cac57:0` Incident | Notes / Related Records / Resolution Information | `S10.O206–O211`，tablist a561 | 3 |
| `132da65a:0` User | 保存页无 tablist；页面底部是 Related Links | 完整原始 AX 与原图 | 无该组 |

所有六张原图已检查：Change 的五个主表单标签、Hardware 七个标签直接可见；Change 的七个相关列表标签及 Problem/Incident 的标签低于首屏，计数来自完整 AX。User 图显示页面底部 Related Links。

有界结论：保存的主表单标签组没有超过七个，Change 的 5 和 7 属于不同 tablist；不能把 5+7 或两份 Change 状态合成一个 subform 组。程序应输出每组归属/计数/来源，不应只按重复的 `Section Tab Lists` 名称合并。如果题目意图是页面所有分组之和，应把范围说明清楚；原始措辞本身存在范围解释空间。

### `45d1e7f1`：Justification 的 mandatory 条件未被证实

当前答案：Justification。题目同时要求“单词标签、空白、Change 独有、mandatory”。`16eb5333:5` 的 `S2.O204–O205` 确认 Justification 文本框为空，原图也能确认；没有 required 属性或 mandatory 提示。任务 `S1.T14` 要求填写 Justification，但业务任务指令不能自动替代表单 required 属性。

这支持“当前答案没有证明完整条件”，**不**支持把缺失 mandatory 属性转换成明确的 `required=false`，也不足以识别一个替代字段。Incident 中 `S4.O68/O71` 的 Caller、`S4.O164/O167` 的 Short description 有明确 Mandatory 提示，可作为属性绑定的正面对照。

### `eb8cf28b`：calendar ownership 与 mandatory 是两个独立谓词

当前答案：create-request。`fc0e8ec3:13` 的 `S2.O229` 是 Planned start date 输入，`S2.O231` 是 **Select Planned start date date and time** 按钮，原图确认日期选择图标；它们支持日历属于该日期字段。该输入没有已保存的 mandatory/required 标记，题目中的 mandatory 部分未获确认。

Hardware 的 `054c4ed2:0` 图中日历属于 Assigned / Installed 等其他字段，不能凭有日历图标就借给 Planned start date。原图和字段相邻/归属关系足以修复错误绑定；没有 mandatory 证据时仍应保留未知，不能自动断言该字段非必填。

## 实现建议与验证边界

1. **协议完整区段优先。** 当任务显式点名协议且正文已保存时，把步骤、条件、tie-break 和终止句作为一个带来源的完整单元交给 Reader。字段存在、界面工具存在不能增添协议未定义的义务。
2. **标注证据的语义类别。** 区分 `observed_value`、`task_requested_change`、`documented_rule`；只有前者时不能直接回答“should set / must change”。保留原始语句，避免摘要把“没有提到”写成“禁止”。
3. **保留组件所有者。** 菜单保存应用→分支→模块关系；History、Favorites、当前 Filter 分别标注；标签计数以 state + ancestor + tablist identity 为键，不能只按标签名称合并。
4. **多条件问题逐项绑定。** mandatory、readonly、可见值、日历按钮归属、唯一性各有独立证据；unknown 不转为 false。任务要求填写不等于 DOM required。
5. **缺少目标来源时进入检索队列。** 搜索结果摘要应引导打开对应文章，列表/History 不能代替 Reports 页面。检索请求明确缺的是文章正文、报表页还是下一状态，不因当前答案错误就全部重新检索。

先做不依赖 gold 的本地结构验证：完整协议不被切掉、菜单分支不串接、多个同名 tablist 不合并、组件属性不借用邻居、历史链接不冒充保存过滤器。再由主流程冻结方法并运行统一对照；本审计未产生模型结果或新分数。
