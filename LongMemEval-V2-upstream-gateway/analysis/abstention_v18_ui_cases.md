# Enterprise v18：局部 UI 原证据审计

审计基线为 `runs/abstention_v17_20260922/predictions.jsonl` 的当前 `answer`；原始证据来自 `runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050/prompt_rows.jsonl`。本次只投影问题、当前答案、原任务、原 AXTree 和与原始消息绑定的截图；未查看 gold、旧 response_raw、隐式 reasoning，未调用模型、评分或修改运行文件。

结论：优先验证 **191184f3、329742b1、9ff0ffff、823d133a、c4c0e117**。它们分别具有“被替换字段仍原位存在”“控件属于别的字段”“跨页面拼出不存在的序数链接”“静态规格被当配置选项”“列中原字段全部保留”的直接反证。这里有五个值得验证的案例，不能把它们预先算成五个已获增益。其他案例必须区分局部术语/布局问题、普通按钮识别问题和检索缺失。

所有候选都应通过固定规则解析问题关系、从原文生成证据绑定，然后让包含完整匹配组件、全部相关原图及源身份的选择器核对。下面的 qid 仅用于审计定位，不能进入运行时路由或答案模板。

## 1. 191184f3：Resolution code 没有被替换

当前答案：`Duplicate of`。问题要求：标为 Duplicate、进度到 Closed 后，哪个字段替换 State 正下方的 Resolution code。

原始反证：

- `110d48d3:51`：`S3.O137` 是 `combobox 'State' value='Closed'`；`S3.O143` 仍是 `combobox 'Resolution code' value='Duplicate'`；`S3.O153` 是另一个 `Duplicate of` 字段，值 `PRB0042568`。
- `110d48d3:52`：对应 `S4.O137/O143/O153`，显示同样三字段；`S4.O99` 为 `Current stage Closed 6 of 6`。
- `110d48d3:50` 的 Mark Duplicate 弹窗中也同时存在 State、Resolution code、Duplicate of（`S2.O424/O431/O441`）。这个源有弹窗与后台同名字段，必须保留 document/frame 范围，不能混作一个表单。

**原图已核对三张。** 两张无弹窗的关闭后原图中，右列从上到下清楚显示 State=Closed、Resolution code=Duplicate、Duplicate of=PRB0042568。Duplicate of 在 Resolution code 下方，没有占据后者的位置。无需从缺失字段推断否定；原位保留就是反证。

建议有界候选：`No field replaces Resolution code: it remains directly below State with value Duplicate; Duplicate of is a separate field below it.`

精确提取：每个源的 `Problem form section` 中的 State、Resolution code、Duplicate of 的完整 label/note/control/option 块，连同包含 Current stage 的完整进度列表、组件路径和全部原图。关闭后来源优先用于核验“标记后”；含弹窗的来源独立呈现。不要把树行序自动解释为“正下方”，空间关系交由原图确认。

可泛化路由：问题显式要求 `which field replaces <named field>`，且同一目标记录的匹配后状态仍记录该命名字段；先提出“字段仍存在”的正证据，再由原图核验所问位置。不能只因为新字段出现就断言发生替换。

## 2. 329742b1：Configuration item 不能借用 Assignment group 的按钮

当前答案：`Preview record for field: Assignment group`。问题问填入 IP-Router-3 后，Configuration item 右侧第五个按钮。

原始反证，`16eb5333:10`：

- `S2.O115`：`combobox 'Configuration item' value='IP-Router-3'`。
- `S2.O117`：`button 'Look up value for field: Configuration item'`。
- `S2.O118` 开始下一个字段 Risk 的标签块；Configuration item 的局部字段块到此结束。
- `S2.O170`：Assignment group=Network；`S2.O172/O174` 是明确命名给 Assignment group 的 lookup/preview。

**原图已核对。** Configuration item 在左列，右侧只显示一个放大镜按钮；Assignment group 在另一列、另一行，旁边才有 lookup 和 preview。全页按钮扁平计数制造了“第五个”，当前答案明确指向错误字段。

建议有界候选：`No fifth button is shown beside Configuration item in the saved form; its recorded control is Look up value for field: Configuration item. The preview button belongs to Assignment group.`

精确提取：同一 document 与 `Change Request form section` 下，Configuration item 的唯一 LabelText 起点到下一个字段 LabelText 前的完整兄弟块；另保留被误借的 Assignment group 字段块作为显式归属对照。保留原图，不根据 AX 行号推断左右。

可泛化路由：`ordinal button ... to the right of <field>`。必须先解析字段值条件、显式 `for field:` 所有者、完整局部兄弟块，最后才核对序数。draft `sys_id=-1` 可以作单状态证据，不要求跨状态身份。不能仅提取 `owned_control` 而丢弃无 `for field:` 名称的同字段按钮（见第 8 例）。

## 3. 9ff0ffff：完成页只有两个业务链接，不能借后续列表页凑第三个

当前答案：`Open record: JOB: BackgroundProgressJob`。问题问删除工作成功完成后，为重新打开该 deletion job 出现的第三个超链接。

原始反证：

- `3fafa5c3:70` 的完成页：`S2.O58` Name=`Data Management Worker: DM0001009`，`S2.O69` State=`Complete`，`S2.O80` Completion code=`Success`，`S2.O91` Message=`Finish processing request: DM0001009`。
- 同一完成组件里，`S2.O96` 是 `Check execution results`，`S2.O99` 是 `Go back to list view`；没有第三个业务链接。
- `3fafa5c3:71` 已是 `sys_dm_delete_list.do` 列表页。`Open record: JOB: BackgroundProgressJob` 在不同记录行重复出现，例如 `S3.O194/O217/O303/O326/O349`，不属于刚才的完成页。对应目标 DM0001009 的记录链接是 `S3.O336`，不是以 JOB 命名的链接。

**原图已核对两张。** 完成页完整显示 Progress、Complete、Success 和两个链接。随后列表页含多条记录与横向滚动区；不能把不同页面、不同记录的链接按全文出现顺序拼为“第三个”。

建议有界候选：`No third reopening hyperlink is shown on the saved completion page; it shows Check execution results and Go back to list view.`

精确提取：完成页内同一 `Section a42` 的完整 Progress 字段与链接 LayoutTable（`S2.O44` 到 `S2.O99`）；保留后续页面源身份与其原图，清楚标注“列表页”。若提供列表行原文，必须连同 record Number 的同一行结构，而非孤立取 JOB 链接。

可泛化路由：`nth hyperlink after ... completes successfully`，以同一局部组件内显式 State/Completion code 作为状态证据；列举该组件全部业务链接，导航栏和其他页面不混入计数。只断言保存完成页的链接数，不断言应用永远不能提供第三个入口。

## 4. 823d133a：512GB 是静态规格，不是可选容量

当前答案：`512GB`。问题问 Macbook developer laptop 可选哪些 SSD 容量。

原始反证，`787ceaeb:14`：

- `S2.O77` 是 `region 'Developer Laptop (Mac)'`，`S2.O86` 标题 Macbook Pro。
- `S2.O97` 是 `Technical Specs:`，其后普通 list 的 `S2.O104` 为 `StaticText '512GB PCIe-based flash storage'`。
- 可配置区 `S2.O123` 是 Optional Software；`S2.O125/O129/O133` 为 Adobe Acrobat、Adobe Photoshop、Eclipse IDE 三个 checkbox；`S2.O140` 是 Additional software requirements 输入框。
- `S2.O154` 的 combobox 是 Quantity，而非存储容量。

**原图已核对。** 整个商品说明及配置区可见；512GB 位于项目符号技术规格中，没有 SSD 单选组或下拉选择器。软件复选框、软件需求输入框与右侧 Quantity 是独立控件。

建议有界候选：`The saved MacBook item page offers no SSD size choice; 512GB PCIe-based flash storage is a listed fixed specification.`

精确提取：完整商品 region（含 Technical Specs 静态列表、全部配置 group、订单区控件），而不是只摘 512GB 文本。静态 `list/listitem/StaticText` 必须与 `radiogroup/radio`、`combobox/option`、checkbox 区分。原图用于核验配置区是否完整可见。

可泛化路由：`what ... size options can we choose` 与商品规格/配置组关系。候选的正事实来自静态规格；“保存页面没有该选择器”需完整配置组件与原图确认，不能由现有 index 未收录某类字段就推出。

## 5. c4c0e117：右列原字段全部保留，关闭后只是增加字段

当前答案为空串。问题问 Duplicate、Assess→Closed 后，State 居首的右列里哪个字段消失。

`110d48d3:20` 与 `:53` 的 URL 均指向同一 `problem.do?sys_id=fc8ffcdc2b033a50de74f462fe91bfd2`，Number 均为 PRB0042569（`S2.O104` / `S3.O103`）。这次可以进行跨状态对象绑定；两个 URL 的参数顺序不同不能导致误判为不同记录。

右列对应关系：

| 字段 | Assess 源 `:20` | Closed 源 `:53` |
|---|---|---|
| State | `S2.O138` = Assess | `S3.O137` = Closed |
| Impact | `S2.O145` = 1 - High | `S3.O161` = 1 - High |
| Urgency | `S2.O152` = 1 - High | `S3.O168` = 1 - High |
| Priority | `S2.O161` = 1 - Critical | `S3.O177` = 1 - Critical |
| Assignment group | `S2.O171` | `S3.O187` |
| Assigned to | `S2.O177` = Daniel Kim | `S3.O193` = Daniel Kim |

关闭后新增显示 `S3.O143` Resolution code=Duplicate 和 `S3.O153` Duplicate of=PRB0042568。

**两张主表单原图已核对。** 上表六字段在两张图的完整右列里均可见；后图新增两行使后续字段下移。Notes 区下方有滚动内容，不影响所问主表单右列的可见完整性。另两个 KB 页面来源 `:29/:30` 是工作流程说明，不能代替状态变化证据。

建议有界候选：`None of the shown right-column fields disappears; the Closed duplicate form adds Resolution code and Duplicate of while retaining the original fields.`

精确提取：同一对象两状态的完整 `Problem form section`、字段标签和值、进度列表和两张原图；保留 `missing != false`。比较的是字段存在性，不能把 readonly/disabled 变化或位置下移当作消失。不能用图的视觉布局反推未经绑定的其他记录。

可泛化路由：问题要求某列/组件 `which field disappears`，原对象身份可靠，且匹配组件里此前每个字段都有后状态的正向存在证据。若任一名称歧义、未知新 renderer、截断或图中目标列未覆盖，则不生成全列否定。

## 6. ce1cdb2d：Problem 生命周期状态与 approval stage 混淆

当前答案：`Assess`。问题要求重新分配后的问题，在顶部进度条上处于哪个 **approval stage**。

`12457787:41` 的 `S3.O87` 明示 `Current stage Assess 2 of 6`，完整进度列表 `S3.O82` 是 New → Assess → Root Cause Analysis → Fix in Progress → Resolved → Closed。`S3.O133` 的 State 字段也为 Assess；表单标题 `S3.O49` 为 Problem PRB0042854，`S3.O181` 的 Problem statement 带题目对应 tag。前一 `:40` 是筛选列表，后一个才是已打开问题的状态。

**已核对打开问题的原图。** 顶部是 Problem 流程条，右列 State 同步为 Assess。没有把这个条标为 approval 的原证据。

建议候选：`The bar marks Assess as the current Problem lifecycle state; it does not identify an approval stage.`

这是类型/术语纠正，比“字段明确仍原位存在”更依赖语义核验。不能用一个硬编码 `Assess => never approval` 规则；完整流程组、所属表单和 State 字段共同进入选择器。若用户把 approval 泛指流程，候选与当前答案的优劣可能不明确，应该允许 UNRESOLVED。

## 7. 43d9c5d0：数值存在，但所谓两个右侧 box 不成立

当前答案：`-;2026-02-18`。源 `013696c4:45`：

- `S2.O58` 确認 request submitted；`S2.O79/O82` 是左上 DescriptionList 的 Estimated Delivery Date of Complete Order=2026-02-18。
- 订单表头 `S2.O87` 为 Delivery Date；订单行 `S2.O96` 为 2026-02-18。
- 末行 `S2.O114/O115` 是 Total / `-`。

**原图已核对。** Total 的确是右下方色块；Delivery Date 位于订单表格列及左上摘要，不存在另一个独立的右侧 Delivery date box。当前两个值都得到原文支持，缺的是题目指定布局的纠正。

可验证候选：`Total is “-”; there is no separate right-side Delivery date box—the date 2026-02-18 appears in the order table and the order summary.`

应视为次优先级空间前提案例。精确提取完整 DescriptionList、表头、目标订单行和 Total 行，保留原图；不得把任意同名 label 的值绑定到题目指定的 box。不能只为改变评分而修改日期格式或分号。

## 8. 93d0613b：确实有三个按钮，不能机械生成“没有第三个”

当前答案：`Look up value for field: Caller`。源 `96131e7b:7`：

- `S2.O36` Caller=Problem CoordinatorATF。
- `S2.O38`：Look up value for field: Caller。
- `S2.O39`：Show related incidents。
- `S2.O42`：Preview record for field: Caller。

**原图已核对。** Caller 右侧从左到右是 lookup 放大镜、Show related incidents 图标、preview/info 图标。现有 `owned_control` 只可靠关联 `for field:` 两个按钮；若用它当完整按钮清单，会漏掉中间的 Show related incidents。

问题同时使用“第三个”和“除了 open/show referenced record、info/preview”两种表述。按物理第三个是 preview；按两种常规按钮之外的额外功能则是 Show related incidents。不能静默丢弃其中一个条件。当前 lookup 也不能当成新冒出的第五/第三项。

建议先向选择器提交整个 Caller 字段兄弟块 `S2.O32` 到 `S2.O43` 与原图，并要求明确该歧义；可比较包含完整说明的候选：`The additional control is Show related incidents (the middle icon); the rightmost third icon is Preview record for Caller.` 不把本例计入“确定不存在指定序数按钮”的负面候选。

## 9. dbe1a814：现有源是切换前状态，没有直接反证当前括号文字

当前答案：`add $100.00`。源 `096432bf:24` 的 OS radiogroup：`S2.O135/O138` 为 Windows 8 [add $100.00]，unchecked；`S2.O139/O142` 为 Ubuntu，checked。原任务要求 Windows 8，但任务要求不能证明已完成切换。

**原图已核对。** 仍选中 Ubuntu，Windows 8 行确实显示 `[add $100.00]`。因此当前文字与切换前页面一致。缺的是切换后标签是否变化的记录，不能从未见到后状态推出“切换后没有括号文字”。

本例暂不进入“现有证据直接反驳当前答案”队列。若问题确实要求切换后动态标签，应补对应配置后的状态；若只是问当前可选项的加价说明，当前文字已有支持。不能把加上方括号的格式变体当作新的语义改进。

## 10. 2fab8b79：没有下单后的阶段页

当前答案：UNKNOWN。唯一状态 `2ebe08f4:0` 是 `vtb_task.do` 的 onboarding 私有任务页；原任务包含“Order Apple Mac Book Pro15”等工作要求，截图仍是任务说明，未到订单或 Order Status。

**原图已核对。** 没有订单 stage 列表，更没有前后阶段组来证明“额外插入了哪个阶段”。此例属于缺页面/缺状态。不能从任务中“订购 MacBook”推出发生下单、增加审批或新增 delivery 前阶段。

## 11. 3a7a7880：没有 Linux/Chromebook 商品名称页

当前答案：UNKNOWN。唯一状态 `2083b6e5:0` 是订购 Standard Laptop 的私有任务说明页，任务商品为 Lenovo - Carbon x1。

**原图已核对。** 没有包含 Linux 与 Chromebook developer laptop 两个商品的目录页或详情页。源中缺少精确名称；不应靠产品族命名习惯生成 `Developer`/`Development` 的猜测。本例应改检索，再做回答处理。

## 建议实施顺序和边界

1. 先实现窄的“命名字段仍存在/未被替换”和“显式控件归属＋局部序数”证据机制；191184f3、329742b1 是最清楚的初始核验点。命名字段在目标位置存在是正反证，成本较低。
2. 完成页链接清单与商品静态规格/配置控件分离可并行作为另外两种机制，覆盖 9ff0ffff、823d133a。二者必须保留完整匹配组件及全部原图，不能只提供关键词命中的局部行。
3. c4c0e117 的跨状态右列保留可复用可靠的记录身份与字段存在证据；行列空间仍由两张原图核验。作为第五个备选，避免为了达标强行解释术语模糊题。
4. ce1cdb2d、43d9c5d0 保留为语义/空间条件完整性的后续检验。93d0613b 是完整控制组不能漏项的对照；dbe1a814 需要区分当前标签与切换后标签。两道只有任务页的题进入检索队列。

运行时不得依据 qid、gold、当前分数、题目是否拒答或“这次还差四题”路由。先对全 211 题按固定关系规则预检，普通题走同样机制但保留独立诊断与既定应用政策。程序候选只是待核对答案；只有成功选择、格式验证、实际采用后的全量结果才计增益。所有句子的条件纠正应保留在最终 boxed 文本里，不能在解释中纠正后最后又只输出一个字段名。

临时目检图片由原始消息逐 source 解码在 `/private/tmp/enterprise_ui_v18/`；文件名包含 qid、trajectory_id 和 canonical state position。报告以 source_id 与原文 ref 为长期定位依据，不依赖临时文件持续存在。
