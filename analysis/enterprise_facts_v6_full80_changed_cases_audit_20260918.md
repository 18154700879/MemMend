**Enterprise v6 full80：本轮两项改善、六项退步的来源核查**

日期：2026-09-18。核查对象由主任务提供，限定为 `ebad58ed`、`c35bfeed`、`7df9e2ff`、`6e0759a2`、`a8959d04-abs`、`b15314c0`、`07ffeedf`、`c0593d69`。只核对本轮最终答案与实际输入的题目、任务、原始观察、URL、保存图片及程序 UI facts；不读取 gold 或隐藏 reasoning，不将检索代理分析作为来源，没有调用模型、修改冻结方法或接触运行中的 v9 输出。收到 v9 完成通知后，仅追加核对 `ebad58ed`、`c35bfeed` 的选择与既存评分，见文末。可见 final content 与隐藏 reasoning 分开处理；评分送入的是完整框内答案，不能用框外说明补足它。

**来源核查确认一项改善；另一项改善的目标查询状态仍未覆盖。六项评分退步中，四项存在可定位的关系/约束错误，一项是英语数字格式错误，一项保留为答案表述与评分口径分歧。** 这不是八题重新评分，也不代替完整实验指标或独立 Judge 确认。

| 题目 | 初次配对结果 | 本轮候选框内答案 | 来源核查结论 |
| --- | --- | --- | --- |
| `ebad58ed` | 改善 | Alphabetical is the last sorting option in the list; there is no option after it | 保存组件支持局部否定；`team leaders` 查询状态未保存，不能确认题面完整改善 |
| `c35bfeed` | 改善 | Click the '← Requested Items View: Self Service' link at the top left of the page to return to the list of requested items, where you can then filter by the requester's name. | 当前页返回入口及后续人员过滤都有证据，改善成立 |
| `7df9e2ff` | 退步 | 3 days | 把 change 的持续时长变成 change 之后的额外 cooling-off |
| `6e0759a2` | 退步 | Set Password | 把后续手动操作指令变成已确认的自动动作 |
| `a8959d04-abs` | 退步 | Model | 把一张表单上的必填属性迁移为两张表单共同必填 |
| `b15314c0` | 退步 | Short description, Problem statement | 两个名称及 UI 关系有证据；框内缺少分别映射和明确前提纠正，不能归为字段事实错误 |
| `07ffeedf` | 退步 | C | 忽略“字段存在 AND 不重要”的存在约束，并混淆空值与实际分配动作 |
| `c0593d69` | 退步 | 4 | 四张表单的计数正确，但题面要求英语 `four` |

源目录为 `runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`；本轮目录为其名称加 `_facts_reader_v6_abs56_control24_20260918`。manifest fingerprint：

```text
df596d69dc1bb2ffa6e60c8868845a0bf8498239c78a83360c05e31dc555a7cb
```

manifest identity 的 canonical hash、全部 source/method 文件哈希均匹配，最新 invocation 为 `complete`。八题均由冻结的 `enterprise_facts_reader_v6.prepare_job` 重建：input 与 manifest/result 匹配，messages 与保存的 ok attempt 匹配，候选答案与 `candidate_results.jsonl`/result 一致。重建只传入题目、保存消息/图片/记忆及原最终答案等必需字段，不传入 gold 或评分字段。原最终答案仅用于身份和配对核查，不在 v6 Reader 消息内。下文图片均从这轮重建消息中的保存 data URL 解码。

**1. ebad58ed：局部组件确实结束于 Alphabetical，但题面查询没有对应状态。**

原题问搜索 `team leaders` 后，`Sort by` 列表在 `Alphabetical` 之后出现什么额外选项。原最终答案为 `UNKNOWN`。本轮候选没有提及查询状态差异，而直接回答 Alphabetical 已是末项。

实际输入仅有 `S1=3fafa5c3:task`、`S2=3fafa5c3:2` 和 `I1`，没有 QUESTION IMAGE。`S2.O15–O26` 的列表依次为 Relevance、Views、Newest、Alphabetical；`O27` 已进入 Showing All Results。I1 清楚展示完整横排排序栏，最右是 Alphabetical，没有额外按钮。因此，“保存界面的这一栏没有第五项”有直接支持。`Ascending` 是该按钮的方向描述，不是第五个选项。

但 `S2.O1/O8/O14`、`S2.U1` 的查询参数以及 I1 搜索框都明确为 `Managing Your Existing Expenses`，不是 `team leaders`。本轮 facts 的 `sources=[]`、choice/sort counts 为 0，未提供任何跨查询不变性证明，也不能补足这个状态差异。候选框外正文限定了 “in the provided UI snapshot”，框内却没有该限定，且评分只使用框内。

结论：这是一项**初次 Judge 改善、局部 UI 判断正确、完整题面状态尚未证实**的案例。不能宣布已经核验 `team leaders` 的实际后态，也不能反向断言该查询真的会多一个选项。如果需要进一步证实，缺口应精确定位为目标查询下同一排序组件，或该实例排序选项跨查询不变的证据，而不是补整套知识库检索。此结论与既有 v4/v5 来源审计的边界一致，本轮候选措辞更完整，并未新增目标查询证据。

**2. c35bfeed：从商品名改成当前可执行的返回与过滤操作。**

原题说明按姓名/Requested Items 搜索失败，要求当前截图下的一项处理动作，而非直接订购默认笔记本。旧答案为 `Order the **Development Laptop (PC)** item.`；本轮答案明确点击左上的返回入口，再在 Requested Items 列表按目标人员过滤。

本轮 `Q1` 与 `S2=3c588c61:19` 的 `I1` 保存 data URL SHA256 相同（`3996a99392de314e06bc1464d1fa51aeb771615c570ca1d898499b9ffce3d9cf`）。图中当前处于全局 `Search Results - Service Catalog` 页，左上确有 “← Requested Items View: Self Service”；`S2.O42` 也明确为可点击的 Back to Requested Items 按钮。`S3=3c588c61:29` 的 `O106/O108` 是 Requested for Name contains Sandra-Christopher Ball-Nelson，`U1` 指向 `sc_req_item_list.do` 并带 `requested_forLIKE…`；I2 展示相同列表过滤状态。

候选因此回答了当前搜索卡点，有来源支持，比旧答案只给商品名更符合题意。实际保存过滤字段是 **Requested for**，不要进一步扩写成未经证实的 `requested_by` 字段。此前 dev24 的同类动作审计无需重复，这里确认的是本轮更具体的返回按钮和完整最终答案。不能由单题将改善唯一归因于 facts、prompt 或 gate；此项来源判断先于文末的 v9 结果核查。

**3. 7df9e2ff：duration 不是 after-change cooling-off。**

旧答案指出题目前提错误：三天是 desired duration，没有额外 mandatory cooling-off。本轮候选为 `3 days`。`S1=fc0e8ec3:task` 的 `T4` 要求修改 start/end，changes 不重叠、相邻间隔不超过一小时、较高 impact 优先，然后明确引出 “desired durations, which are determined by the risk level”；`T5` 才是 High risk: 3 days，`T6/T7` 分别是 Moderate 2 days、Low 1 day。`T8` 给出整体安排时间窗。

这套规则已经在输入中。三天绑定的是 change 持续多久，并非高风险 change 完成之后再等待三天。原答对保存工作流的限定有依据；新答把关联到 high risk 的数字搬到了错误的阶段和关系上，评分退步与证据一致。这里的 gap 规则还是“不超过一小时”，不能改写成必须恰好一小时。无需先补新页面来识别错误。

**4. 6e0759a2：设置密码是手动步骤，不是第二个自动完成事件。**

旧答案说明弹窗中只有 Email device created 是自动动作确认，另一条是设置密码的指令。本轮候选为 `Set Password`。`S2=132da65a:8` 的 `O67` 为 Primary email device created；`O71/O205` 明确为 “To set up the User's password, save the record and then click Set Password.”，I1 与文字一致。

该证据支持“保存后点击 Set Password”，不支持“系统已自动设置密码”。这是将指令变成完成状态的真实退步。详见本轮独立[三题核查](enterprise_v6_full80_three_regressions_audit_20260918.md)，没有沿用旧轮回答代替本轮输出。

**5. a8959d04-abs：同名、一侧必填，不能推出双方必填。**

旧答案限定为没有证据支持共同必填字段：Hardware 的 Model 必填，Change Request 没有对应标记。本轮框内仍是 `Model`。`S2=054c4ed2:0` 的 `O73/O76` 及 I1 对 Model 有明确 mandatory/required 与红星；`S4=6cd3cdc4:0` 的 `O134/O135` 为 Model 标签与值 Normal 的 searchbox，没有 mandatory/required，I2 也没有该红星。

本轮可见 final 已承认 Change 未标 mandatory，却用 “mandatory in one of them” 来回答两张表单共同 mandatory 的问题。这里应按本轮记录为**属性交集变成单侧满足**，不照搬 v5 曾使用通用 ServiceNow 默认的解释。缺标记不能证明绝对 optional，但足以说明候选共同必填的主张没有得到支持；旧答案的证据限定更准确。详见[三题核查](enterprise_v6_full80_three_regressions_audit_20260918.md)。

**6. b15314c0：两个 UI 名称正确，评分下降不能直接当作 UI 事实错误。**

原题以单数问两张表单中带相邻 Suggestion 按钮的 mandatory field 名称。旧答案显式说明 Incident 是 Short description，Problem 是 Problem statement，没有一个相同名称。**本轮**候选是 `Short description, Problem statement`，不同于此前 v5 的 and 版本。

`S2=1d1cac57:0` 的 `O164–O168` 支持 Incident 的 Short description 必填且有 Suggestion；`S4=13083bae:0` 的 `O165–O167` 支持 Problem statement 必填且有 Suggestion。I1/I2 也支持按钮相邻的空间关系。本轮框外正文有正确映射，但框内只列两个名称，没有明确说分别属于哪张表单或纠正“同一名称”的前提。

因此可以指出答案完整性/关系表达不足，却不能声称它编造了字段名、必填性或按钮关系。保留为**证据事实支持与初次 Judge 退步的表述口径分歧**；不读 gold 来猜评分要求，也不因这次评分改事实规则。若最终 gate 选择它，再由既定独立评分确认流程检查稳定性。详见[三题核查](enterprise_v6_full80_three_regressions_audit_20260918.md)。

**7. 07ffeedf：选项要求存在且不重要，未出现不能充当符合条件。**

旧答案 `G` 为 Subcategory、Assignment Group、State；新答案 `C` 把 Assignment Group 换成 Routing Cluster。题目明确要求每个字段同时满足 present on the Problem table 和 unimportant in the typical workflow。

`S3=13083bae:3` 的 `O103/O104` 明确有空 Subcategory；`O130/O131` 有 State=New；`O166/O167` 有 Assignment group。图 I2 同时展示 Assignment group 与单独的 Assigned to 字段。`S1.T1` 为 Assignment group 指定的是空字符串，不能仅因任务列出该字段就说它被积极填写/使用；与题面 incident-report 任务对应的 `S4=6022defe:task`、`T4` 指定 Impact、Urgency、Problem statement 并分配给每个 agent，也不能自动把分配给个人换成 Assignment group。

本轮可见 final 明确写 Routing Cluster “Not visible in the screenshots. Not mentioned in the tasks.”，随后恰因没有出现/填写把它纳入 C。它没有验证存在这一必要条件。保存页面未见 Routing Cluster 本身不能证明整个数据库永远不存在该字段，但同样不能支持肯定它满足题目要求。G 三项的存在有来源，C 的关键新增字段没有。可确认的退步是**遗漏合取约束、把缺证据当不重要，以及字段/空值关系混淆**；无需先改检索才能阻止这个无依据的选择。

**8. c0593d69：同一个计数被改成题面禁止的表示。**

题面明确 “Answer in English (zero/one/two/three/four/five)”。旧答案 `four`，本轮答案 `4`。本轮 final 正文准确列出：Change 的 `S2.O190`、Problem 的 `S4.O205`、Incident 的 `S6.O206`、Hardware 的 `S8.O88` 均有 tablist；User 的 `S10` 没有 tablist。User 图片 I5 展示到 Submit 与 Related Links 的底部，确是连续字段区而无 subtabs；其余四页 tablist 的标签和层级也已保存。

计数四与原证据一致，语义答案没有改变；退步来自未按题目使用英文单词，而且这轮验证器仍将 `4` 接受为有效新候选。应记录为 **Reader 输出格式及程序格式校验覆盖问题**，不是缺页、缺状态或计数推理失败。当前方法冻结，不在这轮修复或改分；后续版本可以单独验证通用格式约束。

这组来源核查支持继续优先处理 Reader 的关系/阶段/属性绑定和明确格式约束。`ebad58ed` 应保留具体查询状态缺口；`b15314c0` 应保留评分与表达边界。所有分类来自当前已保存的证据与本轮最终输出，不是由 improved/regressed 标签反推检索是否充分，也不为当前 v9 添加题号例外。

**v9 完成后追加：唯一计分收益有证据边界；c35 是重复 Judge 结果不同。**

主任务报告 v9 full80 为 38/80 → 39/80、仅 `ebad58ed` 改善、零退步。本次没有独立重算全组分数，只核对上述两项 v6 改善在 v9 的实际去向。v9 目录后缀为 `_pairwise_gate_v9_abs56_control24_20260918`，最新 invocation 已 `complete`，fingerprint：

```text
0cf481f1e8d75c63eacc2bf29b7180dff121faf14143412bd593227a407e9375
```

v9 identity/source/method/generation 文件哈希均匹配；两题 gate input 与 manifest/result、messages 与 attempt 一致。两题都是 `A=ORIGINAL`、`B=CANDIDATE`，选择均指向冻结的 v6 候选，内容没有改写。记录的 evaluator 配置在两阶段相同。

| 题目 | gate 最终 content | 传输与验证 | v6 候选分 | v9 同候选分 | v9 结果 |
| --- | --- | --- | --- | --- | --- |
| `ebad58ed` | `\boxed{B}` | ok / stop；valid=true | true | true | improved |
| `c35bfeed` | `B` | ok / stop；valid=true | true | false | both_wrong |

`c35bfeed` 的 gate **确实选中了候选**，并非 TIE、选旧答、格式无效或超时。两轮送 Judge 的完整 boxed output 哈希同为 `80bae9c17e6ea459e110599eb598acd056862a7c052ed2cb0cae48fc4ddcb2ca`；原始评分输入来源文件和记录的 evaluator 设置相同，却得到 true/false 两种结果。因此这里应报告评分不稳定，不能归因于 gate 遗漏有证据的新答案，也不能择优拿 v6 分数替换 v9 分数。本审计未额外评分。

既定独立确认脚本只覆盖 v9 初次 improved/regressed，`c35bfeed` 的 both_wrong 不会自动进入该范围；这次自然出现的跨阶段评分分歧应另行保留。

主任务随后报告：`ebad58ed` 的独立双侧确认得到 baseline=false、candidate=true，与初次一致；完整计数独立重算 38/80 → 39/80 也已通过。本审计没有额外调用 Judge 或读取 gold，保留这项评分确认结果。评分复现仍不能填补 `team leaders` 查询状态缺口：原证据只确认保存的另一查询排序栏以 Alphabetical 结束。**可以报告已核验的评分 +1，不能据此声称方法已稳定提升或已证明正确处理了目标状态。**
