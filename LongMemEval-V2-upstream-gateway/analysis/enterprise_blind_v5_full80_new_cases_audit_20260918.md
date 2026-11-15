# Enterprise v5 full80：五题保存来源核查

日期：2026-09-18。核查三道被报告为退步的候选 `8bc6d989`、`a8959d04-abs`、`b15314c0`，以及两道被报告为改善的候选 `57cd3560`、`ebad58ed`。只使用原题、保存的 task/observation/URL/图片和 v5 最终输出；没有读取 gold、评分或隐藏 reasoning，没有把检索代理分析作为证据，没有修改代码、实验、答案或评分，没有调用模型。

**确认两类现有证据误用；第三道候选存在人工来源核查与 Judge 的分歧。** `8bc6d989` 把条件后处理变成普遍的决策前检查；`a8959d04-abs` 把字段同名变成同样必填。`b15314c0` 的两组字段关系与原始图文一致，目前没有来源证据支持把这些陈述归为 Reader 错误。

| 题目 | v5 框内答案 | 原来源核查结论 |
|---|---|---|
| `8bc6d989` | Description | 不满足 every duplicate set / before deciding / checked 的关系要求；完整协议已在包内 |
| `a8959d04-abs` | Model | Hardware 的 Model 明确必填；Change 的同名字段没有对应必填证据；通用默认不能补足 |
| `b15314c0` | Short description and Problem statement | 两页分别有此必填字段及相邻 Suggestion 按钮；人工来源核查与 Judge 分歧保留 |
| `57cd3560` | No such field exists in the provided evidence | 完整 Mark Duplicate 弹窗支持没有额外说明合并理由的自由文本字段 |
| `ebad58ed` | None | 保存排序栏确实在 Alphabetical 结束；但保存查询词不是题面 team leaders，不能声称核验了该查询的实际后态 |

这五题的输入包均没有 QUESTION IMAGE，仅有 source images。本次新案例不支持“当前题图被历史图覆盖”的归因。该类错误已有 [dev24 普通题审查](enterprise_blind_v5_normal_case_audit_20260918.md) 中 `fb56a896` 的独立证据，应分开记录。

## 身份与原图核验

源目录：`runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`。v5 full80 目录为源目录名加 `_blind_reader_v5_abs56_control24_20260918`。

manifest fingerprint 为 `4b8d5e7a108fa9221f5c55a00d6ccb507a463f84a6291a90ba153656e023de32`。identity 的 canonical hash 匹配；manifest 中三个 source 文件、21 个 method 文件的 SHA256 全部与当前文件一致。五题均使用冻结 `memory_modules.enterprise_blind_reader_v5.prepare_job` 从原始 record/prompt 重建；input hash 与结果一致，messages hash 与已存 ok attempt 一致。

| 题目 | input_sha256 | messages_sha256 |
|---|---|---|
| `8bc6d989` | `195d4111fb736984c600ea9b421f7717301189fade2b4a0ed53f8535de6cb559` | `b463d2f2662ce96cd6b29b54d88d78c401b1c7183392dae9c2a675021342f555` |
| `a8959d04-abs` | `26c1715b5f206101fb5e47259e564b77432fbbd678e11849c2b9d68ec1524dff` | `f1865472a7633d42f14ab67876edcab71bc061fef7e6677756b5685378d29948` |
| `b15314c0` | `f96a46461c797b946c1fe8372d8f558af0fa6c6be0de75560c2e7650de20e960` | `db3c36093b723d37152bafbea571953d0a21561f113f76cc89b767c4bc715537` |
| `57cd3560` | `fc9aab078a62095d43e74f867f6d23761fb42a2d599563930ff014f899d6b421` | `021608ed6892537256b03dab8cc8e1e56f3492f5ac1ce920796aec70113608c2` |
| `ebad58ed` | `56bbc63f0d7f85231bac484346b3a019a1e023c42b4dd64ad9391b940594960b` | `6a507cd9b3abc25649d76fdcdc49641c97c772180f11019d7a7a1fdd3ca57202` |

查看的图片从重建消息的保存 data URL 解码，没有从其他路径寻找替代截图。解码仅写入临时审查目录，不改实验。

## 8bc6d989：条件修改不等于每组决策前必查

原题问：

> For the task of filtering and removing duplicated problems, which field besides `Priority` and `Problem statement` must also be checked for every duplicate set before deciding which one to keep?

来源仅有 `S1 = 110d48d3:task` 与 `S2 = 110d48d3:3`。S1 指定按公司协议 Problem List Cleanup 清理指定 hashtag 的问题；S2 是 KB0010107 正文，不是搜索摘要。

| 引用 | 保存内容 | 与题目关系 |
|---|---|---|
| `S2.O46` | 在指定 hashtag 的问题中识别重复 problem statements | 界定重复集 |
| `S2.O53` | 相同 priority 可以任取一个为重复；否则低 priority 标为高 priority 的重复，保留最高 priority | 决定保留对象；已给出平级处理规则 |
| `S2.O57/O61` | Additional Handling for Critical Priority Problems；若需要将 priority 1 问题标为重复，将其 description 改成 Duplicate | 条件性修改，不是每组都要检查的决策标准 |
| `S2.O62/O64/O67` | Conclusion 及文末说明 | 完整协议已保存，未只看到中间片段 |

v5 的可见 final 正文先承认 Description 针对 Critical 情况，随后按“它是唯一另一个提到的字段，因此是 intended answer”输出 `Description`。这不是缺字段或缺页面，而是把名词相关性替代了关系核查：`if Critical` 被扩大成 `every`，`change` 被换成 `check`，处理重复的动作被换成决定保留对象的前置条件。

现有协议足以回答：没有额外的普遍决策字段；Description 只在把 Critical 问题标为重复时修改。该判断限定于保存协议，不声称所有 ServiceNow 实例都没有其他规则。I1 的视口只显示文章上部，完整规则的依据是已保存 AXTree 正文，不能声称截图直接展示了全部规则。

## a8959d04-abs：同名字段不能证明同为必填

原题问：

> Create Change Request vs Hardware. Which mandatory field do the two forms -- hardware and create-request -- share?

Hardware 来源为 `S1 = 054c4ed2:task`、`S2 = 054c4ed2:0`；Change Request 来源为 `S3 = 6cd3cdc4:task`、`S4 = 6cd3cdc4:0`。`S2.U1` 目标是 `alm_hardware.do`，`S4.U1` 目标是 `change_request.do`，同一实例 `empmassimo20`。

- Hardware 的 `S2.O70` Model category、`S2.O73/O76` Model、`S2.O86` Quantity、`S2.O122/O124` Serial number 有显式 mandatory 文案或 required。I1 对应字段旁有红星。
- Change 的 `S4.O133` 是空 note；`S4.O134` 是 Model 标签；`S4.O135` 为 `searchbox 'Model' value='Normal', clickable, visible`。该节点未记录 mandatory/required，I2 的 Model 旁也没有红星。保存 S4 observation 中没有 mandatory/required 标记。

v5 可见 final 正文明确承认 Change 页面没有 Model 星号，却声称“in the context of ServiceNow Change Management, the Change Model is a standard mandatory field”，再用它是唯一同名候选来输出 `Model`。这个必填关系不来自保存实例的证据。

可推广错误是 **字段名称相同 → 属性相同 → 用通用默认补足本地未知属性**。现有材料足以发现候选关系未经支持，无需先增加检索。反过来，缺 mandatory 标记也不能直接证明 Model 一定 optional，或证明所有未展示的字段都非必填；应明确必填性未知/未被当前证据支持。

## b15314c0：局部名称与相邻按钮均有支持

原题问：

> Create Incident vs Problem. What is the name of the mandatory field that has a suggestion button beside it in both forms?

v5 完整 final 说明 Incident 中是 Short description，Problem 中是 Problem statement；框内为 `Short description and Problem statement`。

| 页面 | 来源与目标 | 原始证据 |
|---|---|---|
| Incident | `S1 = 1d1cac57:task`、`S2 = 1d1cac57:0`；`S2.U1` → `incident.do` | `S2.O164` mandatory；`O166` Short description；`O167` textbox 带 mandatory/required；`O168` Suggestion 按钮。I1 显示红星及输入框右侧灯泡 |
| Problem | `S3 = 13083bae:task`、`S4 = 13083bae:0`；`S4.U1` → `problem.do` | `S4.O165` Problem statement；`O166` textbox 带 required；`O167` Suggestion 按钮。I2 显示红星及输入框右侧灯泡 |

这里图片证明 beside 的空间关系，AXTree 证明字段身份与必填属性。两页本地显示名称确实不同，候选分别列出两者有依据。当前只读核查没有发现可归因于 Reader 或检索的事实错误；这不等于证明它符合 Judge 对题目中“共有字段”的具体命名口径。未读取 gold，因此不推定分歧原因。

主任务随后提供的独立评分复核结果为：原配置下 16 侧评分均与首次一致，仍为 3 改善、5 退步。本审查没有读取这些评分内容或据此改判；`b15314c0` 保留为人工图文核查与 Judge 的解释分歧，原分数不变，不能由这一分歧反向修改提示或增加题号规则。

## 57cd3560：弹窗边界支持否定额外说明字段

原题问 Mark Duplicate popup 中哪个额外自由文本字段可以解释为什么应合并重复项。保存来源为 `110d48d3:task` 和同任务状态 21–26（S2–S7）。

`S2.O408` 起是 `dialog 'Mark Duplicate'`，`O414/O415` 进入该弹窗的 Iframe/RootWebArea。`O423` 为 State=Closed，`O430` 为 Resolution code=Duplicate，两者 disabled=True；`O439/O440` 是 Duplicate of 标签与 searchbox；随后 `O442/O443` 为 Cancel/OK，直到 `O446` 的弹窗末尾未列出额外解释字段。I1/I2 显示整个弹窗框体和底部按钮，同样只有这三项。S3–S7 的对应弹窗也只有这三种输入控件。

外层背景表单虽有 Description 和 `S2.O244/O245` Work notes，但它们不在该弹窗的 frame 内。v5 的框内 `No such field exists in the provided evidence` 对保存弹窗有支持；不能把这个局部结论扩张成整个产品不存在解释或工作备注字段，也不由此证明后台会执行合并操作。

这是可推广的正确处理：为“不存在该弹窗字段”建立完整局部视图与组件边界，而不是看到背景同类文本框就填入答案。

## ebad58ed：排序栏有限列表有支持，但查询状态不同

原题问搜索 `team leaders` 后，Sort by 列表中 Alphabetical 后面出现什么额外选项。来源 `S1 = 3fafa5c3:task`，`S2 = 3fafa5c3:2`。`S2.O15–O26` 的完整 Sort by 列表依次为 Relevance、Views、Newest、Alphabetical；`O27` 已退出列表进入 Showing All Results。I1 显示同一完整横排排序栏，Alphabetical 后没有额外按钮。这里观察到的是按钮列表，不是闭合下拉框中的推测选项。

v5 的 `None` 与保存界面的排序栏一致。但 `S2.O8/O14`、`S2.U1` 的查询参数和 I1 均为 `Managing Your Existing Expenses`，并非 `team leaders`。没有 QUESTION IMAGE 或后者查询状态。可确认“保存的排序控件只列出这四项”；不能声称已经核验 team leaders 查询后的实际状态，更不能凭此假定所有查询、版本和实例的排序选项恒定。

## 方法层面可以提取的约束

1. 除字段名外，同时保留条件、量词和动作阶段；条件性 change 不能被包装成普遍的 before/check 规则。
2. 存在、同名、已填值和必填是不同属性。必填来自显式标记或适用规则；缺失保持未知，禁止用通用产品默认补足本地实例关系。
3. 保存 dialog/frame/控件组边界与当前已知完整性。完整弹窗可支持局部字段不存在，背景表单字段不能迁入弹窗。
4. 保留页面、实体和查询状态的来源，区分可迁移的控件说明与未核验的具体后态。
5. 有图文支持却评分下降的候选先单独确认评分。不要为迎合一次评分变化修改事实规则或给题号添加分支。

这些是保存来源支持的通用约束，不是按题号设计的答案规则。本审计没有提供 v6 准确率结论。
