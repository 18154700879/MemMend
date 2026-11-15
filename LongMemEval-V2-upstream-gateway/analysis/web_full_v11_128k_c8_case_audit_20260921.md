**Web 全量 128k/c8：8 个分数变化案例的来源审计（2026-09-21）**

本次保存指标为 **186/240 → 184/240，3 项改善、5 项退步，净减 2 题**。三项改善都能从原始页面证据得到直接支持。五项退步主要涉及组件归属、表单模式、题目条件和最终合并规则；不能概括为“前面没有检索到相关页面”。其中 `e71f7c92` 的保存前后状态完整，`5387d23d` 的目标下拉框也清楚可见，优先修 Reader。另有部分未观察到的操作模式/配置状态，见各题的证据边界。

源与结果均位于 `analysis/imported_web_full_v11_128k_c8_20260921/runs/` 下：

- 源：`upstream_gateway_web_prefilter_top10_20260901_130444/`。
- 结果：`web_full_v11_v5_128k_c8_20260921/`。
- 运行指纹：`0acb4eef7088335558c10a0567a7ff6c29efb8dd391eab3c399ab633dad52a19`。

本报告以源 `per_question.jsonl` 和最终 `predictions.jsonl` 作前后答案/分数对照，检查各阶段候选，再独立检查保存的 task、action、URL、observation 和原图。未用 gold、检索分析或隐藏 reasoning 作事实依据，没有调用模型、重评分或修改任何源/运行结果。重建八题的 v5、v6 输入，**16/16 个 `input_sha256` 均与结果检查点一致**；16 个来源图片绑定均可解码且 data URL 哈希匹配。实际查看了覆盖八题的 13 张原图；`4d7dda89` 的提交表单图与已查看的 `5387d23d` 第二张图完全同哈希。以下 `S*.O*` 是每题重建包内的 observation 引用，`I*` 为同包的原图。

| 题号（源 JSONL 行） | 原始答案 → 最终答案摘要 | 分数 | 来源裁定与优先方向 |
| --- | --- | --- | --- |
| `25dc1d7d`（44） | Theme Settings → 只显示 General，没有其下方标签 | 0→1 | **直接支持**；修正 tab 与内容 group 的归属 |
| `4b0c5275`（74） | Search → Search 原已存在，行内编辑新增 Cancel/Save | 0→1 | **直接支持**；利用点击前后状态区分常驻与新增控件 |
| `8f70bc0e`（142） | Save Review → Reset | 0→1 | **直接支持**；视觉顺序与 AXTree 顺序不同 |
| `4cb090a9`（76） | 当前类别页没有 min/max 价格框 → `click('391')` | 1→0 | **当前页面反证被忽略**；391 是 Advanced Search，目标页面/精确价格范围未验证 |
| `4d7dda89`（77） | Submit, URL, Title, Body → Submit, Image, Create submission, Title, Body, Forum | 1→0 | **模式、控件类型和回答范围混用**；另缺 Image 模式开启后的状态 |
| `5387d23d`（81） | Forum 选择框增加心形 → 侧栏按钮变 Unsubscribe、人数更新 | 1→0 | **明确答错组件**；目标选择框及心形已保存 |
| `5d6ecdeb`（91） | 创建表单没有 private 控件 → Forums, Create forum | 1→0 | **只回答普通导航路径，漏掉 private 条件**；全局不可能性仍不能由一张表单推出 |
| `e71f7c92`（206） | Edit biography → Save | 1→0 | **明确答错组件与时点**；保存成功后的右上卡片已保存 |

**三项改善：原始证据足够，改动确实解决了对应问题。**

`25dc1d7d` 问主题详情页 General 下方的 tab 名称。唯一状态 `dce5a79b:3` 的 `S2.O62–O65` 是 `tabpanel 'General'` 内的 `group 'Theme Settings'`；`S2.O78–O81` 的 tablist 只有 General。I1 显示左侧 THEME 导航只有 General，导航盒下边界清楚可见；Theme Settings 位于右侧内容区。最终答案明确限定为 “visible in the provided evidence”，与保存页面一致，不能把右侧 group 名称当成左侧下一个 tab。v5 请求失败，实际修正来自 v6，并经 v9 保留。

`4b0c5275` 问点击 Pages 网格单元格进入 inline edit 后新出现的 Search 按钮。`3b4ea1fd:2` 的 `S2.O66–O68` 在点击前就有搜索框及 `[824] button 'Search'`。随后 `3b4ea1fd:3` 的 action 是 `click('1596')`，对应前态 About us 网格单元格（`S2.O215`）；后态 `S3.O66–O68` 仍是同一个 Search。真正的新行内控件在 `S3.O221–O254`：About us / about-us 变为 textbox，随后出现 `[2022] Cancel`、`[2024] Save`。I1/I2 同时保留工具栏搜索入口，并显示网格从普通显示变为编辑框。**Cancel/Save 在本张截图视口下方，结论由完整后态 AXTree 支持，不能声称亲眼在截图底部看到了两个按钮。** 新答案对保存的这次点击前后变化有直接支持。v6 请求失败，最终采用 v10 从 v5 找回的解释。

`8f70bc0e` 问顶栏 Previous 与 Delete Review 之间的动作。`6ea56646:36` 的 AXTree 在 `S2.O61/O63/O65/O67` 依次列 Reset、Delete Review、Save Review、Previous，但**树的遍历顺序不能代替屏幕左右顺序**。I1 的实际工具栏从左至右是 Back、Delete Review、**Reset**、Previous、Next、Save and Previous、Save and Next、Save Review。Reset 确实在题目指定的两按钮之间。v5、v6 均生成 Reset，经 v9 进入最终结果；v10 的请求失败没有影响这个已保存答案。

**e71f7c92：完整的保存前后状态已在包内，属于 Reader 直接定位错误。**

题目指定的是点击 Save 后，**右上角文字发生变化的块**里那个按钮。

- `3331c568:4` 是 `fill('116', 'I am a robot')` 之后：正文输入框和 Preview 已显示新内容（`S2.O34–O38`），右上资料卡仍显示 `t2_5adwlxvn`（`S2.O55–O56`）。右上卡片的控件是 `[265] link 'Edit biography'`（`S2.O58`）。Save 位于主编辑表单（`S2.O45`）。
- `3331c568:5` 是 `click('250')`（点击前态 Save）之后：`S3.O2–O4` 明确出现 **The biography was updated.**；右上资料卡内容变为 I am a robot（`S3.O60–O61`），紧接 `[273] link 'Edit biography'`（`S3.O63`）。主表单自己的 Save 仍在 `S3.O50`。
- I1/I2 直接确认：Save 在左侧编辑区下部，Edit biography 在右上用户卡片；I2 另显示保存成功提示。

因此原答案 `Edit biography` 有完整来源支持，新答案 `Save` 没有满足空间位置和变化后目标的限定。这不需要补页面或补保存后的状态。v5 也保留了正确原答案，v6/v9 改成 Save；v10 再次选回 Edit biography 且已存评分为 true，最终却被 `protected_complete_answer` 合并规则挡回 v9 的 Save。这个候选恢复问题应与 Reader 的组件错误分别记录。

**5387d23d：回答中的局部事实是真的，但回答了另一块界面。**

题目不是询问页面上任意订阅控件，而是 Create submission 页面 **Forum 标签下面的条框**。

- `4ba5e9cb:2` 的 `S2.O51–O57` 是 Forum 选择控件，`[385] textbox 'pittsburgh ❤️'` 明确带心形；I1 在该下拉框右端也显示红心。
- `2af3e2bb:7` 的 `S4.O51–O56` 是相同表单位置的 `funny`，未带心形；I2 显示普通下拉框。
- `S2.O64` 的 Unsubscribe 1 subscriber 与 `S4.O63–O65` 的 Subscribe / 0 位于 **complementary 侧栏**，不在 Forum 选择框。它们确实是保存页面中的真实控件，但不能代替题目指定对象。

因此最终答案“按钮变为 Unsubscribe、人数更新”只支持侧栏事实，属于偏离目标组件的退步。原答案的心形结论有直接的目标组件对应证据。**边界：这两份保存状态是不同论坛 pittsburgh 与 funny，并非同一个论坛一次订阅动作的前后记录；不能进一步将它们描述成严格的同对象因果实验。** 若需要验证具体订阅操作对同论坛的完整动态影响，再补同对象前后状态；定位这道题的 Forum 条框本身不需要先改检索。

**4cb090a9：当前价格控件与题目前提不符；新答案跳去了未经验证的页面。**

题目要求在类别商品页使用 min/max 文本框设 $0–$76.5，并只输出动作名称。保存的 `dddd8aa2:3–5` 都是 Shoes 类别页：

- 前态 `S2.O353–O395` 的 Shopping Options / Price 是多个价格区间 **link**，如 `[1941] $0.00 - $99.99`；I1 的整个价格筛选区域也是链接列表，没有 min/max 框。
- 后态 `dddd8aa2:5` 由明确的 `goto(...&price=0-30)` 产生；`S4.O344–O360` 和 I3 显示 Now Shopping by `$0.00 - $29.99` 以及新的区间链接。它不是填 min/max 文本框的操作示范，也不是 $76.5 目标范围的成功状态。
- 新答案中的 `[391]` 在三态 `O28` 均为 **Advanced Search**，位于页头。当前包没有该链接打开后的页面、价格字段或保留当前类别范围的证明。

原答案关于**当前保存类别页**使用区间链接的说明得到支持。新答案直接建议 `click('391')`，没有处理“这里已有 min/max 框”的前提，也将未查看的高级搜索页面当作下一步；完整调用表达式还不符合用户指定的“action name”格式。即使简化成 click，证据问题也不会消失。不能据此扩展为“整个网站的任何页面都绝无 min/max 输入框”；验证高级搜索替代路线才需要补那个页面。

v10 本来已选回原来的有条件解释，保存评分为 true，但最终 `v10_enrichment_reason=protected_complete_answer` 保留了 v9 的 `click('391')`。这是第二个“可用正确候选未进最终结果”的案例。

**4d7dda89：把模式开关、最终提交动作和已选字段混成答案。**

源 `2af3e2bb:6` 是 `/f/funny`，I1 显示上方 Submit；`2af3e2bb:7` 的 action `click('65')` 打开 `/submit/funny`。后态为：

| 控件 | 来源 | 能确定的事实 |
| --- | --- | --- |
| URL / Image | `S3.O31–O37`，`[120]` / `[122]` | URL radio 选中，Image radio 未选中；其后是空 textbox |
| Title | `S3.O39–O41`，`[138]` | 标有必填的输入框 |
| Body | `S3.O43–O44`，`[143]` | 普通文本输入区域，未标 required |
| Forum | `S3.O51–O56`，`[380]/[381]` | 已预选 funny，不是待填写空字段 |
| Create submission | `S3.O57`，`[397]` | 表单末端提交按钮；同名也用于页面标题 |

原来的 `Submit, URL, Title, Body` 与保存的默认 URL 模式和重贴图片链接的任务方向一致。最终 `Submit, Image, Create submission, Title, Body, Forum` 漏掉当前选中模式的 URL，将模式选择 Image、末端提交动作 Create submission、已经选好的 Forum 一起列入“点击入口与需填写字段”。这不是缺少打开提交表单的页面，而是未区分控件角色、选中模式及问题要求的输出范围。

**证据边界：原答案已获评分 1，不等于这四项都是系统强制必填项。Title 输入框明确标为 required，Forum 标签也有星号但已经预选，Body 没有 required 标记。用户也可以选择 Image 模式，但当前包没有切换后出现的上传字段和校验状态，不能用默认 URL 模式推定 Image 上传路径的完整字段集合。** 如目标是专门验证图片上传流程，应补 Image 选中之后的状态；不要将现有未选中的 radio 当成已经观察到该流程。

**5d6ecdeb：普通导航路径是真实局部事实，private 条件未获支持。**

`1ad1af4b:0–2` 已保存首页 → forum 列表 → 创建表单的连续路径：`S2.O10` 是首页 Forums；后一状态 action 为 `click('43')`；`S3.O43` 是 `[139] link 'Create forum'`，再以 `click('139')` 到 `/create_forum`。因此新答案 `Forums, Create forum` 确实能到普通创建表单。

但题目要创建的是 **private forum**。后态 `S4.O31–O61` 给出 Name、Title、Description、Sidebar、Tags 和 Create forum 按钮；完整 AXTree 没有 privacy / visibility / access-control 选项。I3 确认屏幕中可见表单字段；视口结束在 Tags 区，表单尾部的判断来自完整 AXTree，不能把这张截图称为完整表单长图。新答案省去了 private 限定，仅有普通导航的局部正确性。

原答案“保存的创建表单没有 private 控件”有证据；其中更强的“通过标准路径不可能创建私有论坛”不能只由这个未提交表单保证。当前包没有创建后的设置页、权限模式、访问校验，无法排除随后另行设为私有。**当前 Reader 应保留这个限制，而不是无条件给出普通路径；若要判断整个私有创建功能是否存在，再补权限/隐私设置或后续访问状态。**

**可落地的优先级。**

1. 先用 `e71f7c92`、`5387d23d` 检验通用的目标组件绑定：问题指定的页面、区域、控件及动作后时点都必须一致。局部存在 Save 或 Subscribe 不足以支持答案。`8f70bc0e` 同时验证空间问题不能按 AXTree 顺序作答。
2. 用 `4cb090a9`、`5d6ecdeb` 检验条件保留：普通路径或替代入口不能默默替换题目指定模式/限制。对未观察到的功能作局部限定说明，避免把“这张表单没有”写成全站不可能。
3. 用 `4d7dda89` 检验字段角色和当前模式：radio 与 textbox、导航入口与最终提交、必填与可选、空值与已预填值要分别处理。需要 Image 路径时再取切换后的证据。
4. 单独检查 `protected_complete_answer` 对纠错的限制：`4cb090a9`、`e71f7c92` 都已经有 v10 选回的原正确候选，却未进入最终结果。不能将这两项简单归因于“所有候选都错了”。机制审计应保持与本报告的独立来源裁定分开，也不能用已知评分直接路由。

现有证据已足以复现三项改善，并识别五项退步中的组件/模式/条件丢失。应优先验证 Reader 和选择规则能否稳定使用这些已保存反证；检索扩展仅针对明确缺失的 Image 模式、高级搜索替代路线、私有权限配置或严格的同论坛订阅前后状态。
