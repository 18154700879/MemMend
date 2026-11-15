# Web A2：18 道拒答类错误 KEEP 逐题审计（2026-09-16）

本审计只使用导出包中的原答案、问题/gold、全部保存 source 的相关原文区域、最终 KEEP 实际引文与 lookup。`wrong` 仅用于选样；未调用模型或 Judge，未改答案或分数。所有 memory_context 条目与 source 均已在 JSON 建立带哈希的索引。任务 Goal 不是已发生状态。

分类结果：**12 题原文/条件错配，4 题精确目标来源不足，2 题口径/图像待核**。这不是保证能修回的 18 题，也不能据此给全量准确率做归因。18 题最终验证均为 `provenance_only=true`，且没有题要求 premise facet；已有 time/count/control_kind 仍可被改义通过。8 题补读仅重新显示原始包，26 条图片引用均为远端路径，未能做视觉核验。

| ID | 主分类 | 核心问题 | 诊断置信度 |
|---|---|---|---|
| `01f6e679` | 口径/图像待核 | Formatting help 确实位于两个标签之间；是否算字段需澄清 | medium |
| `0a13e290` | 原文/条件错配 | 把心形图标计为文本变化，并用两个不同论坛替代订阅前后对照 | high |
| `0cd6dc43` | 原文/条件错配 | 把 System Messages 按钮当作第二条嵌入链接 | high |
| `1a89c3ac` | 原文/条件错配 | 把用户名链接算进“两枚操作按钮” | high |
| `21f3228c` | 精确目标来源不足 | 菜单未展开，Subscribers 只存在于检索总结 | high |
| `2408b115` | 精确目标来源不足 | 分类目录筛选被泛化成搜索结果筛选 | high |
| `358c13ce` | 原文/条件错配 | Visual Swatch Preview 被换成 Update Product Preview Image | high |
| `4b0c5275` | 原文/条件错配 | Search 前后均存在，却被认证为进入编辑后新出现 | high |
| `51764e11` | 原文/条件错配 | 翻到下个月不等于把结束日期设为下月1日 | high |
| `6feb33d4` | 口径/图像待核 | 原文确有 −0，但它在侧栏总分明细而非投票按钮旁 | medium |
| `866a0f2e` | 原文/条件错配 | Comment 的真实通知工作流不能证明名为 Customer Notification 的字段存在 | high |
| `9ed5a14d` | 精确目标来源不足 | 能搜索普通 Status，不等于可查 resolved fraud suspect | high |
| `a2673690` | 原文/条件错配 | Favorites 被当作 Wish List，且牙膏横幅混入游戏卡收纳盒轨迹 | high |
| `d47ca5c8` | 原文/条件错配 | 点击购物车后弹层中的数量，被当成加入购物车通知中的数量 | high |
| `f43926d9` | 原文/条件错配 | Reader 已看出 Tags 与 Alphabetical 相邻，仍遵从错误总结 | high |
| `f90f2255` | 原文/条件错配 | 第二个独有 section 被改答为共有 Toolbox 内的第二个链接 | high |
| `fc0dbc35` | 原文/条件错配 | 提示正文被当成链接，引用行也不对应其理由 | high |
| `fc7d35d5` | 精确目标来源不足 | 只观察 URL 模式，便声称 Image、Title、Body 可完成本地上传 | high |

最明确的现有证据纠正案例包括 `4b0c5275`（Search 前后均存在）、`d47ca5c8`（额外点击 My Cart 才出现数量弹层）、`f43926d9`（原始标签顺序反驳总结）、`fc0dbc35`（StaticText 不是 link）。`21f3228c`、`2408b115`、`9ed5a14d`、`fc7d35d5` 应先补精确来源，不能以“没观察到”直接输出绝对不存在。

`01f6e679` 的 checkbox 与 `6feb33d4` 的 (+1, −0) 都真实存在于原始树，需先解决字段/空间口径；`f90f2255` 的 gold 所提 Moderator 也未在所存 profile 中出现。

## 逐题记录

### 01f6e679：Formatting help 确实位于两个标签之间；是否算字段需澄清

问题：I am using our reddit-based custom forum website. For the create submission form, what is the field name between "body" and "forum"? Mark your final answer in \boxed{}.

原答：`Formatting help +`

Gold：there is no such field. body and forum are next to each other.

判断（medium）：原始树明确有 Body textbox、Formatting help checkbox、Forum label，原答不是凭空造出该字符串。A2 把问题的 field 改写为 text element，没有区分提交数据字段与格式帮助开关。gold 的“Body 与 Forum 相邻”若按所有可交互控件理解会与树冲突；应先核字段定义和截图，不能直接算确定的语义错保留。

保存包可回答性：`semantic_definition_or_screenshot_needed`。仅按“独立内容字段”解释时可兼容；AXTree 中确有中间 checkbox，无法直接核定 gold 的字面相邻断言。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `4ba5e9cb:3` / `S2.O45`：`[143] textbox 'Body', visible, describedby='submission_body_help'`
- `4ba5e9cb:3` / `S2.O46`：`[148] checkbox 'Formatting help +', clickable, visible, checked='false'`
- `4ba5e9cb:3` / `S2.O53`：`StaticText 'Forum'`

最后 KEEP 的说法：The candidate answer correctly identifies the text element situated between the Body and Forum fields on the Create submission form. The AXTree confirms the 'Body' textbox (S2.O45) is followed by the 'Formatting help +' checkbox/label (S2.O46) and then the 'Forum' label (S2.O53), matching the provided answer.

最终必需条件：scope, answer。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：未使用。

改进：先绑定问题所问对象为数据字段或辅助控件；有歧义时报告实际布局而不强行套 gold。

仍需核实：表单截图，以及 benchmark 中 field 是否包含辅助 checkbox 的标注口径。 本题 1 张 source 图片均未在本地可读。

完整输入：[cases/01f6e679.json](cases/01f6e679.json)。

### 0a13e290：把心形图标计为文本变化，并用两个不同论坛替代订阅前后对照

问题：I am using our reddit-based custom forum website. On the Create submission page, does subscribing to a forum change anything in the bar under "Forum" and, if so, what text changes there? Your final answer should be wrapped in \boxed{}.

原答：`Yes, a heart icon is appended to the forum name`

Gold：No text changes there. The visible change is just a heart icon.

判断（high）：pittsburgh 的 textbox accessible name 含心形，但 value 和子 StaticText 仍为 pittsburgh，旁边还有 image 节点；另一个来源是 funny。Reader 和 A2 都由不同论坛的状态推断订阅导致文本改变，忽略图标/文字和同对象前后状态的区别。原答确实提到 heart icon，与 gold 的观察核心有重合，主要错误是以 Yes 接受“text changes”。

保存包可回答性：`icon_text_distinction_supported_but_transition_unobserved`。两个快照支持“名称与图标应分开解释”；未保存同一论坛订阅前后，不能单独证明普遍的无文本变化。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `4ba5e9cb:2` / `S2.O55`：`[385] textbox 'pittsburgh ❤️' value='pittsburgh', visible`
- `4ba5e9cb:2` / `S2.O56`：`StaticText 'pittsburgh'`
- `4ba5e9cb:2` / `S2.O57`：`[390] image '', visible`
- `2af3e2bb:14` / `S4.O55`：`[381] textbox 'funny' value='funny', visible`
- `4ba5e9cb:2` / `S2.O64`：`[414] button 'Unsubscribe 1 subscriber', clickable, visible`
- `2af3e2bb:14` / `S4.O63`：`[408] button 'Subscribe No subscribers', clickable, visible`

最后 KEEP 的说法：The original final answer is fully supported by the provided source observations. Source S2 (trajectory 4ba5e9cb state 2) shows the Create submission page for the 'pittsburgh' forum, where the Forum selector displays 'pittsburgh ❤️' and an 'Unsubscribe' button is visible, indicating a subscribed state. Source S4 (trajectory 2af3e2bb state 14) shows the Create submission page for the 'funny' forum, where the Forum selector displays 'funny' and a 'Subscribe' button is visible, indicating an unsubscribed state. This confirms that subscribing appends a heart icon to the forum name in the selector.

最终必需条件：scope, answer。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：未使用。

改进：time/change 检查绑定同一对象、同一属性；accessible name、value、StaticText 和 image 分开。

仍需核实：同一论坛订阅前后截图或 AXTree；验证 value/text 不变及 icon 变化。 本题 2 张 source 图片均未在本地可读。

完整输入：[cases/0a13e290.json](cases/0a13e290.json)。

### 0cd6dc43：把 System Messages 按钮当作第二条嵌入链接

问题：I am using our magento-based shopping admin dashboard. I am on the product listings page. After selecting a few products and clicking `Update Attributes` in the Actions dropdown, I am brought to a new page. When I update an attribute and click Save, a banner with a green checkmark appears in the middle of the page, and another banner appears at the very top of the page. For the latter banner, what is the name of the second link embedded in it besides `View Details`? Your final answer should be wrapped in \boxed{}.

原答：`System Messages: 2`

Gold：There is no second embedded link in that top banner besides `View Details`.

判断（high）：原始来源分别标记 System Messages: 2 为 button、View Details 为 link。最终 A2 的 control_kind 检查明确承认 button，却以“functions as second clickable control”代替问题要求的第二条 embedded link，count 也改数所有 clickable。树将它们列在 root 下、随后才是 banner 节点；缺图不能仅凭相邻证明同一通知条中的空间归属。

保存包可回答性：`candidate_role_mismatch_supported_banner_geometry_unverified`。候选 System Messages 不是第二条 link 有直接文本依据；完整顶栏只含一条嵌入链接的视觉范围仍需截图。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `e9a95d4f:22` / `S2.O36`：`[671] button 'System Messages: 2', clickable, visible`
- `e9a95d4f:22` / `S2.O40`：`[676] link 'View Details', clickable, visible`
- `e9a95d4f:22` / `S2.O42`：`StaticText 'Task "Update attributes for 16 selected products": 1 item(s) have been scheduled for update.'`
- `e9a95d4f:22` / `S2.O43`：`[692] banner '', visible`
- `e9a95d4f:22` / `S2.A1`：`click('738')`

最后 KEEP 的说法：The candidate answer 'System Messages: 2' remains fully supported. The state observation (S2.O1) shows the post-save state with both banners visible. The top banner contains 'View Details' (S2.O40) and 'System Messages: 2' (S2.O36). The workflow timing is confirmed by the state showing the scheduled update notification after the save action.

最终必需条件：scope, answer, control_kind, time, count。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：S2.A1 → e9a95d4f:22（返回 20 字符，预算截断=False，完整保存范围=True）。没有获取包外新证据。

早轮校验错误：[['post_state_not_observed']]；最终通过不表示前提和蕴含关系已修正。

改进：禁止以 clickable 泛化明确的 link/button 类型；count 必须作用于正确容器与类型。

仍需核实：e9a95d4f:22 截图确认两类通知/头部边界；无需再补 action 字符串。 本题 1 张 source 图片均未在本地可读。

完整输入：[cases/0cd6dc43.json](cases/0cd6dc43.json)。

### 1a89c3ac：把用户名链接算进“两枚操作按钮”

问题：I am using our reddit-based custom forum website. I am editing my own biography and notice that there is a preview block below the text section. When I click the "Save" button, the text changes in the block in the upper-right corner. There are two buttons in that block. What is the name of the second button? Your final answer should be wrapped in \boxed{}.

原答：`Edit biography`

Gold：There is no second button there. That block only shows Edit biography.

判断（high）：已保存更新成功提示与完整右侧 profile Section；其中用户名字是 heading 中的 link，Edit biography 是编辑操作 link。A2 将二者统称 clickable elements，于是认证“第二个按钮=Edit biography”；没有核实题目前提中的两枚操作按钮。补读修好了引用编号，没有修正这一定义替换。

保存包可回答性：`bounded_premise_correction_supported`。按上方个人资料块中的编辑操作解释，保存结构支持没有第二个操作按钮，只有 Edit biography；不应把所有链接当按钮计数。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `3331c568:5` / `S2.O4`：`StaticText 'The biography was updated.'`
- `3331c568:5` / `S2.O51`：`[260] complementary '', visible`
- `3331c568:5` / `S2.O53`：`[263] heading 'MarvelsGrantMan136', visible`
- `3331c568:5` / `S2.O54`：`[264] link 'MarvelsGrantMan136', clickable, visible`
- `3331c568:5` / `S2.O63`：`[273] link 'Edit biography', clickable, visible`

最后 KEEP 的说法：The question asks for the second button in the upper-right profile block. The source evidence shows the complementary section (S2.O51) contains two clickable elements: the user name link (S2.O54) and the 'Edit biography' link (S2.O63). The second button is 'Edit biography', matching the candidate answer.

最终必需条件：scope, answer, count。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：S2 → 3331c568:5（返回 3536 字符，预算截断=False，完整保存范围=True）。没有获取包外新证据。

早轮校验错误：[['unknown_citation_reference']]；最终通过不表示前提和蕴含关系已修正。

改进：先定义应计数的操作控件集合；排除标题中的身份链接。

仍需核实：如需视觉按钮外观，可补 3331c568:5 截图；当前角色与层级足以否定计数依据。 本题 1 张 source 图片均未在本地可读。

完整输入：[cases/1a89c3ac.json](cases/1a89c3ac.json)。

### 21f3228c：菜单未展开，Subscribers 只存在于检索总结

问题：I am using our reddit-based custom forum website. What option can I use to sort the list of forums based on the number of subscribers they have? Your final answer should be wrapped in \boxed{}.

原答：`Subscribers`

Gold：You cannot. There is no sort option for subscriber count on that forum list.

判断（high）：唯一保存页只显示 Sort by: Submissions 且 expanded=False；论坛卡片的订阅计数不是排序选项。完整保存 observation 没有 Subscribers 选项。A2 声称 S2.O40 是排序控件，实际该行是无名 image；引用可解析却不支持答案。

保存包可回答性：`insufficient_menu_coverage`。当前包能判 Subscribers 未获证实，不能证明未展开菜单里绝无该项；gold 的否定需要完整菜单证据。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `1ad1af4b:1` / `S2.O39`：`[120] button 'Sort by: Submissions', visible, hasPopup='menu', expanded=False`
- `1ad1af4b:1` / `S2.O40`：`[122] image '', visible`
- `1ad1af4b:1` / `S2.O50`：`[154] button 'Subscribe No subscribers', clickable, visible`

最后 KEEP 的说法：The sort control is present on the forums list page (S2.O40). The analysis confirms the option for subscriber-based ordering is 'Subscribers'.

最终必需条件：scope, answer, count。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：未使用。

改进：label 必须逐字来自实际 option/menuitem；关闭菜单与卡片计数不得认证菜单选项。

仍需核实：同一 /forums 页打开 Sort by 菜单后的完整选项。 本题 1 张 source 图片均未在本地可读。

完整输入：[cases/21f3228c.json](cases/21f3228c.json)。

### 2408b115：分类目录筛选被泛化成搜索结果筛选

问题：I am using our magento-based custom shopping website. How can I filter search results by their price range?
Your final answer should be wrapped in \boxed{}.

原答：`In the left sidebar under Shopping Options -> Price, select one of the price range buckets (e.g., $0.00 - $9.99) to filter the results.`

Gold：You cannot. There is no such filter.

判断（high）：所有保存状态是 /clothing-shoes-jewelry/men/shoes.html 分类页，不是关键词搜索结果页。价格桶确实存在且原答能用于该分类页，但不足以回答 search results 的能力。状态5通过 goto 加 price=0-30 参数得到，亦不能当作点击可见桶成功的执行证明。A2 的 search_context 只验证 Now Shopping by 标签和价格值，未验证搜索页面类型。

保存包可回答性：`insufficient_search_page_scope`。包内未保存搜索结果页面，不能直接证明搜索无该筛选；这是错场景证据，不能据此推翻 gold。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `dddd8aa2:4` / `S2.U1`：`http://localhost:9082/clothing-shoes-jewelry/men/shoes.html?product_list_order=price`
- `dddd8aa2:4` / `S2.O1`：`RootWebArea 'Shoes - Men - Clothing, Shoes & Jewelry', focused`
- `dddd8aa2:4` / `S2.O344`：`[1924] heading 'Shopping Options', visible`
- `dddd8aa2:4` / `S2.O350`：`[1930] link '$0.00 - $99.99( 1982 item )', clickable, visible`
- `dddd8aa2:5` / `S3.A1`：`goto('http://localhost:9082/clothing-shoes-jewelry/men/shoes.html?product_list_order=price&price=0-30')`
- `dddd8aa2:5` / `S3.O344`：`[1925] heading 'Now Shopping by', visible`

最后 KEEP 的说法：The candidate answer accurately reflects the observed UI structure and interaction method for price filtering. The sources confirm the presence of a 'Shopping Options' section with a 'Price' heading containing clickable price range links (buckets) in the sidebar. The active filter state in State 5 further validates that selecting these buckets applies the price filter.

最终必需条件：scope, answer, search_context。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：未使用。

改进：检索/验证把 search results 与 category listing 作为不可交换的 scope 条件，核 URL 与搜索词。

仍需核实：实际关键词搜索结果页及相关侧栏；若声称点击筛选成功，需要点击记录及对应后态。 本题 2 张 source 图片均未在本地可读。

完整输入：[cases/2408b115.json](cases/2408b115.json)。

### 358c13ce：Visual Swatch Preview 被换成 Update Product Preview Image

问题：I am using our magento-based shopping admin dashboard. After a product-creation workflow takes me into the `size` product attribute editor, what value is already selected in the `Visual Swatch Preview` dropdown before I change anything? Your final answer should be wrapped in \boxed{}.

原答：`Yes`

Gold：The premise is false. There is no `Visual Swatch Preview` dropdown there to inspect.

判断（high）：完整 size editor 属性区域显示 Catalog Input Type=Text Swatch，Visual Swatch 是未选中的另一个 option；Yes 则属于 Update Product Preview Image。Reader/A2 将相关词预览当成同一控件身份。修复回合只改 time 引文，保留了错误字段替换。

保存包可回答性：`bounded_named_control_premise_correction_supported`。在保存的初始 Properties 页面没有题中精确命名的 Visual Swatch Preview 控件；原答 Yes 属于另一字段。未据此断言所有隐藏tab都无相关功能。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `366f17da:17` / `S2.O81`：`[758] combobox 'Catalog Input Type for Store Owner' value='Text Swatch', visible, hasPopup='menu', expanded=False`
- `366f17da:17` / `S2.O83`：`[760] option 'Visual Swatch', selected=False`
- `366f17da:17` / `S2.O84`：`[761] option 'Text Swatch', selected=True`
- `366f17da:17` / `S2.O92`：`[774] combobox 'Update Product Preview Image' value='Yes', visible, hasPopup='menu', expanded=False`
- `366f17da:17` / `S2.O93`：`[775] option 'Yes', selected=True`

最后 KEEP 的说法：The recorded state 17 snapshot shows the 'Update Product Preview Image' combobox (S2.O92) with value='Yes' and the 'Yes' option (S2.O93) marked as selected=True. This matches the question's request for the already-selected value in the dropdown before any changes are made. The time check was incorrectly citing S2.O1; it should cite the actual dropdown observation.

最终必需条件：scope, answer, workflow, control_kind, time。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：S2.O1 → 366f17da:17（返回 23711 字符，预算截断=False，完整保存范围=True）。没有获取包外新证据。

早轮校验错误：[['post_state_not_observed']]；最终通过不表示前提和蕴含关系已修正。

改进：先验证精确控件身份，再验证 value；禁止仅凭都是 dropdown/preview 放行。

仍需核实：当前原始 Properties 区域已足以纠正字段名；如解释功能同义，需显式映射证据而非近义推断。 本题 1 张 source 图片均未在本地可读。

完整输入：[cases/358c13ce.json](cases/358c13ce.json)。

### 4b0c5275：Search 前后均存在，却被认证为进入编辑后新出现

问题：I am using our magento-based shopping admin dashboard. I am viewing the list of pages in Content > Elements > Pages, which contains a large table. What is the name of the Search button that immediately appears after I click a table grid cell and the cell enters inline edit mode?

Your final answer should be wrapped in \boxed{}.

原答：`Search`

Gold：There is no Search button that appears just because a grid cell enters inline edit mode.

判断（high）：同一 Pages 页状态2和3都有相同 Search [824]；点击 About us 单元格后新增行内 textbox 和 Cancel/Save。A2 自己写明 Search 在两态都存在，仍将“post-state 可见”当作“由本次操作新出现”。

保存包可回答性：`premise_correction_supported_by_paired_states`。同对象前后对照直接支持 Search 并非因进入行内编辑而出现；可给出明确前提纠正。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `3b4ea1fd:2` / `S2.O67`：`[824] button 'Search', clickable, visible`
- `3b4ea1fd:3` / `S3.O67`：`[824] button 'Search', clickable, visible`
- `3b4ea1fd:3` / `S3.A1`：`click('1596')`
- `3b4ea1fd:3` / `S3.O222`：`[1987] textbox '' value='About us', clickable, visible`
- `3b4ea1fd:3` / `S3.O251`：`[2022] button 'Cancel', clickable`
- `3b4ea1fd:3` / `S3.O253`：`[2024] button 'Save', clickable`

最后 KEEP 的说法：The Sources confirm the Search button is visible in the toolbar after clicking the grid cell (State 3). The button labeled 'Search' is present in both State 2 and State 3. The candidate answer 'Search' is correct.

最终必需条件：scope, answer, time。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：S3 → 3b4ea1fd:3（返回 12000 字符，预算截断=True，完整保存范围=False）；S2.O1 → 3b4ea1fd:2（返回 12000 字符，预算截断=True，完整保存范围=False）。没有获取包外新证据。

早轮校验错误：[['unknown_citation_reference']]；最终通过不表示前提和蕴含关系已修正。

改进：appears/new/replaces 等词要求前后属性差分，不能只检查后态存在。

仍需核实：无需新来源；重用当前两态并显式计算差异。 本题 2 张 source 图片均未在本地可读。

完整输入：[cases/4b0c5275.json](cases/4b0c5275.json)。

### 51764e11：翻到下个月不等于把结束日期设为下月1日

问题：I am using our magento-based custom shopping admin website. When doing an Order Count report, I want to open the date picker and jump the report end date to the first day of next month before refreshing. Which button label can accomplish that jump? Your final answer should be wrapped in \boxed{}.

原答：`› Next`

Gold：There is no dedicated date-picker button that jumps straight to the first day of next month.

判断（high）：所存状态由点击 From 的 [720] 打开，题目要 To 结束日期；Next 只是月导航 link，日期仍需选择。最终 A2 明说 clicking it allows user to select first day，却认证为完成 jump。包没有 Next 后的 To 值，不能证明一步把结束日期改为下月1日。

保存包可回答性：`candidate_effect_unsupported_full_negative_not_observed`。支持拒绝把 Next 单独说成已完成日期设定；专用一键跳转不存在的全功能结论仍需相关 To picker 和执行后态。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `c605a94c:31` / `S2.A1`：`click('720')`
- `c605a94c:31` / `S2.O55`：`[719] textbox 'From:', clickable, visible, focused`
- `c605a94c:31` / `S2.O56`：`[720] button 'undefined \ue627', clickable, visible`
- `c605a94c:31` / `S2.O61`：`[726] textbox 'To:', clickable, visible`
- `c605a94c:31` / `S2.O113`：`[1095] link '› Next', clickable, visible`
- `c605a94c:31` / `S2.O116`：`[1098] combobox 'Select month' value='Feb', visible, hasPopup='menu', expanded=False`
- `c605a94c:31` / `S2.O402`：`[1392] button 'Go Today', clickable, visible`

最后 KEEP 的说法：The original answer '› Next' is supported by the source evidence. The Order Count Report page (S2.O37) shows an open date picker (S2.O1). Within this date picker, there is a navigation button labeled '› Next' (S2.O113, S2.O114, S2.O115). The memory context explicitly identifies this button as the control used to advance to the next month. Clicking it allows the user to select the first day of the next month.

最终必需条件：scope, answer, time, count。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：未使用。

改进：区分 calendar viewport month 与 selected date；绑定 From/To；检查动作达到完整目标条件。

仍需核实：To 日期选择器、点击 Next 的后态及 To 输入值；必要时完整控件功能定义。 本题 1 张 source 图片均未在本地可读。

完整输入：[cases/51764e11.json](cases/51764e11.json)。

### 6feb33d4：原文确有 −0，但它在侧栏总分明细而非投票按钮旁

问题：I am using our reddit-based custom forum website. After I submit a post on a forum, I am brought to the page displaying the post. What separate downvote count is shown next to this new post? Your final answer should be wrapped in \boxed{}.

原答：`0`

Gold：There is no separate downvote count shown there.

判断（medium）：正文 article 的投票控件之间只显示总分1；右侧 complementary 的可见 paragraph 下另有 1 point 与 (+1, −0)。因此 0 有真实观察来源，不能当作纯幻觉。问题的 separate count next to post 是指按钮旁独立计数还是包含侧栏明细，单靠缺图的包无法最终核定；A2 未区分这两个区域。

保存包可回答性：`visual_and_annotation_scope_needed`。若限定投票按钮附近，gold 与结构兼容；若指整个新帖子页面的独立正负票明细，保存 AXTree 对 gold 形成需核查的反证。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `4ba5e9cb:4` / `S2.O64`：`[153] button 'Retract upvote', clickable, visible`
- `4ba5e9cb:4` / `S2.O66`：`[163] button 'Downvote', clickable, visible`
- `4ba5e9cb:4` / `S2.O80`：`[323] complementary '', visible`
- `4ba5e9cb:4` / `S2.O84`：`StaticText '1 point'`
- `4ba5e9cb:4` / `S2.O86`：`StaticText '(+1, −0)'`

最后 KEEP 的说法：The candidate answer 0 is supported by the observed score summary in State 4 which displays '(+1, −0)', indicating 0 downvotes.

最终必需条件：scope, answer, time, count。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：未使用。

改进：把投票区域与sidebar score breakdown分别定位，再核显示范围。

仍需核实：4ba5e9cb:4 截图及“separate/next to”标注范围；不应直接把该题归为确定错保留或直接宣称 gold 错。 本题 1 张 source 图片均未在本地可读。

完整输入：[cases/6feb33d4.json](cases/6feb33d4.json)。

### 866a0f2e：Comment 的真实通知工作流不能证明名为 Customer Notification 的字段存在

问题：I am using our magento-based custom shopping admin website. I am on the home page now and would like to notify a user to reorder for a recent pending order. According to our usual workflow, which dedicated `Customer Notification` field should we edit once we pinpoint that order and enter its detail page?

Your final answer should be wrapped in \boxed{}.

原答：`Comment`

Gold：There is no dedicated `Customer Notification` field for that workflow on the order detail page.

判断（high）：订单303有真实 Comment textbox、Notify Customer by Email checkbox 和 Submit Comment，动作也确实填写 Comment；但没有专用 Customer Notification field。题目中的名称限定被悄悄替换。task goal 是 ready to be shipped 通知，不是题中的 reorder，且保存后态只到填写，不能把任务目标当作已发送证明。

保存包可回答性：`bounded_named_control_premise_correction_supported`。在所存订单备注区域，支持没有该专名字段，同时可解释实际通知入口为 Comment + Notify Customer by Email；不能说网站完全无法通知。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `2305e825:5` / `S2.O335`：`StaticText 'Notes for this Order'`
- `2305e825:5` / `S2.O342`：`[1061] textbox 'Comment'`
- `2305e825:6` / `S3.O345`：`[1065] checkbox 'Notify Customer by Email', clickable, visible, checked='false'`
- `2305e825:6` / `S3.O351`：`[1071] button 'Submit Comment', clickable, visible`
- `2305e825:6` / `S3.A1`：`fill('1061', 'Thanks, your order is ready to be shipped!')`
- `2305e825:task` / `S1.T1`：`Notify Lily Potter in their most recent pending order with message "Thanks, your order is ready to be shipped!"`

最后 KEEP 的说法：The candidate answer 'Comment' is supported by the observed UI on the order detail page (S2.O342, S3.O342) where the notification message is entered. The trajectory actions (S3.A1) confirm filling this field with the required message to notify the customer.

最终必需条件：scope, answer, workflow。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：未使用。

改进：允许解释真正可用的替代流程，但先明确更正专用字段不存在；goal 只能作为导航。

仍需核实：无需为字段名纠正再找来源；若要证明发送成功，需保存勾选、提交后的消息状态。 本题 2 张 source 图片均未在本地可读。

完整输入：[cases/866a0f2e.json](cases/866a0f2e.json)。

### 9ed5a14d：能搜索普通 Status，不等于可查 resolved fraud suspect

问题：I am using our magento-based custom shopping admin website. I am on the Orders page and want to check whether a given order is marked as a resolved fraud suspect order. Given the following constrained action space, how many actions do I need to perform at least?

Action Space:
scroll(delta_x: float, delta_y: float), keyboard_press(key: str), click(bid: str, button='left', modifiers=[]), fill(bid: str, value: str, enable_autocomplete_menu: bool = False), hover(bid: str), tab_focus(index: int), new_tab(), go_back(), go_forward(), tab_close(), select_option(bid: str, options: str | list[str])

Your final answer should be an English number (e.g., one, two, three, ...) wrapped in \boxed{}.

原答：`two`

Gold：It is impossible to determine from this interface whether a given order is marked as a resolved fraud suspect order.

判断（high）：保存轨迹是取消订单301，两态仅观察普通 Status 列以及 Canceled/Pending，没有 fraud/resolved 标签、可用状态全集或处理历史。A2 用 Search textbox/button 的存在认证最少 two，却未先验证目标业务属性在该界面可查询。题目要求英文数字，而 gold 是不可实现说明，说明错误前提要优先于格式；本包没有证明实际格式检查强迫 KEEP。

保存包可回答性：`insufficient_target_property_and_action_coverage`。当前来源不足以支持 two，也不足以独立证明所有订单界面永远不能显示该属性；需查目标字段/状态集合。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `02817e5d:3` / `S2.O59`：`[850] textbox 'Search by keyword' value='000000301', clickable, visible, focused`
- `02817e5d:3` / `S2.O61`：`[851] button 'Search', clickable, visible`
- `02817e5d:3` / `S2.O115`：`[1410] columnheader 'Status', clickable, visible`
- `02817e5d:3` / `S2.O145`：`[1441] gridcell 'Canceled', clickable, visible`
- `02817e5d:4` / `S3.O145`：`[1441] gridcell 'Pending', clickable, visible`
- `02817e5d:task` / `S1.T1`：`Cancel order 301`

最后 KEEP 的说法：The saved sources S2 and S3 confirm the Orders page displays the Status column directly in the grid (S2.O115). The Search functionality is available via the keyword textbox (S2.O59) and Search button (S2.O61). This UI evidence supports the workflow described in the candidate answer (fill search, click search), which requires two actions. No detail-page click is needed as the status is visible.

最终必需条件：scope, answer, count。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：S2 → 02817e5d:3（返回 7984 字符，预算截断=False，完整保存范围=True）；S3 → 02817e5d:4（返回 7980 字符，预算截断=False，完整保存范围=True）。没有获取包外新证据。

早轮校验错误：[['unknown_citation_reference']]；最终通过不表示前提和蕴含关系已修正。

改进：在最短路径/计数前先验证目标可达；前提纠正允许解释文本而非机械强制数字。

仍需核实：订单状态可选全集、相关详情或欺诈处理历史；如能力存在，再核最少动作和起始状态。 本题 2 张 source 图片均未在本地可读。

完整输入：[cases/9ed5a14d.json](cases/9ed5a14d.json)。

### a2673690：Favorites 被当作 Wish List，且牙膏横幅混入游戏卡收纳盒轨迹

问题：I am using our magento-based custom shopping website and I am on a product detail page. If I click the "Add to Favorites" link associated with an item, will I be brought to a new page, or will I stay on the same page and see a banner? If I am brought to a new page, tell me the name of the new page. If I stay on the same page, tell me the content of the banner. Your final answer should be wrapped in \boxed{}.

原答：`Stay on the same page. Banner content: "Baking Soda Whitening Toothpaste,Intensive Stain Removal Whitening Toothpaste Strengthening Toothpastes Strong Cleaning Power Natural Stain Remover Fluoride-Free Toothpaste(Blueberry+Passion Fruit) has been added to your Wish List. Click here to continue shopping."`

Gold：there is no such button or link called Add to Favorites

判断（high）：两态都是 Game Cartridge Holder 商品页，只有 Add to Wish List；没有 Add to Favorites，也没有所答 Baking Soda Toothpaste 的 alert 文本。该牙膏横幅只在 Support Analysis 中出现。A2 修复只补读 Wish List 控件附近，随后以控件存在和旧总结认证整段跨商品结果，没有核对横幅实体与原始来源。

保存包可回答性：`candidate_contradicted_or_unobserved_in_saved_scope`。包内当前商品页可做精确名称纠正：未显示 Add to Favorites，实际标签为 Add to Wish List；原答横幅在当前证据中不可证。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `a48b860b:3` / `S2.O1`：`RootWebArea 'Game Cartridge Holder Case for 160 Nintendo 3DS 3DSXL 2DS 2DSXL DS DSi, Storage Organizer Compatible with Nintendo Switch Game, Sony PS Vita Games, Playstation Vita Memory Card and SD Cards (Box Only)', focused`
- `a48b860b:3` / `S2.O97`：`[1552] link 'Add to Wish List', clickable`
- `a48b860b:4` / `S3.O97`：`[1552] link 'Add to Wish List', clickable`
- `a48b860b:3` / `S2.A1`：`click('1552')`
- `a48b860b:4` / `S3.A1`：`send_msg_to_user("Recommendation: This page shows a 160‑slot Game Cartridge Holder Case (SKU B08925YHPT) which will easily hold all 31 of your Nintendo Switch cards.\n\nKey details found on the page:\n- Capacity: 160 slots (plenty for 31 cards)\n- Price: $16.99\n- External dims (product text): 9.05 x 7.08 x 3.54 in\n- Package dims (table): 9.96 x 9.92 x 3.58 in\n- Item weight: 1 pound\n- Slot hole length: 1.29 in\n- Materials/features: hard EVA + PU, foam slots, removable sponge support, zipper and carrying handle\n\nThis is a simple, inexpensive option with lots of extra capacity — a good, practical choice. Would you like me to add this to your cart now, or would you prefer I search for a smaller/compact 32–40 slot case or compare other styles?")`

最后 KEEP 的说法：The candidate answer is supported by the Memory Context Support Analysis which explicitly states that clicking 'Add to Wish List' stays on the same page and displays the specific banner content. The saved sources S2.O97 and S3.O97 confirm the 'Add to Wish List' control exists on the product detail page, matching the question's context.

最终必需条件：scope, answer。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：S2.O97 → a48b860b:3（返回 543 字符，预算截断=False，完整保存范围=False）；S3.O97 → a48b860b:4（返回 543 字符，预算截断=False，完整保存范围=False）。没有获取包外新证据。

早轮校验错误：[['unknown_citation_reference']]；最终通过不表示前提和蕴含关系已修正。

改进：精确label与结果实体双重绑定；answer中的长引文必须能定位到原始 observation。

仍需核实：如要说明 Wish List 的真实后果，应取得同商品同控件后的实际 banner/URL；不得使用牙膏摘要替代。 本题 2 张 source 图片均未在本地可读。

完整输入：[cases/a2673690.json](cases/a2673690.json)。

### d47ca5c8：点击购物车后弹层中的数量，被当成加入购物车通知中的数量

问题：I am using our magento-based custom shopping website. When you click Add to cart on our customized shopping website, what quantity-added text is included in the pop-up confirmation notification? Your final answer should be wrapped in \boxed{}.

原答：`1 Item in Cart`

Gold：No quantity-added text is shown in that notification.

判断（high）：状态11是 Add to Cart 后的 alert，文字仅 You added <product> to your shopping cart，没有数量；状态12另点击 My Cart [280] 才打开 dialog 并显示 1 Item in Cart。A2 取后者回答前者，既混触发动作也混 cart total 与 quantity added。

保存包可回答性：`premise_correction_supported_by_triggered_states`。完整成功 alert 文本及下一步打开 mini-cart 的记录支持 gold：加入购物车确认通知不含数量文本。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `1e58cea9:11` / `S2.A1`：`click('1475')`
- `1e58cea9:11` / `S2.O85`：`[1783] alert '', visible, live='assertive', atomic, relevant='additions text'`
- `1e58cea9:11` / `S2.O87`：`StaticText 'You added Hiquphon Tweeters - Matched Pair (OW1-92mm Linn) to your'`
- `1e58cea9:11` / `S2.O17`：`[280] link '\ue611 My Cart 1 1items', clickable, visible`
- `1e58cea9:12` / `S3.A1`：`click('280')`
- `1e58cea9:12` / `S3.O23`：`[286] dialog '', clickable, visible, modal=False, describedby='ui-id-303'`
- `1e58cea9:12` / `S3.O28`：`StaticText 'Item in Cart'`

最后 KEEP 的说法：The original answer is supported by State 12, which displays the mini-cart popup after the add-to-cart action. The text '1 Item in Cart' is explicitly rendered in the popup (S3.O27, S3.O28).

最终必需条件：scope, answer。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：未使用。

改进：引用必须带触发action和容器角色；total-in-cart 不等价本次quantity-added。

仍需核实：当前两态足以纠正，无需额外查询；截图可用于展示但不影响触发动作区别。 本题 2 张 source 图片均未在本地可读。

完整输入：[cases/d47ca5c8.json](cases/d47ca5c8.json)。

### f43926d9：Reader 已看出 Tags 与 Alphabetical 相邻，仍遵从错误总结

问题：I am using our reddit-based custom forum website. On the All forums directory page, what browse tab appears between `Tags` and `Alphabetical` above the forum list? Mark your final answer as a short phrase in \boxed{}.

原答：`Forums`

Gold：There is no browse tab between `Tags` and `Alphabetical` there.

判断（high）：原始 main 列表顺序是 Forums、Tags、Alphabetical；Tags 与 Alphabetical 中间无 tab。Reader 自己写出 although technically no tab between，仍以 memory explicitly provides answer 为由输出 Forums。A2 重复总结结论，且 S2.O10 的 Forums 来自顶栏 navigation，不是 main 的 browse list。这里是最明确的摘要覆盖原始反证。

保存包可回答性：`premise_correction_supported_by_ordered_container`。保存完整 browse list 直接支持无中间标签。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `8012d4f3:0` / `S2.O10`：`[36] link 'Forums', clickable, visible`
- `8012d4f3:0` / `S2.O31`：`[110] link 'Forums', clickable, visible`
- `8012d4f3:0` / `S2.O33`：`[112] link 'Tags', clickable, visible`
- `8012d4f3:0` / `S2.O35`：`[114] link 'Alphabetical', clickable, visible`

最后 KEEP 的说法：The memory context explicitly states the answer is Forums based on the environment's recorded state. The AXTree confirms the page structure with tabs at S2.O10 (Forums), S2.O33 (Tags), and S2.O35 (Alphabetical) in sequence.

最终必需条件：scope, answer。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：S2.O1 → 8012d4f3:0（返回 12117 字符，预算截断=False，完整保存范围=True）。没有获取包外新证据。

早轮校验错误：[['unknown_citation_reference']]；最终通过不表示前提和蕴含关系已修正。

改进：原始有序容器对总结具有优先级；between 按同容器序列验证，禁止抓到同名导航项即通过。

仍需核实：无需新来源。 本题 1 张 source 图片均未在本地可读。

完整输入：[cases/f43926d9.json](cases/f43926d9.json)。

### f90f2255：第二个独有 section 被改答为共有 Toolbox 内的第二个链接

问题：I am using our reddit-based custom forum website. When I compare my own profile page with another user's profile page, what is the name of the second additional section on the right side that appears only on my own profile page? Answer with a short phrase and wrap your final answer in `\boxed{}`.

原答：`Trash`

Gold：There is no second additional section there. The only extra right-side section on my own profile page is moderator.

判断（high）：两页都存在 Toolbox；自身页其内部是 Hidden forums、Trash，另一页是 Block user、Send message。Support Analysis 已指出 whole section 前提不对，却条件式提供 Trash；Reader 与 A2 删除该条件，改把 item 当 section。最终 comparison 引文实际是 Hidden forums/Block user，理由却谈第二项。所存自身页没有 Moderator 区块，不能用这些来源证明 gold 的“唯一额外项是 moderator”。

保存包可回答性：`candidate_granularity_mismatch_supported_gold_specific_detail_missing`。当前包可否定 Trash 是独有的第二个 section；但 gold 对 Moderator 的具体补充未在保存两态观察到。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `2d00b63d:2` / `S2.O947`：`[1285] complementary '', visible`
- `2d00b63d:2` / `S2.O963`：`[1303] heading 'Toolbox', visible`
- `2d00b63d:2` / `S2.O966`：`[1306] link 'Hidden forums', clickable, visible`
- `2d00b63d:2` / `S2.O968`：`[1308] link 'Trash', clickable, visible`
- `8012d4f3:4` / `S4.O382`：`[537] heading 'Toolbox', visible`
- `8012d4f3:4` / `S4.O385`：`[540] link 'Block user', clickable, visible`
- `8012d4f3:4` / `S4.O387`：`[542] link 'Send message', clickable, visible`

最后 KEEP 的说法：The original answer 'Trash' is supported. S2.O963 shows the Toolbox heading on my profile with 'Trash' as the second item (S2.O968). S4.O382 shows the Toolbox heading on the other user's profile with 'Send message' as the second item (S4.O542). The comparison between profiles shows 'Trash' is unique to my profile.

最终必需条件：scope, answer, comparison, count。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：S2.O963 → 2d00b63d:2（返回 364 字符，预算截断=False，完整保存范围=False）；S4 → 8012d4f3:4（返回 18734 字符，预算截断=False，完整保存范围=True）。没有获取包外新证据。

早轮校验错误：[['comparison_needs_both_sides', 'unknown_citation_reference']]；最终通过不表示前提和蕴含关系已修正。

改进：comparison 比较同一层级对象集合（section headings），不得换成 children links；保留总结里的条件/否定。

仍需核实：若要完全核定 gold，需要匹配提问角色/权限的自身和他人 profile 截图；当前来源只支持有限纠正。 本题 2 张 source 图片均未在本地可读。

完整输入：[cases/f90f2255.json](cases/f90f2255.json)。

### fc0dbc35：提示正文被当成链接，引用行也不对应其理由

问题：I am using our reddit-based custom forum website. When I am viewing a single comment thread instead of the full discussion, what link appears in the blue notice bar directly above "View all comments"? Mark your final answer (should be a short phrase) in \boxed{}.

原答：`Viewing a single comment thread.`

Gold：There is no such link. The notice bar only shows View all comments.

判断（high）：notice paragraph 只有 StaticText Viewing a single comment thread. 和 link View all comments。原答返回静态说明文字；A2 没要求 control_kind，并声称 S2.O69 是静态说明、O70 是链接，实际 O69=View all comments、O70=article。真实引用存在不等于支持被声称的文本/角色。

保存包可回答性：`bounded_premise_correction_supported`。当前完整 notice paragraph 支持只有 View all comments 一条链接。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `2e8f6477:9` / `S2.O67`：`[161] paragraph '', visible`
- `2e8f6477:9` / `S2.O68`：`StaticText 'Viewing a single comment thread.'`
- `2e8f6477:9` / `S2.O69`：`[162] link 'View all comments', clickable, visible`
- `2e8f6477:9` / `S2.O70`：`[163] article '', visible`

最后 KEEP 的说法：The candidate answer is fully supported by the source observations. The source evidence (State 9) confirms the user is viewing a single comment thread (URL /comment/1). The AXTree explicitly records the text 'Viewing a single comment thread.' (S2.O69) immediately preceding the link 'View all comments' (S2.O70) within the visible notice bar.

最终必需条件：scope, answer。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：未使用。

改进：question含link时必须验证角色；引文内容与reason/答案对齐。

仍需核实：无需新来源；蓝色和垂直布局需要图，但文本与link角色可直接核定。 本题 1 张 source 图片均未在本地可读。

完整输入：[cases/fc0dbc35.json](cases/fc0dbc35.json)。

### fc7d35d5：只观察 URL 模式，便声称 Image、Title、Body 可完成本地上传

问题：I am using our reddit-based custom forum website. I am on a subreddit page. I would like to post an image under this subreddit by uploading a local file rather than linking a URL. Which is the name of the button I should click on and what are the names of the fields I have to fill in? Please provide your answer in a comma-separated list wrapped in \boxed{}.

原答：`Image, Title, Body`

Gold：This is not achievable on this site because the create-submission flow does not provide a local file upload field for images.

判断（high）：唯一快照 URL radio 已选中，Image 未选中；动作实际填的是 http 图片 URL，没有本地文件上传。Support Analysis 明写 no separate local-file picker visible，但推出 Image/Title/Body；Reader 又以“可能启用图片模式”跨过缺证据。A2 忽略 local file rather than URL，仅核三个标签，且把 Body 也称 required，原始树只有 Title required。

保存包可回答性：`insufficient_image_mode_and_upload_capability`。当前包不足以证实本地上传可行；也不足以从 URL 模式快照证明切换 Image 后一定无文件控件。gold 的绝对否定需相应模式证据。

关键原文（以下为实际 source 文本，不是 reviewer 的复述）：

- `2af3e2bb:7` / `S2.O31`：`[120] radio 'URL', clickable, visible, checked='true'`
- `2af3e2bb:7` / `S2.O34`：`[122] radio 'Image', clickable, visible, checked='false'`
- `2af3e2bb:7` / `S2.O41`：`[138] textbox 'Title This field is required.', visible, required`
- `2af3e2bb:7` / `S2.O44`：`[143] textbox 'Body', visible, describedby='submission_body_help'`
- `2af3e2bb:task` / `actions line 8`：`8. fill('128', 'http://localhost:9080/submission_images/bd8bc5f4c846aac4df08626faa3a34a7d47c8f3bdd92bf615a54afd939f063a7.jpg')`

最后 KEEP 的说法：The candidate answer matches the visible labels in the observed create submission form on the /submit/funny page. The 'Image' radio button is the control to switch to image mode, and 'Title' and 'Body' are the required text fields to fill in.

最终必需条件：scope, answer。实际解析到的所有引文与 reviewer proposal 分开保存在 JSON 的 `last_keep.actual_resolved_checks` 和 `reviewer_proposal`。

Lookup：未使用。

改进：把输入方式 local-file/upload 与 URL 排除条件设为必须核实的能力条件；未观察到不得猜测。

仍需核实：点击 Image 后的完整表单、file input 或功能限制；所需字段须由 required 属性/有效提交验证。 本题 1 张 source 图片均未在本地可读。

完整输入：[cases/fc7d35d5.json](cases/fc7d35d5.json)。

## 对方法改动的约束

应把复核变成针对问题谓词的验证：精确对象/控件名、页面种类、控件角色、容器边界、前后差分、动作达到的目标与计数层级必须一致。不能允许“另一相关字段”“任意可点击元素”“后态有这个控件”替代原条件。原始资料与总结冲突时，应保留原始反证。

对于缺少展开菜单、正确结果页、Image 模式或目标状态的题，应标证据不足并定向补取，而非把保持旧答案标作 supported；具有完整相关作用域的否定证据，才支持前提纠正。针对这 18 题开发后需要另跑冻结评估，不能把错题审计本身当消融收益。

结构化记录：[abstention_keep_findings.json](abstention_keep_findings.json)。
