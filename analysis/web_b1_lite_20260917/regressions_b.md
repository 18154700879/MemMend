# B1-Lite 退步题审计：后 8 题

审计输入：`web_b1_lite_diagnostic_cases_20260917T095945_229329Z.json`。读取了每题保存的原始文本、轨迹动作和前后答案/引用；长重复状态用完整基线加差分检查。未调用模型或 Judge，未改动源结果。截图导出仅含路径/哈希，本地没有找到目标像素文件。

结论：5 题有明确语义问题，1 题是确定的答案格式回归，2 题留有页面范围/视觉顺序歧义。不能把这 8 题都描述成模型把正确事实改错，也不能把引用有效等同于证据支持。

| 题号 | 主分类 | 结论 |
|---|---|---|
| `abadf765` | format_only_boolean_with_explanation | False 的极性不变；把解释放进答案后触发整串匹配失败。 |
| `b05cf470` | semantic_component_scope_violation | See full list 在 Moderators 区，不在题目指定 Toolbox；引用还指向页脚。 |
| `b4dcf650` | semantic_required_step_omitted | 漏掉启用 Sale 字段必须先勾选的 Change checkbox。 |
| `c216174c` | semantic_explicit_constraint_ignored | View 第一步进入详情页，直接违背 without opening detail 条件。 |
| `dea446d0` | evaluation_scope_or_visual_ambiguity | F 描述 Reviews 面板，C 描述整页更多内容；需要截图裁决范围。 |
| `deb008ed` | semantic_component_scope_violation | 误答两个子分类，漏掉已选筛选器旁 Remove This Item/Clear All。 |
| `ecca89b2` | semantic_unsupported_workflow_generalization | 普通投稿按钮并不能证明支持 poll 工作流。 |
| `eff00409` | visual_order_conflict_unresolved | AX 与旧分析的顺序冲突，缺少截图，不能确认谁符合视觉布局。 |

## abadf765

旧答案：False

新答案：False. The item names in the order detail table are displayed as grid cells and are not clickable links.

评分：`mc_choice_match|require_non_empty=true`；置信度：high。

- 判断极性没有变化：旧答 False，新答为 False 加解释；两个 order-detail 状态中的商品名均为 gridcell/strong/StaticText，没有 link 角色，另一个 Recently Ordered 区域才有同名链接。
- evaluation/qa_eval_metrics.py:115 的 mc_choice_match 比较整个规范化字符串；只去 choice/option、句点和首尾空白，不剥离解释。离线执行该原函数：False→true；False. The item names ...→false。
- run_web_b1_lite.py 要求 premise_correction 将纠正说明放进 answer；memory_modules/web_evidence_review.py:552 的 _format_errors 对非 direct 提前返回，而且对 True/False 未建专门格式约束。这里是提示与输出协议/评分协议不匹配，不是语义改错。

关键原文：

- `S2.O101`：`[1497] gridcell 'Disney Mickey Mouse 12th Birthday T-Shirt Silver Women Small', visible`
- `S2.O102`：`[1498] strong '', visible`
- `S4.O98`：`[1383] gridcell "HAFLINGER Men's Wool Felt Open Back Slippers, Beige 550 Peat, US:7", visible`
- `S4.O99`：`[1384] strong '', visible`

通用修复方向：仅从题面识别 True/False 或选项约束，把最终 answer 保持为规范选项；解释放独立 reason。对 kind=premise_correction 也验证题目要求的选项格式，不依赖 gold；不要修改原评测器或原分数。

边界：AX 角色足够支持本次无链接的局部观察，但截图像素未随导出提供。不能将这一状态扩展为所有 Magento 版本的通用事实。

## b05cf470

旧答案：There is no direct Toolbox link to open the moderators list; it is accessed via the 'See full list' link in the separate 'Moderators' section below the Toolbox.

新答案：See full list

评分：`llm_abstention_checker|require_non_empty=true`；置信度：high。

- 问的是该论坛页 Toolbox 内直接打开 moderators list 的链接。保存状态完整列出 Toolbox 的六个链接，See full list 属于后面的独立 Moderators section。
- 新答给出 See full list，丢掉旧答中必须保留的“Toolbox 内没有”限制；它是另一组件中存在的控件，不能满足问题的组件约束。
- 唯一引用 S2.O101 实际解析为 contentinfo 页脚，而非 See full list（S2.O100）。引用存在检查放过了与答案无关的引用。

关键原文：

- `S2.O80`：`[184] heading 'Toolbox', visible`
- `S2.O83`：`[187] link 'Appearance', clickable, visible`
- `S2.O85`：`[189] link 'Bans', clickable, visible`
- `S2.O87`：`[191] link 'Delete forum', clickable, visible`
- `S2.O89`：`[193] link 'Edit forum', clickable, visible`
- `S2.O91`：`[195] link 'Moderation log', clickable, visible`
- `S2.O93`：`[197] link 'Trash', clickable, visible`
- `S2.O95`：`[200] heading 'Moderators'`
- `S2.O100`：`[205] link 'See full list', clickable`
- `S2.O101`：`[206] contentinfo ''`

通用修复方向：要求回答同时满足题面组件和操作约束；用一句 reason 指出被违背的条件。引用带一个来自正确组件的短原文片段，不能只接受任意 state line。

边界：结论只针对已保存的 /f/Cyberpunk 状态；未检查其他权限/论坛版本。没有重新调用 LLM judge。

## b4dcf650

旧答案："Change" checkbox for Sale, "Sale" drop-down, "Save" button

新答案：Sale drop-down, Save button

评分：`norm_phrase_set_match|lower=true|normalize_hyphen=true|strip_punct=true|separators=,;|require_non_empty=true`；置信度：high。

- 题目起点是刚点击 Update Attributes，要求所有需要交互的控件，包括 tick box。
- state19 的 Sale combobox disabled=True，Change checkbox checked=false；action20 click(1594) 后 state20 的 Change=true，Sale 才启用；action21 将 Sale 设 Yes；下一动作22 click(738) 保存。
- 新答只列 Sale drop-down, Save button，漏了启用字段必需的 Change checkbox。它引用的是已完成勾选的中间 state20，忽视起始状态和跨状态依赖。
- norm_phrase_set_match 是确定性评分；旧答涵盖 sale/change/save，新答缺 change，不是评测随机波动。

关键原文：

- `S2.O797`：`[1589] combobox '[global] Sale Change' value='No', disabled=True, hasPopup='menu', expanded=False`
- `S2.O801`：`[1594] checkbox 'Change', clickable, checked='false'`
- `S3.O793`：`[1589] combobox '[global] Sale Change' value='No', visible, hasPopup='menu', expanded=False`
- `S3.O797`：`[1594] checkbox 'Change', clickable, visible, focused, checked='true'`
- `S4.O793`：`[1589] combobox '[global] Sale Change' value='Yes', visible, hasPopup='menu', expanded=False`
- `S4.O64`：`[738] button 'Save', clickable, visible`

通用修复方向：程序题对齐题目起始状态，保留使后续控件 enabled 的前置交互；压缩输出时不能删除 checkbox/action，只需列控件名。

边界：保存动作列表包含 Save 点击，但保存后的状态不在本次三帧导出；本结论是缺少完成更新所必需的交互，不声称已验证最终数据库更新。

## c216174c

旧答案：The premise is flawed because the admin Orders grid only provides a 'View' link for each order row; there is no direct option to add a tracking number from the list page. The workflow requires navigating to the order detail view first.

新答案：View, Ship, Add Tracking Number

评分：`llm_abstention_checker|require_non_empty=true`；置信度：high。

- 题目明确禁止先进入 order detail。新答第一步 View 的保存转移就是从 /admin/sales/order/ 进入 /admin/sales/order/view/order_id/306/，直接违背这一限制。
- Ship 位于订单详情，Add Tracking Number 位于随后 New Shipment 页面。三个真实控件和正确常规顺序不能证明“无需详情页”的工作流存在。
- 旧答识别限制冲突，新答删除了该解释并顺从错误前提。llm_abstention_checker 明确要求识别错误前提；这不是单纯措辞变短导致的格式失败。

关键原文：

- `S2.O158`：`[1444] link 'View', clickable, visible`
- `S3.O73`：`[754] button 'Ship', clickable, visible`
- `S4.O137`：`[810] button 'Add Tracking Number', clickable`
- `S5.O153`：`[810] button 'Add Tracking Number', clickable, visible, focused`

通用修复方向：从题面提取 without/directly/only 等条件，答案中每条动作必须满足这些条件；若正常路径违反限制，应明确指出冲突而不是输出可行的替代路径冒充答案。

边界：Orders 页的 Actions 菜单没有展开，不能仅据此穷举所有可能插件路径；但新答给出的具体路径明确违反“不开详情”约束，不需要先证明全站不存在任何扩展功能。

## dea446d0

旧答案：C

新答案：F

评分：`mc_choice_match|require_non_empty=true`；置信度：medium。

- 新答 F（仅空表单）引用 Reviews tabpanel 和 Submit Review，保存状态确实包含该空表单。
- 同一 AXTree 在商品概要 LayoutTable 中另有 Be the first to review this product（S2.O87），因此从全页面内容看，C 比 F 更完整；新答引用没有覆盖这条证据。
- 但这条 link 不标 visible，Reviews tabpanel 标 visible；链接在 tabpanel 外，而非面板内消息。题目“After I click Reviews ... what is displayed”可能按全页或当前面板/视口解释。
- mc_choice_match 确定性地将 F 对 C 判错；这不是随机 Judge 波动。不能仅凭 gold C 或原 Support Analysis 认定截图画面足以排除 F。

关键原文：

- `S2.O86`：`[1523] LayoutTable ''`
- `S2.O87`：`[1525] link 'Be the first to review this product', clickable`
- `S2.O109`：`[1629] tab 'Reviews', clickable, visible, expanded=True, selected=True, controls='reviews'`
- `S2.O111`：`[1631] tabpanel 'Reviews', visible`
- `S2.O151`：`[1675] textbox 'Nickname*' value='Emma', clickable, visible, required`
- `S2.O156`：`[1680] textbox 'Summary*', clickable, visible, required`
- `S2.O160`：`[1685] textbox 'Review*', visible, required`

通用修复方向：审计时查看保存截图 78f5c752/6.png，明确问题按整页还是 Reviews 面板解释；模型选择选项时同时检查其他选项中的已观察事实，避免只取被引用局部。

边界：本地未找到该 screenshot 像素；导出只保存服务器路径和 image hash。C 与 F 的语义范围差异无法仅靠 AX 文本彻底裁决。

## deb008ed

旧答案：Remove This Item, Clear All

新答案：Home Audio Accessories, Speakers

评分：`norm_phrase_set_match|lower=true|normalize_hyphen=true|strip_punct=true|separators=,;|require_non_empty=true`；置信度：high。

- 保存页面是已筛选的 /electronics.html?cat=51。Now Shopping by 下的 Category: Home Audio 后直接有 Remove This Item 和 Clear All。
- 新答 Home Audio Accessories, Speakers 来自后面 Shopping Options > Category 列表，是进一步筛选的子分类，且同表还有更多非 visible 分类项。
- 因此把“已选类别后新出现的两条清除链接”误认成“分类列表中前两个可见子类”。两个引用文本真实，但引用不蕴含问题的状态变化和组件条件。

关键原文：

- `S2.O328`：`[1796] heading 'Now Shopping by', visible`
- `S2.O334`：`[1801] link 'Remove This Item', clickable, visible`
- `S2.O336`：`[1804] link 'Clear All', clickable, visible`
- `S2.O338`：`[1806] heading 'Shopping Options', visible`
- `S2.O340`：`[1808] heading 'Category', visible`
- `S2.O344`：`[1812] link 'Home Audio Accessories( 41 item )', clickable, visible`
- `S2.O350`：`[1816] link 'Speakers( 478 item )', clickable, visible`

通用修复方向：区分 applied-filter summary 与 available-filter choices；比较控件的组件上下文，不能按出现次数或最先两条可见链接替代题目所问。

边界：仅保存筛选后状态2，无筛选前截图，所以“新出现”没有前后帧差分证明；但清除当前类别的控件和子类别选择控件在保存状态中已明确分区。

## ecca89b2

旧答案：The question's premise is wrong: the explored subreddit pages only show the normal posting flow. In `4ba5e9cb`, the subreddit page exposes `Submit`, and the resulting form only offers `URL`/`Image` plus `Create submission`; there is no poll-specific button/link in the available trajectories.

新答案：Submit, Create submission

评分：`llm_abstention_checker|require_non_empty=true`；置信度：high。

- 保存流程是普通文字提问；论坛页 Submit 后进入 /submit/pittsburgh，表单只显示 URL/Image 类型、Title、Body、Forum 和 Create submission。
- 新答 Submit, Create submission 是普通投稿流程，未提供 poll 类型、选项或投票控件的证据。它把可创建普通帖子泛化为可创建 poll，删除旧答针对所问能力的否定。
- 这两个控件本身真实，仍不能证明所问 poll 工作流；来源相关性不足以支撑能力断言。

关键原文：

- `S2.O20`：`[65] link 'Submit', clickable, visible`
- `S3.O31`：`[120] radio 'URL', clickable, visible, checked='true'`
- `S3.O34`：`[122] radio 'Image', clickable, visible, checked='false'`
- `S3.O41`：`[138] textbox 'Title This field is required.', visible, required`
- `S3.O44`：`[143] textbox 'Body', visible, describedby='submission_body_help'`
- `S3.O58`：`[403] button 'Create submission', clickable, visible`

通用修复方向：操作题须验证目标能力（poll），不能只匹配通用 Submit 按钮；若保存完整表单不含该类型，明确说明该表单仅提供哪些类型，或证据不足。

边界：未验证整站所有路由、插件或隐藏功能，不能把两帧观察当作全站不可实现的形式证明；对本次拟替换答案缺乏 poll 证据的判断明确。

## eff00409

旧答案：The question is flawed because the premise is incorrect: on the edit review page, the 'Reset' and 'Previous' buttons are adjacent in the toolbar, so there is no action between them.

新答案：Delete Review

评分：`llm_abstention_checker|require_non_empty=true`；置信度：high_about_uncertainty。

- 旧答及 Support Analysis 声称屏幕顺序 Back, Delete Review, Reset, Previous, Save and Previous, Save and Next, Save Review，并称 Reset/Previous 相邻。
- 保存 AX 顺序实际为 Back, Reset, Delete Review, Save Review, Previous, Save and Previous, Save and Next, Next；AX 顺序与旧分析不一致，不能将任意一方直接当作屏幕横向顺序。
- 新答 Delete Review 的引用仅给出 Reset/Delete/Previous 三行，跳过未引用的 Save Review。即使按 AX 顺序解读，中间也不是唯一一个 Delete Review。
- 该题需要截图或布局坐标确定空间关系。按 gold 无动作判错可记录，但不能据此确认旧答案像素层面正确，或认定新答案是单纯 Reader 误读。

关键原文：

- `S2.O48`：`[687] button '\ue626 Back', clickable, visible`
- `S2.O51`：`[689] button 'Reset', clickable, visible`
- `S2.O53`：`[691] button 'Delete Review', clickable, visible`
- `S2.O55`：`[693] button 'Save Review', clickable, visible`
- `S2.O57`：`[695] button 'Previous', clickable, visible`
- `S2.O59`：`[697] button 'Save and Previous', clickable, visible`
- `S2.O61`：`[699] button 'Save and Next', clickable, visible`
- `S2.O63`：`[701] button 'Next', clickable, visible`

通用修复方向：空间顺序必须以截图/布局为依据；不能由零散 AX 引用判断 between。先查看 bfd28157/11.png，对缺图或布局冲突标为待核，勿据 gold 自动改回。

边界：本地检索发现历史 trajectory.json，但其 screenshot 也是相对路径 screenshots/0011.png，无图像文件；没有像素或布局坐标可裁决视觉顺序。

## 修复优先级

1. 修正 True/False 与选项输出协议：answer 只放规范答案，reason 放解释；程序验证不能被 premise_correction 绕过。用题面推断格式，不使用 gold。
2. 保留简短语义条件检查：页面/组件、without/directly 等限制、必需前置步骤和所问功能。引用存在检查不足以支持自动替换。
3. 将视觉顺序、整页与面板范围冲突留待截图审计，不把 AX 行序或 gold 视为视觉事实。
4. 保存结果不回写；任何离线格式修复的分数只能另列反事实诊断，不能冒充本轮实测改善。
