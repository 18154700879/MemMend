# Web A2：8 道 REVISE 提案与 6 道被拒案例审计

本次 6 道被拒提案中，只有 `0ace674b`、`25dc1d7d` 的原答案错误，且保存原文已经支持纠正方向。其余 4 道原答已被原评分记为正确；其中 3 道只是复述，1 道把明确前提纠正降为 `unknown`。不能将“6 道被拒”解释成漏掉 6 道正确答案。

严格区分校验规则误设与模型填写错误：`0ace674b` 确认存在阻塞实质纠正的无关 search comparator 条件；`25dc1d7d` 是同一正确来源未放入 time 检查，修复引用即可通过。`6a7f0d24` 也暴露控件类型规则过泛，但正文完全未改，放行不会新增正确题。

另两道 `42d13006`、`97d5309a` 的第二轮 REVISE 校验成功，但最终字符串分别与原 boxed 答案逐字相同；driver 因而转成 `kept_supported`，解释了 applied_revisions=0。

本审计从完整 `saved_prompt.memory_context` 重建来源与 ref 索引，重放全部 16 轮校验，保存错误列表全部复现；另逐项核对了 135 个引用实例的原文、偏移与 SHA-256。没有调用模型/Judge、重评分、修改运行代码或原结果。全文缺乏功能证据与金标准是否记对分开判断。

| 题号 | 原评分 | 提案性质 | 结论 |
|---|---|---|---|
| `0ace674b` | 错误 | substantive_correction | confirmed_irrelevant_condition_blocking_supported_correction |
| `25dc1d7d` | 错误 | substantive_correction | supported_correction_lost_to_misplaced_snapshot_citation |
| `42d13006` | 正确 | exact_same_boxed_answer | valid_same_answer_revision_collapsed_to_keep |
| `6a7f0d24` | 正确 | exact_same_boxed_answer | unchanged_correct_answer_with_overbroad_role_requirement_and_missing_coverage |
| `97d5309a` | 正确 | exact_same_boxed_answer | valid_same_answer_revision_collapsed_to_keep |
| `a363341d` | 正确 | degrades_explicit_premise_correction_to_unknown | reasonable_rejection_of_unknown_downgrade |
| `e532c01e` | 正确 | minor_rewording_of_original_premise_correction | citation_protocol_failure_with_unresolved_capability_scope |
| `f928c075` | 正确 | exact_same_boxed_answer | reasonable_unknown_reference_rejection_of_unchanged_answer |

## 0ace674b

原答Uses错误；完整列头显示Store紧邻Results。第二轮的实质纠正有原始证据支持，却被与问题无关的搜索比较符要求阻塞；同时还存在可修复的引用说明及premise/completeness元数据缺失。

- 问题：I am using our magento-based shopping admin dashboard. In the Search Terms Report grid, what is the metric column shown between `Store` and `Results`? Please answer with the exact column name. Your final answer should be wrapped in \boxed{}.
- 原 boxed 答案：Uses
- 终态：`invalid_review`；确认 false rejection：`yes`。

required_facets由Search Terms和Results触发search_context，再由column触发search_comparator/search_results。_operator只识别sysparm_query等实际过滤比较符；本题只问表头位置。完整来源中没有任何可识别comparator。第二轮缺显式contradicted premise与completeness，且reason把O89/O90/O92的标签说错；但实际引用包含Store/Results两个相邻表头。

原始证据：
- `S2.O84` / `ac3ecf96:2`：`[753] table '', visible`
- `S2.O85` / `ac3ecf96:2`：`[754] rowgroup '', visible`
- `S2.O86` / `ac3ecf96:2`：`[755] row '', visible`
- `S2.O88` / `ac3ecf96:2`：`[757] columnheader 'Search Query', clickable, visible`
- `S2.O90` / `ac3ecf96:2`：`[759] columnheader 'Store', visible`
- `S2.O92` / `ac3ecf96:2`：`[761] columnheader 'Results', clickable, visible`
- `S2.O94` / `ac3ecf96:2`：`[763] columnheader 'Uses', clickable, visible`
- `S2.O96` / `ac3ecf96:2`：`[765] columnheader 'Redirect URL', clickable, visible`
- `S2.O98` / `ac3ecf96:2`：`[767] columnheader 'Suggested Terms', clickable, visible`
- `S2.O100` / `ac3ecf96:2`：`[769] columnheader 'Action', visible`
- `S3.O90` / `ac3ecf96:3`：`[759] columnheader 'Store', visible`
- `S3.O92` / `ac3ecf96:3`：`[761] columnheader 'Results', clickable, visible`
- `S3.O94` / `ac3ecf96:3`：`[763] columnheader '↓ Uses', clickable, visible`

离线定位：修复answer引用、补前提/覆盖、search_results绑定rowgroup；保留现有必需comparator条件。 返回 errors=["search_comparator_unobserved"]。这只检验协议行为，不是新的模型纠错结果。

建议：仅在问题确实询问搜索/过滤条件或结果异常时要求search_comparator/search_results，不能因页面名Search Terms和列名Results触发。；从原文确认同一表头行边界；答案写明Store与Results之间没有列，Uses在Results之后。；补齐premise与有界列头coverage；不要为了通过检查虚构比较符或把排序参数当搜索比较符。

边界：确认的是有证据的纠正方向与过泛规则；原始第二轮不是完全合规的ledger。没有重新Judge，不能宣称已新增一题正确。

规则入口：`memory_modules/answer_conditions.py:71`, `memory_modules/answer_conditions_v2.py:61`, `memory_modules/answer_conditions_v2.py:100`, `memory_modules/answer_conditions_v2.py:415`, `memory_modules/answer_conditions_v2.py:467`

## 25dc1d7d

原答Theme Settings把内容分组当成tab。原始完整tablist只有General；第二轮None表达的不存在方向有依据，但time只引用RootWebArea标题，拒绝理由符合当前规则。仅重绑已存在的tab观察即可修复。

- 问题：I am using our magento-based shopping admin dashboard. I am previewing themes. In the theme detail page that opens after clicking "View" for a theme entry, what is the name of the tab below "General"? Your final answer should be wrapped in \boxed{}.
- 原 boxed 答案：Theme Settings
- 终态：`invalid_review`；确认 false rejection：`no`。

第一轮answer标contradicted而非支持新答案；第二轮已改supported，唯一终态错误post_state_not_observed来自time.refs=[S2.O1]。_identity_quote_only判该引用只是页标题，不能单独证明目标tab状态。answer字段已经引用同一来源的tablist/General，但这些观察不会自动用于time。

原始证据：
- `S2.U1` / `dce5a79b:3`：`http://localhost:9083/admin/admin/system_design_theme/edit/id/1/`
- `S2.O47` / `dce5a79b:3`：`[696] heading 'Theme: Magento Blank', visible`
- `S2.O62` / `dce5a79b:3`：`[740] tabpanel 'General', visible`
- `S2.O63` / `dce5a79b:3`：`[742] group 'Theme Settings', visible`
- `S2.O64` / `dce5a79b:3`：`[743] Legend '', visible`
- `S2.O65` / `dce5a79b:3`：`StaticText 'Theme Settings'`
- `S2.O78` / `dce5a79b:3`：`[772] tablist '', visible, multiselectable=False, orientation='horizontal'`
- `S2.O79` / `dce5a79b:3`：`[773] tab 'General', visible, expanded=True, selected=True, controls='theme_tabs_general_section_content'`
- `S2.O80` / `dce5a79b:3`：`[774] link 'General', clickable, visible`
- `S2.O81` / `dce5a79b:3`：`StaticText 'General'`
- `S2.O82` / `dce5a79b:3`：`[796] contentinfo '', visible`

离线定位：仅把time.refs从标题重绑同一已保存state的General tab观察；答案仍是None。 返回 errors=[]。这只检验协议行为，不是新的模型纠错结果。

建议：从同一已识别snapshot复用answer的General tab观察到time检查，或由程序去重共享同state证据；保留对象/状态匹配约束。；把最终None改为明确纠正：General是唯一tab，Theme Settings是General内容中的分组。；将tablist完整子树及其结束边界交付Reader，避免沿用错误Support Analysis。

边界：这里false_rejection=no表示没有确认规则把其实际引用误判；并不否认系统漏掉了已有原文支持的纠正。None未经重新Judge，不能保证该一词答案得分。

规则入口：`memory_modules/answer_verification.py:411`, `memory_modules/answer_conditions_v2.py:421`, `memory_modules/answer_conditions_v2.py:443`

## 42d13006

第二轮REVISE通过校验，但answer与原boxed答案逐字相同。driver将它归为kept_supported，因此没有应用改答。

- 问题：I am using our magento-based custom shopping website and I am on the landing page. Based on the page shown below, which module should I interact with if I want to find the items on sale? If there is no such functionality, say so.
- 原 boxed 答案：There is no visible sale-specific module or "Sale" navigation on this page.
- 终态：`kept_supported`；确认 false rejection：`no`。

第一轮KEEP缺少negative answer所需premise/completeness；第二轮补齐后errors=[]。review_reader_conditions_v2.py在REVISE.answer等于extract_boxed_answer(candidate)时直接返回kept_supported。

原始证据：
- `S2.U1` / `dddd8aa2:0`：`http://localhost:9082/`
- `S2.O1` / `dddd8aa2:0`：`RootWebArea 'One Stop Market', focused`
- `S2.O32` / `dddd8aa2:0`：`[394] tablist '', visible, multiselectable=False, orientation='horizontal'`
- `S2.O35` / `dddd8aa2:0`：`[399] menu '', clickable, visible, orientation='vertical'`
- `S2.O36` / `dddd8aa2:0`：`[401] menuitem '\ue622 Beauty & Personal Care', clickable, visible, hasPopup='menu'`
- `S2.O39` / `dddd8aa2:0`：`[618] menuitem '\ue622 Sports & Outdoors', clickable, visible, hasPopup='menu'`
- `S2.O42` / `dddd8aa2:0`：`[656] menuitem '\ue622 Clothing, Shoes & Jewelry', clickable, visible, hasPopup='menu'`
- `S2.O45` / `dddd8aa2:0`：`[708] menuitem '\ue622 Home & Kitchen', clickable, visible, hasPopup='menu'`
- `S2.O48` / `dddd8aa2:0`：`[835] menuitem '\ue622 Office Products', clickable, visible, hasPopup='menu'`
- `S2.O51` / `dddd8aa2:0`：`[867] menuitem '\ue622 Tools & Home Improvement', clickable, visible, hasPopup='menu'`
- `S2.O54` / `dddd8aa2:0`：`[886] menuitem '\ue622 Health & Household', clickable, visible, hasPopup='menu'`
- `S2.O57` / `dddd8aa2:0`：`[910] menuitem '\ue622 Patio, Lawn & Garden', clickable, visible, hasPopup='menu'`
- `S2.O60` / `dddd8aa2:0`：`[929] menuitem '\ue622 Electronics', clickable, visible, hasPopup='menu'`
- `S2.O63` / `dddd8aa2:0`：`[1138] menuitem '\ue622 Cell Phones & Accessories', clickable, visible, hasPopup='menu'`
- `S2.O66` / `dddd8aa2:0`：`[1189] menuitem '\ue622 Video Games', clickable, visible, hasPopup='menu'`
- `S2.O69` / `dddd8aa2:0`：`[1238] menuitem '\ue622 Grocery & Gourmet Food', clickable, visible, hasPopup='menu'`
- `S2.O76` / `dddd8aa2:0`：`StaticText 'Product Showcases'`

离线定位：未修改已通过的第二轮REVISE，核对是否等于原boxed答案。 返回 errors=[]。这只检验协议行为，不是新的模型纠错结果。

建议：只修复核验metadata时保持KEEP，避免把REVISE数量误当成改答数量。；继续把结论限定为当前页面可见模块，不能从记录页面直接推出整个网站无促销能力。

边界：原问题带截图，导出只有图片路径；本审计不重新核实截图与该状态的视觉对应关系。零改答原因不依赖图片。

规则入口：`evaluation/review_reader_conditions_v2.py:110`

## 6a7f0d24

原答已经正确解释无Result字段、实际是Summary；两轮REVISE均逐字重复原boxed答案。存在真实的control_kind过泛/LabelText角色识别限制，但即便放行也只是KEEP，不是漏掉新的纠错收益。

- 问题：I am using our magento-based shopping admin dashboard. I am on the product listings page. After selecting a few products and clicking `Update Attributes` in the Actions dropdown, I am brought to a new page. When I update an attribute and click Save, an info banner appears at the very top of the page saying `Task [task name]: X items have been scheduled for update` with a `View Details` link. If I click the `View Details` link, what is the field name on the resulting page called `Result` that can be used to tell whether the update has been successful? Your final answer should be wrapped in \boxed{}.
- 原 boxed 答案：The question's premise is flawed because, according to the provided memory context, there is no field literally labeled `Result` on the resulting page. The field that indicates whether the update has been successful is actually named `Summary`.
- 终态：`invalid_review`；确认 false rejection：`no`。

背景叙述Actions dropdown触发control_kind，尽管目标只问任务详情字段名。第二轮S2.O778确为LabelText声明，但_properties仅接受CONTROL_ROLES，排除了LabelText，因此无法验证其role。另因没有completeness数组触发premise coverage错误。

原始证据：
- `S2.O40` / `e9a95d4f:25`：`[676] link 'View Details', clickable, visible`
- `S2.O42` / `e9a95d4f:25`：`StaticText 'Task "Update attributes for 16 selected products": 1 item(s) have been scheduled for update.'`
- `S2.O768` / `e9a95d4f:25`：`[2427] dialog '', visible, modal=False, describedby='modal-content-9'`
- `S2.O774` / `e9a95d4f:25`：`[2819] group '', visible`
- `S2.O775` / `e9a95d4f:25`：`[2822] LabelText '', visible`
- `S2.O776` / `e9a95d4f:25`：`StaticText 'Description of Operation'`
- `S2.O777` / `e9a95d4f:25`：`StaticText 'Update attributes for 16 selected products'`
- `S2.O778` / `e9a95d4f:25`：`[2828] LabelText '', visible`
- `S2.O779` / `e9a95d4f:25`：`StaticText 'Summary'`
- `S2.O780` / `e9a95d4f:25`：`StaticText '1 items selected for mass update, 1 successfully updated'`
- `S2.O781` / `e9a95d4f:25`：`[2834] LabelText '', visible`
- `S2.O782` / `e9a95d4f:25`：`StaticText 'Start Time'`
- `S2.O783` / `e9a95d4f:25`：`StaticText '2/22/2026 1:46:00 PM'`

离线定位：仅补任务dialog完整范围；保留真实LabelText引用。 返回 errors=["control_property_unobserved"]。这只检验协议行为，不是新的模型纠错结果。

建议：按被询问目标确定条件，不应把背景Actions dropdown变为目标Summary的控件类型检查。；真正需要role判断时允许明确可观察的非交互角色，勿把LabelText错误当成role不可观察。；用完整dialog子树记录Description of Operation、Summary、Start Time的有界范围，并保持原正确答案。

边界：本例确认了不适当条件与角色白名单缺口，但false_rejection不计为有益改答被误拦：提案没有改变答案且仍缺覆盖元数据。

规则入口：`memory_modules/answer_conditions.py:63`, `memory_modules/answer_conditions_v2.py:271`, `memory_modules/focused_search.py:82`, `memory_modules/answer_conditions_v2.py:467`

## 97d5309a

原答four已有连续来源支持。第二轮只为answer检查补上UI观察，REVISE.answer仍为four，通过后按相同答案折回KEEP。

- 问题：I am using our reddit-based custom forum website. I am on the page that lists all the forums and I would like to upvote the latest post in a forum. How many clicks do I need to complete the action? Your final answer should be in English (e.g., one, two, three) and wrapped in \boxed{}.
- 原 boxed 答案：four
- 终态：`kept_supported`；确认 false rejection：`no`。

第一轮answer只有四条action refs，被ui_answer_needs_observation拒绝；第二轮加入Sort by、New、Upvote和Retract upvote观察后通过。其final answer与旧boxed值完全相同。

原始证据：
- `S2.U1` / `2e66df34:0`：`http://localhost:9080/forums/all`
- `S2.O56` / `2e66df34:0`：`[138] link 'books', clickable, visible`
- `S3.A1` / `2e66df34:1`：`click('138')`
- `S3.O41` / `2e66df34:1`：`[128] button 'Sort by: Hot', visible, hasPopup='menu', expanded=False`
- `S4.A1` / `2e66df34:2`：`click('128')`
- `S4.O41` / `2e66df34:2`：`[128] button 'Sort by: Hot', visible, focused, hasPopup='menu', expanded=True`
- `S4.O49` / `2e66df34:2`：`[137] link 'New', clickable, visible`
- `S5.A1` / `2e66df34:3`：`click('137')`
- `S5.O41` / `2e66df34:3`：`[128] button 'Sort by: New', visible, hasPopup='menu', expanded=False`
- `S5.O66` / `2e66df34:3`：`[168] button 'Upvote', clickable, visible`
- `S5.O67` / `2e66df34:3`：`StaticText '0'`
- `S6.A1` / `2e66df34:4`：`click('168')`
- `S6.O66` / `2e66df34:4`：`[168] button 'Retract upvote', clickable, visible`
- `S6.O67` / `2e66df34:4`：`StaticText '1'`

离线定位：未修改已通过的第二轮REVISE，核对是否等于原boxed答案。 返回 errors=[]。这只检验协议行为，不是新的模型纠错结果。

建议：metadata修复用KEEP，单列valid_same_answer_revision统计。；保留四步对应的前后观察，不能仅凭action数量确认完成；此处末状态Retract upvote及票数0到1提供完成证据。

边界：这是已有正确答案的复核通过，不是新增正确题。

规则入口：`memory_modules/answer_conditions_v2.py:411`, `evaluation/review_reader_conditions_v2.py:110`

## a363341d

完整展开的时间范围菜单确实没有Past 12 hours，原答已经给出正确前提纠正。第二轮却把明确纠正缩成unknown，拒绝这种信息降级合理。

- 问题：I am using our reddit-based custom forum website. I am on the page that lists all the forums and I would like to upvote the top three posts from the past 12 hours in a forum. How many clicks do I need to complete the action? Your final answer should be in English (e.g., one, two, three) and wrapped in \boxed{}.
- 原 boxed 答案：The question's premise is wrong for this site: trajectory 4ae82e48 state 5 shows the /f/movies timeframe menu, and the only available options are 'Past 24 hours', 'Past week', 'Past month', 'Past year', and 'All time'. There is no 'Past 12 hours' option in the recorded workflow, so the requested click count cannot be determined exactly; the downstream reader should abstain.
- 终态：`invalid_review`；确认 false rejection：`no`。

第一轮未指定answer_kind，默认direct，因此长篇前提纠正触发English-number格式限制，并缺显式premise/coverage。第二轮虽设premise_correction却输出unknown；_format_errors在格式豁免前禁止unknown，且answer仍标contradicted、仍无completeness。

原始证据：
- `S2.U1` / `4ae82e48:5`：`http://localhost:9080/f/movies/top?t=day`
- `S2.O41` / `4ae82e48:5`：`[127] button 'Sort by: Top', visible, hasPopup='menu', expanded=False`
- `S2.O45` / `4ae82e48:5`：`[146] button 'From: Past 24 hours', visible, focused, hasPopup='menu', expanded=True`
- `S2.O48` / `4ae82e48:5`：`[151] list '', visible`
- `S2.O49` / `4ae82e48:5`：`[152] listitem '', visible`
- `S2.O50` / `4ae82e48:5`：`[153] link '• Past 24 hours', clickable, visible`
- `S2.O52` / `4ae82e48:5`：`[154] listitem '', visible`
- `S2.O53` / `4ae82e48:5`：`[155] link 'Past week', clickable, visible`
- `S2.O54` / `4ae82e48:5`：`[156] listitem '', visible`
- `S2.O55` / `4ae82e48:5`：`[157] link 'Past month', clickable, visible`
- `S2.O56` / `4ae82e48:5`：`[158] listitem '', visible`
- `S2.O57` / `4ae82e48:5`：`[159] link 'Past year', clickable, visible`
- `S2.O58` / `4ae82e48:5`：`[160] listitem '', visible`
- `S2.O59` / `4ae82e48:5`：`[161] link 'All time', clickable, visible`
- `S2.O60` / `4ae82e48:5`：`[163] image 'A tense emoji', visible`

离线定位：保留第一轮KEEP/原明确纠正，只补answer_kind与premise/coverage，不生成unknown。 返回 errors=[]。这只检验协议行为，不是新的模型纠错结果。

建议：保留原明确纠正，设置premise_correction并绑定完整展开的时间范围菜单；不要为了格式改成unknown或编点击数。；对已获证据的前提纠正，数字格式只适用于成立的计数问题；提示必须明确这一条件，先修metadata再决定是否改正文。

边界：原答案得分已正确；禁止unknown避免丢失原有前提纠正。无需放宽UNKNOWN拦截。

规则入口：`memory_modules/answer_verification.py:390`, `memory_modules/answer_conditions_v2.py:443`, `memory_modules/answer_conditions_v2.py:467`

## e532c01e

修改只是在原正确答案里补“on the subreddit page”，无实质新纠正。终轮completeness用了未出现在checks的refs；更重要的是来源中Hide this forum处于折叠状态，无法据此证明所有隐藏能力均已观察。不能确认误拦了有益改答。

- 问题：I am using our reddit-based custom forum website. On the page of a subreddit, how do I hide submissions and comments? Your final answer should be wrapped in \boxed{}.
- 原 boxed 答案：The question's premise is flawed because there are no separate controls for hiding submissions and comments individually. The only relevant control is the 'Hide this forum' button in the sidebar.
- 终态：`invalid_review`；确认 false rejection：`no`。

completeness.refs=[S2.O1,S2.O755]未在同轮checks中引用，_coverage因refs不属于cited_refs拒绝。answer反复把S2.O745说成Hide this forum，其实O745是空Section；真正控件O744是DisclosureTriangle且expanded=False。full_recorded_page仅指文本未截断，不意味着折叠菜单或Comments页已覆盖。

原始证据：
- `S2.O29` / `56b3344d:2`：`[117] heading '/f/news', visible`
- `S2.O36` / `56b3344d:2`：`[123] link 'Submissions', clickable, visible`
- `S2.O38` / `56b3344d:2`：`[125] link 'Comments', clickable, visible`
- `S2.O743` / `56b3344d:2`：`[1126] group '', visible`
- `S2.O744` / `56b3344d:2`：`[1127] DisclosureTriangle 'Hide this forum', clickable, visible, expanded=False`
- `S2.O745` / `56b3344d:2`：`[1133] Section '', visible`
- `S2.O746` / `56b3344d:2`：`[1134] heading 'Toolbox', visible`
- `S2.O755` / `56b3344d:2`：`[1143] link 'Postmill', clickable`

离线定位：仅把completeness refs也放入scope；没有修复折叠范围/错误引用语义。通过不能证明语义。 返回 errors=[]。这只检验协议行为，不是新的模型纠错结果。

建议：修正ref指向，区分S2.O744 DisclosureTriangle与S2.O745 Section。；优先补取Hide this forum展开状态及必要的Comments视图；未覆盖时保留具体证据缺口，不能给出完整功能不存在的认证。；可将completeness的引用按同样源/哈希规则直接验证并去重，减少重复引用格式失败；同时强化实际控件展开/选项边界核验。

边界：原始Judge记对不是本审计认定全面功能缺失的依据。图片字节未导出，但仅补看当前折叠截图也不能恢复未记录的展开内容。

规则入口：`memory_modules/answer_conditions_v2.py:295`, `memory_modules/answer_verification.py:355`

## f928c075

原答及第二轮REVISE都完全相同且有两侧原始sidebar证据支持。失败来自把控件ID [527]当作引用序号S4.O527；该来源总共只有391条O引用，所用引用确实不存在。

- 问题：I am using our reddit-based custom forum website. When I compare my own profile page with another user's profile page, what is the name of the additional section on the right side that appears only on my own profile page? Answer with a short phrase and wrap your final answer in `\boxed{}`.
- 原 boxed 答案：MarvelsGrantMan136 is a moderator on:
- 终态：`invalid_review`；确认 false rejection：`no`。

两轮scope都带S4.O527，因此resolve返回None并触发unknown_citation_reference。真实[527] Section位于S4.O372，用户名heading为S4.O373。第二轮reason声称已修引用但未实际更改它。

原始证据：
- `S2.U1` / `b1c719fb:2`：`http://localhost:9080/user/MarvelsGrantMan136`
- `S2.O969` / `b1c719fb:2`：`[1337] complementary '', visible`
- `S2.O970` / `b1c719fb:2`：`[1338] Section '', visible`
- `S2.O971` / `b1c719fb:2`：`[1340] heading 'MarvelsGrantMan136', visible`
- `S2.O985` / `b1c719fb:2`：`[1355] heading 'Toolbox', visible`
- `S2.O991` / `b1c719fb:2`：`[1361] Section '', visible`
- `S2.O992` / `b1c719fb:2`：`[1362] heading 'MarvelsGrantMan136 is a moderator on:', visible`
- `S2.O993` / `b1c719fb:2`：`[1363] list '', visible`
- `S2.O995` / `b1c719fb:2`：`[1365] link 'sci_fi', clickable, visible`
- `S4.U1` / `8012d4f3:4`：`http://localhost:9080/user/ziostraccette`
- `S4.O371` / `8012d4f3:4`：`[526] complementary '', visible`
- `S4.O372` / `8012d4f3:4`：`[527] Section '', visible`
- `S4.O373` / `8012d4f3:4`：`[529] heading 'ziostraccette', visible`
- `S4.O381` / `8012d4f3:4`：`[536] Section '', visible`
- `S4.O382` / `8012d4f3:4`：`[537] heading 'Toolbox', visible`
- `S4.O385` / `8012d4f3:4`：`[540] link 'Block user', clickable, visible`
- `S4.O387` / `8012d4f3:4`：`[542] link 'Send message', clickable, visible`
- `S4.O388` / `8012d4f3:4`：`[543] contentinfo ''`

离线定位：仅用真实两侧用户名heading重绑scope引用；正文不变。 返回 errors=[]。这只检验协议行为，不是新的模型纠错结果。

建议：引用必须由程序展示/选择，不允许将AXTree控件ID当成Sx.O序号。；将scope重绑S2.O971与S4.O373，正文维持原值；对已正确且未改答的元数据修复使用KEEP。

边界：修复该引用只会把原正确答案从invalid_review变成kept_supported，不增加准确率。

规则入口：`memory_modules/condition_evidence.py:56`, `memory_modules/answer_conditions_v2.py:394`

## 统计与优先改动

- 6 道被拒中：1 道确认无关规则阻塞实质纠正，1 道有依据但 snapshot 引用位置需修复，3 道复述原正确答案，1 道合理拒绝 unknown 降级。
- 不应删除前提覆盖与引用核验。优先修正条件绑定到问题目标的方式、引用 ID 选择，以及只修 metadata 时的 KEEP/REVISE 区分。
- `0ace674b` 的列头相邻关系与 `25dc1d7d` 的完整单-tab列表不依赖额外图片才能判断；`e532c01e` 缺的是折叠控件的展开观察，不能仅凭完整 AXTree 标记认证全部功能不存在。
- 本次审计没有测得新增正确题；两个有依据的纠正方向需要实际执行合规改答并重新评分后才能报告收益。

结构化细节、逐轮提案、原始 ref 引文/偏移/哈希、来源清单、补读是否截断和离线反事实见 `rejected_revision_findings.json`。
