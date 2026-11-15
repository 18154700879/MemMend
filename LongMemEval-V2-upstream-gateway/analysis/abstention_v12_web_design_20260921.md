Web 拒答类应优先改“如何验证问题的前提和范围”，而不是更积极地输出 UNKNOWN 或扩大候选替换。72 题原始 44 分、v11 最终仍为 44 分；当前剩余错误中，有不少可以用现成页面纠正局部前提，也有必须补目标页面、展开状态或前后状态的题。这两类需要不同的回答。

本审计对全部 72 题核对了原答、最终答案、v5/v6/v9/v10 候选及已有评分，对剩余 28 题核对来源；其中 25 题有保存 task/URL/observation，另外 3 题为空来源。另亲自查看了 19 张保存截图，均从原 `prompt_rows.jsonl.messages` 的 data URL 在内存中渲染，未网络读取或改动运行。评分仅用于离线统计，不作为证据，不进入建议的部署规则；未读取 gold 或隐藏推理。现有评分为真的答案也不因此自动获得语义证明。

源与结果都来自 `analysis/imported_web_full_v11_128k_c8_20260921/runs/`：源为 `upstream_gateway_web_prefilter_top10_20260901_130444`，结果为 `web_full_v11_v5_128k_c8_20260921`。剩余错误的精确状态与筛选后的观察索引见 [证据索引](/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway/analysis/abstention_v12_web_evidence_index_20260921.json)。索引不含图片数据或 gold；URL 中的表单 key 已遮蔽。

| 现状 | 数量 |
|---|---:|
| Web 拒答题 | 72 |
| 原答 / 最终正分 | 44 / 44 |
| 剩余错误 | 28：静态 10、动态 10、过程 8 |
| 至少一个 v5/v6 有效独立答案 | 43 |
| v5/v6 两次都传输失败 | 26 |
| 完全无保存来源 | 3 |
| 剩余 28 错题中：有效答案 / 双失败但有源 / 空源 | 18 / 7 / 3 |
| v5 / v6 在 72 题中的传输失败 | 39 / 37 |
| 直接采用 v5 / v6 有效提议、其他回退原答 | 37/72 / 35/72 |

现有答案池在拒答部分只覆盖 47 个正分答案，即原始 44 个，加上 `25dc1d7d`、`4b0c5275`、`a2673690` 三个原错题的新正分候选。最终遗漏的池内正分答案为 `4cb090a9`、`5d6ecdeb` 两个被改坏的正确原答，以及 `a2673690` 的 v5 候选。因此，仅优化选择器最多涉及本轮已知的这 3 个剩余错误；其他 25 个错误没有现成正分答案可选，需要新生成或补证据。47 是使用已有评分得到的事后候选上界，不是新规则的实测或保证。

建议 v12 保持一个短最终答案，不新增逐条件 JSON 审核、多轮修复或模型自报置信分。让 Reader 内部先确定五件事：目标页面/记录、组件及类型、关系或序号、限定条件、所问时点。题目给出的五件事都是待核验约束，不是这些对象确实存在的证明。

随后做三种判断：

1. 目标、关系、条件和时点都有直接支持，正常回答问题。
2. 匹配的完整局部组件明确反驳一个前提，指出失败的前提，并给出实际结构或值。否定范围必须留在该页面、组件、模式或已保存状态内。
3. 缺目标页面、菜单展开、模式切换或匹配的前后状态，说明具体哪个事实无法判断。不把“未展示”升级成“没有这个功能”，也不用相邻的真标签填补答案。

最终措辞可以短至一至两句：已经证伪时写“该组件没有题目所称的 X；实际显示 Y”；仅缺证时写“现有状态只显示 Y，不能确定所问 X”。不要因题目要求按钮名、英文字数或操作名而强行编造一个值；如果这种输出格式本身依赖被证伪的前提，应解释前提。可见事实和未知部分可以同时存在。

建议协议中的通用要求如下，不包含题号、gold、评分或某一道题的标准答案：

> Identify the exact page or record, component type, requested relationship, condition, and time. Treat each as a constraint to verify, not proof that the requested object exists. Answer directly when the evidence supports all essential constraints. If a matching complete local component contradicts a premise, state the failed premise and what is actually shown, limited to that scope. If the target page, expanded menu, selected mode, or relevant before/after state is missing, state what cannot be determined; absence from an incomplete view is not proof of nonexistence. Do not substitute nearby text, another component's count, a similar field, or a generic workflow that omits the requested condition. Confirm that an operation satisfying the constraints is available before naming its action or counting steps. Return one concise boxed final answer; do not speculate through alternative hidden interfaces.

证据选择也应以“完整局部组件”为单位，不能只捞到命中的词。例如核验一个中间列，应保留整个表头组及前后相邻列；核验第二个按钮，应保留该卡片的全部控件；核验菜单不存在某项，需要展开状态。每组同时保留来源状态 ID、URL/页面标题、组件角色、是否展开及已选值。现有 UI facts 可以做索引，但索引未命中或被截断不构成不存在证明。不同页面或记录应保留分组，不能拼接成一个虚构前后状态。

以下几类错误最适合统一处理：

- **角色与相邻关系**：field 不等于格式帮助；静态提示不等于 link；sidebar 子链接不等于独立 section。先确认角色，再核验“之间、第二个、之下”。
- **组件范围**：同一个数字可能是主帖净分、侧栏分项、购物车总数或操作新增量。必须回答所指组件，承认其他组件确有该信息。
- **页面与模式**：分类页的价格筛选不能证明搜索页也有；URL 模式不能证明 Image 模式字段；折叠排序菜单不能证明某选项不存在。
- **时点与效果**：翻到下一月不等于选中下月第一天；提交后的页面不等于初始默认值；两个不同论坛不能证明一次订阅导致了变化。
- **条件保留**：到达普通创建页不能证明能创建 private forum；进入 Submissions 不能证明能编辑 drafts；按价格排序不等于过滤掉价格区间。必须验证限定词后再回答操作或动作数。

剩余 28 题的主要处理路线如下。“局部纠错”表示已见证据支持更谨慎的局部说明，不表示本审计已产生新模型答案或新评分；“缺状态/页面”也可能同时有可纠正的局部称谓。18 题以局部纠错为主，7 题以缺目标页面/状态为主，3 题完全空源。

| 题号 | 精确保存证据 | 独立诊断与 v12 方向 | 主要路线 |
|---|---|---|---|
| `01f6e679` | `4ba5e9cb:3`，Body `[143]`、其后格式帮助、Forum `[384]/[385]`；亲阅图 | Body 与 Forum 之间是格式帮助，不是另一个输入字段。原答只报辅助控件名，接受了 field 前提。 | 局部纠错 |
| `0401f0c8` | source 第 4 行，无保存来源 | 无法确认论坛主页直接发帖框及 placeholder；不能凭题面补造主页。 | 空源 |
| `0a13e290` | `4ba5e9cb:2` 的 `/submit/pittsburgh` 与 `2af3e2bb:14` 的 `/submit/funny` | 所问是 Forum 下的选择栏；候选说的是右侧 Subscribe 按钮。两个论坛不是同一论坛订阅前后对。可说明组件不匹配，不能建立文本变化因果。 | 缺匹配前后状态 |
| `0ace674b` | `ac3ecf96:2–3`，表头 Store `[759]`、Results `[761]`、Uses `[763]`；亲阅图 | Store 和 Results 相邻；Uses 在 Results 后面。不能用真实但位置错误的列名填答案。 | 局部纠错 |
| `0cd6dc43` | `e9a95d4f:22` 顶部任务 banner；亲阅图 | 顶部只有 View Details 这个嵌入链接；System Messages: 2 是右侧消息计数/下拉控件，不能作为第二个链接。 | 局部纠错 |
| `1a89c3ac` | `3331c568:5`，上右个人信息卡仅 Edit biography `[273]`；亲阅图 | 保存后个人信息卡只有一个编辑控件。Save 位于左侧编辑表单，Toolbox 是另一个卡片。 | 局部纠错 |
| `21f3228c` | `1ad1af4b:1`，当前显示 Submissions 的折叠排序控件；亲阅图 | 确有排序下拉，但没有展开选项。不能说 Subscriber 选项存在，也不能据此说功能不存在。 | 缺菜单展开状态 |
| `2408b115` | `dddd8aa2:4–5` 的 Shoes 分类页与 `price=0-30` URL；亲阅图 | 来源证明分类页有价格分组；题目问搜索结果页。不能将分类页能力直接移植过去。 | 缺目标页面 |
| `358c13ce` | `366f17da:17` 的 size 属性编辑器；Text Swatch `[761]`、Update Product Preview Image=Yes `[774]`；亲阅图 | 两个真实值属于不同字段，均不是所称 Visual Swatch Preview。可限定于当前表单纠正字段前提；单状态不能额外证明初始默认值。 | 局部纠错 |
| `4a4aad22` | `c8041f65:25` 的真实搜索页；Shopping Options 只显示 Category，Price 出现在 Sort By；亲阅图 | 排序不等于过滤，也不能借进入分类页改变结果集后声称满足原约束。现有证据不支持 one/two 的最少动作数。 | 局部纠错 |
| `4cb090a9` | `dddd8aa2:3–5`，分类页价格区间链接组 | 请求限定 min/max 文本框，但保存组件是分段价格链接。泛答 scroll/click 丢掉了目标控件和精确区间条件。v10 已选回原有说明，最后被保护拒绝。 | 局部纠错 |
| `51764e11` | `c605a94c:31`，当前打开 From 日期控件；Next `[1095]`、Go Today `[1392]`；亲阅图 | 题目问 To/end date；Next 是月导航，未证明会自动选中下月 1 日。不能以导航标签替代所要求的复合效果。 | 缺匹配日期状态/效果 |
| `5d6ecdeb` | `1ad1af4b:0–2`，普通创建路径及 create_forum 表单；亲阅图，AX 至 Create forum `[274]` | 保存表单无 private 控件。普通导航路径不能回答 private 限定；可以说该表单未提供此设置，不能泛化到整个站点永远不支持。 | 局部纠错 |
| `6feb33d4` | `4ba5e9cb:4`，主帖旁净分 1；右侧明确 `1 point (+1, −0)`；亲阅图 | 题目所指主帖旁没有分开显示的 downvote 数，但侧栏确有 −0。必须限制否定位置，不能说整个页面没有分项计数。 | 局部纠错 |
| `866a0f2e` | `2305e825:5–6`，Comment 文本框 `[1061]`、Notify Customer by Email 复选框 `[1065]` | 没有名为 Customer Notification 的专用文本字段。应解释文本框与通知复选框的分工；填写了 Comment 不证明已发送通知。 | 局部纠错 |
| `86f00073` | source 第 132 行，无保存来源 | 客服电话号码无证据；不能套用用户个人电话或其他商店号码。 | 空源 |
| `8a8f6aac` | `aacfe598:6`，Move to Wishlist `[2022]`、Edit `[2024]`、Remove item `[2026]`；亲阅图 | Edit 与 Remove item 相邻；Move to Wishlist 在 Edit 前面，不在二者之间。 | 局部纠错 |
| `97e1d977` | source 第 151 行，无保存来源 | 没有搜索页折扣筛选证据；不能按题面声明有按钮或声明功能不存在。 | 空源 |
| `9ed5a14d` | `02817e5d:3–4` 都为 Orders grid，只有 Status 列与 View 操作 | 缺订单详情和相关 fraud 状态/控制。无法从这些页面证明“resolved fraud suspect”状态及检查它的最少动作数。 | 缺目标状态 |
| `a2673690` | `a48b860b:3–4` 同一游戏卡收纳盒详情，Add to Wish List `[1552]`；没有 wishlist 操作后状态 | 可纠正 Favorites/Wish List 名称；不能从别的商品购物横幅推断这次跳转或 banner。v5 已有这种限定说明，最后被保护拒绝。 | 缺操作后状态 |
| `bb7ebd5c` | `2d00b63d:2`，Overview/Submissions/Comments 导航及发布内容 | Submissions 是已发布投稿入口，不构成 drafts 入口证据。应指出当前标签不能证明草稿操作；不扩大成全站绝无草稿功能。 | 局部纠错 |
| `cdb47c5d` | `1e58cea9:15` 成功页；Continue Shopping `[1364]`、Print receipt `[1348]`；亲阅图 | 只有蓝色 Continue Shopping 主按钮；Print receipt 是远处文字链接，非旁边灰色第二按钮。 | 局部纠错 |
| `d47ca5c8` | `1e58cea9:11–12`，绿色成功条和展开 minicart；亲阅两图 | 成功条只说产品加入购物车；“1 Item in Cart”属于 minicart 总数，不是通知中的新增数量文本。 | 局部纠错 |
| `ee75b921` | `1e58cea9:15`，与上述成功页相同；亲阅图 | Print receipt 下方没有第二个打印链接；订单号是订单引用，不能用它补成打印相关链接。 | 局部纠错 |
| `f43926d9` | `8012d4f3:0`，导航 Forums `[110]`、Tags `[112]`、Alphabetical `[114]` | Tags 与 Alphabetical 相邻；Forums 在 Tags 前。不要把真实导航项错放到指定位置。 | 局部纠错 |
| `f90f2255` | `2d00b63d:2` 自己与 `8012d4f3:4` 他人侧栏；亲阅两图 | 两边都有 Toolbox；自己侧栏的 Hidden forums/Trash 是 Toolbox 内链接，不是两个额外 section。应直接回答“第二个仅自己有的区块”前提，而非只给 Toolbox 名称。 | 局部纠错 |
| `fc0dbc35` | `2e8f6477:9`，静态通知文本和 View all comments `[162]`；亲阅图 | Viewing a single comment thread 是普通提示文本，与链接同排，不是其上方另一链接。 | 局部纠错 |
| `fc7d35d5` | `2af3e2bb:7`，URL `[120]` 已选、Image `[122]` 未选；亲阅图 | 有 Image 标签但未切换。URL 模式不能证明文件上传模式的字段、必填项或能力；不能断言“本地上传不支持”，也不能直接给填写清单。 | 缺模式切换状态 |

应保留几个否定边界作为本地验证用例：折叠菜单不能支持全菜单不存在；同一页面另一组件真实出现的信息不能被整体否认；另一个记录的成功不能证明当前记录变化；原始来源中任务要求是 prescribed workflow，不是执行成功；目标模式未选中时不能推断模式内部所有字段。反向还要验证：完整局部组确实缺少所称中间项时，不应继续猜测隐藏界面，或把明确反证降成不必要的 UNKNOWN。

本轮有 7 个“两个 Reader 都失败、但保存证据存在”的剩余错误：`01f6e679`、`0ace674b`、`1a89c3ac`、`51764e11`、`8a8f6aac`、`ee75b921`、`f43926d9`。其中多个只是核对一个短组件。优先让模型完成范围判定后尽早形成短答案，而不是反复尝试让题面里的对象成立。高失败率与这类题同时出现是观测关联，本审计没有证明失败全部由推理循环造成。

本地 v12 验证应覆盖全部已选的 128 道拒答题，并分别报告：传输完成率、结构有效率、原题正分保持、新改对/改错、局部纠错与缺证说明的分布。此处的分类、题号和旧评分只用于离线诊断及结果比较，不可用于在线放行、改写某题答案或决定部署分支。Web 已进入方法诊断过程，后续收益还需用未参与规则设计的数据检查推广能力。
