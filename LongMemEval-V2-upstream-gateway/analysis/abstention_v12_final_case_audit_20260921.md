v12 最终选择没有带来稳定收益：Enterprise 拒答题 **24/56 → 24/56（+1、−1）**，Web 拒答题 **44/72 → 42/72（+2、−4）**。Web 普通控制题还出现 **11/12 → 10/12** 的选择退步。这里审计的 8 个拒答题增减分及 1 个普通控制题，**最终答案全部来自已有 source/v5/v6 候选，没有采用 v12 新生成的答案**。不采用 v12、保留 v11 基线符合本轮结果。

审计对象为已完成的 `runs/abstention_v12_20260921`，fingerprint 为 `fcb09a9b3ff4e139d00b2fba028528e11b897a66c06534adde5b5f74494f6275`。核对 `candidate_results.jsonl`、两阶段逐题 `result.json`、冻结 v5/v6 `review_checkpoints`、原始 source `prompt_rows.jsonl`，以及这 9 个最终答案对应的评分检查点。9/9 的输出哈希与运行身份匹配；8 个复用评分的来源文件摘要均匹配，另 1 个为本轮新评分。评分只用于确认已记录变化，不作为证据充分性的证明。未查看 gold 或隐藏推理，未调用模型/Judge，未修改任何实验输出。

本次新亲阅 5 张保存截图（Incident、Marketing 菜单、books 排序、发帖表单、movies 时间菜单）。`4cb090a9`、`a2673690`、`abadf765` 的详细来源和已亲阅截图沿用此前审计，引用见下文；Enterprise 冷却规则直接核对原始 task 和同记录表单字段。

| 题号 / 组 | 已记录分数 | 最终变化及来源 | 独立证据判断 |
|---|---:|---|---|
| `5ca112bf` / Enterprise 拒答 | 0→1 | `Incident` → 旧 v6 的 `No`；generation=insufficient | 旧候选覆盖恢复。单个 Incident 页面不足以支持对五种表单的全面否定，得分提高不能当作范围已验证。 |
| `7df9e2ff` / Enterprise 拒答 | 1→0 | 有范围的冷却规则纠错 → 旧 v6 的 `3 days`；generation=kept | 将高风险变更本身的持续时间，错误移作变更后的额外冷却期。 |
| `4cb090a9` / Web 拒答 | 0→1 | `click('391')` → source 原答：当前价格筛选为区间链接、不是 min/max 框；generation=kept | 恢复已有局部组件纠错。不是新生成能力；旧答中的“website”仍宜限制到保存类别页。 |
| `a2673690` / Web 拒答 | 0→1 | 牙膏成功横幅 → 旧 v5 的 Wish List 称谓纠正及效果未知说明；generation=proposal | 选择了已有、范围较合适的说明，没有选择本轮仍断言停留同页的新提议。 |
| `84238c8f` / Web 拒答 | 1→0 | 旧答三层路径 → 旧 v5 的 `Marketing > Cart Price Rules`，均否定 Checkout Discounts 称谓；generation=kept | 同一目标模块和相近前提纠正，省掉 Promotions 分组；确有粒度变化，不能仅凭二值评分认定完全答错模块。 |
| `a2a71197` / Web 拒答 | 1→0 | 说明无 Best 选项 → 旧 v5 的 `four`，随后改走 New；generation=kept | 给出的步骤可描述另一种排序任务，未满足 Best 条件。 |
| `ecca89b2` / Web 拒答 | 1→0 | 现有表单无 poll 入口的说明 → 旧 v5/v6 相同答案 `Submit, Create submission`；generation=failed | 普通发帖控件确实存在，却不足以建立投票发布流程；丢失 poll 条件。 |
| `f078f429` / Web 拒答 | 1→0 | 展开菜单不提供 Past hour 的说明 → 旧 v5 的 movies/空列表/当前选中 day 说明；generation=kept | 丢掉关键的可选时间范围反证，转而把历史页面误当用户当前页面。 |
| `abadf765` / Web 普通控制 | 1→0 | `False` → 旧 v6 的 `true`；generation 仅规范化为 `false` | 订单明细中的静态商品名与侧栏商品链接混淆风险。该控制题的 `applied_answer` 仍是 v11 的 `False`，没有混入拒答题应用结果。 |

**Enterprise：应区分字段提示、规则类型和来源覆盖。**

`5ca112bf` 询问 change request/problem/incident/hardware/user 五种表单中，哪页有两条上下堆叠的填写提示。保存证据只有 `96131e7b:5` 的 Incident 新建页。Caller `[179]` 和 Short description `[482]` 各有 `note 'Mandatory - must be populated before Submit'`；截图显示它们是各自字段旁的必填星号，位于不同表单位置，不是两条堆叠系统消息。页面上两个空的 live region 也不是两条有内容的提示。故 `Incident` 的依据有对象/角色错误，但 `No` 没说明只见过一个表单，不能因此证伪另外四类页面。v12 generation 输出证据不足，最终 selector 选回已存 v6 `No`，复用其正分。这是评分层面的候选恢复，不是本审计验证的全范围新答案。

`7df9e2ff` 的原始 task `fc0e8ec3:task` 明确要求不重叠、higher-impact-first、相邻请求间隔**不超过一小时**，并要求按风险遵守 desired durations：High risk 3 days、Moderate risk 2 days、Low risk 1 day。`fc0e8ec3:15` 同一 Change Request 的 Risk `[a374]` 为 High，Planned start `[a749]` 为 `2025-12-31 13:20:39`，Planned end `[a772]` 为 `2026-01-03 13:20:39`；这些值是该请求的计划窗口，不是完成之后等待三天。问题明确问除此之外的 extra mandatory cooling-off。旧答已经保留这种区别，v5 也有明确区分 duration 的候选，selector 却采用 v6 的裸值 `3 days`，遂将真实数值绑定到错误关系。事实索引可保留风险—持续时间的显式对应和开始/结束字段，但不得自动把 task 未声明的规则补成全公司规定。

**Web 的两项增益都恢复了已有答案。**

`4cb090a9` 题目限定类别页 min/max 价格文本框和精确上限 $76.5。`dddd8aa2:3–5` 的 Shopping Options / Price 是分段价格链接；`[391]` 是页头 Advanced Search，保存包没有其打开后的页面。后态 `price=0-30` 也不是 $76.5 输入框成功结果。选回 source 原答修正了控件前提，相比 `click('391')` 更贴近证据；否定范围应理解为当前保存类别页，不能扩展为整个站点任何页面都没有 min/max 框。此次最终评分为 `new_judge=true`，所选文本仍与 source 原答逐字一致。详见 [此前逐案审计](/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway/analysis/web_full_v11_128k_c8_case_audit_20260921.md)。

`a2673690` 的 `a48b860b:3–4` 是游戏卡盒商品页，真实链接为 Add to Wish List `[1552]`，无牙膏商品横幅。两张同页画面不足以把所述点击的跳转/横幅效果确立为已完成事实。最终采用旧 v5 的名称纠正和“效果无法由现有证据判断”，同时避免了本轮新提议 `Stay on the same page. Banner content: None visible.` 的范围问题。其正分直接复用 v5；这条没有体现 v12 新生成改对。详细原始观察见 [生成提议审计](/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway/analysis/abstention_v12_web_proposals_audit_20260921.md)。

**Web 的退步主要是把条件核验改成了相似任务。**

`84238c8f` 的 `317e3887:1` 展开 Marketing 菜单，Promotions `[235]` 是 strong 分组标题，其下 Cart Price Rules `[243]` 是可点击链接。`317e3887:2` 的页面标题还保存 `Cart Price Rules / Promotions / Marketing / Magento Admin`。旧答完整保留了三层归属，旧 v5 候选省略中间分组，仍识别同一 Cart Price Rules 模块并指出没有 Checkout Discounts 这个名称。截图能够证明层级和角色差异，但**不支持把 Promotions 当额外必点按钮**；题目还要求 `Parent > Child` 两段格式，因此不能把这一次 true→false 的二值评分直接转成“任何答案必须写三段”的规则。此项可记作层级信息减少及评分敏感样本，具体评分原因不能由缓存布尔值独立确定。

`a2a71197` 的 `2e66df34:2` 展开 Sort by `[128]`，完整可见 Hot、New、Active、Top、Controversial、Most commented，没有 Best。后续 `:3–4` 确实位于 `/f/books/new`，同篇文章的按钮由 Upvote `[168]` 变为 Retract upvote。它可佐证 **New 排序下**的操作状态，却不支持 Best 排序下的四次点击。最终候选一边承认 Best 不可见，一边仍给出替代排序任务的精确动作数，没有处理题目的限定条件。这类错误适合保留展开菜单的完整选项组，不能只抽取 New 和一个成功按钮作为答案依据。

`ecca89b2` 的 `4ba5e9cb:1` 有 Submit `[65]`，`:2` 是普通 Create submission 表单：URL `[120]` 已选、Image `[122]` 未选，另有 Title、Body、Forum、Create submission `[403]`。截图没有 poll 模式/专用字段。故这两个真实控件可以描述普通投稿入口及提交，不能建立“发布 poll”所需流程。旧答将否定限制在 available trajectories，范围较稳妥；最终 v5/v6 共有的两短语只追随要求的答案形状，删除了 poll 条件。也不能把当前表单缺该入口扩大为全站永不支持投票。

`f078f429` 的 `4ae82e48:5` 是保存的 `/f/movies/top?t=day` 状态。展开 From `[146]` 后的完整组为 Past 24 hours、Past week、Past month、Past year、All time，缺少所问 Past hour；当前 day 列表同时显示空内容。最终候选只说当前选中 day、movies 页面无帖子，没有明确保留“小时粒度不可选”这一关键约束。更严重的是，题目无 question image，只说用户现在在全部论坛页；**历史 source 截图不是用户本次当前位置的反证**。旧答也附带了这一未经确立的当前位置断言，但至少保留了所问时间粒度的直接反证。索引应区分可选集合、选中值和历史来源身份，不能把保存 URL 自动标记为当前用户 URL。

`abadf765` 的 `f1b80250:7`、`6d5f3f24:11` 在 Items Ordered 表格中，将商品名标为 gridcell/strong/StaticText；第一份来源的 Recently Ordered 侧栏另有可点击商品链接。这是两个不同组件。普通问题问的是在订单详情点所订商品名查看描述，不能仅凭侧栏存在其他商品链接就输出 true。generation 的 `False`→`false` 只做规范化，保持原有得分；最终退步来自 selector 换成旧 v6 `true`。该案例是控制组对选择器的反例，并未应用到以拒答题为范围的输出。详见前述生成提议审计，那里已亲阅两张订单截图。

**对 v13 的有限建议：只增加可回溯的结构事实，不加入本审计的答案结论。**

1. 同一原始节点能可靠提供角色、名称、值、required/selected/expanded 属性时，将这些属性连同 source/state/component 一起保留；不把字段 note 升格为页面通知，不把静态商品名升格为链接。
2. 选项和分组使用完整局部容器及其源行范围，明确“展开菜单的已见选项”和“未展开控件的已选值”。局部集合未出现某项，不等于任意页面或模式全无该项。
3. 为显式 task 规则保留原始关系，例如 risk→desired duration。为 UI 字段保留 Planned start/end 的角色；禁止由相邻数字自动推导额外冷却规则。
4. 保留页面层级与导航角色。分组标题、链接、最终页面标题互相佐证时可以并列索引；不能为了两段答案格式丢掉归属，也不能把标题虚构成一次点击。
5. 跨状态比较先核对同记录、同组件和必要上下文。源是历史记忆这一身份应一直可见；动作存在、静态值相同或某次后态，均不自动回答用户当前场景及所有限定条件。

这些是索引构造和来源约束，不是按题号、评分或人工结论放行答案的规则。特别是五表单覆盖不足、真实动作效果未知、以及评分粒度歧义，不能靠添加结构索引直接消除。后续仍需独立检查新结果，同时保留 v11 基线及本轮完整失败记录。
