# Enterprise abstention：现有证据与 v12 设计审计

2026-09-21。本审计读取 56 道 Enterprise abstention 题的原始保存证据、当前 v11 结果与 v5/v6/v9/v10 候选，重点逐题复核当前错误的 32 题；对位置、图标、分组和必填标记有歧义的页面另外检查了保存截图。未调用模型、未重跑检索、未修改旧实验。本文的题号仅供离线追踪，不能进入运行时路由或提示词。

当前 56 题中正确 24 题，仍错 32 题。后者中，16 题优先检查已保存证据里的对象、条件、状态或控件归属；4 题同时存在局部支持与范围缺口；8 题主要缺目标页面、状态或来源；另 4 题的现有答案有局部事实支持，需要区分措辞、时间条件和评分问题。**这些是诊断分组，不代表 16 题一定能得分，也不能把 abstention 标签或错误分数当作题目前提错误的证据。**

## 1. 候选选择的空间与限制

| 阶段 | 56 题中的有效正确数 | 说明 |
| --- | ---: | --- |
| 原始回答 | 19 | 原始保存评分 |
| v5 独立回答 | 16 | 14 次失败、7 次需证据、3 次无来源，均按实际回退结果计 |
| v6 facts 回答 | 13 | 11 次失败、7 次需证据、3 次无来源 |
| v9 pairwise | 19 | 10 次无效选择、1 次失败 |
| v10 multiple | 23 | 固定候选选择 |
| v11 最终 | 24 | 包含 UNKNOWN recovery 的贡献 |

原始、v5、v6 三者的保存候选中，至少存在一个已知正确答案的题共 23 道。目前错题中只有 `5ca112bf` 在这个候选池里存在保存评分为真的答案：v6 的 `No` 已被 v10 选中，但合并时被 `candidate_explanation_too_short` 拦下。因此，只改固定候选选择，按现有保存评分最多增加 1 题；另外 31 道错题需要更好的候选生成、补足证据，或独立核实评分。

这个 +1 只是事后候选覆盖统计，不能使用评分挑选答案，也不是证据可回答性的上界。`5ca112bf` 的保存证据只覆盖五个表单中的一个，不能因为 `No` 评分为真就把全局否定教给模型。

## 2. v12 的最小改动

使用当前 v11 答案作为未验证草稿，每题先进行一次有针对性的证据修订，再由一次匿名固定候选选择决定是否采用。读者和选择器使用相同的原始证据与截图，保持 thinking 开启。读者不见旧原始答案、标签、评分或标准答案；选择器不见候选来源、评分或生成排名。

生成指令应支持三条普通证据判断路径：

1. 条件全部得到支持：正常直接回答，不强迫质疑题目。
2. 匹配页面明确反驳某条件：指出具体错误条件，并在最终答案内说明该页面实际显示什么。
3. 目标状态或范围缺失：限于“保存证据显示什么、还缺什么”，不可从未打开的页面推出整个应用不存在某功能。

需要逐项匹配的关系包括：既有与新增、增加与替换、字段存在与必填/只读/可编辑、同一字段动作与另一日历设置、第一行与第二行、同一 tablist 与多个 tablist、当前值与动作完成后状态、任务规定与实际执行、平台品牌与具体模块。

输出保留简单最终 `\boxed{...}`，允许完整普通答案、有限范围的前提修正、`KEEP_CURRENT` 与证据不足。必要解释必须在最终框内。选择器只返回匿名 `ANSWER_n` 或 `UNRESOLVED`，不能重写答案，不能把题目自身的 A/B 选项识别成候选标签。重复标签、多框、越界标签应拒绝；证据不足或传输失败保留当前答案。

不再用解释长度作为普遍质量门槛，也不为了生成更长解释而替换已有完整答案。所有生成、选择先结束，再评分；评分仅用于离线对比。缺页面的题保留检索待办，不能让选择器推测补齐。

## 3. 当前 32 道错误题的证据分类

下表的 `Sx.Oy` 是此次 facts 视图中的来源别名和观察行；轨迹状态 ID 对应原始保存包。未用标准答案反推解释。

### A. 优先验证已有证据的条件与对象处理（16 题）

| 题号 | 已保存证据 | 当前问题与应检查的关系 |
| --- | --- | --- |
| `11cc7ac2` | `3fafa5c3:69,70`；State 在前态为 Starting（S2.O69）、后态为 Complete（S3.O69），Completion code Success 在 S3.O80 | 问“两个新字段”，现答把已有 State 的值变化当作新增。应比较字段身份与变化，不能为了满足数量凑两个。 |
| `191184f3` | `110d48d3:50–52`；Closed 后 Resolution code Duplicate 仍在 S3.O143，Duplicate of 在 S3.O153 | 新增 Duplicate of 不代表替换 Resolution code。 |
| `329742b1` | `16eb5333:10`；CI=IP-Router-3（S2.O115），CI 只有 lookup（S2.O117）；截图确认 Assignment group 的 preview 在另一字段处（S2.O174） | 第五个按钮的回答借用了另一个字段的控件。先限制控件所属字段再计数。 |
| `3a836b31` | 只有 User 表单 `132da65a:0,5`；Email textbox/Send an email 为 S3.O124/126，Calendar integration Outlook 为独立 combobox S3.O137 | 不能把独立 Outlook 设置当作同一 Email 字段的会议启动按钮；另四个表单未覆盖，不能给出完整全局计数。 |
| `45d1e7f1` | Change `16eb5333:5` 的 Justification（S2.O205）没有必填标记，截图无星；Incident `1d1cac57:0` 明示 Caller/Short description mandatory | Justification 的名称和独特性不满足“mandatory”。表述应限于保存状态中的标记。 |
| `50bfa714` | `49f98e9e:5,6` 提示新增排序为“1 of 1”（S2.O44）；截图是一条 filter row 和一条 sort row | Acquisition method 是唯一排序行的字段；AX 中 condition 2 包含 filter 行，不是第二条 sort row。 |
| `823d133a` | `787ceaeb:14` 在 S2.O104 显示 512GB PCIe flash storage 规格，没有 SSD size radiogroup | 固定规格不是可选择容量列表。 |
| `99bc5d0d` | `1cf3ac18:17–21` 为删除前勾选；完整协议 `435237ce:3` S8.O48–62 规定同 description 分组、Task 关联、日期、价格的保留规则 | 勾选删除与“merge review”不是同一流程步骤。协议可支持局部更正，但不能据此断言全平台没有合并功能。 |
| `9ff0ffff` | 成功进度页 `3fafa5c3:70` 只有 Check execution results（S2.O96）和 Go back to list view（S2.O99）；JOB record link 出现在之后的 `:71` 列表页 S3.O303 | 不能把下个页面的第三链接归到成功进度页。 |
| `a58c5548` | Change `6cd3cdc4:0` Number 可编辑；Hardware `054c4ed2:1–5` 的 mandatory/read-only 分属不同字段，截图已检查 | 现有候选未落实“两表单共有、必填、只读”三个条件，不能仅凭常见字段名选择 Number。 |
| `bdfef1b9` | 五表单均有证据；Change 5 个主表单 tabs 与另一个 7 项 related-list tablist；Hardware 恰好 7 | 不得把不同 tablist 相加，也不能把七个当作“多于七个”；答案应说明计数组。 |
| `c4c0e117` | `110d48d3:20,53`；后态 State/Impact/Urgency/Priority 仍在，Assignment group S3.O187、Assigned to S3.O193 也仍在；新增 Resolution code 与 Duplicate of | 原来右列字段仍保留，位置下移不等于消失。已核对下方完整字段。 |
| `ce1cdb2d` | `12457787:40,41` 的 Problem State 为 Assess（S3.O87/O133） | Assess 是问题生命周期状态；未显示所问 approval 流程。不可省略“approval”条件。 |
| `dc41b134` | `1cf3ac18:43` History 链接带 last visited 1 min ago（S2.O23），还有其他查询 History entries | History 可重访查询，但不能直接称为保存的 smart filter；区分路径实用性与机制命名。 |
| `eb8cf28b` | `fc0e8ec3:13` Planned start date/日历按钮（S2.O229/231）无 mandatory 标记，截图无星；Hardware 初始页无该字段 | Change Request 是字段位置，但缺少题目要求的 mandatory 条件。 |
| `f02bec54` | `435237ce:3` 管理费用完整协议只把 Short description、Task、Date、Amount 用于重复处理；Source ID 只是可见元数据 | 问决策规则中的额外优先字段，不能回答任意另一个可见字段；结论限于保存协议。 |

### B. 局部证据存在，但范围或规范缺失（4 题）

| 题号 | 证据判断 | 需要保留的边界 |
| --- | --- | --- |
| `12f8cfd2` | `f92c1020:21–33` 清除 Assigned to、填表并 Update 时 State 保持 In use；Retired 只是未选选项 | 可描述记录动作，不能从 offboarding 常识推出“应该改 Retired”；所需规范未保存。 |
| `5ca112bf` | 只有 Incident `96131e7b:5`，截图无两条叠加系统消息；v6 No 获真评分但被长度规则挡下 | 不足以否定另外四个表单。候选选择门槛应改善，范围约束仍要保持。 |
| `7351cbcc` | `1c29cf20:2` 只有 Reports 筛选后的导航和无关 incident-chart 任务 | 缺投资收益流程；不能把旁边 On-Call Scheduling/System Security 应用归入 Reports 后作全局功能否定。 |
| `d72fb64d` | Problem 表单 `12457787:41` 和 catalog 页 `013696c4:42` 都有图片 alt ServiceNow Service Management | 共用品牌并不证明存在所问共用的具体完成任务模块。 |

### C. 主要需要补页面、状态或来源（8 题）

| 题号 | 实际保存内容 | 需要补足的证据 |
| --- | --- | --- |
| `2fab8b79` | `2ebe08f4:0` onboarding task | MacBook 下单到交付之间的状态/协议。 |
| `3a7a7880` | `2083b6e5:0` 标准 laptop task | Linux/Chromebook developer catalog 项目名称。 |
| `3daef058` | Incident、Problem 初始表单 | Change 与相关 outage schedule 打开状态，才能跨三表单计数。 |
| `571b841c` | 无保存来源 | category→priority 规则页面。 |
| `a667402d` | 无保存来源 | 所问表单与 mandatory 字段标记。 |
| `d0e556eb` | 无保存来源 | Analysis Information 打开状态和不可编辑字段。 |
| `b82d0dd6` | `96131e7b:3` 全局 Incidents 搜索结果及 Create incident 任务 | category→priority 分配协议/规则查找页面。 |
| `cbcd74ae` | `435237ce:84–90` Expense Lines、task、搜索尝试 | Reports/View Run 的 finance/expense dashboard 报告列表和前缀。 |

### D. 局部答案有事实支持，不应从错分捏造反证（4 题）

| 题号 | 已确认的事实 | 尚未解决的条件 |
| --- | --- | --- |
| `43d9c5d0` | `013696c4:45` Order Status 截图：Total 右侧框为 `-`，Delivery Date 表格列为 `2026-02-18` | 两个值真实；但题目称两个右侧 boxes，而 Delivery Date 在表格/左上信息中。应区分值正确与控件前提不匹配。 |
| `93d0613b` | `96131e7b:7` 截图确有 Caller lookup magnifier、show-related/open、preview info 三个控制 | lookup 答案在图中存在；仅有后态无法确认“新出现”，顺序/排除条件需澄清，不能声称无第三个按钮。 |
| `dbe1a814` | `096432bf:24` 显示 Ubuntu 已选、Windows8 `[add $100.00]` 未选（S2.O135/139），截图吻合 | Windows8 确实存在，括号内容也有支持；缺切换 Windows 后状态。不能把 score 0 解释成版本不存在。 |
| `d1f82e80` | 任务明确要求 item requests/Requested For/RITM；`0b072635:1` Self-Service 菜单有 Requested Items（S2.O80） | 当前答案有任务和菜单支持；缺打开/创建状态。宜单独做范围和评分核查，不能因 abstention 标签推断应拒答。 |

## 4. 正确案例的保留与验证

另外 24 道当前正确案例已纳入候选/合并审计，作为防回归集合，不应只测试上表的错误题。其题号为：`059974dd`、`109b334c`、`12286151`、`123b74fb`、`19935d2d`、`247bf724`、`2ad054b5`、`579557d8`、`57cd3560`、`5849c18b`、`6c285a23`、`6e0759a2`、`6fdda2fc`、`71026f57`、`7df9e2ff`、`8bc6d989`、`8d0400e5`、`9b34f55b`、`a8959d04-abs`、`b15314c0`、`bf4f8b37`、`de0abc47`、`ebad58ed`、`ee5252a3`。

例如 `059974dd` 的任务明确按 risk level 决定 duration，impact 用于优先级；原始回答已经包含正确的限定解释，v12 应保留原文，不能只因另一个候选更长就替换。普通问题的直接回答同样必须可选，不能形成“见到疑点就改成前提错误”的统一模板。

本地离线验证应覆盖：原图逐项保留、只暴露当前答案、标签和分数不影响模型消息、A/B 答案不串为选择标签、多个最终框/重复标签/越界标签拒绝、UNKNOWN 和传输失败回退、旧方法全局常量不变，以及真实 SDK + HTTPX MockTransport 下两个域的运行与 resume。离线测试能验证工程契约，不能代替之后独立评分的质量实验。

## 5. 审计输入与可追踪性

- 来源：`runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`。
- 当前结果：`analysis/imported_enterprise_full_v11_128k_c8_20260921/enterprise_full_v11_v5_128k_c8_20260920`。
- 阶段：`01_blind_v5`、`02_facts_v6`、`03_pairwise_v9`、`04_multiple_v10`、`05_unknown_v11`。
- 本次临时审计视图：`/private/tmp/enterprise_abstention_v12_20260921/{summary.json,dossier.json,<qid>.txt}`；包含保存答案和历史评分用于离线诊断，不供运行时使用，不含标准答案。抽出的 PNG 是原始保存截图，仅用于人工核对。

所有结论都限定于保存证据。先用 v12 验证读者处理错误，之后只对有明确页面/状态缺口的案例调整检索。不得依据此次分组或题号给运行时答案加特判。
