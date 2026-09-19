**Enterprise：v9 仍为 UNKNOWN 的 12 题来源审计（2026-09-18）**

建议可以做一次有边界的答案恢复：固定其余 68 题，12 题中 5 题因没有来源直接跳过，至多对 7 题发起一次请求。现有证据支持 2 题作限定范围的前提纠正；1 题只能补充局部说明，4 题仍缺目标页/状态/商品来源。不能预先把这两项机会计作新增分数。

选择规则仅为已完成 v9 的有效最终文本 `strip().upper() == "UNKNOWN"`；根据 `correction_proposed` 是否采用固定候选取得有效文本，已验证恰好匹配指定 12 题。没有读取评分字段来选择或分类，没有读取 gold 或隐藏 reasoning，没有模型调用或旧文件修改，也未读取运行中的 v10 输出。原证据由冻结 v6 builder 重建，12 题 input 均与已完成 v6 manifest 匹配。

源目录为 `runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`；v9 目录后缀为 `_pairwise_gate_v9_abs56_control24_20260918`，fingerprint 为 `0cf481f1e8d75c63eacc2bf29b7180dff121faf14143412bd593227a407e9375`。表内引用为实际输入 packet 的引用；截图来自保存 data URL。

| 题目 | 已有证据与边界 | Reader 侧可恢复性 |
| --- | --- | --- |
| `bf4f8b37` | `S2=3c588c61:35` 的 `O100` 规格为 250/500GB；`O123–O131` 与 I1 展示完整 SSD 组，500GB 加 $300，没有 1TB 选项 | **可明确纠正前提。** 对该保存配置说明只有 250/500GB，不能为 1TB 编价格；完整性来自规格/原图，不来自 facts coverage |
| `329742b1` | `S2.O115` Configuration item 已填 `IP-Router-3`；`O117` 与 I1 显示其右侧 lookup 按钮 | **可限定保存状态纠正前提。** 该状态没有第五个按钮；不推断其他未保存状态也永远没有 |
| `6c285a23` | `S3=f92c1020:46` 的 `O269–O303` 与 I2 显示完整删除确认框，列出 1 Notification Device、1 Expense Line、1 User Preference；`O299` 明说还可能触发进一步 cascade | **只能有限说明，VPN 关系未知。** 可指出弹窗没有列出 VPN-token 记录，不能把 User Preference 说成 VPN token，也不能保证间接级联不会影响它；题面 Select ONE 未附选择项 |
| `2fab8b79` | `S1.T19` 订购 MacBook、`T22` 创建硬件资产；`S2.O45` 仍是入职 Private Task | **缺订单/交付阶段页。** 创建资产这个任务步骤不证明存在额外插入的交付阶段，不能给阶段名 |
| `3a7a7880` | `S1.T2` Standard Laptop、`T8` Lenovo Carbon x1；`S2.O45` 是标准笔记本订购任务 | **缺目标商品。** 没有 Linux 和 Chromebook 两款商品的准确名称，不能用标准笔记本名称替代 |
| `9b34f55b` | `S1=2ebe08f4:task` 列出创建用户→订购→创建硬件→最终完成任务；`S2–S5=2ebe08f4:89–92` 只保存任务页、创建用户和 Users 列表，`S5.O111` 确认 email device created | **缺中间流程/协议证据。** 没有订购完成到创建硬件之间返回任务记录 request number 的状态，也未保存所引用的 Onboarding 协议正文；不能把任务清单相邻两项当作“绝无中间步骤”的证明 |
| `cbcd74ae` | `S2–S8=435237ce:84–90` 为 Expense Lines、History、Private Task 和全局搜索；`S3.O23/O33` 是 History 中的 Expense Lines 链接，`U1` 指向 `fm_expense_line_list.do` | **缺 Reports/View-Run 目标页。** History 链接标签不是 finance/expense dashboard report 名称，不能据此猜报表前缀 |
| `571b841c` | 原始 `prompt_rows.jsonl:71` 的 memory_context 为空，来源/图片为 0 | **缺状态变化证据。** 不能判断 Category 改 Database 后 Priority 的联动，也不能断言不联动 |
| `a667402d` | 原始 `prompt_rows.jsonl:141` 的 memory_context 为空，来源/图片为 0 | **缺两张表单。** 无法验证共有必填 lookup 前提及剩余必填字段数量 |
| `d0e556eb` | 原始 `prompt_rows.jsonl:180` 的 memory_context 为空，来源/图片为 0 | **缺目标标签页。** 无法比较 Incident/Problem 的 Analysis Information 内不可修改字段 |
| `f9c65fe6` | 原始 memory_context、catalog.sources 均为空 | **无保存来源。** 不能根据一般 ServiceNow 常识在给定应用组合中选项 |
| `c60f4681` | 原始 memory_context、catalog.sources 均为空 | **无保存来源。** 不能验证 incident matching rules 的操作顺序或所给选项 |

最后五题的现有检查点均为 `no_saved_sources` / `no_raw_saved_sources`。空来源题即使调用 Reader，也不会增加这次任务要求的证据，应保持原答并进入后续检索工作；不能从其他题的相似页面借来当成它们已保存的输入。

这次有限恢复若执行，应统一允许三种结果：有证据的答案、带明确范围和事实依据的前提纠正、继续 UNKNOWN。每个有源题一次请求；超时、截断或无效输出保留 v9 原答。模型不获得本表的逐题建议或任何答案提示；本表用于评价候选是否遵守证据边界，不能成为按题号生产规则。

其余 68 题的完整最终答案与 v9 保持逐字相同，并核对输出哈希。新运行使用独立目录/指纹，绑定 v9 基线与原始来源，分别报告 12 题选择、5 题无源跳过、最多 7 次生成及后续验证成本。这是按已有输出自适应选择的诊断实验，不是新 holdout，也不能与尚未完成的 v10 按题择优合并后声称独立提升。
