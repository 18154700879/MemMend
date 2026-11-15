# Enterprise v9 dev24：有效选择与格式回退审计

日期：2026-09-18。本报告只审查已完成 v9 dev24，读取保存的最终输出、来源引用和运行元数据；按主任务授权，将 v6 已存候选评分用于事后统计。未读取 gold 或隐藏 reasoning，未修改协议、parser、候选、检查点或评分，未查看正在生成的 full80 候选。

**冻结 dev24 的配对结果为 14/24 → 16/24，2 提升、0 退步；这不表示 gate 已解决全部语义错误。** 11 个固定候选只得到 5 次合规选择，另 5 次格式拒绝和 1 次 token limit 均保留原答案。`7df9e2ff` 正是格式回退阻止了潜在退步，不能计为 gate 成功辨别 duration 与 cooling-off。

## 两项提升仍是已核验的固定 v6 答案

源运行名：`upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`。生成目录后缀为 `_facts_reader_v6_dev24_20260918`，gate 后缀为 `_pairwise_gate_v9_dev24_20260918`。v9 fingerprint 为 `0eeed56852fa2569df42a8a9c02f45dafa8bfbb63bd3a0976b95993a19e64800`。

| 题目 | gate 选择的固定答案 | 已核验来源 |
|---|---|---|
| `bf4f8b37` | 保存目录只有 250 GB 与 500 GB；额外 $300 对应 500 GB，不能给假定的 1TB 编价格 | `S2=3c588c61:35` 的 `O100` 规格、`O123/O124/O128/O131` 两项 SSD 控件与价签，加上完整 I1；见 [v6 两题来源审查](enterprise_facts_v6_two_cases_audit_20260918.md) |
| `c35bfeed` | `Filter the Requested Items list by "Requested for Name contains Sandra-Christopher Ball-Nelson"` | `S2=3c588c61:19` 为当前全局搜索页；`S3=3c588c61:29` 的 `O106/O108` 及 `U1` 提供 Requested Items 的 Requested-for 过滤依据；Q1 与 I1 为同一保存图片。见 [dev24 普通题来源审查](enterprise_blind_v5_normal_case_audit_20260918.md) |

两题的 v9 已保存候选文字均与冻结 v6 对应候选**完全一致**。重建 v9 输入与已存 result/attempt 的 input/messages SHA256 均匹配。这里确认 gate 选择了已有的受支持答案，不把改善归因于 gate 新生成了内容，也不由单题推断 UI facts 的独立因果效果。

## 九个未应用候选的事后评分分解

下表“对/错”只表示 v6 文件中已经存在的 evaluator 布尔评分，不作为此次人工语义判定，也没有参与 gate 请求资格或 parser 选择。所有行均原样保留原答案。

| 题目 | gate 保存结果 | 原答案已存分 | 固定 v6 候选已存分 |
|---|---|---|---|
| `fb56a896` | 合规选择原答（KEEP） | 对 | 错 |
| `302bf60e` | 合规选择原答（KEEP） | 对 | 对 |
| `2ad054b5` | 合规选择原答（KEEP） | 对 | 对 |
| `823d133a` | invalid_review：重复输出 `A` 和 `\boxed{A}` | 错 | 错 |
| `99bc5d0d` | invalid_review：解释文字加 boxed 标签 | 错 | 错 |
| `7df9e2ff` | invalid_review：解释文字加 boxed 标签 | 对 | 错 |
| `5849c18b` | invalid_review：解释文字加 boxed 标签 | 对 | 对 |
| `aa4a4b7b` | invalid_review：解释文字加 boxed 标签 | 对 | 对 |
| `ee5252a3` | review_failed：output_token_limit | 对 | 对 |

11 个生成候选原有评分为 7 对、4 错。合规选择新答的 2 个候选均为真改善；合规选择原答的 3 个候选是 2 对、1 错；5 个格式拒绝候选是 2 对、3 错；token limit 的 1 个候选为对。未应用的 9 个候选合计 5 对、4 错，其中 5 个对候选的原答也都对，因此本 dev24 没有因这些回退漏掉另一项已知改善。该观察不能外推成格式拒绝不会损害其他题的提升。

24 题中另外 12 题没有改变的可用生成候选，1 题无保存来源，因此未调用 gate。11 次请求有 10 次传输 ok，但只有 5 次通过标签格式验证；传输成功率与有效选择率必须分开。

## 7df9e2ff：语义错误仍在可见最终解释中

该题询问每个高风险变更后是否存在额外 mandatory cooling-off 规则。保存 task 的 `S1.T4` 要求设置开始/结束时间、不重叠、相邻请求间隔不超过一小时、优先安排高 impact，并遵守按风险规定的 **desired durations**；`S1.T5` 是 `High risk: 3 days`。三天描述变更的持续时间，没有给出变更后的额外等待期。

本题冻结映射为 A=原答、B=固定 v6 候选。v9 可见 final 解释仍声称三天 duration “functions as the mandatory spacing or cooling-off period”，并以 `\boxed{B}` 结尾。这段输出表明模型仍将两种时间关系混淆；源任务和提示中的明确区分没有在该最终解释中得到遵守。

整个最终输出含解释文字，统一 parser 将它保存为 `invalid_review`，所以程序保留原答。**这是格式校验触发的回退，不是有效的 A/TIE 判断，也不是对错误候选的语义拒绝。** 本审计没有从解释中重新提取 B 来回填决策或重计分。

重建 input SHA256：`74eef7b9815e714e763e18673aed949b2830f100616e5c3040a161ce68e7b10b`；messages SHA256：`9e219b242bb6c1428074e659fd408e2d42ff62bace147886dfd328558a822dba`。二者均与保存调用一致。

## 严格格式规则是在请求前统一冻结的

[enterprise_pairwise_gate_v9.py](../memory_modules/enterprise_pairwise_gate_v9.py) 第 62 行使用 `re.fullmatch`，仅接受 A/B/TIE 或完整单个 `\boxed{A/B/TIE}`，允许外围空白及大小写。附加解释、重复标签等对所有题一律拒绝；第 72 行继续限制 proposal 只有合法 selection。A/B 位置由 generation input hash 首字节奇偶确定，TIE 统一保留原答，没有按题号设置特例。

当前已声明 method 文件的 SHA256 全部匹配 v9dev manifest；其中协议为 `1c9189d8fef18fc8824769c8ae80a3c3e9ee1103d2e6215344c01c3cb720fb0b`，dev wrapper 为 `8525601d4d1afb8cacf049dc786fa45e2b44deee9b6a5370bf1b94ba1b889f6f`。manifest 于 `2026-09-18T08:20:30.258002+00:00` 创建，invocation 于 `08:20:30.258093+00:00` 开始，`08:23:02.715120+00:00` 完成。底层 driver 在首次 gate 调用前计算方法哈希并写入 manifest；记录与事先统一冻结规则一致。

在固定 dev24 cohort 内，请求路由只依据生成结果是否为 `correction_proposed`，全部 11 个此类候选都调用了 gate。loader 校验生成输入和完整响应；生成 metrics 只用于报告 transport 成本，没有读取生成 `candidate_results` 进行路由。原始成绩用于完整性检查、基线与最终配对统计；本次对候选评分的读取发生在运行结束后的审计中。不能将这些事实扩大表述为“程序完全不接触成绩”，或称历史 dev24 是无偏样本。

## 成本与结论边界

生成阶段仍计入已完成的 23 次请求：Reader 墙钟 189.13 秒，原评分 43.94 秒。本次新增 gate 11 次请求：墙钟 144.22 秒，两个选中新答评分 8.05 秒。两阶段独立报告，不能只拿 gate 耗时表示完整方法成本。

本次可以报告“固定 dev24 上配对 +2、原始结果未覆盖”；尚不能报告统一语义审查成功、全体候选都被有效比较，或已验证推广到 full80。后续 full80 继续使用冻结协议；本报告不改变输入、候选资格或解析规则。
