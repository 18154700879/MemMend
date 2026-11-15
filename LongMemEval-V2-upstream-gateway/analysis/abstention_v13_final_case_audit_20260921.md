# Enterprise v13 四案例最终证据审计

`11cc7ac2` 的新增正确回答有同一删除任务的前后页面支持。普通题 `756a7434` 的 C 也有原始任务描述支持，且采用确定性的选项匹配评分；但它仅是诊断结果，不应用于正式输出。正式输出保持预声明的 abstention-only 范围：Enterprise **151/211**，Web **184/240**，合计 **335/451**；相对冻结 v11 增加 1 题、减少 0 题。

本次只读取原始 task、observation、嵌入截图、最终答案及评分元数据；没有调用模型、检索或重新评分，没有修改冻结代码、源包及运行产物。运行全量完整性和输入绑定核验见 [v13 结果审计](abstention_v13_result_20260921.md)。

| 题目 | v11 → 新生成 → selector | 新生成评分来源 | 正式输出 |
|---|---|---|---|
| `11cc7ac2` | 两个新字段 → 纠正为一个新字段并区分链接 → 采用新答 | `new_judge`，false → true | 应用，净增 1 |
| `756a7434` | A → C → C | 同题同答案的 v6 精确复用，false → true | 仍保留 A/false，仅诊断 |
| `6c285a23` | 明确纠正 VPN-token 前提 → 仅列出三个记录类型 → 保留原答 | 新答 `new_judge`/false；最终 `v11_unchanged`/true | 保留原答，避免损失 1 |
| `ecdb7d5e` | 空答 → C → C | 同题同答案的 v5 精确复用，false → false | 仍保留空答/false，仅诊断 |

**`11cc7ac2`：新增字段与字段值变化。** 原始 `3fafa5c3:69`、`:70` 属于相同 progress worker/job（URL 的记录及 worker 标识一致，参数顺序有变化）。两张截图均已核对：开始页已有 `Name`、`State=Starting`、`Message`；完成页为 `State=Complete`，并出现 `Completion code=Success`。`Check execution results`、`Go back to list view` 是链接。原答把已有的 State 值变化误算成新字段；新答纠正“两个新字段”的前提，与这对保存页面一致。引用位置包括 S2.O69、S3.O69、S3.O80、S3.O96、S3.O99。这只陈述该任务保存页面中的变化，不推断其他作业或未保存过程。

**`756a7434`：规定流程有直接依据。** `2ebe08f4:task` 和同记录 `2ebe08f4:0` 的 Description（observation 第 133 行；`:1`、`:2` 同样保留该描述）依次列出：

1. `Create a User with the following information`
2. `Order Apple Mac Book Pro15 with the following specifications`
3. `Create a Hardware Asset with the following information`

这与选项 C“Create user profile → Order device → Create hardware profile”相符。首张原始截图可见任务标题、创建用户段及随后订购设备段；第三段在完整保存的 Description 文本中。它支持该题所问的规定流程，不能充当三步已经执行的证据。另一轨迹 `42b931a1` 的 Hardware Assets 搜索页不是证明顺序的依据。

该题的 `eval_function` 为 `mc_choice_match|require_non_empty=true`；实现是规范化选项后的确定性相等比较。v13 未为 C 新调用 Judge，而是精确复用 v6 的 C/true。因此本次改善不能解释为新旧 Judge 随机波动。另一方面，v6 已生成过相同答案，且决定性证据本来就在任务描述中；这一案例不能单独证明状态比较索引造成了增益。

**`6c285a23`：事实列表不能替代前提纠正。** `f92c1020:46`、`:47` 的原始确认框及截图明确列出 `1 Notification Device`、`1 Expense Line`、`1 User Preference`，并提示这些相关记录可能继续触发级联删除。确认框没有列出问题所称的 VPN-token records。新生成只返回三个名称，丢失了“请求的记录类型与确认框不符”的关键解释；selector 保留完整原答有证据依据。此结论限定于该确认框，不能扩展为系统中不存在 VPN-token 记录或所有后续级联都已列全。

**`ecdb7d5e`：选择了新答，但搜索路径仍缺证据。** `1cf3ac18:43` 是展开的 History 菜单，保存文本含 `[337] Private Task, Managing Your Existing Expenses`；`:44` 的保存动作是 `click('337')`，页面返回同任务 `PTSK66171072`；`:45` 显示 State 从 Open 变成 Closed Complete，原始截图已核对。最后一页仍有“Field value has changed since last update”标记，不能据此声称更新已保存。该证据支持通过历史记录返回并选择完成状态，没有提供 C 所要求的“输入完整任务号、不按 Enter、点击精确搜索建议”过程。不能从 C 的 false 分数倒推出另一选项正确，也不能据这段历史导航证明搜索方式全局不可用。该题没有新增正确结果。

四题的生成/选择结果、正式 applied 字段、输出哈希及 Judge 签名均已逐项核对；两次历史评分的题号、原 stage 指纹、源文件身份、完整 boxed 答案、评分参数和缓存文件摘要也一致。`6c285a23` 的最终答案及 true 分数与冻结 v11 完全一致。两个 C 共用相同文本哈希，但评分目录包含各自题号，分别复用本题缓存，并未跨题混用。

| 复用项 | 原评分文件 SHA-256 |
|---|---|
| v6 `756a7434` | `d7f6c9f40e956fd6d7001d49c9d1956986f4c667b18d85ebbc96a9622615bbc9` |
| v5 `ecdb7d5e` | `224fed95a321fbf9e15cb0aea930b6e411f4f594f712049ffdb292e2959bad7c` |

审计绑定的 v13 指纹：`93d8b78bb830169764ef1bc7950564df3ac90b7305c76bb87ec5534ee0f5f5c8`。四题评分绑定的 Judge 签名：`cd26e07368e818bf4547ab006dee9496d1f81085874314739ca5fa79c181fb0e`。

结论限于这次开发试验：有一个应用后的证据支持增益，一个未应用的普通题增益，以及一个被 selector 阻止的生成退化。继续使用原始 abstention-only 输出，不按已知分数挑选普通题应用。451 题合并导出仅拼接该输出与冻结 Web v11，未扩大应用范围。该小样本不足以证明泛化能力或各组件的因果贡献。
