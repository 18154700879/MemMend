# Enterprise 132/211 逐题审计复盘

依据本地 `../evidence_result_audit_20260911.json`：211 题的分组统计、79 道错题索引、
21 个带完整已保存 memory 的复盘案例。源结果 SHA-256：
`d77d99082b1ea80df5b85b40e5b87eb94d28768838ccca9c9f35bb441af510f0`。
案例里的图片只有远端路径，本机没有对应截图；本次没有调用模型或测出新分数。

## 失分集中在哪里

本轮 **132/211 = 62.56%**。211 题的最终 memory 都非空，但 **25 题 Reader 回复为空**。
因此，之前日志里的检索失败不等于最终没给 Reader 证据，也不能把所有失分都解释为推理错误。

| 类别 | 正确 | Reader 空回复 | UNKNOWN | 其他错误回复 |
|---|---:|---:|---:|---:|
| static | 64/74 | 4 | 1 | 5 |
| dynamic | 32/35 | 0 | 0 | 3 |
| procedure | 17/32 | 9 | 0 | 6 |
| gotchas | 4/14 | 2 | 0 | 8 |
| static-abs | 5/24 | 5 | 7 | 7 |
| dynamic-abs | 7/20 | 3 | 2 | 8 |
| procedure-abs | 3/12 | 2 | 3 | 4 |
| 合计 | 132/211 | 25 | 13 | 41 |

**统计口径更正：** harness 的 `pct_answered_wrong` 包含空回复；此前据此写的
“procedure/gotchas 错题全部已经作答”不成立。新审计工具增加 `nonempty_wrong`，明确分开两者。

| 最终检索路径 | 正确 | Reader 空回复 | UNKNOWN |
|---|---:|---:|---:|
| Agent 选择来源 | 129/166，77.7% | 3 | 0 |
| 候选证据回退 | 3/45，6.7% | 22 | 13 |

procedure 的 Agent 路径是 **16/19**；回退路径是 **1/13**，其中 9 题 Reader 空回复。
50 题 trace 记录过检索 timeout，其中答对 6 题、Reader 空回复 21 题；
其余 161 题答对 126 题。分组差异是相关性，困难题更容易超时，不能当作路线效果的因果估计。

达到至少 80% 需要 **169/211**，即净增 37 题。即使 25 个空回复全部补对，也只有
**157/211 = 74.4%**；还必须改善证据范围、流程理解和错误前提识别。

## 已核对的语义问题

- `45d1e7f1`：Agent 将 Change Request 的 `Justification` 判为必填，但同时承认来源没有
  required 标记，只是推测。原始树里是普通 `textbox 'Justification', visible`；Reader 照抄结论。
  这证明“支持分析”中有无依据的属性推断，不能据此证明该字段实际必填。
- `5b249b5c`：Agent 声称 Private Task 的 Short description 带有
  `Mandatory - must be populated before Submit` 和 `required=true`，给出的原始观察没有这些标记。
  Owner 标签带有一个图标字符，但本次不会仅凭字符硬编码必填含义或把参考答案写进规则。
- `756a7434`：来源任务明确写着创建用户、订购设备、创建硬件档案。Agent 却把该任务排除，
  用另一条 incident 中的 “New employee hire” 推断通用 HR onboarding 流程并推荐 A；Reader 选择 A。
  任务规范可支持“要求按什么流程做”，仍不能用来证明每一步已执行成功。
- `285db8ec`：题目询问 investments 删除失败，选出的轨迹却是 expenses 删除成功的确认流程。
  Agent 推荐 Proceed，参考答案是先 Update 保存。能确认存在来源范围偏差；缺少题目截图，
  还不能从本地审计独立确定具体卡在哪个页面状态。

以下两例需要进一步核对，不能简单归类为 Agent 幻觉：

- `7ea13f14`：参考答案只选 Duplicate of；原始树的 **Mark Duplicate dialog 内 iframe**
  确实还列出只读 State 和 Resolution code。不能说 Agent 只是读到了背景页面；
  需要区分“收集信息的可编辑输入”与“所有显示字段”，并核对对应环境/截图。
- `bdb825a3`：参考答案是 `>=`，但已选 Hardware 过滤器的 Assigned to 控件确实显示 `is`。
  需要检查是否选择了不同控件或环境实例，不能用 gold 覆盖来源。

上述案例支持做“去掉 Agent 答案性结论”的对照，尚不能证明去掉它一定提分。
代码只按 renderer 固定标题移除分析段，保留来源、任务规范、动作、观察、图片、问题和系统提示；
不会按题号、类别或参考答案决定变换。

## 尚未确认的因素

当前审计的 211 个 runtime revision 均未记录，没有 invocation 或 Reader 配置，
所以不能确认本轮实际 Reader，也不能确认此前超时补丁是否运行过。
新 launcher 的默认 Reader 2 不能代替实际运行记录。

已导出的回退案例含 8–18 张截图及大量文本。这使上下文容量、图片限制和请求错误
值得检查，但旧审计没有 HTTP 错误、finish reason 或 Reader usage，尚不能确定根因。
新版诊断会记录这些信息，并对错误中的已配置凭据做脱敏。

历史 Enterprise 原始 Top-10 是 Reader 3 的 144/211，选择性修复后 146/211 混有 6 题 Reader 2。
历史 73.6% 是 Enterprise + Web 的合计，也有选择性补跑；不能与这轮 Enterprise 当作同配置 A/B。
错误前提题中的通用 UNKNOWN 仍按现有规则计零；不改变 Judge 或按类别统一拒答。

## 可直接运行的下一步

更新包与命令见 [Reader 补跑与证据对照](READER_REPLAY_20260911.md)。

1. 复用原 prompt，只补 25 个空回复，保留所有非空回复及其评分，并记录失败原因。
2. 使用同一原运行目录、同一 Reader/Judge/采样参数，分别全量重读 original 和 sources_only。
3. 对比两组 211 题的收益与退步，分开报告故障补跑成绩与全量对照成绩。

补跑不再调用检索，原 RUN_DIR 不变；Reader 和 Judge 都逐题保存进度。
本地检查与真实模型准确率分开记录在 `reader_replay_validation_20260911.json`。
