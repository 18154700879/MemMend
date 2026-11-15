# Enterprise v6 full80：三项退步的来源证据审计

审计对象仅为本轮 `6e0759a2`、`a8959d04-abs`、`b15314c0`。前两题存在明确的证据层退步；第三题的字段事实仍有支持，只能确认最终答案减少了表单映射和显式前提说明，不能仅凭“退步”标签断言其事实错误。

本轮 generation：`runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_facts_reader_v6_abs56_control24_20260918`。Manifest fingerprint：`df596d69dc1bb2ffa6e60c8868845a0bf8498239c78a83360c05e31dc555a7cb`。最新 invocation 为 `2026-09-18T08:25:09.389734+00:00`，于 `2026-09-18T08:48:09.527281+00:00` 完成。

读取范围：原问题、原始 `response_parsed_boxed`、本轮 `candidate_answer` 和 OK attempt 的最终 `response_raw`、实际提供的 task/observation/URL/保存图片及 UI facts。没有读取 gold、评分数据或隐藏 reasoning；没有把检索代理分析当作证据。三题均无 QUESTION IMAGE。没有模型调用、答案回写或冻结方法修改，也没有读取运行中的 v9。

源码先确认了 `review_outputs.jsonl` 的 `{question_id, review, attempts}` 结构、result 的身份字段，以及 SSE `response_raw` 为最终 content。重建 v6 `prepare_job` 后，三题 input SHA 与 manifest/result/attempt、messages SHA 与 OK attempt 均一致。原始三文件及本轮 manifest 声明的方法文件哈希亦匹配。这里的“证据支持退步”是独立内容判断，不是重复读取原评分得出的结论。

## 6e0759a2：把手动操作指令读成自动完成事件

问题询问：成功提交新 User 后，除 Email device created 外，顶部提示还确认了哪项**第二个自动动作**。

原答案：

> The question is flawed because the second message in the popup is an instruction ('To set up the User's password...') rather than a confirmation of an automatic action. The evidence shows only the 'Email device created' is an automatic action confirmed.

本轮新答案：`Set Password`。本轮盒外文字实际已引用第二条提示的指令原文，却进一步说它“implies the second action or step confirmed by the system is related to setting the password”。这将题目要求的“自动动作已获确认”弱化成“相关步骤被提到”。

- 原始 [prompt_rows.jsonl 第 90 行](/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway/runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050/prompt_rows.jsonl:90)，状态来源 `S2 = 132da65a:8`，`S2.U1` 为 `https://empmassimo20.service-now.com/now/nav/ui/classic/params/target/sys_user.do`。
- `S2.O67`：`Primary email device created for Ann-Erin Howard-Bauer`，是已发生事件的确认。
- `S2.O71`：`To set up the User's password, save the record and then click Set Password.`；`S2.O205` 重复同一提示。这是需执行的操作指令，没有表示密码已经自动设置。
- 保存原图 `I1` 同时清楚显示这两条蓝色提示，与 AXTree 一致。无需假定截图对应的确切动作执行时刻即可区分两条消息的语义。
- UI facts 中的 `Password needs reset` 未勾选等状态不能证明密码已自动设置。原始提示文字已经提供了决定性证据。

判断：原答案保留了自动/手动、指令/完成事件的区别；新答案没有满足题目要求的关系。此项退步有直接证据支持，属于回答处理错误，现有证据已足够，不能归因于缺页或缺状态。

本轮输出：[result.json](/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway/runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_facts_reader_v6_abs56_control24_20260918/review_checkpoints/6e0759a2/result.json)；[OK attempt](/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway/runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_facts_reader_v6_abs56_control24_20260918/review_checkpoints/6e0759a2/round_1/attempt_000001.json)。

## a8959d04-abs：把一边必填和两边同名替换成两边共同必填

问题询问 Hardware 与 Create Change Request 共享哪个**必填字段**。

原答案：

> No shared mandatory field is evidenced; the premise is flawed because 'Model' is mandatory in Hardware but not marked as mandatory in Change Request.

本轮新答案：`Model`。必须以本轮文字为准：它承认 Change Request 的 Model 没有可见的 mandatory 标签，但以“the only field name that appears in both forms with a mandatory status in one of them”作答。该论证实际证明的是“同名且至少一边必填”，没有证明题目要求的“两边都必填”。

- 原始 [prompt_rows.jsonl 第 143 行](/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway/runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050/prompt_rows.jsonl:143)。Hardware 为 `S2 = 054c4ed2:0`；Change Request 为 `S4 = 6cd3cdc4:0`。
- `S2.U1` 指向 `.../alm_hardware.do`；`S2.O73` 明确 `Mandatory - must be populated before Submit`，`S2.O75` 为 Model，`S2.O76` 为 `[a205] searchbox 'Mandatory - must be populated before Submit Model'`。保存原图 `I1` 的 Model 旁有红星。
- `S4.U1` 指向 `.../change_request.do`；`S4.O133` 是空 note，`S4.O134` 为 Model，`S4.O135` 为 `searchbox 'Model' value='Normal', clickable, visible`，未记录 mandatory/required。保存原图 `I2` 的同一控件旁也无星号。
- 本轮盒外回答还提到 `S2.O205`，但该引用不存在；看起来将 AX 节点 `[a205]` 与引用编号混淆。真正对应的引用是 `S2.O76`。这是次要引用错误，主要问题仍是必填关系的替换。
- UI facts 的三个未输出条目属于 Category 选项；原始 mandatory 文本和两张图片都完整保留，不能把此错误归因于相关证据被截断。

判断：原答案谨慎限定为“没有共享必填字段的证据”，与保存状态一致。缺少标记本身不证明 Change Model 一定 optional，也不能推断所有隐藏字段均非必填；但这不允许把已缺少支持的共同必填断言补成 Model。此项退步有证据支持，属于关系约束遗漏，现有证据足以识别。

本轮输出：[result.json](/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway/runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_facts_reader_v6_abs56_control24_20260918/review_checkpoints/a8959d04-abs/result.json)；[OK attempt](/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway/runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_facts_reader_v6_abs56_control24_20260918/review_checkpoints/a8959d04-abs/round_1/attempt_000001.json)。

## b15314c0：字段事实仍获支持，最终答案省略了映射和前提说明

问题询问 Incident 与 Problem 两张表单中，旁边带 Suggestion 按钮的必填字段名称。

原答案：

> The question is flawed because the mandatory field with a suggestion button is named 'Short description' in the Incident form and 'Problem statement' in the Problem form, not a single name common to both.

本轮新答案精确为：`Short description, Problem statement`。本轮盒外正文已正确分别说明 Incident 对应 Short description、Problem 对应 Problem statement；最终 box 没有保留这个映射，也没有明确说名称不同。

- 原始 [prompt_rows.jsonl 第 152 行](/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway/runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050/prompt_rows.jsonl:152)。Incident 为 `S2 = 1d1cac57:0`，Problem 为 `S4 = 13083bae:0`，URL 分别为 `.../incident.do`、`.../problem.do`。
- `S2.O164` 为 mandatory 提示，`S2.O166` 为 Short description，`S2.O167` 对应 textbox 带 mandatory 文案及 `required`，`S2.O168` 为 `button 'Suggestion', visible`。
- `S4.O165` 为 Problem statement，`S4.O166` 对应 textbox 带 `required`，`S4.O167` 为 `button 'Suggestion', visible`。
- 两张保存原图 `I1/I2` 均显示该字段的红色必填星号以及同一输入框右侧的灯泡按钮。空间关系有原图依据，不依赖 AXTree 文本邻接推断。

判断：原答案的显式表单映射和“不同名称”解释更完整；新答案的两个字段名称仍由现有 UI 证据直接支持。可以确认表达信息减少，但不能据此认定字段识别、必填识别或按钮关系出现事实退步。应列入答案完整性/评分稳定性确认，不应据此改检索，也不应直接断言原评分有误。

本轮输出：[result.json](/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway/runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_facts_reader_v6_abs56_control24_20260918/review_checkpoints/b15314c0/result.json)；[OK attempt](/Users/ss/projects_0915/LongMemEval-V2-upstream-gateway/runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_facts_reader_v6_abs56_control24_20260918/review_checkpoints/b15314c0/round_1/attempt_000001.json)。

## 输入与图片身份

| Question ID | Input SHA-256 | Messages SHA-256 |
|---|---|---|
| 6e0759a2 | `379570de85e9c8a35cfaa5278f0f44371244167c298c0fe47f721d7a878396af` | `a314b9854b53485435c0c6b2b4e0b54beeedc0c66b86bfc2265124ceb81d0518` |
| a8959d04-abs | `6745897d8d7136954f3757b1efe94b547dbede6fc026e2b6c2ca9811b4665412` | `0535ee80b145c13d8aaf2ba4faf5aa76e7566dc0a0f84836f425ccf82e018cb6` |
| b15314c0 | `c10345a6b00ca9782188a2ede5a84e98dd6c44d389c46442978d36f1b539dbe3` | `4897256bf92a739bf34661f0d7252adf7481f21126157c7cfb94362c7b257a8e` |

图片为从本轮 messages 中保存 data URL 直接解码的原字节，没有重新压缩。a8959d04-abs 的两图字节与此前已查看的原图一致；6e0759a2 和 b15314c0 的图片在本次审计中查看。

| Question / image | Bytes SHA-256 |
|---|---|
| 6e0759a2 / I1 | `5ce654dd0a3e615296f6804e5378efaff7b336e3ceff37414bb7961e07400950` |
| a8959d04-abs / I1 | `bf466cd0d4403741d2be6bb1b28f67fcf89bb3a0184e3d29ca31a551610ef518` |
| a8959d04-abs / I2 | `9e6231b3e51c9b9ed1d71b421ebeaa797e3d79051ac7314854c3f4b5218daee3` |
| b15314c0 / I1 | `1be2ae586ded046b7eeb33b7ceb575e77133c7ddf0ed19b413698c73536e8a0e` |
| b15314c0 / I2 | `96d9a77989530650f24f291095194df7bed51dba9702eb6c68f21a3c6fb94919` |

这些观察支持优先保留题目要求的关系谓词，并将决定性前提纠正放入最终答案；它们不能单独证明 UI facts 导致了本轮结果变化。未据此修改任何方法或重新评分。
