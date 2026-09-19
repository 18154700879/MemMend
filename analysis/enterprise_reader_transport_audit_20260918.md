# Enterprise Reader：传输与备用 UI 状态提取审计

日期：2026-09-18。范围是源码、原始 Enterprise run args、已完成的 v5 dev24 传输元数据，以及备用 `enterprise_ui_facts.py` 的离线测试和 dev24 覆盖率。不读取扩展组候选评分来设计方法，不调用模型，不修改冻结或正在运行的 v5。

源运行：`runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`。dev24 运行目录为源目录名加 `_blind_reader_v5_dev24_20260918`，fingerprint 为 `909c8c123759ede75c813198c03896df04a53b29ace8a1bf95ed1bd881f915c4`。

## 原 Reader 与 v4/v5 的实际差别

| 项目 | 原 Reader | v4 / v5 |
|---|---|---|
| 模型 | `userprofile_reader_2` | 同一模型别名 |
| thinking | 保存参数为 `reader_enable_thinking=true`；builder 此时不显式发送 true，由服务端默认决定 | 显式发送 `chat_template_kwargs.enable_thinking=true` |
| 输出上限 | `max_tokens=20000` | `max_tokens=32768` |
| 并发与超时 | 并发 4，保存的客户端 timeout 为 43200s；不能突破部署端 500s 上限 | 并发 4，450s 绝对请求截止时间 |
| 传输 | 非流式 Chat Completions | SSE；每题每次执行至多一次请求，SDK retries=0 |
| 成功条件 | 抽取到非空文本即可；不要求 `finish_reason=stop` | 正常 stop、收到 DONE、最终正文非空，且响应没有传输/解析错误 |
| reasoning | content 为空时可回退到 `message.reasoning` | reasoning 与最终 content 分开记录；reasoning 不作为答案 |

源码位置：原 builder 与抽取逻辑在 [evaluation/harness.py](../evaluation/harness.py) 的 `build_messages`（530 行）、`extract_text_from_response_message`（865 行）、`build_extra_body`（889 行）、`build_reader_request`（904 行）、`call_reader_model_async`（940 行）。原 Reader 的应用层重试循环从 1006 行开始，间隔为 2/4/8 秒，通常最多四次；BadRequestError 提前结束。

v4 通过 [run_enterprise_abs_review.py](../run_enterprise_abs_review.py) 调用原 pilot engine 的 `explicit_thinking_request`；v5 对应 [run_enterprise_blind_reader.py](../run_enterprise_blind_reader.py) 的 88 行。共同使用 [evaluation/probe_review_http.py](../evaluation/probe_review_http.py) 的 `ResponseStats.payload` / `finish` 分离 reasoning/content 并校验结束信息，`probe_one` 的 342 行用 `asyncio.wait_for` 约束整个读取过程。

**代码允许 reasoning 回退或接受非 stop 文本，不等于实际原始结果使用过这些路径。** 本审计不据此改判原结果，也不建议把截断 reasoning 当成最终答案。原 run 的采样参数为 temperature=0.6、top_p=0.95、top_k=20，reasoning_effort/repetition_penalty/presence_penalty 均为空。客户端记录的模型别名和参数也不能单独证明后端实际模型版本或服务端默认行为。

原 Reader 直接使用 memory context，可能包含检索代理分析；v4/v5 的保存证据包移除 renderer 所有的分析块。v4 提供原答案并要求复核结构；v5 移除 builder 所有的原答案块，独立生成 boxed 答案，并取消模型生成 JSON/citation 的负担。不能只用总耗时差异推断是并发或 SDK 导致。

## dev24 的慢请求是什么

24 题中一题无可用来源，实际发出 23 次请求；20 次 ok、3 次 output_token_limit。

| 传输结果 | 耗时 | 输出与结束信息 |
|---|---|---|
| 20 次 ok | 最小 5.625s，中位数 25.871s，最大 82.539s | completion tokens 550–7306；首次 final 中位数 23.573s；final 233–2556 字符 |
| 3 次 token limit | 292.153–321.087s | 均为 32768 completion tokens、final 0 字符、无首次 final 时间；reasoning 98657–125230 字符 |

这三次是尚未产生最终正文就耗尽输出上限，不能描述为 500s 网络截断。字符数不能换算成 token。把上限直接改到 100k，可能使同类请求继续思考直到部署端 500s 截断，并不保证出现 final。应保留严格结束校验；若部署栈支持独立 thinking budget 或 final 预留，须先验证实际请求和输出行为，不能把通用 `max_tokens` 当作 final 预留功能。

后续可先减少重复证据与界面状态歧义，保留来源、URL、状态和动作时序的出处。当前审计不改运行中的输入或传输策略。

## 当前题目图片的规则缺口

[memory_modules/web_review_packet.py](../memory_modules/web_review_packet.py) 的 309 行已经把题目图片标成 `QUESTION IMAGE`，与历史截图区分。v5 只有“Question images are not evidence of a historical state”这一禁止规则。

后续版本宜补充肯定规则：当题目询问当前图示界面时，当前可见选中项、顺序和值来自 QUESTION IMAGE；历史状态可解释工作流，但不能覆盖冲突的当前像素。询问历史事件时，当前图片不能证明该历史事件。规则取决于题目指向，不能写成“题目图片永远优先”。此处仅记录建议，未修改 v5。

## 备用 UI facts 修复及覆盖率

修改文件仅为 [memory_modules/enterprise_ui_facts.py](../memory_modules/enterprise_ui_facts.py) 和 [tests/test_enterprise_ui_facts.py](../tests/test_enterprise_ui_facts.py)。模块仍为 `summarize_ui_facts(job) -> str`、最多 12000 字符；只读取 catalog 的保存来源和 reference index，不用题目、旧答案、gold 或 action 字符串决定提取内容。输出 JSON 升为 version 2，采用 `sources/groups`，不再采用平铺 `facts`。

- 属性解析在首个可信标签边界后遇到重复/歧义属性即拒绝，避免把较早的 checked 属性吞进标签、再接受后面的 checked。
- 来源哈希与分组祖先只保存一次；按来源轮转、在来源内按组轮转分配预算，单组装不下时仍继续其他组。
- 根、来源、已输出组均记录 observed/emitted/omitted；被整组省略的数量在来源及根覆盖率中可见。
- `visible` / `disabled` 只记录显式值，缺失或非布尔值为 null。`owns` / `controls` 仅连接同一来源、同一 frame 中唯一的显式 node ID，绝不按 label 拼接。
- 分组查找在 RootWebArea/Iframe 边界停止；属性解析失败的原始角色和 ID 仍用于限制跨 frame 关联和排除重复 ID。独立审查发现的三项边界缺陷均已修复并复核。
- 只使用已验证文本范围的既有引用，不根据物理行号编造 O 编号。URL 排序项保留参数及嵌套导航上下文。

离线命令：

```bash
/opt/anaconda3/envs/longmemeval/bin/python -B -m unittest discover -s tests -p test_enterprise_ui_facts.py -v
```

22 项合成测试通过（0.117s），覆盖歧义属性、未知状态、分组/来源/文档边界、未解析节点的歧义限制、显式关系、嵌套 URL、来源引用、平衡预算和输入隔离。

原 dev24 使用冻结 v5 的 `prepare_job` 重建相同保存来源，再分别统计备用模块修复前后的输出；没有增加检索或调用模型：

| 指标 | 修复前 | 修复后 |
|---|---:|---:|
| 题目数 | 24 | 24 |
| 输出被预算截断 | 22 | 13 |
| 无可提取项 | 2 | 2 |
| 已输出显式 choice state | 270 | 370 / 1451 |
| 已输出 URL sort directive | 3 | 5 / 5 |
| 有可提取项的来源覆盖 | 未统计 | 57 / 57 |
| 组覆盖（含 URL query 组） | 未统计 | 157 / 296 |
| 最大输出字符数 | 11996 | 11997 |

修复后输出字符数最小 693、中位数 11863；省略 1081 个 choice state、139 个组；293 个 choice 节点没有显式布尔状态，未推断状态，未发现无法解析的 choice 行。来源计数按题包汇总，同一物理来源被多题引用会重复计数。

**覆盖率只描述已解析显式项，不证明 UI 选项完整、控件不存在或答案正确。** 13/24 仍有预算截断，未支持的语法保守跳过；模块尚未接入任何 v5 输入，也没有模型准确率结论。

此次版本 SHA256：模块 `4a83fbde83405945b04a63d910c79b889a23bcfb8e4167ba4114e3b6c8d7a35b`；测试 `4459fb2bde2574abd90cc6b644f289fe5dc894e23f0230cef2cc95b7da199df1`。
