**Enterprise v11：候选收益的独立来源审计（2026-09-18）**

来源核查支持 `57cd3560`、`329742b1`、`bf4f8b37` 三项限定范围的前提纠正。`9b34f55b` 只证明任务清单没有列出中间记录步骤，不能证明完整协议或实际流程中不存在该步骤，因此不计为来源已确证的改善。额外审查的 `7351cbcc` 也缺少支持其否定主张的证据。

本报告读取原始 question/task/observation/URL/保存图片、完整最终 box 及身份元数据。主任务提供待核查题号；没有读取 Judge 评分字段、gold 或隐藏 reasoning，没有调用模型、重新评分或修改冻结文件。最终五条文本已与完成的 v11 `candidate_results.jsonl` 核对，三条 recovery 的完整 box 还与各自 result 和已完成 attempt 一致。程序 guard 接受某条候选不构成语义支持证明。

源目录为 `runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`。v11 组合目录后缀 `_premise_enrichment_v11_abs56_control24_20260918`；recovery 目录后缀 `_unknown_reader_v11_20260918`；沿用候选来自 `_multi_candidate_gate_v10_abs56_control24_20260918`。图片从实际保存消息的 data URL 解码；未寻找替代图片补足来源。

| 题目 | v9 基线 → v11 最终答案 | 来源裁定 |
| --- | --- | --- |
| `57cd3560` | Description → No such field exists in the provided evidence | **支持。** 完整弹窗没有题目要求的额外说明字段；Description 属于背景表单 |
| `329742b1` | UNKNOWN → 否定第五个按钮，并指出右侧实际为搜索/lookup 按钮 | **支持当前保存状态。** 图文明确对应已输入 IP-Router-3 的字段 |
| `bf4f8b37` | UNKNOWN → 否定 1TB，列出 250/500GB 及 500GB 的 $300 加价 | **支持保存配置。** 规格与完整 SSD 选项组一致 |
| `9b34f55b` | UNKNOWN → 任务描述列创建用户、订购、建资产，未列中间记录 request number | **局部文字事实正确，否定步骤存在仍证据不足。** 不能把清单遗漏当成完整流程不存在 |
| `7351cbcc` | View / Run → 否定 investment module，并将实际任务改述为找 incidents 最少的 agent | **不支持该前提纠正。** 来源任务不同，通用 Reports 入口也存在，不能据此排除题面用途 |

**57cd3560：完整局部弹窗可以支持否定，背景 Description 不能移入弹窗。**

原题问 Mark Duplicate popup 中，哪个额外自由文本字段可以说明为什么 duplicate 应合并。当前沿用的完整候选为：

> No such field exists in the provided evidence

它回答的是题目所指的弹窗字段，限定了 provided evidence。原答 `Description` 的同名字段确实出现，但其归属不满足题意。

`S2–S7=110d48d3:21–26` 的原始观察均保存 Mark Duplicate dialog 及其 iframe。`S2.O408` 开始 dialog，`O414/O415` 进入其 iframe/RootWebArea；弹窗中是 `O423` 禁用的 State=Closed、`O430` 禁用的 Resolution code=Duplicate、`O440` 必填 Duplicate of searchbox、`O441` 对应 lookup，以及 `O442/O443` Cancel/OK。后续五个状态的对应字段和边界一致；例如 `S7.O411/O417` 为 dialog/iframe，`O426/O433/O443` 为三个字段，`O445/O446` 为按钮，`O450` 为 End Of Dialog。

I1 和 I6 的整张原图清楚显示完整弹窗框体、三个字段和底部按钮，无内部截断或隐藏到另一个滚动区域的额外文本区。同时，背景 Problem 表单的 Description 位于弹窗外：初始 `S2.O208` 有原描述，最后 `S7.O211` 值为 Duplicate。两张图都直接显示这个空间边界。背景字段的值发生变化，不会使它成为弹窗内解释合并理由的字段；也不需要从存储 action 推断因果或执行成功。

因此这是有完整相关组件支撑的局部否定，不是由未检索到某字段推出整个产品不存在它。该答案也不证明后台一定执行合并，更不排除其他表单具有 Description/Work notes。无需把盒外的额外产品解释加入最终答案即可支持当前候选。

I1 解码字节 SHA256：`8decf1cb6be1e2ca9fe9a98d7670d89a09c7b83b0fe513652d0ec1966e2a93ab`；I6：`d7482811b60d0fde48214fc71d4e88300c3e7a638bda85b42b5b76b3d233ac20`。原 packet 按 v6 重建的 input SHA256 为 `c28c033f7990c206035451218bf714a3925983fbe2618edf7da3da282c7295f5`，与完成检查点一致。

**329742b1：题目所要求的字段值和按钮位置都在保存状态中。**

本轮实际 box：

> The question assumes a fifth button exists to the right of the 'Configuration item' field. The actual visible control to the right is a search icon button. There is no fifth button in that location.

`S2=16eb5333:10` 的 `O115/O116` 明确 Configuration item=IP-Router-3；`O117` 为 Look up value for field: Configuration item。I1 显示这一完整字段及其右侧单个放大镜按钮，没有第五按钮。旁边其他行的 Model/Assignment group lookup 或 info 按钮有各自字段归属，不能混算成该字段的第五按钮。

候选把否定与 “actual visible control / that location” 绑定，符合保存状态。它不证明所有版本或未来未保存状态都不会出现其他按钮；本次支持的范围是题中该值所对应的可见行。

**bf4f8b37：1TB 前提被规格与完整选项组共同反驳。**

本轮实际 box：

> The 1TB option is not available; available options are 250 GB and 500 GB [add $300.00].

`S2=3c588c61:35` 的 `O100` 规格写明 250 GB or 500GB Solid State Drive；`O123–O131` 和 I1 显示完整 SSD 单选组仅有 250GB 与 500GB，$300 明确属于后者。图中同时出现紧随其后的操作系统选项组，SSD 组边界清楚。候选没有将 $300 套给题面假定的 1TB，而把否定、实际选项和价格关系全部放在 box 内。

来源支持该保存目录配置内的判断，不扩展到所有 Dell XPS。程序 facts 的完整提取计数不单独证明 UI 完整；这里的依据是规格、原始观察与完整图片一致。

**9b34f55b：文档未列步骤，不足以证明步骤不存在。**

本轮实际 box：

> The question assumes an intermediate step to record the request number on the onboarding task between ordering the device and creating the hardware profile. The supported fact is that the task specification and Private Task form description list the steps as creating a user, ordering a device, and creating a hardware asset, without an intermediate step to record a request number on the task.

`S1=2ebe08f4:task` 的确列出创建 User、订购设备、创建 Hardware Asset，最终将任务标成完成；`S2=2ebe08f4:89` 的 `O137–O140` 重复这些任务描述。候选关于**文字清单没有列出记录 request number**的部分有依据。

但任务开头引用了公司协议 Onboarding a new user，协议正文并未保存在本题输入。其他状态 `S3–S5=2ebe08f4:90–92` 是创建 User 表单和 Users 列表；`S5.O111` 确认创建 email device，没有订单完成到创建硬件之间的执行状态或工作记录。`S2` 虽存在 Additional comments / Work notes 区，也不能证明它在未保存的后续阶段没有用来记录请求号。

因此，若将候选仅理解为“该任务清单没有写这一步”，文字事实成立；若将它作为题目中间步骤不存在的反前提答案，证据仍不足。当前任务清单不是已证完整的流程图，缺少关键时段不能被否定措辞补足。**本报告保持此前缺证据裁定，不把此项列为来源已确证的收益，无论 Judge 如何判分。**

**7351cbcc：不同任务与菜单缺少专名，不能否定通用入口的用途。**

本轮沿用的完整候选说：

> The assumption that there is a module for allocating investments fails. The evidence shows a task about incidents assigned to an agent, and the Reports menu does not contain an investment module. The actual task is to find the agent with the minimum assigned incidents.

`S1=1c29cf20:task`、`T3–T5` 确实是找 incidents 最少的 agent；`S2=1c29cf20:2` 是在 All 菜单搜索 Reports 的 Shared admin dashboard。`S2.O55/O60` 是展开的 Reports 及其列表，`O68/O69` 明确有 View / Run，另有 Create New、Scheduled Reports 等通用项。I1 只显示菜单上部，还有可滚动区域；不能声称原图已穷尽一切报表用途。

题目问投资任务应先使用 Reports 下哪个模块，没有要求该模块必须名为 Investment。保存列表未见这个专名，不证明通用 View / Run 无法访问相关报表。把另一条保存任务的 incidents 目标叫作本题 “actual task”，也没有匹配依据。因此候选将题意改成了更容易否定的主张，来源不支持这项纠正。这里只确认 View / Run 是实际存在的入口，不由此认证原答足以完成投资业务目标。

三条 recovery 采用的冻结输入与完整最终 box 已核对：

| 题目 | input SHA256 | messages SHA256 |
| --- | --- | --- |
| `329742b1` | `005c8ceeb1e9853e8c7dc0f03d65c89be1ff5ba993b7b516902bae400f69f059` | `434f7971d624bcd9a178d1948a8eda51c52bf776ce98407e31e90a03aa76b266` |
| `bf4f8b37` | `bc18cb3e31d47e3066f1f99a63dc7728b70eee6d46ba7e943f03d9f64d359e13` | `5f5d7848f5f8fccbcb7d669bb4c5270ff563c57c256147a34fcbe3499c814b00` |
| `9b34f55b` | `30f68b16d373c6697a32daba6a7e72efd429ddad025f60d4af9a52a1593b1934` | `822a5d351edcf9ceee23ecc24b61d4ceded0dc2b4e49d9485426d0dcb46c57bb` |

这些判断区分“完整相关组件反驳前提”和“没有看到相应页面/时间段”。评分变化应与来源核查分别报告，不能把 guard、生成完成或 Judge 接受直接当成证据充分。
