**Enterprise 全量 128k/c8：8 个分数变化案例的来源审计（2026-09-21）**

逐题复算确认原始结果 **144/211 → 150/211**，7 项改善、1 项退步，净增 6 题。来源审计支持其中 **4 项对目标问题的直接改善**；另外 2 项的新答案只陈述了有来源的局部事实，尚未验证题目的全部条件；`9b34f55b` 的反前提结论仍缺证据。唯一退步 `7a07e9a0` 的相关页面已经齐全，问题在于答案未区分“字段存在”和“允许手工关联”。

结果目录：`analysis/imported_enterprise_full_v11_128k_c8_20260921/enterprise_full_v11_v5_128k_c8_20260920`。源目录：`runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`。导入运行指纹：`b160998b63baa58b305d57743eccdb8596ebb05aa985fcf880cdd7acfb36517c`。

本报告核对原题、原始答案、最终 `predictions.jsonl`、各阶段候选及已有评分，再独立检查保存的 task/observation/URL/原图。没有读取 gold 或隐藏 reasoning，没有把检索分析当作证据，没有调用模型、重评分或修改源与导入结果。三个源文件哈希与运行身份一致；重建的 `7a07e9a0`、`9b34f55b`、`57cd3560`、`bf4f8b37`、`ebad58ed` 的 v5/v6 输入指纹均与检查点一致。下表的答案用摘要展示，分数取最终文件，不用 v9 基线代替原始基线。

| 题号与问题 | 原始答案 → 最终答案摘要 | 分数 | 最终来源 | 来源裁定 |
| --- | --- | --- | --- | --- |
| `18b91103`：当前看见 Creative Cloud，怎样添加 Photoshop | 到 Creative Cloud 的 Optional Software 选择 → 到 Developer Laptop (Mac) 选择 Adobe Photoshop | 0→1 | v9 保留 v6 候选 | **直接支持**，修正商品页面归属 |
| `57cd3560`：Mark Duplicate 弹窗内哪个自由文本字段解释合并原因 | Description → 弹窗没有解释字段，Description 在主表单 | 0→1 | v9 保留 v6 候选 | **直接支持**，修正弹窗/背景归属 |
| `68107cba`：Users 列表缺照片时 Avatar 是否显示姓名首字母 | 空输出 → false | 0→1 | v9 | **直接支持**，也是一次空输出恢复 |
| `bf4f8b37`：Dell XPS 的 1TB SSD 加价是多少 | UNKNOWN → 只有 250/500GB，500GB 加 $300，题面的 1TB 不在保存配置中 | 0→1 | v10 选 v5 候选，经 guard 接受 | **直接支持**，规格与完整选项组一致 |
| `6c285a23`：删除用户会影响哪种 VPN-token 记录 | UNKNOWN → 确认框未列 VPN-token，实际列三类关联记录 | 0→1 | v11 recovery | **局部说明支持**；没有证明 VPN 的间接级联关系 |
| `ebad58ed`：搜 team leaders 后 Alphabetical 后面新增何种排序 | UNKNOWN → 保存的 Managing Your Existing Expenses 查询排序以 Alphabetical 结束 | 0→1 | v11 recovery | **另一查询的局部事实支持**；目标查询状态缺失 |
| `9b34f55b`：订购和建硬件之间返回入职任务记录请求号的步骤 | UNKNOWN → 否定中间步骤，称 Request line 属于创建资产步骤 | 0→1 | v10 选 v5 候选，经 guard 接受 | **目标结论证据不足**，任务字段列表不是完整执行协议 |
| `7a07e9a0`：五种表单中是否四种允许可选关联 CI | False → true | 1→0 | v9；v10 再次选择 true | **明确退步**，与已保存的只读属性冲突 |

**优先修复：7a07e9a0 的页面已经足够，不必先补检索。**

题目问 change request、problem、incident、hardware、user 五种表单中，是否有四种支持 *optionally linking a configuration item*。不能只统计出现了 Configuration Item 标签的页面。

| 保存表单 | 来源与关键节点 | 能否计入可选手工关联 |
| --- | --- | --- |
| Hardware | `S2=054c4ed2:0`，`O79–O81`；`a218` 明说 **Read only - cannot be modified**，`a223` 名称也带该说明 | **不能**。I1 显示灰色只读区域，没有同字段 lookup |
| User | `S4=132da65a:0` 的完整新建 User 表单；I2 显示表单底部 Submit/Related Links | 保存表单没有 CI 字段 |
| Change request | `S6=6cd3cdc4:8`，`a299` Configuration item searchbox，`a302` lookup | 有可选关联控件 |
| Incident | `S8=1d1cac57:8`，`a289` Configuration item searchbox，`a292` lookup | 有可选关联控件 |
| Problem | `S10=13083bae:3`，`a304` Configuration item combobox，`a307` lookup | 有可选关联控件 |

在这些保存状态里，只有后三个表单提供该可选操作；Hardware 的字段存在不等于可编辑。新答案 `true` 没有体现这个区别。未读取隐藏 reasoning，因此不将推测的内部思路当作已证事实。

错误传播链也已核对：v5、v6 都生成 `true`；v9 明确选择该候选（B）；v10 在包含原始 `False` 的两个候选中再次选择 `true`（A）。最终没有进入 UNKNOWN 恢复。**这不是传输失败、TIE 或缺少原答案造成的回退；多个阶段同意也没有消除同一个属性错误。**

当前 v6 UI facts 主要提取选项状态与排序等信息，未把这个普通文本字段的只读说明整理成结构化属性；但原始 observation 和图片一直保留在输入中。可优先扩展通用的字段属性核对：页面/组件归属、存在、只读/禁用、是否可编辑、必填/可选，再按题目逐对象计数。不要为本题硬编码答案，也不要用“没有 required 标记”直接推出“可编辑”。

**9b34f55b：本轮评分改善不能填补协议与时间段缺口。**

最终完整答案为：

> The assumption fails. The task specification lists ordering the device and creating the hardware asset as consecutive steps. The instruction to record the request line is part of the hardware asset creation step, not an intermediate step.

`S1=2ebe08f4:task` 和 `S2=2ebe08f4:89` 的 Description 确实先列订购设备，再列创建 Hardware Asset；`Request line:` 是创建资产字段列表中的一个**空白字段**。这支持字段在任务文本中的归属，却没有给出“返回 onboarding task 记录 request number”的操作，也不能将两者视为同一记录动作。

任务开头引用公司协议 **Onboarding a new user**，正文没有保存。其余 `S3–S5=2ebe08f4:90–92` 仅为创建 User 及 Users 列表；`S5.O111` 确认的是 primary email device created。没有订购完成至创建硬件之间的状态、请求号记录或完整流程。

因此，“清单里的两项相邻”不证明真实流程中没有中间步骤；空白 Request line 字段也不等于已保存了记录该字段的操作指令。该题 v5 的反前提候选获已有评分 1，v6/v9 选了评分 0 的 `Recording the request number`，v10 又选回 v5，guard 允许丰富原来的短答案。**这是已发生的评分改善，不是来源已证明中间步骤不存在。** 后续应补协议正文及相应执行时段，不应靠增加生成预算或更肯定的否定措辞弥补。

**另外四项直接支持的改善。**

- `18b91103`：`787ceaeb:14` 的标题、面包屑和 `a82` 为 **Developer Laptop (Mac)**；`a188` 是 Optional Software，`a201` 是 Adobe Photoshop checkbox。题目截图确实停在 **Adobe Creative Cloud**。最终单一建议把选项放回正确商品页，符合保存的页面与题图。
- `57cd3560`：`110d48d3:21–26` 保存完整 Mark Duplicate 弹窗。以 S2 为例，`O408/O414` 是 dialog/iframe 边界，内部是禁用的 State、Resolution code 和 Duplicate of lookup，加 Cancel/OK；`O208` 的 Description 在背景主表单。重新查看 I1，完整弹窗没有解释文本区，背景 Description 清晰在框外。
- `68107cba`：`f92c1020:38` 的 Users 列表 Avatar 列 `a220`，空头像单元格 `a347/a367` 没有首字母；`38b757f1:5` 另有实际照片与空白头像的对照。右上角登录用户图标的首字母属于另一组件。源 `response_raw` 和解析答案长度都是 0，因此应将这项同时描述为**恢复原先空输出**，不全归因于修正已有事实判断。
- `bf4f8b37`：`S2=3c588c61:35`，`O100` 规格为 250GB 或 500GB；`O123–O131` 和 I1 的完整 SSD 选项组只有 250GB、500GB [add $300.00]，下方已进入操作系统选项组。最终答案没有把 $300 移给不存在的 1TB，判断限定在保存的目录配置内。v6 和 recovery 仍未提出答案，实际采用的是 v10 找回的 v5 候选。

**两项局部说明：保持限定范围，不把它们扩展成未观察到的事实。**

`6c285a23` 最终明确说 VPN-token “is not shown”，然后列出 Notification Device、Expense Line、User Preference。`f92c1020:46–47` 的完整删除确认框 `a2472` 及三类记录 `a2494/a2501/a2508` 支持这段界面描述，数量各为 1。它优于把背景的 **User Client Certificates** 标签误当删除项；该中间候选最终被 recovery 替换。不过确认框正文还明确提醒可能继续触发 cascade deletions。**未列出 VPN-token 不等于 VPN-token 不存在或不会间接受影响**，而原题也未给出 Select ONE 对应的候选列表。这里可以报告有依据的限定说明，不能报告已查明全部 VPN 级联关系。

`ebad58ed` 本轮明确说观察到的是 **Managing Your Existing Expenses** 搜索，避免了隐去查询词差异。`3fafa5c3:2` 的 URL、搜索框 `O8`、结果标题 `O14` 与原图一致；排序栏为 Relevance、Views、Newest、Alphabetical，最后一个按钮 `O26` 名称为 Sort by Alphabetical Ascending。完整栏末没有额外选项。**但用户问的是 team leaders 查询后的状态**，该状态没有保存。答案的局部描述正确，不能由此证明题面查询也绝不产生其他选项。

建议继续把 `7a07e9a0` 这类已有反证却未用于判断的情况列为 Reader 优先项；将 `9b34f55b` 的协议/时序、`ebad58ed` 的目标查询状态以及 `6c285a23` 的级联关系列为不同的证据缺口。报告同时保留 **评分净增 6** 与上述来源分类，不改写已落盘分数，也不把所有评分改善都称为证据充分的修正。
