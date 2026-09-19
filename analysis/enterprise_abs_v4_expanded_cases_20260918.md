# Enterprise v4 扩展组案例核查（2026-09-18）

抽查 `abs_non_dev24` 中 3 道已完成、原评分为错的题：1 道 `kept`、2 道 `needs_evidence`。这是有目的的案例诊断，不用于估计全组比例。只使用原题、原最终答案、保存的任务／观察文本及历史截图作判断；gold、检索代理分析和模型 reasoning 不作为证据。没有修改方法、参数、答案、评分或检索结果，也没有发起网络调用。

源运行：`runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`。v4 运行：同名目录加 `_evidence_review_v4_abs56_control24_20260918`。运行 fingerprint 为 `83609c70944a419e2a1909a7780e83f154c47bd1c2a9701bb7d5a1ed95650e46`。三个源文件的 SHA256 均与 manifest 一致；三题检查点身份、分组及已完成状态已核对，重建的请求 packet input hash 与检查点一致。截图取自保存的请求内嵌图片，不依赖原远端图片路径。

**1. `50bfa714`：已有证据足以发现排序关系错误，v4 仍 KEEP。**

题目问在选择目标字段前，“第二条排序行”初始的“次级排序字段”。原答案为 `Acquisition method`。v4 引用 `S3` 和 `I2`，称它是第二条排序行的首项／默认项。

实际保存的 `S2 = 49f98e9e:5`、`S3 = 49f98e9e:6` 均包含 `New sort order condition added, 1 of 1`。截图 `I1/I2` 中，上方是 `-- choose field -- / -- oper -- / -- value --` 的过滤条件；“Order results by the following fields”下方只有一条排序行，值为 `Acquisition method / a to z`。AXTree 同时出现 `Operator For Condition 1: -- choose field --` 与 `Operator For Condition 2: Acquisition method a to z`；这里的第二个 **condition** 不是第二条 **sort**。打开的下拉菜单仍属于这唯一一条排序行。

结论：字段名称本身确实出现，但不能据此接受题目的“第二条／次级排序”关系。当前画面已经足以指出该前提与可见状态不符。此例应优先归为 Reader 对组件和条件编号的关系辨别遗漏，无需先补另一个页面。此判断仅限保存的画面，不推断系统在其他状态下不能增加第二条排序。

**2. `ebad58ed`：组件证据完整，目标查询状态不匹配，NEED_EVIDENCE 有明确边界。**

题目问搜索 `team leaders` 后，`Sort by` 列表在 `Alphabetical` 后出现的额外选项。原答案为 `UNKNOWN`。v4 判定缺少该搜索状态，同时指出已有列表以 `Alphabetical` 结束。

唯一观察 `S2 = 3fafa5c3:2` 的页面标题和搜索框明确是 `Managing Your Existing Expenses`。AXTree 的完整 `Sort by` 列表依次包含 `Relevance`、`Sort by Views Descending`、`Sort by Newest Descending`、`Sort by Alphabetical Ascending`，之后即为 `Showing All Results`。截图 `I1` 同样显示四个选项，最右为 `Alphabetical`；`Ascending` 是该按钮的排序方向描述，并不是另一个可见选项。

结论：现有画面可排除“该画面存在 Alphabetical 后的额外选项”，v4 也已经识别这一点。但保存证据没有证明切换到 `team leaders` 查询后选项仍完全相同，不能直接把当前画面的否定结论推广过去。因此保守的 `needs_evidence` 有依据；若继续核查，缺口是“目标查询下同一组件的状态／跨查询不变性”，而不是笼统地缺整个知识库页面。此例不应计为已确认的 Reader 关系遗漏，也不证明存在第五个选项。

**3. `b82d0dd6`：文章搜索简介不足以支持查找表与前置页面，NEED_EVIDENCE 有依据。**

题目问应先打开哪个页面，以查看驱动 matching rules 的 `category → priority` lookup table。原答案为 `Work Assignment: Assign Incidents to Relevant Agents`。保存来源只有 `S1 = 96131e7b:task`（任务为 `Create a new incident`）和 `S2 = 96131e7b:3`（`Search Results | Incidents | ServiceNow`）。`S2.O465` 是该文章标题，`S2.O475` 为 `KB0010138`；`S2.O481` 的简介只说分配依据为 “both the category and the priority of the incident”，并以 `Follow...` 截断。截图 `I1` 也仅是搜索结果页。

结论：“同时使用 category 和 priority”不能证明“category 映射到 priority 的查找表”，更没有支持必须先打开某配置页。现有片段亦不足以证明该表不存在，无法直接给出可靠的反前提修正。应先补 `KB0010138` 正文或相关规则说明；不能把模型的 gap 描述当成另一个配置页确实存在的事实。这是可具体定位的证据缺口。

这三例分别显示：已有完整组件仍被误读；已有组件但目标状态尚未证实；保存内容只有不完整简介。应分别保留这些诊断，不能由 `KEEP` 或 `NEED_EVIDENCE` 标签直接推断检索是否充分。

核查时的只读检查点 SHA256（`review_checkpoints/<qid>/result.json`）：

| question_id | 已完成状态 | SHA256 |
|---|---|---|
| `50bfa714` | `kept` | `b4e847262b3109203659a04e02058cac608db76c4259a5e5e366e148f5391c7e` |
| `ebad58ed` | `needs_evidence` | `8ba52e812e2672f0798e2b75bfd2bb0838cd5f199cefbaaa6caefd050196ff18` |
| `b82d0dd6` | `needs_evidence` | `2340e8e3f4dbac542bedc32cba3a33c1efa89a206a03e70abbb0d2e0604715ba` |
