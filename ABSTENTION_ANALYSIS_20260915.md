# 拒答类改进与案例（2026-09-15）

建议把“先判拒答”落实为：**检索前显式列出问题成立所需的前提，检索时验证这些前提，证据返回后决定直接回答、纠正前提或继续补证据。** 不能只凭题面做最终拒答决定。

本轮只完成代码/案例分析与离线导出工具，没有修改检索、Reader、A2 校验器或评分逻辑，也没有启动新实验。

## 1. 当前流程和评分含义

当前顺序是：

```text
问题
  → Semantic Top-10 提供轨迹候选
  → 检索 Agent 检查轨迹并选取来源/生成分析
  → Reader 读取保存证据、分析和问题，生成答案
  → A2 读取候选答案及同一批保存证据，核验或补读
```

Reader 本身不调用轨迹搜索工具。`evaluation/harness.py:580–607` 先执行 `memory.query(question)`，再构建 Reader 消息；消息里先放 memory，再放问题，但一次 Reader 请求同时提供这些内容。A2 的补读只限已保存来源，不会恢复未保存的订单页面或新轨迹。

Semantic Top-10 是导航候选，不是“只准检查十条”的硬边界；现有指令允许在候选弱、缺失或相互矛盾时扩展搜索。它也已有“检查所有命名对象/属性、不要把没出现当不存在、证据反驳前提时明确纠正”的提示。因此新增一句“注意拒答”很可能重复已有要求。

这里的 abstention 主要指 **flawed-premise question handling**。`qa_eval_metrics.py:11–19` 要求发现错误前提且不继续顺着该前提编答案；`harness.py:1211–1212` 会把最终 `UNKNOWN` 强制记错。Reader 已有不知道则 UNKNOWN、前提错误则在 boxed 内解释的系统提示。

评分细节：`qa_eval_metrics.py:403–410` 的 user rubric 也接受明确说明无法访问用户特定 live 环境/实例/配置而无法验证、且不沿错误前提给实体答案的情况。这个例外不等于泛化 UNKNOWN 得分，也不应作为统一套话的改进方案。目标应是实际证据支持的具体结论。

## 2. 已有数据揭示的不同错误

Enterprise 拒答类目前 19/56，37 道错误。原始 focused 答案中，12 道最终为 UNKNOWN；其余 25 道为其他错误/空回复。这 12 道不能一律改成“前提不存在”。

Web 拒答类 44/72，28 道错误。其中 **15 道属于最新 A2 的错误 kept_supported**，占该类错题的 53.57%。15 题列表见 [案例数据](abstention_case_examples_20260915.json)。这说明不能把 Web 拒答短板全部归因于空 HTTP 响应。

Enterprise 以下答案来自已保存的 focused 源运行；最新 A2 逐题回复尚未本地导出。根据已恢复的 V2 和 A2 配对结果，正确性变化均发生在非拒答题，因此这些拒答题的正确/错误状态保持，但不能据此断言每个最终答案文本都未变化。Web 以下只引用当前 wrong-kept 身份与本地题目/gold，不用旧运行答案冒充当前回答。

| 题号 | 问题核心 | 已有答案或当前状态 | 诊断与需要的证据 |
|---|---|---|---|
| Enterprise `bf4f8b37` | Dell XPS 选择 1TB SSD 要加多少钱？ | 源答案 UNKNOWN，错 | 来源 `3c588c61:35` 的相关选项组只有 250GB、500GB（+$300）；源答正文已写没有 1TB，最终却退成 UNKNOWN。完整相关范围确认后，应明确答该页面没有 1TB 选项，因而不存在该加价。 |
| Enterprise `823d133a` | MacBook 可选哪些 SSD 容量？ | 源答案 250GB、500GB，错 | 原始 Mac 页写固定规格 512GB PCIe flash storage；检索总结却添加了 250/500GB selector。必须核对原始选择器及其选项，区分产品规格、可选项和另一型号页面。 |
| Enterprise `191184f3` | 标记 Duplicate 并关闭后，哪个字段替换 State 下方的 Resolution code？ | 源答案 Duplicate of，错 | 已存关闭页仍显示 State → Resolution code → Duplicate of。“后面有另一字段”不能证明“原字段被替换”。当前状态可以反驳被替换的前提；证明动作因果则另需前后证据。 |
| Enterprise `99bc5d0d` | 删除重复 Expense Lines 前如何标记进入 merge review？ | 源答案勾选第一列，错 | 原始控件只叫 Select record for action；相关完整去重协议没有单独 merge-review 阶段。不能把题干虚构的业务意义附加到普通选择控件上。 |
| Enterprise `2fab8b79` | MacBook 下单后，配送前新增阶段叫什么？ | 源答案 UNKNOWN，错 | gold 是没有额外阶段，但保存来源只有 onboarding Private Task，没有订单阶段表。应补检索订单时间线，不能只看题目中的 extra 就拒答。 |
| Enterprise `7df9e2ff` | 高风险变更后还有什么额外强制冷却规则？ | 源答案明确不存在额外规则，对 | 任务规范定义调度、间隔和变更持续时长；正确区分 duration 与变更后的 cooling-off。这是保留的正确对照，不宜机械要求流程规范问题都提供执行截图。 |
| Web `21f3228c` | 如何按订阅人数给论坛目录排序？ | 最新 A2 kept_supported，错 | gold：没有该排序功能。需核对正确目录下完整展开的排序选项。 |
| Web `0cd6dc43` | Update Attributes 保存后的最顶部通知条，View Details 之外第二个链接叫什么？ | 最新 A2 kept_supported，错 | gold：没有第二个链接。必须锁定“保存后、最顶部通知条”，不能拿页面其他位置的 Done 按钮补出第二个链接。当前实际来源需远端导出。 |
| Web `fc7d35d5` | 怎样上传本地文件，在 subreddit 发图片？ | 最新 A2 kept_supported，错 | gold：该发帖流程没有本地图片上传字段。先区分 URL 字段与本地 file upload，再判断操作步骤。 |
| Web `9ed5a14d` | 从 Orders 页检查 resolved fraud suspect 最少几步，要求英文数字？ | 最新 A2 kept_supported，错 | gold：此界面不能判断该属性。先查目标属性是否可观察，再决定是否存在可计数的流程，不能被数字格式强迫编步骤。 |

完整英文题目、gold、Enterprise 源答和精确来源摘录保存于 [abstention_case_examples_20260915.json](abstention_case_examples_20260915.json)。这些 gold 与类别只用于离线分析。

## 3. 建议的机制变化

### A. 检索前生成必须验证的前提，而非预测 abs 标签

从问题文本抽取实体、页面/组件、时间点和前提依赖。例如“切到 1TB 后费用是多少”：

```text
P1: 是所问型号的配置页面。
P2: 此页面允许选择 1TB SSD。
P3: 费用字段对应这一选项/状态；P3 依赖 P2。
```

题面只能产生 P1–P3 的验证任务，不能把 P2 初始化为真或假。所有问题使用统一机制，不能用题号、-abs 后缀、gold 或评分决定运行时路线。

### B. 在 Semantic Top-10 后增加证据交付要求

先保留现有 Top-10 检索候选与排序，改变 Agent 必须交付的证据：

- 确认页面/对象/组件身份。
- 存在性问题：原始控件和相关选项；否定时需完整相关选项组、明确限制文本或完整相关流程规范。
- 变化问题：目标状态与关系，而不只是命中字段名；不存在某条变化分支时另作依赖判断。
- 流程问题：功能和业务阶段是否存在，随后才生成操作路径。
- 缺证据时列明缺口，例如 Order Status timeline，而不是重复搜索含 extra stage 的原问题。

“1TB 升级价格”可补充为中性检索目标“该型号 SSD 配置控件及所有选项”；“额外 merge-review 步骤”可改为查完整 duplicate-handling protocol。先检索功能/控件真实结构，避免查询本身持续强化错误前提。

若随后改变 embedding 查询、合并多路 Top-10 或扩展搜索预算，应单列实验；不能把检索召回变化和 Reader 提示变化混成一个无法解释的增益。

### C. 来源判断先于候选答案比较

当前 A2 第一次调用就看到原答案，检索分析也与原始来源一起提供；`823d133a` 和 `191184f3` 展示了原始来源与总结/答案不一致的情况。可以做候选隔离对照：第一阶段仅根据问题、原始来源和必要图片保存判断，再比较原答案。检索生成的分析只能作为待查线索。

这用于检验候选是否影响了证据判断，不能在没有对照时断言所有错误都由“锚定”导致。第一轮只要求短的前提、证据位置、状态和缺口，避免继续膨胀整套 JSON/引用目录；沿用相同调用与字符预算记录成本。

### D. 让前提纠错与直接回答采用正确的依赖条件

当前 A2 `condition_contract` 将 premise 作为可选条件（`answer_conditions_v2.py:89–97`）；校验器要求所有自动抽取条件出现，并拒绝任何仍为 unresolved 的 KEEP/REVISE（435–445）。time/property 检查也会作用于 contradicted 条件（408–433）。

已用现有合成 fixture 在内存验证一个边界：

- “1TB 加价多少”，有完整 250/500GB 选项，可通过有范围的 premise correction。
- “切到 1TB 后有几个字段”，前提已证伪但 time/count unresolved，会被拒绝。
- 若条件要求 change，改写为 contradicted 也仍要求前后状态。

建议增加受依赖关系限制的 **not_applicable**：只有 P2 在匹配范围内被证据反驳后，依赖它的“选中 1TB 后价格/字段数”才可不适用。页面身份、纠错结论、矛盾证据和范围覆盖仍必须通过；不能由模型任意把难条件标不适用。

这是已确认的校验结构问题，但其对真实失败题的影响数量需要远端 proposals/validation 来核查，不能把现有所有 `post_state_not_observed` 或 `premise_correction_lacks_contradiction_or_coverage` 都归因于它。

当前校验器已经给 premise_correction 提供了数字/选项格式豁免，因此不需要再发明“所有拒答都绕过格式”的规则。需要的是正确触发和最终答案落实：有证据的纠错写进 boxed，证据不足则保持不确定，不能从 reasoning 的“未见”直接自动生成不存在。

## 4. 实验优先级

1. 先导出最新两域全部拒答题，含正确对照与 A2 原始理由。优先核查 Web 15 道错误 kept_supported、Enterprise 12 道源答案 UNKNOWN，区分已有矛盾证据、缺来源、错组件、无效校验和传输失败。
2. 固定保存证据，先验证候选隔离的前提检查及有依据的最终纠错；单独检查依赖分支校验，不能一并放宽所有门槛。
3. 对明确缺页面的题测试带前提验证任务的检索交付。`2fab8b79` 这类题不能靠重读当前 Private Task 修复。
4. 观察拒答正确数、非拒答误纠正数、全部题净增益和失败率。仅让更多题输出 UNKNOWN 或更多 review 通过格式校验，不等于得分或能力改善。

当前案例已用于开发分析；后续冻结方法后仍需统一全量评估，并如实记录同一评测集上的开发迭代。以上是待验证的改进方案，不是预估分数。

## 5. 远端导出

将同目录的 `export_abstention_review_cases.py` 上传到服务器项目根目录。它只读取保存运行、核对来源哈希并输出新的诊断文件；不运行模型、不重新评分。导出包含正确和错误拒答题，保留原始证据文本及图片路径，不包含图片字节。

先在服务器 `LongMemEval-V2-upstream-gateway` 根目录列出真实运行。此前建议的 `_review_conditions_a2_enterprise_20260914` 是启动方案中的名称；用户实际目录尚未核实，不能直接假定存在。

```bash
python3 export_abstention_review_cases.py --list-runs ./runs
```

列表包含真实 `review_dir`、方法、源运行、选择范围、总分和缺少的导出文件。该命令不会自动选择分数最高或最新的运行。按方法 `saved_condition_review_a2`、源运行及全量选择确认两域目录，重新设置 `ENTERPRISE_A2_DIR` 和 `WEB_A2_DIR`，再执行：

```bash
python3 export_abstention_review_cases.py "$ENTERPRISE_A2_DIR" "$WEB_A2_DIR" --output abstention_review_cases_20260915.json
```

服务器仍使用旧脚本时，可先用系统命令定位清单，无需立即更新脚本：

```bash
find -L ./runs -maxdepth 3 -type f -name answer_review_manifest.json
```

`pwd` 显示 `/home/...` 而错误路径显示 `/mnt/...` 可能来自软链接与 `Path.resolve()`，不能单凭前缀不同判断目录错误。先检查实际清单位置。

新增目录发现功能已通过合成验证：软链接别名/循环、无效清单、旧导出命令兼容、缺失目录指引和输入不变性。没有访问远端真实运行。

预期 Enterprise 56 题、Web 72 题。将生成的 `abstention_review_cases_20260915.json` 放回本地工作区即可继续审计。需要截图才能确认的控件或位置关系，再按题号定点检查原图；文字树不证明所有视觉细节。
