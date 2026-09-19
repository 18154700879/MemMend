# Evidence Slicing 实验结果与下一步（0904）

## 1. 实验目的

本轮在现有 trajectory Top-10 之后增加第二阶段 state-level evidence slicing：

```text
whole-trajectory semantic / label-aware Top-10
    ↓
仅在选中 trajectory 内构造 radius-N state windows
    ↓
使用 question text-only embedding 对 windows 排序
    ↓
输出精确 state slices，作为 Retrieval Agent 的导航提示
    ↓
Agent 检查原始 states，并自行生成最终 trajectory_spans
    ↓
Reader 展开 Agent 选择的 spans 后回答
```

默认切片配置：

```text
trajectory Top-K:             10
slice radius:                  1
slice global Top-K:           12
slices per trajectory:         3
max slice document chars:   6000
```

当前 slices 只是 advisory navigation hints，不直接作为 Reader evidence。完整 `trajectories/` 始终可访问；切片生成或 embedding 失败时回退到 trajectory candidates，不改变最终 `trajectory_spans` schema。

### 数据泄漏边界

切片查询只使用 question text，不使用：

- gold answer 或 answer-bearing annotation；
- question ID；
- `question_type`、category 或 evaluator 名称；
- 历史得分或人工 question→trajectory 映射；
- 图片文件名中的隐式路由信息。

切片文档包含 trajectory goal、canonical state position、局部 URL、到达状态的 action 和 AXTree text；不包含 outcome、thoughts、截图路径、存储的 `state_index`、完整 action history 或评测元数据。

---

## 2. 总体结果

对照为选择性修复后的 Semantic Top-10；Evidence slicing 使用当前合并结果，其中 Web 已合并 29 道 timeout 题的选择性补跑。

| Domain | Semantic Top-10（无 slicing） | Evidence slicing | 正确数变化 | 准确率变化 |
|---|---:|---:|---:|---:|
| Enterprise | 146/211（69.2%） | 145/211（68.7%） | -1 | -0.5 pp |
| Web | 186/240（77.5%） | 184/240（76.7%） | -2 | -0.8 pp |
| **Combined** | **332/451（73.6%）** | **329/451（72.9%）** | **-3** | **-0.7 pp** |

Evidence slicing 没有提升总体得分，Combined 比选择性修复后的 Semantic Top-10 少答对 3 题。

### 重要比较限制

这不是严格的单变量 A/B：

1. Semantic Top-10 的 Enterprise 结果包含 6 道 Reader 选择性修复，并混用了 Reader 2/3；
2. Semantic Top-10 的 Web 结果包含 4 道 UNKNOWN Reader-only 选择性重采样；
3. Evidence slicing 的 Web 结果合并了 29 道 Retrieval timeout 题的选择性补跑；
4. slicing 运行采用了不同的 timeout、outer-attempt、HTTP retry 和并发策略；
5. 当前 slicing 结果仍有大量最终 Retrieval timeout。

因此，这些数字适合分析系统瓶颈和下一步方向，但不能证明 slicing 本身产生了统计显著的准确率退化。

---

## 3. Evidence slicing 各 Category 结果

| Category | Enterprise | Web | Combined |
|---|---:|---:|---:|
| static | 65/74（87.8%），U=1 | 53/60（88.3%），U=0 | 118/134（88.1%），U=1 |
| dynamic | 31/35（88.6%），U=1 | 44/51（86.3%），U=0 | 75/86（87.2%），U=1 |
| procedure | 23/32（71.9%），U=6 | 36/42（85.7%），U=2 | 59/74（79.7%），U=8 |
| gotchas | 7/14（50.0%），U=0 | 9/15（60.0%），U=0 | 16/29（55.2%），U=0 |
| static-abs | 11/24（45.8%），U=4 | 23/31（74.2%），U=2 | 34/55（61.8%），U=6 |
| dynamic-abs | 5/20（25.0%），U=3 | 9/21（42.9%），U=1 | 14/41（34.1%），U=4 |
| procedure-abs | 3/12（25.0%），U=5 | 10/20（50.0%），U=2 | 13/32（40.6%），U=7 |
| **Overall** | **145/211（68.7%），U=20** | **184/240（76.7%），U=7** | **329/451（72.9%），U=27** |

Enterprise 的主要短板仍然集中在 premise-sensitive 类别：

```text
static-abs:       11/24 = 45.8%
dynamic-abs:       5/20 = 25.0%
procedure-abs:     3/12 = 25.0%
Enterprise abs:   19/56 = 33.9%
```

相比之下，Enterprise 的普通 `static` 和 `dynamic` 均接近 88%，说明当前主要问题不是普遍性的事实读取失败，而是反证、状态未发生以及错误流程前提的识别与表达。

---

## 4. Free-form 对比

按 evaluator 类型，Free-form 包括：

```text
llm_abstention_checker
llm_gotchas_checker
```

| Domain | Semantic Top-10 | Evidence slicing | 变化 |
|---|---:|---:|---:|
| Enterprise | 24/70（34.3%） | 26/70（37.1%） | +2，+2.9 pp |
| Web | 52/86（60.5%） | 50/86（58.1%） | -2，-2.3 pp |
| **Combined** | **76/156（48.7%）** | **76/156（48.7%）** | **0** |

Evidence slicing 只改变了 Free-form 正确题在两个 domain 之间的分布，Combined Free-form 没有净提升。

总分少掉的 3 题来自 Multiple-choice/Short-answer，而不是 Free-form：

```text
Semantic Top-10 Combined: 332 - 76 = 256 个非 Free-form 正确
Evidence slicing Combined: 329 - 76 = 253 个非 Free-form 正确
变化: -3
```

---

## 5. Abstention 与 Gotchas 对比

### 5.1 三类 abstention 合计

| Domain | Semantic Top-10 | Evidence slicing | 正确数变化 | 准确率变化 |
|---|---:|---:|---:|---:|
| Enterprise | 19/56（33.9%） | 19/56（33.9%） | 0 | 0.0 pp |
| Web | 44/72（61.1%） | 42/72（58.3%） | -2 | -2.8 pp |
| **Combined** | **63/128（49.2%）** | **61/128（47.7%）** | **-2** | **-1.6 pp** |

因此，当前 slicing 没有改善 Combined abstention，反而净少答对 2 题。Enterprise abs 总正确数完全不变，仍为 `19/56`。

### 5.2 Web abstention 精确拆分

| Category | Semantic Top-10 | Evidence slicing | 变化 |
|---|---:|---:|---:|
| static-abs | 21/31（67.7%） | 23/31（74.2%） | +2，+6.5 pp |
| dynamic-abs | 9/21（42.9%） | 9/21（42.9%） | 0 |
| procedure-abs | 14/20（70.0%） | 10/20（50.0%） | -4，-20.0 pp |
| **Web abs 合计** | **44/72（61.1%）** | **42/72（58.3%）** | **-2，-2.8 pp** |

Web 并不是所有 abstention 类别都下降：`static-abs` 增加 2 题，但 `procedure-abs` 减少 4 题，最终净下降 2 题。固定 radius-1 window 可能较适合单状态存在性判断，但不足以覆盖 procedure-abs 所需的较长步骤链、缺失步骤或错误顺序。

### 5.3 Enterprise abstention 子类别

Evidence slicing 的 Enterprise 子类别为：

```text
static-abs:       11/24 = 45.8%
dynamic-abs:       5/20 = 25.0%
procedure-abs:     3/12 = 25.0%
合计:             19/56 = 33.9%
```

Semantic Top-10 的可靠存档只保留了修复后 abstention 合计 `19/56`，未保存三个子类别的精确拆分。因此不能用 Top-18 的类别数字代替 Semantic Top-10。可以确定的是：Enterprise 三类 abs 的总正确数没有变化，子类别内部即使发生翻转也相互抵消了。

### 5.4 Gotchas

| Domain | Semantic Top-10 | Evidence slicing | 变化 |
|---|---:|---:|---:|
| Enterprise | 5/14（35.7%） | 7/14（50.0%） | +2 |
| Web | 9/15（60.0%） | 9/15（60.0%） | 0 |
| **Combined** | **14/29（48.3%）** | **16/29（55.2%）** | **+2** |

按 category 口径，Free-form 内部变化正好抵消：

```text
abs:       63/128 → 61/128  (-2)
gotchas:   14/29  → 16/29   (+2)
合计:      77/157 → 77/157  (0)
```

这里的 category 合计是 157 题，而 evaluator-based Free-form 是 156 题，因为 Web 的 15 道 gotchas 中有 1 道使用的 evaluator 不属于 `llm_gotchas_checker`。因此两种口径的绝对数相差 1，但“Free-form 总体没有净提升”的结论一致。

---

## 6. Timeout 与运行效率

Evidence slicing 初始运行出现了较严重的 Retrieval timeout：

| Domain | 初始 slicing 最终 timeout | 选择性补跑后仍 unresolved |
|---|---:|---:|
| Enterprise | 36/211 | 36/211（补跑未完成） |
| Web | 29/240 | 16/240 |
| **Combined** | **65/451** | **52/451** |

Web Semantic Top-10 曾确认有 6 道 Retrieval 完全超时；Evidence slicing 初始增加到 29 道，选择性补跑后仍有 16 道。Enterprise slicing 有 36 道最终 timeout；现有报告没有保存可直接配对的 Semantic Top-10 Enterprise 最终 timeout 精确计数，因此不在此虚构具体增量，但从本轮运行日志和最终失败量看，slicing 没有降低 Retrieval 尾延迟。

超时策略也构成混杂因素：最初由 `1200 秒 × 3 outer attempts` 改为 `1800 秒 × 1 outer attempt` 后，最终失败明显增多。后续选择性补跑改用：

```text
1200 秒 / outer attempt
2 次总 outer attempts
1 次 HTTP retry / request
5 个 prompt workers
```

这一配置修复了部分 Web 问题，但仍未消除长尾。更长的单次 timeout 并不会纠正 Agent 的错误探索路径；多个独立 outer attempts 反而能提供干净上下文和新的请求序列。

---

## 7. 为什么当前 Evidence Slicing 没有转化为收益

当前实验现象可以概括为：

```text
精确 slices 已生成
      ↓
它们只作为 Agent 的导航提示
      ↓
Agent 工作量没有真正下降
      ↓
Agent 仍需检查原始轨迹并自行选择最终 spans
      ↓
过度探索、错误 span 选择和长请求仍然存在
      ↓
timeout 反而增加
      ↓
Combined abs 没有提升
```

虽然 state-level ranking 将候选位置缩小到了局部窗口，但当前数据流没有保证高分 slice 会进入 Reader context。Retrieval Agent 仍可能：

- 忽略高分 slice；
- 在完整 trajectory 中继续过度探索；
- 选择比 slice 更宽且噪声更大的 span；
- 没有同时保留关键的 before/action/after 状态；
- 将负向观察压缩成不足以否定前提的模糊描述；
- 在完成 `memory_module_output.json` 前 timeout，使 Reader 得到空 memory。

因此，本轮实际增加的是“Agent 可查看的导航目标”，而不是“Reader 最终得到的精确证据”。这解释了为什么生成了精确 slices，却没有复现论文 oracle slices 的大幅收益。

论文中的 oracle 结果显示，完整 oracle trajectories 与精确 oracle slices + notes 之间存在很大差距：

```text
Qwen3.5-9B:   59.6% → 82.5%
GPT-5.4-mini: 65.3% → 86.3%
```

它支持的结论是：命中正确 trajectory 仍不足够，回答阶段需要更精确、紧凑且可追溯的局部证据。但论文使用的是 oracle slices/notes；本轮自动 slice ranking 不能直接等同于论文 oracle 设置。

---

## 8. 下一步：Reader-facing Precise Evidence Packing

建议将下一阶段称为：

> **Reader-facing Precise Evidence Packing（面向 Reader 的精确证据包）**

也可归入更通用的 `evidence-grounded context construction`、`evidence packing` 或 `retrieve–rerank–pack–read`。

数据流改为：

```text
Question
    ↓
trajectory Top-10
    ↓
自动检索 precise state slices
    ↓
去重、排序并构造带 provenance 的 evidence packet
    ↓
Reader 直接判断 SUPPORTED / CONTRADICTED / INSUFFICIENT
    ↓
生成最终 boxed answer
```

与当前路径的关键区别是：

```text
当前：slices → Agent 导航 → Agent-selected spans → Reader
下一步：slices → deterministic evidence packet → Reader
```

这可以真正利用 slicing 的压缩价值：减少 Agent 工具调用和上下文积累，并避免在已经找到局部证据后再次让无界 coding agent 浏览完整轨迹。

### 8.1 Packet 的基本内容

每个 evidence item 应保留：

```text
trajectory_id
canonical start/end state positions
trajectory goal
before-state relevant text
local action
resulting/after-state relevant text
local URL
retrieval score
```

示例：

```text
[EVIDENCE ITEM 1]
Source: trajectory abc123, canonical states 12–14
Goal: Update the incident assignment

State 12 — before action
URL: ...
Relevant page text:
State: In Progress

Action
Click Save

State 14 — after action
URL: ...
Relevant page text:
State: In Progress

Observed comparison
- Before: In Progress
- After:  In Progress
- The claimed transition to Resolved is not visible in this slice.
```

最后一句应是可由原始状态直接重算的观察，不应读取 gold answer 后直接写成“问题前提错误”。最终是否构成充分反证仍由 Reader 判断。

### 8.2 面向 abs 的 Reader 决策协议

Reader 应先执行显式三分类：

```text
SUPPORTED
CONTRADICTED
INSUFFICIENT
```

规则：

1. `CONTRADICTED`：指出具体哪个实体、动作、状态转换或步骤与证据冲突；
2. `INSUFFICIENT`：只有 packet 既不能支持也不能否定前提时才输出 UNKNOWN；
3. 不得仅因目标结果未出现就机械判为前提错误；
4. 不得只输出 `UNKNOWN` 代替 premise rejection；
5. 最终答案仍按 benchmark 要求写入 `\boxed{}`。

这与 abstention Judge 的标准一致：单纯 `\boxed{UNKNOWN}` 得 0 分，必须明确说明问题前提哪里不成立。

### 8.3 不同 abs 类别的 packet 粒度

#### static-abs

通常适合单状态或相邻状态：

```text
对象/字段/按钮是否存在
页面实际显示了什么
```

#### dynamic-abs

必须成组保留：

```text
before state → attempted action → after state
```

仅提供 after state 无法证明“没有变化”，仅提供 action 也不能证明结果是否发生。

#### procedure-abs

固定 radius-1 可能不足。应优先构造事件中心的可变长度 slice：

```text
precondition state
→ attempted step
→ resulting state/error
→ next available control or blocked continuation
```

这能覆盖步骤不存在、顺序错误、中途失败以及后续步骤不可执行。Web `procedure-abs` 从 `14/20` 降至 `10/20`，正是需要重点验证的类别。

---

## 9. 推荐的安全落地方式

第一版不建议立即删除 Agent 路径，而应保留 fail-open 双通道：

```text
                    ┌→ precise slices → direct evidence packet ┐
Question → Top-10 ──┤                                         ├→ Reader
                    └→ Agent-selected spans（fallback）────────┘
```

推荐规则：

1. slicing 成功且满足最低证据条件时，Reader 优先读取 direct packet；
2. slice embedding/count mismatch、候选为空或证据分数过低时，回退现有 Agent；
3. 两种证据同时存在时分区呈现，不能混成无来源长上下文；
4. 保留完整 haystack 供 Agent fallback，但 direct path 不必启动 Agent；
5. packet 设独立的 item 数量、每项字符数和总 token 上限；
6. 所有来源使用 canonical state positions，保持可审计性；
7. 不把标签、启发式关系或自动摘要当作已证实答案。

---

## 10. 最小验证实验

先只运行 Enterprise 的 56 道 abs，避免再次对 451 题进行高成本全量试验。

| 组别 | Reader 输入 |
|---|---|
| A | 当前 Agent 最终选择的 spans |
| B | 自动 precise slices 直接组成 packet，不运行 Agent |
| C | direct packet；证据不足时回退 Agent spans |

固定：

```text
同一批 56 道问题
同一 trajectory Top-10 与 slice ranking
同一个 Reader、Judge、temperature、top-p、top-k
同一个 packet/token budget
不依据首轮得分选择性重采样
```

至少报告：

```text
static-abs /24
dynamic-abs /20
procedure-abs /12
abs total /56
UNKNOWN 数
Retrieval timeout 数
平均/中位 Retrieval 时间
平均 Agent tool calls（A/C）
平均 Reader 输入 token
slice 检索正确但 Reader 判断错误的数量
packet 证据冲突或不足的数量
```

如果 B 在准确率不下降的同时显著减少 timeout，说明 coding Agent 对这类问题并非必要；如果 C 最好，则保留 Agent 作为只在证据不足时触发的高成本恢复路径。

---

## 11. 当前结论

1. Evidence slicing 的 Combined 结果为 `329/451 = 72.9%`，低于选择性修复后的 Semantic Top-10 `332/451 = 73.6%`。
2. Combined Free-form 完全不变，均为 `76/156 = 48.7%`。
3. Combined abs 从 `63/128` 降为 `61/128`；Enterprise abs 仍为 `19/56`，没有提升。
4. Gotchas 从 `14/29` 提升到 `16/29`，正好抵消 abs 的 -2，因此 Free-form 总体没有净收益。
5. 当前结果仍被 52 道 unresolved Retrieval timeout 严重污染，不能将全部差异归因于 slice 质量。
6. 核心问题是 precise slices 仍只服务于 Agent 导航，没有直接控制 Reader context；Agent 的探索、span 选择和 timeout 瓶颈仍然存在。
7. 下一步应验证 Reader-facing direct evidence packet，重点处理 Enterprise `dynamic-abs` 与 `procedure-abs` 的 before/action/after 和可变长度事件链，同时保留 Agent fail-open fallback。
