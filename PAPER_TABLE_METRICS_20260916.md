# 当前 A2 的论文表格口径与 M4 定义（2026-09-16）

以下使用截图中的 0–1 标度。Web 分类分数与源检索延迟已由用户于 2026-09-16 提供的远端源运行 `aggregated_metrics.json` 输出核实；Enterprise A2 分类仍根据已有计数与配对修正重建，尚未取得其最新全量产物。Static、Dynamic、Workflow 均包含对应拒答类；Workflow 对应代码中的 procedure，Gotchas 单独统计。

| 范围 | Overall | Static | Dynamic | Workflow | Gotchas | Latency（原 memory_query） |
|---|---:|---:|---:|---:|---:|---|
| Enterprise | 0.692 | 0.796 | 0.673 | 0.614 | 0.286 | 698.2s |
| Web | 0.775 | 0.802 | 0.736 | 0.823 | 0.600 | 643.7s |
| Combined Small | 0.736 | 0.799 | 0.709 | 0.736 | 0.448 | 669.2s |

合并正确数/题数：Overall 332/451，Static 151/189，Dynamic 90/127，Workflow 78/106，Gotchas 13/29。按题数加权，四类正确数之和等于 332、分母之和等于 451。

官方 Latency 字段读取 `memory_query.avg_seconds`。Enterprise 源运行均值为 698.1550781989991 秒，Web 源运行均值为 643.7097680788099 秒。合并按题数加权：`(147310.7214999888 + 154490.34433891438) / 451 = 669.1819641660825 秒`；这里分子是两域逐题查询耗时之和，等价于 `(211 × Enterprise均值 + 240 × Web均值) / 451`。

表中延迟只包含原始 `memory_query`，不含 Reader、Judge 和 A2 额外复核，因此 **669.2s 不是 A2 端到端延迟**。A2 额外复核开销须另报；不能用复核 invocation 总墙钟时间除以 240 代替。Web 源检索 p50 为 443.95434250310063 秒，p95 为 2192.761814046651 秒，最大值为 3690.8262854423374 秒。尚无本次 Medium 结果。

Enterprise 修正题 `18b91103` 原始题型为 errors-gotchas，映射到 Gotchas；`95ae824f` 为 procedure，映射到 Workflow，各增加一题正确。Enterprise A2 分项属于配对变更重建，不能替代其最新远端全量产物。Web 最新源运行输出来自 `runs/upstream_gateway_web_prefilter_top10_20260901_130444/aggregated_metrics.json`，确认 Overall 186/240、Static 73/91、Dynamic 53/72、Workflow 51/62、Gotchas 9/15，与同源历史分类表一致；A2 报告零实际改答，因此这些分类分数同时适用于当前 Web A2。

结构化数值与来源：[paper_table_metrics_20260916.json](paper_table_metrics_20260916.json)。分类字段依据 `leaderboard/submission_utils.py:384–408`。

## M4：仅保留附加核查提示，不提供问题相关候选

| 组别 | 基础 Agent 与全库访问 | Semantic 模式附加核查提示 | 问题相关 Top-10 |
|---|---|---|---|
| M0 | 保留 | 无 | 无 |
| M4 | 保留 | 保留 | 无 |
| M1 | 保留 | 保留 | 有 |

附加规则包括核查原始状态、比较时看两侧、逐项验证属性、空白不等于必填、未出现不等于不存在、对有证据的错误前提作具体纠正等。基础 Agent 原有的指令仍保留。

M4 应移除整份该问题的候选导航信息，包括 ID、排名、分数、候选目标和起始 URL 等；只删 ID 而保留可定位候选的描述仍会泄漏导航信息。全库通用 SUMMARY、轨迹文件、检查工具、Reader、模型预算继续一致。

- M4−M0：附加核查提示的作用。
- M1−M4：问题相关候选导航整体的作用，不能仅归因于排名顺序。
- M1−M5（随机 Top-10）：语义选择相对于随机提供少量候选的作用。

当前 `agent_only` 会联动关闭附加提示，所以直接切换该开关得到 M0，不能冒充 M4。M4 尚无已核实结果或直接对应的启动开关。原矩阵针对基础 Semantic Top-10；若采用 focused 工具，还需控制其对 Top-10 的依赖。

Latency 按实际执行路径统计：M4 正常无需计算语义候选。若仅为质量诊断仍计算后隐藏，需将该额外计算单列，不能混作 M4 的部署耗时。
