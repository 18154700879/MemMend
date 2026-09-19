# Enterprise Small Top-10 初筛实验结果

## 实验概览

| 项目 | Top-18 | Top-10 原始结果 | Top-10 六题补跑后 |
|---|---|---|---|
| 结果目录 | `runs/upstream_gateway_enterprise_prefilter_top18_20260831_154221` | `runs/upstream_gateway_enterprise_prefilter_top10_20260901_025229` | 同一目录，原子更新结果文件 |
| 数据集 | Enterprise Small（211 题） | Enterprise Small（211 题） | Enterprise Small（211 题） |
| Retrieval | `gpt-5.4-mini`，`xhigh` | `gpt-5.4-mini`，`xhigh` | 不重跑，复用 Top-10 prompt |
| Embedding | `userprofile_gotchas` | `userprofile_gotchas` | 不重跑 |
| Prefilter top K | 18 | 10 | 10（复用） |
| 最大轨迹文档长度 | 16000 字符 | 16000 字符 | 16000 字符（复用） |
| Embedding batch size | 8 | 8 | 8（复用） |
| Reader | `userprofile_reader_3` | `userprofile_reader_3` | 205 题 Reader 3；6 题 Reader 2 |
| Judge | `gpt-5.2` | `gpt-5.2` | `gpt-5.2` |
| 正确数 | 143/211 | 144/211 | **146/211** |
| 准确率 | 67.8% | 68.2% | **69.2%** |
| UNKNOWN | 10 | 13 | **13** |
| 空响应 | 0 | 3 | **0** |

原始 Top-10 相比 Top-18 净增加 1 道正确题，但包含 3 个 Reader 空响应。随后使用 256K 上下文的 `userprofile_reader_2` 对 6 道问题做 Reader-only 补跑，6 道均返回有效响应；补跑后总分增加到 146/211，空响应归零。由于补跑后混用了两个 Reader，该结果是完整的修复结果，但不是严格的单一 Reader A/B。

## 六题 Reader 2 补跑（2026-09-01）

本次复用已经生成的 `prompt_rows.jsonl`，没有重新调用 Retrieval，也没有改变 Top-10 shortlist。Reader 使用 `userprofile_reader_2`，最大并发为 2。

| Question ID | Category | 选择原因 |
|---|---|---|
| `2d4e08b9` | dynamic | Top-18 正确，原始 Top-10 变为 UNKNOWN |
| `6fdda2fc` | static-abs | Top-18 正确，原始 Top-10 变为 UNKNOWN |
| `eb3cfd03` | procedure | Top-18 正确，原始 Top-10 变为 UNKNOWN |
| `95ae824f` | procedure | 原始 Top-10 Reader 空响应 |
| `c60f4681` | procedure | 原始 Top-10 Reader 空响应 |
| `ce9aa351` | gotchas | 原始 Top-10 Reader 空响应 |

补跑结果：

```text
成功更新：6/6
仍然失败：0
正确数：144 → 146（+2）
准确率：68.2% → 69.2%（+1.0 个百分点）
UNKNOWN：13 → 13
空响应：3 → 0
```

请求过程中出现过可恢复的 `JSONDecodeError`，均由重试机制恢复，最终没有空响应。三个此前因 Reader 3 的 65,536-token 上下文限制而失败的长 prompt，也都由 Reader 2 成功处理。

结果目录同时保存：

- `reader_rerun_6_reader2.jsonl`：六题的新 Reader 原始输出；
- `per_question.before_rerun_6_reader2.jsonl`：补跑前逐题结果；
- `aggregated_metrics.before_rerun_6_reader2.json`：补跑前汇总结果。

## Top-18 候选覆盖分析

在 Top-18 实验中，根据成功 Retrieval attempt 的最终有效 `trajectory_spans` 与 embedding 排名对照：

| Evidence 使用情况 | 题数 | 占 168 道成功 Retrieval 题的比例 |
|---|---:|---:|
| 所有 evidence 均位于 Top-10 | 126 | 75.0% |
| 使用 rank 11–18 | 12 | 7.1% |
| 使用 Top-18 之外的轨迹 | 30 | 17.9% |
| 没有成功 Retrieval attempt | 43 | — |

### 按类别

| Category | 全部位于 Top-10 | 使用 rank 11–18 | 使用 Top-18 外 | 成功 Retrieval 合计 |
|---|---:|---:|---:|---:|
| dynamic | 27 | 2 | 3 | 32 |
| dynamic-abs | 14 | 0 | 0 | 14 |
| gotchas | 6 | 0 | 3 | 9 |
| procedure | 23 | 0 | 1 | 24 |
| procedure-abs | 6 | 0 | 0 | 6 |
| static | 40 | 9 | 18 | 67 |
| static-abs | 10 | 1 | 5 | 16 |

### Evidence 排名分布

| Rank | Evidence 数量 |
|---:|---:|
| 1 | 78 |
| 2 | 29 |
| 3 | 35 |
| 4 | 15 |
| 5 | 15 |
| 6 | 12 |
| 7 | 7 |
| 8 | 6 |
| 9 | 4 |
| 10 | 3 |
| 11 | 1 |
| 12 | 1 |
| 13 | 1 |
| 14 | 4 |
| 15 | 3 |
| 16 | 2 |
| 17 | 2 |
| Top-18 外 | 45 |

最终 evidence 明显集中在排名前部，Top-18 中后 8 个候选的实际使用率较低，因此 Top-10 是合理的效率消融点。但该统计只覆盖 168 道具有成功 Retrieval attempt 的题，另有 43 道题未进入覆盖分析。

## Top-10 的 UNKNOWN 与空响应

### 分布

| Category | UNKNOWN | 空响应 | 无有效答案合计 |
|---|---:|---:|---:|
| procedure | 4 | 2 | 6 |
| procedure-abs | 4 | 0 | 4 |
| static-abs | 3 | 0 | 3 |
| dynamic-abs | 1 | 0 | 1 |
| dynamic | 1 | 0 | 1 |
| gotchas | 0 | 1 | 1 |
| **总计** | **13** | **3** | **16** |

Top-10 的无有效答案主要集中于 procedure 系列：`procedure` 与 `procedure-abs` 合计占 10/16。

### UNKNOWN 题目

| Question ID | Category | 得分 |
|---|---|---:|
| `12f8cfd2` | procedure-abs | 0 |
| `2d4e08b9` | dynamic | 0 |
| `2fab8b79` | dynamic-abs | 0 |
| `3a7a7880` | static-abs | 0 |
| `58c34839` | procedure | 0 |
| `6fdda2fc` | static-abs | 0 |
| `7e32e4a2` | procedure | 0 |
| `99bc5d0d` | procedure-abs | 0 |
| `9b34f55b` | procedure-abs | 0 |
| `b82d0dd6` | procedure-abs | 0 |
| `cbcd74ae` | static-abs | 0 |
| `cdd0e687` | procedure | 0 |
| `eb3cfd03` | procedure | 0 |

`-abs` 题只输出 `UNKNOWN` 仍会判错，因为评测要求明确解释问题前提哪里不成立。

### 空响应题目

| Question ID | Category |
|---|---|
| `95ae824f` | procedure |
| `c60f4681` | procedure |
| `ce9aa351` | gotchas |

这些空响应来自 Reader 请求失败，属于基础设施问题，不代表 Top-10 Retrieval 本身必然失败。

## UNKNOWN 状态转换

### 非 UNKNOWN → UNKNOWN

| Question ID | Category | Top-18 得分 | Top-10 得分 |
|---|---|---:|---:|
| `2d4e08b9` | dynamic | 1 | 0 |
| `2fab8b79` | dynamic-abs | 0 | 0 |
| `58c34839` | procedure | 0 | 0 |
| `6fdda2fc` | static-abs | 1 | 0 |
| `7e32e4a2` | procedure | 0 | 0 |
| `b82d0dd6` | procedure-abs | 0 | 0 |
| `eb3cfd03` | procedure | 1 | 0 |

共有 7 题从正常回答变成 UNKNOWN，其中 3 题在 Top-18 原本正确，因此新增 UNKNOWN 直接损失了 3 道正确题。

### UNKNOWN → 非 UNKNOWN

| Question ID | Category | Top-18 得分 | Top-10 得分 |
|---|---|---:|---:|
| `12286151` | dynamic-abs | 0 | 0 |
| `3daef058` | static-abs | 0 | 0 |
| `82cdfcc3` | dynamic | 0 | 0 |
| `ebad58ed` | static-abs | 0 | 0 |

共有 4 题从 UNKNOWN 变成正常回答，但仍全部答错，因此没有贡献得分。

### UNKNOWN 净影响

```text
非 UNKNOWN → UNKNOWN：7 题
UNKNOWN → 非 UNKNOWN：4 题
UNKNOWN 净增加：3 题
由新增 UNKNOWN 造成的正确题净损失：3 题
```

## Top-10 与 Top-18 的分数翻转

### Top-10 变好：11 题

```text
25b00876
2f6a21cd
3b375e30
507a0fe8
5b249b5c
71026f57
8b2a9dd3
aca57021
c0696888
d72fb64d
f1d8a168
```

### Top-10 变差：10 题

```text
2d4e08b9
329742b1
571b841c
57cd3560
6fdda2fc
c60f4681
c80ca967
e823a94a
eb3cfd03
fb56a896
```

### 汇总

```text
错误 → 正确：11 题
正确 → 错误：10 题
净变化：+1 题
```

其中 `c60f4681` 在 Top-18 正确，但 Top-10 因 Reader 500 错误产生空响应，因此至少有 1 道退化是明确的基础设施损失。

## 结果解读

Top-10 可能带来两种相反影响：

### 潜在收益

- 初始候选更集中，减少弱相关轨迹对 Retrieval Agent 的干扰；
- 部分问题从错误变为正确，共 11 题；
- Top-18 的 evidence 排名显示前 10 名已经覆盖大多数最终证据；
- 可能降低工具调用、累计输入 token、检索延迟和超时率。

### 潜在风险

- 候选更窄后，部分问题缺少足够补充证据；
- 新增 UNKNOWN 导致 3 道原本正确的题变错；
- 无有效答案主要集中在 procedure 与 procedure-abs；
- 少数正确题确实使用了 rank 11–18 的 evidence；
- 当前初筛只是 advisory shortlist，完整轨迹仍可搜索，因此 K 的影响还会受到 Agent 搜索策略和随机性的影响。

## 当前结论

原始结果与六题修复结果如下：

```text
Top-18：143/211 = 67.8%，UNKNOWN 10，空响应 0
Top-10 原始结果：144/211 = 68.2%，UNKNOWN 13，空响应 3
Top-10 六题补跑后：146/211 = 69.2%，UNKNOWN 13，空响应 0
```

补跑后 Top-10 比 Top-18 多答对 3 题，即高约 1.4 个百分点，并且没有空响应。但它仍不足以证明 Top-10 稳定优于 Top-18：原始完整运行存在较多逐题翻转，而补跑后的 Top-10 又是 Reader 3 与 Reader 2 的混合结果。它可以作为当前最佳可用结果以及效率优化候选，严格结论仍需使用同一个 Reader 完整重跑。

## Web Small Top-10 结果（2026-09-01）

Web 使用相同 Top-10 prefilter 配置，并统一采用 `userprofile_reader_2`：

```text
运行目录：runs/upstream_gateway_web_prefilter_top10_20260901_130444
题目数：240/240
正确数：183/240
准确率：76.2%
UNKNOWN：10
空响应：0
```

与 clean Web baseline 对比：

| 配置 | 正确数 | 准确率 | UNKNOWN | 空响应 |
|---|---:|---:|---:|---:|
| Web baseline（无 prefilter，Reader 2） | 187/240 | 77.9% | 2 | 0 |
| Web Top-10（Reader 2） | 183/240 | 76.2% | 10 | 0 |
| 变化 | -4 | -1.7 个百分点 | +8 | 0 |

因此，原始 Top-10 Web 运行没有复现 Enterprise 的提升，反而少答对 4 题，并显著增加 UNKNOWN。

### UNKNOWN Reader-only 补跑

从原始 10 个 UNKNOWN 中，筛出 4 个具有非空 memory 且不属于 Retrieval 完全超时的问题，复用原 prompt，以相同的 `userprofile_reader_2` 再生成一次：

| Question ID | Category | Memory tokens | 补跑后状态 |
|---|---|---:|---|
| `3b8210a1` | procedure-abs | 105951 | 非 UNKNOWN |
| `577ab4ee` | static-abs | 8899 | 非 UNKNOWN |
| `bb7ebd5c` | procedure-abs | 13406 | 仍为 UNKNOWN |
| `ecca89b2` | procedure-abs | 13502 | 非 UNKNOWN |

补跑结果：

```text
成功更新：4/4
仍为 UNKNOWN：1/4（bb7ebd5c）
正确数：183 → 186（+3）
准确率：76.2% → 77.5%（+1.3 个百分点）
UNKNOWN：10 → 7
空响应：0 → 0
```

补跑后的 Web Top-10 为 `186/240 = 77.5%`，比 clean Web baseline 的 `187/240 = 77.9%` 少 1 题。原始运行与补跑后结果应同时保留：这次按 UNKNOWN 状态选择性重采样会引入 best-of-two 偏差，因此 `186/240` 是探索性修复结果，不应替代 `183/240` 作为严格单次运行结果。

### Web 各类别得分

| Category | 题数 | 原始 Top-10 | UNKNOWN 补跑后 | 正确数变化 | UNKNOWN 变化 |
|---|---:|---:|---:|---:|---:|
| static | 60 | 52/60（86.7%） | 52/60（86.7%） | 0 | 1 → 1 |
| static-abs | 31 | 20/31（64.5%） | 21/31（67.7%） | +1 | 3 → 2 |
| dynamic | 51 | 44/51（86.3%） | 44/51（86.3%） | 0 | 0 → 0 |
| dynamic-abs | 21 | 9/21（42.9%） | 9/21（42.9%） | 0 | 1 → 1 |
| procedure | 42 | 37/42（88.1%） | 37/42（88.1%） | 0 | 2 → 2 |
| procedure-abs | 20 | 12/20（60.0%） | 14/20（70.0%） | +2 | 3 → 1 |
| gotchas | 15 | 9/15（60.0%） | 9/15（60.0%） | 0 | 0 → 0 |
| **总计** | **240** | **183/240（76.2%）** | **186/240（77.5%）** | **+3** | **10 → 7** |

普通非弃答类别表现较高：`procedure` 88.1%、`static` 86.7%、`dynamic` 86.3%。主要短板集中在 premise-awareness 类别和 gotchas：`dynamic-abs` 只有 42.9%，`gotchas` 为 60.0%。本次 +3 全部来自 abstention 类别，其中 `procedure-abs` +2、`static-abs` +1；说明原始 UNKNOWN 中有 3 题在相同 memory 下通过 Reader 重新采样即可正确识别错误前提，而不是 Retrieval 缺少证据。

相关文件：

- `reader_rerun_unknown_nonempty_memory_reader2.jsonl`：4 题的新 Reader 输出；
- `per_question.before_unknown_reader2_rerun.jsonl`：补跑前逐题结果；
- `aggregated_metrics.before_unknown_reader2_rerun.json`：补跑前汇总结果。

### Retrieval 完全超时的问题

日志显示共有 6 题耗尽全部 3 次 Retrieval attempt；每次 attempt 的上限均为 1200 秒，最终返回空 memory context：

```text
0401f0c8
07b49858
4252cc1c
73297783
86f00073
97e1d977
```

其余日志中 `196a68fb`、`4cb090a9`、`6fc8c511`、`8cb3280c`、`98e6d369`、`c56e69ca`、`f13eb38d` 等只显示了部分 attempt timeout，不能据此判定最终 Retrieval 失败。后续仅补跑上述 6 个确定的全失败问题，避免选择性重跑所有慢题。

### 当前 Combined Small

严格保留的原始 Web Top-10 结果组合为：

```text
Enterprise Top-10 六题补跑后：146/211 = 69.2%
Web Top-10 原始完整运行：183/240 = 76.2%
Combined：329/451 = 72.9%
```

加入 Web UNKNOWN Reader-only 选择性补跑后的探索结果为：

```text
Enterprise Top-10 六题补跑后：146/211 = 69.2%
Web Top-10 UNKNOWN 补跑后：186/240 = 77.5%
Combined：332/451 = 73.6%
```

探索性 Combined 比 clean baseline `327/451 = 72.5%` 多 5 题，约高 1.1 个百分点，但不能作为严格 A/B：Enterprise 是 Reader 3 为主、六题 Reader 2 修复的混合结果；Web 则按 UNKNOWN 状态选择性重采样了 4 题。此外 Web 仍有 6 题 Retrieval 完全超时，尚待扩展 Retrieval context 后补跑。

## 后续建议

1. 补跑 Web 中 6 道 Retrieval 完全超时题，并单独保存结果及补跑前备份。
2. 对比 Top-10 与 Top-18 的 Retrieval 平均/中位输入 token、工具调用数、超时数和查询延迟。
3. 若需要严格 A/B，使用同一 Reader 分别完整运行 Top-10 与 Top-18，而不是采用选择性补跑结果。
4. Web 超时修复后重新计算 Web 与 Combined Small，并明确保留“选择性基础设施修复”标记。
