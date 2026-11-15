# Enterprise Small 初筛实验结果

## 实验概览

| 项目 | Baseline | Treatment |
|---|---|---|
| 结果目录 | `runs/upstream_gateway_enterprise_20260828_192037` | `runs/upstream_gateway_enterprise_prefilter_top18_20260831_154221` |
| 数据集 | Enterprise Small（211 题） | Enterprise Small（211 题） |
| Retrieval | `gpt-5.4-mini`，`xhigh` | `gpt-5.4-mini`，`xhigh` |
| Trajectory prefilter | 关闭 | `userprofile_gotchas`，top-18，max chars 16000，batch size 8 |
| Reader | `userprofile_reader_2` | `userprofile_reader_3` |
| Judge | `gpt-5.2` | `gpt-5.2` |
| 正确数 | 140/211 | 143/211 |
| 准确率 | 66.4% | 67.8% |
| UNKNOWN | 10 | 10 |

Treatment 相比 Baseline 净增加 3 道正确题，准确率提高 1.4 个百分点。

> 注意：本次同时改变了 trajectory prefilter 和 Reader（`userprofile_reader_2` → `userprofile_reader_3`），因此不能把提升单独归因于 embedding 初筛。

## 分类结果

| Category | 数量 | Baseline | Treatment | 净变化 | 错误→正确 | 正确→错误 |
|---|---:|---:|---:|---:|---:|---:|
| dynamic | 35 | 29/35 | 30/35 | +1 | 1 | 0 |
| dynamic-abs | 20 | 6/20 | 9/20 | +3 | 4 | 1 |
| gotchas | 14 | 7/14 | 4/14 | -3 | 1 | 4 |
| procedure | 32 | 25/32 | 23/32 | -2 | 1 | 3 |
| procedure-abs | 12 | 2/12 | 2/12 | 0 | 0 | 0 |
| static | 74 | 64/74 | 65/74 | +1 | 5 | 4 |
| static-abs | 24 | 7/24 | 10/24 | +3 | 4 | 1 |

## Question type 结果

| Question type | 数量 | Baseline | Treatment | 净变化 | 错误→正确 | 正确→错误 |
|---|---:|---:|---:|---:|---:|---:|
| dynamic-environment | 35 | 29/35 | 30/35 | +1 | 1 | 0 |
| dynamic-environment-abs | 20 | 6/20 | 9/20 | +3 | 4 | 1 |
| errors-gotchas | 14 | 7/14 | 4/14 | -3 | 1 | 4 |
| procedure | 32 | 25/32 | 23/32 | -2 | 1 | 3 |
| procedure-abs | 12 | 2/12 | 2/12 | 0 | 0 | 0 |
| static-environment | 74 | 64/74 | 65/74 | +1 | 5 | 4 |
| static-environment-abs | 24 | 7/24 | 10/24 | +3 | 4 | 1 |

## Abstention 类别含义

`-abs` 表示 abstention / premise awareness，测试模型能否识别问题中与当前环境不一致的错误前提，而不只是回答 `UNKNOWN`。

### `static-environment-abs`

测试对错误静态前提的识别。问题可能错误地假定某个字段、按钮、模块、固定配置或页面状态存在。模型应指出该静态事实前提不成立，并说明当前环境中的实际情况。

### `dynamic-environment-abs`

测试对错误动态前提的识别。问题可能错误描述某项状态变化、动作结果、事件顺序或因果关系。模型应指出所述变化并未发生、实际状态不同，或变化由其他动作触发。

### 与 `UNKNOWN` 的区别

| 情况 | 预期回答 |
|---|---|
| 前提成立且证据充分 | 正常回答 |
| 证据不足，无法确定 | `\boxed{UNKNOWN}` |
| 证据表明问题前提错误 | 在 `\boxed{}` 中解释错误前提及实际情况 |

`-abs` 题由 `llm_abstention_checker` 判断 premise rejection 是否正确；只输出 `UNKNOWN` 通常不足以证明模型识别了错误前提。

## 答案翻转

- 错误 → 正确：16 题
- 正确 → 错误：13 题
- 净变化：+3 题
- UNKNOWN：10 → 10

### 错误 → 正确

```text
07ffeedf
1bfd2eac
247bf724
2721ca7f
329742b1
571b841c
57cd3560
68107cba
8f752563
a58c5548
bf4f8b37
c4c0e117
c80ca967
d0e556eb
e823a94a
fb56a896
```

### 正确 → 错误

```text
123b74fb
18b91103
25b00876
2f6a21cd
3b375e30
48a52262
4964afed
5f100f22
668f7b74
6c285a23
8b2a9dd3
aca57021
ecdb7d5e
```

## 结果解读

主要提升集中在错误前提识别：

- `dynamic-abs`：+3
- `static-abs`：+3

普通环境知识也有小幅提升：

- `dynamic`：+1
- `static`：+1

主要退化来自：

- `gotchas`：-3
- `procedure`：-2

Treatment 更擅长识别错误的静态或动态前提，但在环境 gotchas 和操作流程题上有所退化。由于共有 16 题变好、13 题变差，这不是稳定地额外答对 3 题，而是存在较明显的答案翻转。

要隔离 trajectory prefilter 的真实贡献，应使用相同 Reader 做严格 A/B：

1. 无初筛 + `userprofile_reader_3`；
2. top-18 初筛 + `userprofile_reader_3`。

其余 Retrieval、Judge、并发、上下文限制和工具输出上限保持不变。
