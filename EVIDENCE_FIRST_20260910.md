# Semantic Top-10 Evidence-first 改进

日期：2026-09-10。状态：实现与离线验证完成，**尚无新的 Reader/Judge 准确率结果**。

远端出现大量超时后的运行修复见 [超时补丁说明](EVIDENCE_FIRST_TIMEOUT_HOTFIX.md)：
增加保存证据工具、严格 JSON 恢复、最终状态诊断和恢复启动配置；下文的 45/191 项为首版验证记录。

本轮保留 `semantic_top10` 的 embedding 文档、原问题 query、排序和 K=10，
增加原始证据导航、动作时序校正、动作端点补齐和检索失败后的证据恢复。
新实验后缀是 `semantic_top10_evidence_first`；原 A、B 与旧 slicing 配置仍可独立运行。

历史最优可用结果为选择性修复后的 **332/451 = 73.6%**，不是同一 Reader 的严格单次结果。
80% 对应至少 **361/451**，需要在此基础上净增 29 题。
本轮优先处理动态/流程证据和错误前提识别，不能把代码检查或离线回放换算成准确率增益。

## 已确认的问题

1. **动作时序错位。** 本机旧 Web 运行保存了 100 条轨迹、1,737 个状态，全部是
   `state[i].action` 从 observation `i-1` 到达 observation `i` 的 incoming 格式。
   532 个动作目标只存在于前一观察，只有 3 个只存在于当前观察。
   旧 complete-units / packet 的事件逻辑按 outgoing 解释，会把动作和结果错开一格。
   这些数据证明了本地轨迹的格式；不能假定所有未来导出文件都相同。
2. **检索失败损失证据。** 原路径在所有 Agent attempts 失败后返回空 memory，
   即使 Top-10 已经包含可用观察。完整证据 B 则完全跳过 Agent，无法搜索 Top-10 之外。
3. **Reader 输入有额外干扰。** 原 span header 每次重复整条轨迹的 action transcript，
   包括选中范围之外的操作和可能的最终消息；局部动作与观察缺少明确的边界。

## 新路径

```text
原问题 → 原 semantic Top-10
            ↓
完整控件/选项/表头/事件单元 → 小型索引 + 分开的原文文件
            ↓
原 Retrieval Agent 核查问题假设，可继续搜索全部 haystack
            ↓
及时写入有效 JSON checkpoint，选取 trajectory_spans
            ↓
保留全部选中观察 + 局部动作时序 + 预算内补齐缺失端点
            ↓
同一 Reader / Judge
```

- 候选单元只是导航和失败恢复来源。成功的 Agent 仍决定最终来源，可选 Top-10 之外的轨迹。
- Reader 接收完整的原始 AXTree，不做按关键词删除选项、字段或正文的处理。
  原始选中状态优先；最多 20 个不同源状态。动态/流程问题的端点补齐不会挤掉比较的另一侧。
- 只对同一轨迹、同一 URL、逐字一致的观察使用明确的重复引用；其他观察不压缩正文。
- 删除成功路径中重复的全局 action transcript，保留本地相邻观察之间的动作。
  保留每条来源的 task request 一次，并明确区分任务要求与执行事实。
- `auto` 依据首尾 action 边界判断 incoming/outgoing；缺少足够边界信息时记为 unknown，
  不构造虚假的因果链。已确认导出格式时可显式指定 `incoming` 或 `outgoing`。
- Reader 协议要求区分“有证据的前提纠正”和“证据不足”：前者解释具体矛盾，后者才输出 UNKNOWN。
  不根据检索未命中、局部片段缺失或问题类型直接断言前提错误。
- Agent instructions 要求发现可用来源后立即写有效 checkpoint；超时前已完成的有效输出可以保留。
  全部配置的 attempts 结束后仍无来源时，才使用预先保存的完整候选单元。
  不更改尝试次数，不按 gold/得分选择结果，不重采样 Reader。取消操作始终传播。

原 B 默认的动作约定保留，以便复现旧配置。新路径显式传入 `action_alignment=auto`；
不能把旧 B 的结果归因于本轮时序修复。

## 启动与同配置对照

使用有完整 `data/longmemeval-v2`、模型接口和 `keys_pool/set_keys.sh` 的实验环境。
`DATA_ROOT`、`KEYS_FILE` 现在可指向已有路径，无需复制数据或密钥。

```bash
# 新方法：每次启动一个 domain
DOMAIN=enterprise bash run_evidence_first_foreground.sh
DOMAIN=web bash run_evidence_first_foreground.sh

# 匹配的新 A 对照
DOMAIN=enterprise NAVIGATION_MODE=semantic_top10 bash run_navigation_mode_foreground.sh
DOMAIN=web NAVIGATION_MODE=semantic_top10 bash run_navigation_mode_foreground.sh
```

两组继承同一个 launcher 的 Retrieval / Reader / Judge、采样、并发、重试、timeout、
completion 和 harness memory 预算。需要调整运行策略时，对 A 和新方法同时设置，
不要把新方法与历史混合 Reader / 选择性修复分数当成严格对照。

```bash
# 可选的共同运行设置；同时应用于 A 和新方法
export PROMPT_WORKERS=5
export RETRIEVAL_TIMEOUT_SECONDS=1200
export RETRIEVAL_MAX_ATTEMPTS=2
export RETRIEVAL_API_MAX_RETRIES=1

# 恢复中断的新方法运行；其余参数须与初始运行一致
DOMAIN=enterprise RESUME=1 RUN_DIR=/absolute/path/to/interrupted_run \
  bash run_evidence_first_foreground.sh
```

候选文件默认最多 16 单元、每单元 40,000 字符、合计 160,000 字符、事件最多 6 步。
它们是导航/失败恢复的预算；成功 Agent 的最终原始观察沿用 harness 的 200,000-token 上限。
长单元需分段读取；instructions 明确要求发现 shell 输出截断后读取缺失区间。

```bash
EVIDENCE_ACTION_ALIGNMENT=auto EVIDENCE_MAX_ITEMS=16 \
EVIDENCE_MAX_UNIT_CHARS=40000 EVIDENCE_MAX_TOTAL_CHARS=160000 \
EVIDENCE_MAX_EVENT_STEPS=6 DOMAIN=enterprise bash run_evidence_first_foreground.sh
```

直接使用 CLI 时，新开关为 `--c-v2-evidence-first`，需同时指定
`--method agentrunbook_c_v2 --c-v2-navigation-mode semantic_top10`。
可用 `--no-c-v2-evidence-first-expand-transitions` 做端点补齐消融；
它不能和 B、旧 slicing 或旧 direct packet 组合。

## 本地验证

```bash
python -m unittest tests.test_evidence_first tests.test_complete_evidence -q
```

本机 Python 环境：`/opt/anaconda3/envs/longmemeval/bin/python`。
**45 项通过**，覆盖动作方向与未知格式、完整观察保留、比较双方优先、来源顺序、图片对应、
Top-10 embedding 输入/排序一致、全 haystack 搜索、checkpoint、全部重试后的恢复、
取消操作、跨问题状态隔离、配置冲突和启动参数。旧 B 的相关测试也通过。

全套回归 **191 项，183 项通过**；其余 8 项是修改前已存在的同样问题，没有新增失败。
具体清单见 [evidence_first_validation_20260910.json](evidence_first_validation_20260910.json)。
涉及旧 packet 预算/动作检测、旧配置测试缺失 fixture、resume identity、shell 环境输出截断、
旧 launcher 及限制新增功能的历史断言。没有为了通过测试而删除这些断言。

可重复的真实来源回放：

```bash
python evaluation/audit_evidence_first.py \
  --run-dir ../LongMemEval-V2_old/run/cv2_notes_web_mini_20260814_145734 \
  --output evidence_first_source_audit_20260910.json
```

报告：[evidence_first_source_audit_20260910.json](evidence_first_source_audit_20260910.json)。
这是旧 Web 方法的最终 attempt 来源回放，**不是 semantic_top10 新 A/B 评测**。

| 离线检查 | 结果 |
|---|---:|
| 有有效来源且完成回放的问题 | 175 |
| 保留原始选中的所有状态 | 175/175 |
| 因动态/流程上下文补入端点的问题 | 73 |
| 新增端点总数 | 88 |
| 重复观察精确复用 | 22 |
| 相同选中状态下的文本字符数变化 | −5.02% |
| 补齐后相对原 renderer 的总文本字符数变化 | +12.32% |
| 本轮测得的新模型准确率 | **无** |

报告保存轨迹、summary 和实现文件的 SHA-256；校验 canonical positions、原文 hash 和 20-state 上限。
另有 65 道旧运行的最终 attempt 没有 spans，未计入 175 道来源保留检查。
字符数不等于 token/延迟，补齐增加了部分题的实际输入。

## 远端评测需检查的结果

每题保留 `evidence_candidates.json`、`evidence_units/`、`evidence_first_candidates.json`，
最终 `summary.json` 和 `memory_post_query_metadata.evidence_first` 记录实际路径、动作方向、
源状态、补齐数量、缺失截图和 fallback 来源。失败恢复保留原 `status_after`，不会把超时伪装成成功。

用完整 Enterprise 211 + Web 240 题报告 `overall_full_set`、七类得分、UNKNOWN、空 memory、
最终超时、fallback 数、Reader tokens、`memory_context_was_truncated` 和检索延迟。
先确认普通 static/dynamic/procedure 没有明显退化，再看 premise-awareness 和 gotchas 的净增益。
不能只统计修复的错题，也不能用失败题排除后的分母宣称接近 80%。

本机当前项目没有完整数据集/当前 semantic_top10 原始运行目录，且评测网关域名无法解析。
因此本轮交付的是可运行的新方法和来源验证，**80% 仍是待完整模型评测验证的目标**。
