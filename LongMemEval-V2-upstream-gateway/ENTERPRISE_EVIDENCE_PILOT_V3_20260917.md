# Enterprise evidence pilot v3

v2 在同一 24 题开发样本上改对了 1 题、未改错，配对正确数为 15/24。但 7 题被协议拒绝，其中出现 ERROR 输出漏引用、condition 未逐字复制的情况。v3 是针对这些问题的第二轮提示修订。

入口为 `run_enterprise_evidence_pilot_v3.py`，仍可直接无参数运行。输出独立目录：

```text
runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_evidence_pilot_v3_dev24_20260917
```

## 与 v2 的差异

v3 直接复用 v2 的 JSON 解析和全部校验函数，仅替换系统提示并重算输入身份：

- SUPPORTED、ANSWER_ERROR、PREMISE_ERROR、EVIDENCE_GAP 各给一份完整 JSON 模板，每份均明确列出 refs，不再依赖“公共字段再追加”的说明。
- 强调 condition 必须是包含决定性条件的连续原文片段，不能删词、换引号或拼接。没有自动标点规范化、补引用、丢弃未知引用或模糊匹配。
- 先匹配页面、表单、记录和操作前后状态。错页面或尚未选择目标选项的旧状态不能否定问题前提，也不能证明操作后情况。
- 前提纠错必须在最终答案中完整说明错误假设和实际情况，不能只换成另一个名词或数字。

题号、人工组别、gold、评分和先前模型输出不会加入提示。四种分支仍由通用规则判定。

## 保持的实验条件

仍使用原源运行及同一 24 题、相同证据和图片、相同旧最终答案；thinking 开启、并发 4、20k 输出上限、450 秒整请求截止。每题每轮一次请求，不增加修复轮或检索。原模型、采样及评分器沿用源配置。Judge 保留原有 SDK 重试策略，不等同于 Reader 的单次调用限制。

v1/v2 的代码、结果和指纹保留。v3 在独立命名空间加载已有驱动，所有依赖代码都进入 v3 身份。重复运行会按原规则续跑未完整生成的请求，并保留完整诊断/评分缓存。

所有候选仍单独评分，应用数量始终为零。语义支持和最终解释完整性不是程序的格式校验能证明的；本轮开发样本也不能作为未见数据或全量 Enterprise 的提升证据。

## 本地执行

```bash
KEYS_FILE=/Users/ss/projects_0915/LongMemEval-V2_old/keys_pool/set_keys.sh conda run --no-capture-output -n longmemeval python run_enterprise_evidence_pilot_v3.py
```

在已有 `keys_pool/set_keys.sh` 的项目目录中，直接 `python run_enterprise_evidence_pilot_v3.py` 即可。

本地 32 项协议、图片隔离、传输、并发、截止、恢复和版本身份测试通过；真实源预检核对了 24 题证据与 v2 完全一致。实测配对结果单独记录，不能用测试通过替代模型效果。
