# Enterprise evidence pilot v2

v1 的真实试验发现：模型会在理由中承认题目前提与证据冲突，却保留旧答；或者只修改一个数值，没有在最终答案里解释错误前提。v2 先要求给出题面条件和简短证据发现，再判断旧答是否完整。程序由证据判定映射保留、纠正或补证据，不让模型同时给出相互冲突的 verdict 和 decision。

| 模型 verdict | 程序决策 | 含义 |
|---|---|---|
| `SUPPORTED` | KEEP | 证据支持旧答完整回答原问题，包括已经正确说明错误前提的旧答 |
| `ANSWER_ERROR` | CORRECT / direct | 证据完整，但旧答的事实或必要解释有误 |
| `PREMISE_ERROR` | CORRECT / premise_correction | 完整相关证据否定题目前提，且旧答未完整说明矛盾 |
| `EVIDENCE_GAP` | NEED_EVIDENCE | 缺少所需页面、状态、比较、选项组或规则 |

所有输出的 `condition` 必须是题面原文的非空片段；纠正仍要求 `old_quote` 是旧最终答案原文片段。`finding` 是简短证据摘要。True/False 与选择题仍遵守严格最终值格式，不把一个正常的 False 答案自动变成前提纠错。

引用要求明确为复制现有 ID，来源标题不能充当引用，不能按截图重新编号。未知引用仍直接报错。NEED_EVIDENCE 可以不给引用，避免为了描述缺口猜造引用。

v2 移除了“前提解释必须包含某个英文否定词”的旧校验。除此之外，保留 v1 的格式、题面片段、引用来源及历史图片要求。**校验不证明语义支持或解释完整**；删除词表误拦不意味着一个候选正确。候选仍单独评分，不自动应用。

## 冻结对比条件

复用相同 24 题、原始证据、截图字节、问题和旧最终答案。只替换系统指令和最终诊断协议。仍开启 thinking，并发 4，20k 输出上限，450 秒整请求截止，单次调用，不即时重试、不修复多轮、不补检索。

`run_enterprise_evidence_pilot_v2.py` 在独立模块命名空间加载原驱动，再配置 v2 协议。原 v1 源码和结果均保持原样。原驱动、v1/v2 协议、新入口全部计入 v2 identity；新的输出目录为：

```text
runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_evidence_pilot_v2_dev24_20260917
```

运行无需命令行参数：

```bash
python run_enterprise_evidence_pilot_v2.py
```

本地 `longmemeval` 环境可通过已有 `KEYS_FILE` 指向凭证脚本：

```bash
KEYS_FILE=/Users/ss/projects_0915/LongMemEval-V2_old/keys_pool/set_keys.sh conda run --no-capture-output -n longmemeval python run_enterprise_evidence_pilot_v2.py
```

再次执行会重试上次未完整生成的请求，已完整诊断和已完成评分保留。它是手动续跑，并非本轮即时重试。

本轮依然是已用于开发的固定样本验证。即使有增益，也不能作为全量 Enterprise 或未见数据的提升结论。五道 v1 输出超限没有共同的超大或重复输入特征；本次不改变证据和预算，不承诺提示改动能消除长思考。
