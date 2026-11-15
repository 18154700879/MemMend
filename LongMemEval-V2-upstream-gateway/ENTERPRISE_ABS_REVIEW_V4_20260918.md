# Enterprise 全拒答类验证（v4）

目标是检验已保存证据是否足以纠正回答，先不重跑检索。旧 24 题用于修复协议，不能据此判断 Enterprise 整体收益。本轮冻结为源实验的全部 56 道 benchmark 拒答类，加 24 道正常题对照。

已完成本地实跑：[结果报告](analysis/ENTERPRISE_ABS_V4_RESULT_20260918.md)。拒答类 19/56 → 19/56、正常对照 19/24 → 19/24，均无提分或回归；这版仅作为诊断实验保留。重复运行会重试 9 个 token-limit 失败项，因此若只想查看结果，应读取报告，不必重新调用模型。

## 冻结范围

| 分组 | 数量 | 用途 |
|---|---:|---|
| abs_dev24 | 12 | 旧开发题中的拒答类 |
| abs_non_dev24 | 44 | 不属于旧 24 题的其余拒答类 |
| normal_dev24 | 12 | 旧开发题中的正常题 |
| normal_hash_control | 12 | 从其余正常题按固定种子的 ID 哈希抽取 |

源实验共 211 题，原分数 144/211；拒答类原分数 19/56。拒答类依据 `is_abstention_problem`，交叉检查 category 和 evaluator。它不是“原答案写了 UNKNOWN”的集合。运行时仅用冻结 ID 选择，题目分类、分数、gold、分组不会进入 Reader。新增 44 题不宣称从未被此前诊断接触过；本轮开始后不据其结果继续改协议并重报同一轮。

## 方法

v4 输出五个字段：`scope / verdict / finding / answer / refs`。问题和原答案由程序完整绑定，不要求模型再抄写 `condition`、`old_quote`。`scope=missing/uncertain` 优先转为 `NEED_EVIDENCE`，禁止输出修订候选。模型仍须区分缺页面、缺操作后状态与匹配证据明确否定问题前提。

引用支持精确行 ID、截图 ID，以及完整来源别名/原生来源 ID。整来源引用绑定完整 observation/task 文本的哈希，保留来源类型检查；图片仍须用其图片 ID。未知行号不会降级成有效整来源引用。引用可解析只能证明来源存在，不能自动证明语义蕴含或 scope 判断正确。

Reader 显式开启 thinking，并发 4，单次输出上限 32,768 tokens（v1–v3 为 20,000），450 秒绝对截止；每轮每题一个请求，无自动修复或即时重试。保留原模型及采样配置。token 上限也改变，因此本轮不能分离“只改提示词”的因果效果。Judge 沿用原实验配置和 SDK 重试策略。Reader 传输失败、格式失败、缺证据分别统计。

所有修订仅独立评分，不覆盖原结果。paired 分数对没有有效修订候选的题保留原答案，不等同于独立作答准确率。正常题对照必须同时观察回归；不按正确/错误挑选。

## 本地运行

```bash
KEYS_FILE=/Users/ss/projects_0915/LongMemEval-V2_old/keys_pool/set_keys.sh conda run --no-capture-output -n longmemeval python run_enterprise_abs_review.py
```

直接运行，不需要参数。可复制该入口为同目录 `test.py`，但已经开始的实验必须保持启动文件及所有方法文件不变，否则拒绝恢复。重复执行只请求没有完整模型输出的题，完整判定（包括 invalid）和已有评分复用；它不会按评分好坏筛选重试。不要为了提高分数反复重跑完整失败项。

只做无网络预检：

```bash
conda run --no-capture-output -n longmemeval python -c 'import run_enterprise_abs_review as r; r.run_review(dry_run=True)'
```

输出目录后缀为 `_evidence_review_v4_abs56_control24_20260918`。`pilot_manifest.json` 保存来源、方法、分组和请求配置身份；`candidate_results.jsonl` 保存逐题原分数与候选分数；`cohort_metrics.json` 汇总全部拒答类、44 题扩展组及正常对照；`retrieval_backlog.jsonl` 记录待人工核对的缺证据诊断。数据与既有 v1–v3 输出均保留。
