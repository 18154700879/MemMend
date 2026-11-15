# v5 full80 评分确认

脚本：`analysis/confirm_enterprise_candidate_scores.py`。默认目标与冻结的 `run_enterprise_blind_abs.py` 一致：`runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050_blind_reader_v5_abs56_control24_20260918`。

在仓库根目录、`longmemeval` 环境中，等 full80 完成后运行：

```bash
python analysis/confirm_enterprise_candidate_scores.py
```

无参数入口沿用原 driver 的 `KEYS_FILE` 加载方式，默认 `keys_pool/set_keys.sh`；它只重评已有答案，不运行 Reader 或检索。原运行仍持有锁，或最新 invocation 尚未完成时，会拒绝评分。

不调用模型的检查：

```bash
python analysis/confirm_enterprise_candidate_scores.py --self-test
python analysis/confirm_enterprise_candidate_scores.py --dry-run
```

`--self-test` 使用临时合成数据和模拟传输，不读取进行中的 full80 答案。`--dry-run` 需要一个已完成且身份一致的目标运行，只打印待确认题号和评分配置，不加载凭证或创建输出。

## 比较口径

选择首次 `candidate_results.jsonl` 中的**全部 improved 和 regressed**，每题两侧都重评一次。未变化题不进入这次评分稳定性检查。

| 项目 | 原答案 | 新答案 |
|---|---|---|
| Judge 输入正文 | 保存的原 `response_raw`，逐字保留 | 与首次候选评分相同的 `\boxed{完整 candidate_answer}` |
| parsed / UNKNOWN | 保存的原 `response_parsed_boxed`、`is_unknown` | 沿用原候选 scorer 的提取与 UNKNOWN 判定 |
| 题目与标准答案 | 原 `prompt_rows.jsonl` 的 evaluation metadata | 同一份原 metadata |
| 评分路径 | 原 `score_prediction` | 原 `score_prediction` |
| Judge 配置 | 同一模型、端点、reasoning effort、token 参数与 v5 的 evaluator timeout 设置 | 相同 |

LLM 和确定性评估都经过原 scorer。旧答案可能包含框外解释，新答案只有完整方框内答案；这是复现各自原评分输入的有意差异，不是统一输入格式的对照实验。新 Reader 的框外解释不会加入候选的 Judge 输入。

## 输出与恢复

结果写入 `analysis/enterprise_blind_v5_abs80_score_confirmation_20260918/confirmation.json`。其中保留原 source baseline 分数、首次 candidate 分数、新确认分数、每侧 `score_agreement` 和确认后的 `confirmed_outcome`。例如首次 improved、确认后 regressed，会同时保留两次结果，不选择较高分。

每个 `(question_id, baseline/candidate, output hash, run fingerprint)` 分别缓存，并额外绑定完整评分输入、Judge 配置及确认脚本身份。中断后直接重新运行同一命令，只补缺失的评分侧。原 scorer 自带的 SDK 重试策略保持原样；这里“一次”指一次原评分函数调用。

脚本会验证 source、manifest、冻结 method 文件、原 review/score checkpoints；确认期间以只读共享锁阻止原运行同时续跑。原实验的答案、分数、指标和检查点不被改写。缓存被改名、出现额外路径、内部符号链接或身份不符时直接报错；已完成报告引用的评分缓存丢失时也报错，不再抽取一个新分数。

离线审查结果：**17 项测试通过**，覆盖原文与 boxed 输入、LLM/确定性分派、未完成运行拒绝、运行锁、hash 读取竞态、双侧缓存恢复、缓存损坏/改名/丢失拒绝、禁止写入原目录、原 bootstrap 隔离，以及 `KEYS_FILE` 引入旧仓库 `PYTHONPATH` 时当前评分代码仍优先。准备和离线审查没有调用线上模型，也没有修改冻结方法。

后续授权执行结果：full80 的 3 道改善、5 道退步共完成 16 个独立新评分，全部与首次评分一致，两个方向的评分分歧均为 0；原来的 38/80 → 36/80、净 -2 结论不变。确认文件为上述独立输出目录的 `confirmation.json`，未替换原评分。
