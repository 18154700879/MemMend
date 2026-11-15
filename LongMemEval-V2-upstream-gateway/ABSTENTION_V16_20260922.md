# 排序组件归属修复 v16

本轮以已采用的 v13 为基线：Enterprise 151/211，拒答 25/56。v14 无收益；v15 网络恢复后拒答降至24/56，没有采用。Web保持184/240、拒答44/72；实验前合并335/451、拒答69/128。

目标是修复已核实的回答处理错误：过滤条件与排序行在同一页，但题目请求“第二排序行”时，Reader把过滤字段或Condition编号当成排序行。原始检索证据已经包含所需组件和截图。

程序只接受明确的默认排序字段/排序行序号问题，并逐张核对所有保存状态。heading、picker、operator和row须绑定文档与局部组件，名称、值和归属要一致；已支持的 combobox 语法之外的可疑排序控件、孤立operator、跨iframe、截断、来源冲突会触发跳过。冻结 v16 仍有未知非 combobox 排序输入和嵌套 filter row 归属的 guard 边界，后续版本另行修复，不回写冻结试验。候选只描述记录内的一条排序行和字段，不推断整个应用不支持多列排序。默认时序、题目目标和原图中的完整可见组件仍交给Reader复核。

生成阶段不调用模型。相同固定规则预检全部211题，命中1道拒答题和1道普通题；没有题号、评分或拒答标签白名单。程序候选与当前答案交给完整原文/原图的selector，只有选中才形成改答；普通题只作诊断。所有选择固定后使用原Judge评分。全量分数包含未命中题沿用的v13答案，因此不能称为重新独立回答了211题。

Reader为`userprofile_reader_2`，thinking显式开启，选择请求最多16,384 tokens、450秒、SSE、无自动重试。原始数据、v13/v14/v15与恢复结果均不改写。

```bash
export KEYS_FILE=/Users/ss/projects_0915/LongMemEval-V2_old/keys_pool/set_keys.sh
set -o pipefail
/opt/anaconda3/envs/longmemeval/bin/python -u run_abstention_v16.py \
  --domains enterprise --controls-per-domain 155 \
  --output-dir runs/abstention_v16_20260922 \
  2>&1 | tee -a abstention_v16_20260922.log
```

实现：`memory_modules/abstention_sort_candidates.py`、`memory_modules/abstention_evidence_v16.py`、`run_abstention_v16.py`。31项离线测试覆盖真实来源、组件归属、数据隔离、零模型生成、恢复一致性和普通题不应用。

## 实测

已完成并通过离线审计，未采用 v16。生成阶段 211 题均无模型请求；202 题不符合窄问题契约，7 题无来源。2 个有效候选中，普通题 `0d07143c` 与当前答案相同；拒答题 `50bfa714` 产生新候选，原 Judge 配置的新评分为正确。

完整原包选择仅调用 1 次，耗时 145.381 秒，输入 44,664 tokens，输出 16,384 tokens，以 `length` 结束，最终内容为空。选择没有正常完成，故沿用 v13；候选的潜在 +1 没有应用，不能把失败回退称为选择器确认或保护正确率。

| 范围 | 当前 v13 | 直接采用程序候选（潜在） | 实际最终 |
|---|---:|---:|---:|
| Enterprise 全量 | 151/211 | 152/211 | 151/211 |
| Enterprise 拒答 | 25/56 | 26/56 | 25/56 |
| Web + Enterprise 全量 | 335/451 | 336/451 | 335/451 |
| Web + Enterprise 拒答 | 69/128 | 70/128 | 69/128 |

普通题仅诊断，Web 未重新请求或改答。规则覆盖面很窄，尚未验证未见数据上的推广能力。完整原文/原图选择保留了证据，但该请求仍耗尽输出预算，后续简化需要处理选择输入和任务复杂度。

独立审计脚本：[analysis/audit_abstention_v16_20260922.py](analysis/audit_abstention_v16_20260922.py)。结果：[JSON](analysis/abstention_v16_result_20260922.json)、[Markdown](analysis/abstention_v16_result_20260922.md)。审计封禁网络、凭证、模型和 Judge 入口，重建全部 211 题的程序提案及选择输入，核验原句、组件、图像、精确评分来源和最终应用范围；未修改 runtime 或任何冻结结果。
