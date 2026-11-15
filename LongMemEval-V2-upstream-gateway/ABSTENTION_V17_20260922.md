# 紧凑排序组件复核 v17

已采用v17结果：Enterprise 152/211、拒答26/56；Web保持184/240、拒答44/72；合并336/451、拒答70/128。相对本轮v13对照基线，新增正确1题、无回退，唯一选择请求31.855秒正常完成。这是窄范围开发集改进，尚未验证未见数据上的收益。

v13对照基线为Enterprise 151/211、拒答25/56，合并335/451、拒答69/128。前版v16只有候选潜在加分，选择请求截断，未采用其候选。

v17继续使用基于原始排序组件的程序候选，并增加未知排序控件形态、filter picker/operator最近row不一致的跳过保护。完整211题按固定题干关系和来源结构预检；命中1道普通题及1道拒答题，无题号、答案、评分或类别白名单。普通题程序答案与基线一致。生成阶段不调用模型，改答必须先经Reader选择。

本轮把复核任务限定为排序关系：给Reader每个保存状态中的完整排序组件原文与引用、所有原始任务、来源身份、以及全部原始截图。其余AXTree文字不进入请求；完整原包继续保留供离线审计。不能把抽取范围之外的信息当成不存在；默认时序和局部可见组件仍由原图核对。选择器只能选当前答案或程序候选，无法编写新答案，无法使用旧实验候选池。

Reader仍为`userprofile_reader_2`，thinking显式开启，SSE、16,384输出token、450秒期限、一次请求、无自动重试。原500秒部署上限不变。所有选择固定后才评分，普通题改答只作诊断。未命中题沿用v13答案，故全量统计不代表重新独立回答211题。

```bash
export KEYS_FILE=/Users/ss/projects_0915/LongMemEval-V2_old/keys_pool/set_keys.sh
set -o pipefail
/opt/anaconda3/envs/longmemeval/bin/python -u run_abstention_v17.py \
  --domains enterprise --controls-per-domain 155 \
  --output-dir runs/abstention_v17_20260922 \
  2>&1 | tee -a abstention_v17_20260922.log
```

新增入口与协议：`run_abstention_v17.py`、`memory_modules/abstention_evidence_v17.py`、`memory_modules/abstention_sort_candidates_v2.py`。前序实现和结果保持冻结。

## 实测

本轮已完成，并通过全部211题独立离线审计。生成阶段零模型调用：202题不符合窄问题契约、7题无来源；普通题 `0d07143c` 的程序候选等于当前答案，不发选择请求。拒答题 `50bfa714` 的唯一选择请求正常完成，`stop`、`done` 和最终选择均完整，选中的程序候选已进入本轮最终答案。

该精确答案使用原Judge配置新评分为正确，score checkpoint的来源为 `new_judge`，绑定本轮指纹 `3a38c21b2212e45f29107bc75ebf1de2cb97717f1ce338f40a79cf0a6e2da295`。没有复用v16的分数；本轮生成与最终结果共用同一精确答案评分。最终新增正确1题、无回退，区别于v16只有候选潜在加分。

| 范围 | v13基线 | v17实际最终 | 变化 |
|---|---:|---:|---:|
| Enterprise全量 | 151/211 | 152/211 | +1 |
| Enterprise拒答 | 25/56 | 26/56 | +1 |
| Enterprise普通题 | 126/155 | 126/155 | 0 |
| Web全量 | 184/240 | 184/240 | 0 |
| 合并全量 | 335/451 | 336/451 | +1 |
| 合并拒答 | 69/128 | 70/128 | +1 |

| 唯一排序选择请求 | v16完整原包 | v17组件与原图 |
|---|---:|---:|
| 输入tokens | 44,664 | 9,249 |
| 输出tokens | 16,384 | 4,153 |
| 请求秒数 | 145.381 | 31.855 |
| 结束状态 | length，最终内容为空 | stop，正常选中候选 |

这是一道请求的实测对照，不是全量模型耗时的稳定估计。v17全流程约36.0秒，含程序生成约0.05秒、选择约31.9秒和评分约3.5秒；未命中题沿用v13，因此不能称为36秒重新回答了211题。

离线审计核对了2个保存状态的完整组件原文、全部任务、2张原图及全部来源身份。选择正文约20,294字符，原完整来源正文约113,672字符；省略范围明确限定为组件之外的AXTree文字。原始输入、v13结果、Web答案及普通题应用范围保持不变。共46项离线测试通过：17项v1、6项v2、14项v16、9项v17。

审计：[脚本](analysis/audit_abstention_v17_20260922.py)、[JSON](analysis/abstention_v17_result_20260922.json)、[Markdown](analysis/abstention_v17_result_20260922.md)。完整451题导出：[predictions](analysis/abstention_v17_combined_predictions_20260922.jsonl)、[receipt](analysis/abstention_v17_combined_predictions_20260922.receipt.json)。导出已绑定审计、manifest和输出哈希；相对v13仅 `50bfa714` 改答并由错变对，全部Web值未变。

该规则只覆盖一种很窄的排序问题；这是已诊断开发集上的迭代，不代表对其余拒答原因或未见数据有效。原图已送入选择请求，但哈希和已有Judge评分本身不证明所有语义判断普遍成立。
