# Web A2 复核诊断导出

本次导出用于查看“按评测仍然错误，但核验保留原答案”和“REVISE 提议被校验拒绝”的具体来源。更新后的 `export_abstention_review_cases.py` 新增 `--scope all`；默认仍仅导出拒答题，旧命令保持兼容。

将更新后的单文件脚本上传到远端项目根目录，覆盖同名导出脚本，然后在之前的实验终端执行（保留行尾反斜杠）：

```bash
python3 export_abstention_review_cases.py \
  "$WEB_A2_DIR" \
  --scope all \
  --output web_a2_diagnostic_cases_20260916.json
```

如果新开了终端，可先重新设置变量：

```bash
WEB_A2_DIR="$PWD/runs/upstream_gateway_web_prefilter_top10_20260901_130444_review_conditions_a2_web_20260915"
```

输出文件在项目根目录。它必须是新文件，不能放进原始运行或核验目录中；若同名文件已存在，请改用新输出文件名。

按用户贴出的最新补跑结果，预计摘要为：

| 字段 | 预期 |
|---|---:|
| `exported_count` | 240 |
| `diagnostic_counts.wrong_kept_supported` | 32 |
| `diagnostic_counts.correct_kept_supported_control` | 124 |
| `diagnostic_counts.revision_proposed` | 8 |
| `diagnostic_counts.rejected_revision_final_unapplied` | 6 |

这些数字由当前文件动态计算；不会按旧题号名单选择，也不会把输出强制凑成这些数量。不同诊断组可以重叠，题数不能直接相加。

每题包括问题、原答案、最终答案、原评分、参考答案、从 `prompt_rows.jsonl` 读取的原始保存来源、来源截断标志、两轮核验回复、解析后的提议、校验错误和引用详情，以及补读内容。全部题一起导出，以保留正确对照。JSON 的 `runs[0].diagnostic_groups` 列出分组题号，`cases[*].diagnostics` 给出逐题标签。

被拒提议按**任意一轮** `proposal.decision == REVISE` 且 `validation.valid == false` 识别，不要求最终状态是 `invalid_review`。因此第一轮被拒后改为 KEEP、UNRESOLVED 或第二轮调用失败的题也能找到。若后续已成功应用修订，会另列 `rejected_revision_later_applied`；两轮均被拒时计一题、两轮。两道其余 REVISE 题也会保留，便于检查为何没有实际改答。

只读已保存文件，不调用模型、检索、Judge 或重新校验，不改原结果/断点。原始来源哈希与 manifest、题号覆盖和已有输入哈希会交叉核对；导出期间输入文件变化则拒绝输出。该导出脚本不属于 A2 的方法指纹文件，更新它不会使已有 resume 失效。

图片仅保留路径，嵌入的 data URL 字节被省略。若判断依赖视觉证据，需要后续补充相关图片。导出能判断的是**本次保存来源**是否足够，不能据此断言整个轨迹库没有证据。被拒提议没有独立评分，不能因为被拒就认定校验规则误拦。
