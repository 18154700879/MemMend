**Enterprise v5/v6 full80：候选补充的只读审计（2026-09-18）**

最值得先验证的是保留多个已完成候选，再统一匿名比较；目前没有依据保证在 v9 的 39/80 上再增 2–3 题。v5 有一些得到来源支持的回答，在 v6 因生成截断或退为 UNKNOWN 而没有进入候选池。相反，v6 也修正过 v5 的错误，不能无条件恢复 v5 答案。

本审计比较全部 80 题的生成状态、最终候选和传输元数据，不读取 gold、候选评分或隐藏 reasoning，不按分数选候选，不调用模型，不修改旧文件。来源结论使用原题、保存 task/observation/URL/图片；既有来源审计仅作背景，本轮均核对实际 full80 输出，避免混用 dev24 答案。

源目录名称为 `upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050`，位于 `runs/`。两个完成目录后缀及 fingerprint：

| 阶段 | 后缀 | fingerprint |
| --- | --- | --- |
| v5 | `_blind_reader_v5_abs56_control24_20260918` | `4b8d5e7a108fa9221f5c55a00d6ccb507a463f84a6291a90ba153656e023de32` |
| v6 | `_facts_reader_v6_abs56_control24_20260918` | `df596d69dc1bb2ffa6e60c8868845a0bf8498239c78a83360c05e31dc555a7cb` |

两轮 source/method hashes 均匹配，全部 160 个重建 input 与 manifest/result、messages 与已有 attempt 一致。80 题的原始 catalog 和图片绑定逐题相同。因此下面的候选损失不是两轮保存检索结果发生变化；这并不证明每题已有证据都充分。

| 状态 | v5 | v6 |
| --- | ---: | ---: |
| 不同于原答的有效候选 `correction_proposed` | 32 | 31 |
| 有效但与原答相同 `unchanged_proposal` | 15 | 15 |
| `needs_evidence` | 4 | 8 |
| 传输/生成失败 `review_failed` | 24 | 21 |
| `no_saved_sources` | 5 | 5 |

v5 的 32 个不同候选，在 v6 中有 22 个仍为不同候选、7 个变成 `output_token_limit`、1 个变成 `needs_evidence`、2 个与原答相同。那 7 个依次为 `109b334c`、`12286151`、`57cd3560`、`71026f57`、`7351cbcc`、`823d133a`、`ecdb7d5e`；这里只列生成状态，不把所有候选认作正确答案。唯一退为 `needs_evidence` 的是 `bf4f8b37`。

如果将两轮所有 `correction_proposed` 按题合并、按完整文本精确去重，候选覆盖为 **41/80 题、56 个不同候选**：26 题各有 1 个、15 题各有 2 个，39 题没有不同候选。这个规则完全不需要评分信息。`99bc5d0d` 在 v5 full80 本身就是 token limit，不能把它此前 dev24 的成功算作本轮 v5 被 v6 丢失的候选。

**本轮确有证据支持的损失，以及必须保留的边界。**

| 案例 | v5 full80 实际框内答案 | v6 full80 | 来源裁定 |
| --- | --- | --- | --- |
| `57cd3560` | No such field exists in the provided evidence | 16k 触顶，无最终内容 | 完整 Mark Duplicate 弹窗支持局部否定；背景表单字段不能迁入弹窗 |
| `bf4f8b37` | The premise is mistaken; the available options are 250 GB and 500 GB [add $300.00]. | 完整输出，但框内 UNKNOWN | 规格和完整 SSD 组选项支持反前提回答；v6 框外也已识别同样证据 |
| `823d133a` | 512GB | 16k 触顶，无最终内容 | 数值正确，但实际是固定规格；框内未说明不存在可选 SSD 容量，不能保证候选完整回答了“可选择哪些选项” |
| `7df9e2ff` | The evidence does not mention a 'cooling-off rule'. It specifies a mandatory 'desired duration' of 3 days for high-risk changes. | 3 days | v5 保留 duration 与额外等待期的区别；v6 框内丢失关系纠正 |

`57cd3560` 的 `S2–S7=110d48d3:21–26` 保存了 Mark Duplicate dialog/iframe。`S2.O408/O414` 给出边界；`O423/O430` 为禁用的 State=Closed、Resolution code=Duplicate，`O440/O441` 为 Duplicate of 查询控件，之后即 Cancel/OK。原图 I1/I2/I6 显示完整弹窗，没有解释合并理由的自由文本字段；背景 Problem 表单中的 Description 在弹窗外。v5 的局部限定有依据，不能扩大成整个 ServiceNow 没有相关字段。v5 1487 completion tokens、30.10 秒正常结束；v6 16384 tokens、167.06 秒触顶，最终 content 为 0。

`bf4f8b37` 的 `S2=3c588c61:35`，`O100` 明确 “250 GB or 500GB Solid State Drive”；`O123–O131` 的完整 SSD 组只有 250 GB 与 500 GB [add $300.00]，原图展示完整组及紧随的下一选项组。v6 facts 也保存这两个明确状态，未被截断；组完整性来自原图/规格，不来自 coverage 数字。v6 可见 final 正文已复述这些证据，却在 box 中变成 UNKNOWN。v5 用 2039 completion tokens、15.81 秒完成；v6 5462 tokens、52.62 秒完成。这是反前提说明未作为最终候选保留，不能归因于本次传输失败。

`823d133a` 的 `S2=787ceaeb:14`、`O97/O104` 为 Technical Specs 下的 `512GB PCIe-based flash storage`。原图 I1 显示固定规格，可配置区是 Optional Software、Additional software requirements 与 Quantity（`O123–O140/O154`），没有 SSD 容量选项。v5 盒外解释了固定规格，但本轮完整候选仅为 `512GB`；不能用盒外说明或 dev24 的更完整回答补齐它。v5 2829 tokens、25.74 秒完成；v6 16384 tokens、128.93 秒触顶，无最终内容。

`7df9e2ff` 的 `S1=fc0e8ec3:task`、`T4–T7` 明确按 risk 给出 desired durations，高风险三天；T4 另规定不重叠、间隔不超过一小时、较高 impact 优先。v5 的完整 box 保留关系，v6 的 `3 days` 没有。它说明候选池需要保存完整解释，不能只抽取数字/名词。不过 v9 当前已保留原答，此例不能直接计作未来新增一分。

两轮上限分别为 v5 32768、v6 16384，客户端期限都为 450 秒。上述两项触顶损失发生在 129–167 秒，未触及部署的 500 秒限制；此前 v5 完成用量均远小于 16k。单次对照不能区分 prompt、facts 或生成波动的因果影响，也不能据此保证单纯加大 token ceiling 就会正常结束。

**建议一：使用全部完成候选的固定集合，保留匿名比较。**

将两个冻结生成目录中所有合法、完整的最终候选合并，按完整答案去重；不得读取评分决定是否入池。最多比较原答与两个生成答案，标签匿名且顺序确定，比较器只能选择固定答案或 TIE。无最终内容的截断请求不入池，不能读取其隐藏 reasoning 拼候选。

若下一轮以 v9 的 39/80 为配对基线，先冻结 v9 各题实际保留/选择的完整答案，TIE 或失败保留这个固定基线；不能重新把原始 38/80 当成“在 39 上提升”。v9 答案本来来自原答或 v6，精确去重后仍至多三个不同文本。建立新方法指纹和新目录，同时绑定来源、两份生成快照及基线；保持旧实验和评分原样。报告全部历史生成成本和新增比较成本。

这个改进直接覆盖“完整候选因下一轮生成失败而消失”的问题，无需先重复检索或重新生成。比较器仍必须逐项核对证据：`8bc6d989` 在 v5 是无依据的第三决策字段 Description，v6 才正确指出协议没有第三普遍字段；`ebad58ed` 的两份候选都不能填补目标查询状态缺口。候选变多不等于答案变好，57cd/bf4 是可检验机会，不是预先分配的加分名单。

**建议二：比较前统一处理明确的答案格式，避免同义表示成为新候选。**

对题面明确列出输出形式的情形，增加窄范围、确定性的格式规范：例如明确要求英语 zero/one/two/three/four/five，且答案只有一个对应整数时，将 `4` 规范为 `four`。适用于所有题，不依赖题号、评分或来源语义；不改写短语内容，不为 UNKNOWN 补答案，也不把 `3 days` 改成反前提说明。规范后的完整文本和变换理由须单独绑定哈希，在比较前冻结，不能回写旧候选或挪用旧分数。

当前 `c0593d69` 的 v5/v6 都给 `4`，来源计数为四，而题面明确要求英语单词；原答 `four` 已正确。统一规范后可精确去重，减少无意义的候选和格式退步机会。它是稳健性改进，不应宣称此题会给当前 v9 新增一分。

需要验证的是固定规则在全 80 题上的候选覆盖、选择成功率、改善/退步和独立评分稳定性。现有证据支持尝试这些规则，但不足以承诺再增 2–3 题；尤其要保留已观察到的同候选 Judge 分歧，不能挑选更有利的历史分数。
