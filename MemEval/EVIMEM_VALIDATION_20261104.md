# EviMem 最终修订链、预算基线与外部验证

当前状态（2026-11-05）：用户已授权真实实验。网关已成功返回 Sol Reader `gpt-5.6-sol-2026-07-09` 和 GPT-5.2 Judge `gpt-5.2-2025-12-11`；端到端小批量 72/72 个结果已通过，98 次请求零失败；LongMemEval 候选验证已完成 106 题、2,544 项评分及分析；LoCoMo 全量生成进行中。实时记录见 `EVIMEM_LIVE_RUN_20261105.md`。论文未修改。

本次实际执行协议是 `experiments/evimem_validation_sol_v1.json`：Reader low reasoning，每次 completion 上限 2,400 tokens；Judge none reasoning，上限 512 tokens。协议绑定的本地数据位于 `data/evimem_validation_20261105/{locomo_sol_development,longmemeval_sol_candidate}/`。原 GPT-5.2 Reader 协议仍作为备选。网关记录：`artifacts/evimem_gateway_probe_20261105_network.json`。

## GPT-4 下线后的模型方案

当前默认协议是 `experiments/evimem_validation_gpt5_v1.json`。早期 GPT-4 草案 `experiments/evimem_validation_v1.json` 仅保留历史记录，不再作为运行默认。

| 角色 | 默认请求模型 | 参数及用途 |
| --- | --- | --- |
| 初始答案、PG、VAR、AR、VCR、两类基线 | `gpt-5.2` | `reasoning_effort=none`，每次输出上限 2,400 tokens，要求响应快照 `gpt-5.2-2025-12-11` |
| LoCoMo Judge | `gpt-5.2` | 独立请求，沿用 relevance / completeness / accuracy 三维 rubric，输出上限 512 tokens |
| 原版 LongMemEval Judge | `gpt-5.2` | 保留原生五路 rubric，严格 yes/no；评分模型已不同于官方旧 GPT-4o 配置 |
| 可选第二 Reader | `gpt-5.6-sol` | 已有网关实验标识；需确认当前接口可用，并在新协议中声明实际返回模型与 reasoning 参数 |

主方案只需要一种模型服务，不需要 GPT-4、额外 embedding 或 proposition extraction API。Reader 与 Judge 是不同请求，**同一模型不构成跨模型独立评审**。跨模型复验可以用当前可用的 Sol、Gemini 或 DeepSeek；各自需要固定协议和相同模型内的完整对照，不将不同模型的结果拼接成一条流水线。

OpenAI 官方文档已核对：GPT-5.2 支持 Chat Completions、structured outputs 和 `none` reasoning；GPT-5.1 页面当前标记 deprecated，故不作为新默认。2026-11-05 已进行两次真实网关探测，两种模型均成功。

- https://developers.openai.com/api/docs/models/gpt-5.2
- https://developers.openai.com/api/docs/models/gpt-5.1

若使用 Sol，复制协议到新文件，设置 `reader_model`、`reader_response_model` 和实际 `reasoning_effort`，然后重新绑定数据。Judge 保持 GPT-5.2。旧协议下的已生成答案不得自动作为另一 Reader 的 SC/PG。

## 实验内容

八组输出为 SC、PG、VAR、VAR_AR、VAR_VCR、VAR_AR_VCR、GENERIC_REVISION、CRITIQUE_REWRITE。VAR 表示在 PG 后运行 VAR。VAR_AR_VCR 是完整最终链；VAR_VCR 是此前缺少的 VCR-only 因子对照。所有修订臂从同一个 Reader 的 SC/PG 出发，共享同一个冻结原始证据池。

GENERIC_REVISION 每轮直接进行证据辅助修订；CRITIQUE_REWRITE 交替生成批评和重写，奇数个剩余调用执行一次自检重写。两类基线均可看到原始记录、SC 和 PG，避免 AR 独占额外的历史答案。这里实现的是明确公开的通用基线，不声称它们是任何已发表方法的官方复现。

注册的增量调用上限为 1、3、7，所有方案每次输出上限相同。**相同上限不代表实际 token 消耗相同**：报告必须同时给出实际 input/output/reasoning tokens、调用数和延迟。预算不足以完成验证时保留上一个已完成的答案；网络错误不计为成功 KEEP。

新上游协议是确定性的 session BM25，5 个 seed 加邻接会话，整会话不截断，证据池序列化字符上限 240,000，然后复用 RSR → LR → SC → PG。所有臂采用同一池。该新协议不等同于历史 dense/BM25 proposition 导航，不能直接把结果与旧 63.52 或 66.41 分数当作同设置比较。

## 数据与“新测试”范围

- `data/evimem_validation_20261104/locomo_gpt5_development/`：1,986 题、10 个来源组；明确是 development，不能再事后切分成独立测试集。
- `data/evimem_validation_20261104/longmemeval_gpt5_candidate/`：官方原版 LongMemEval-S cleaned 500 题，通过已用 question ID、问句、原始 session 排除后保留 106 题。此前同级 MemoryAgentBench 使用了 300 个官方 ID，共 394 题涉及已用问题或来源。
- 这 106 题标记为 **candidate**，不是已确认的真正新测试。现有会话去重只覆盖可审计的本地使用史；它不证明不存在其他服务器上的开发使用，更不证明训练数据无污染。
- 106 题的共同干扰会话形成一个来源连通组。分析器不输出误导性的零宽 group-bootstrap 区间；可以给描述性分数，强泛化证据仍需更多独立的新会话。
- `external-conversations` 适配器支持之后独立采集的新对话。首次使用声明必须绑定 source、exposure ledger 和 protocol 的 SHA256；声明是使用史记录，不能把已用数据变成新数据。

生成器只读取 `inputs.jsonl`。reference、category、原生 `_abs` ID 和答案标签只存在 `targets.jsonl`，由独立评分阶段读取。LME 的问题日期和观测到的会话日期仍保留；source ID 在输入侧使用不携带答案类别的标识。

数据准备命令见 `scripts/prepare_evimem_validation_data.py --help`。原始数据和暴露登记的文件哈希记录于 `data/evimem_validation_20261104/DATA_PROTOCOL.md` 及各数据包 manifest。

## 运行方式

在 `MemEval` 目录执行，使用现有 `.venv/bin/python`。凭据从 `READER_API_KEY(S)` / `EVALUATOR_API_KEY(S)` 读取，缺省使用 `OPENAI_API_KEY(S)`；端点从角色 `BASE_URL`、`GATEWAY_BASE_URL` 或 `OPENAI_BASE_URL` 读取。脚本不需要把密钥写入命令行或配置文件。

只做预估，不创建 API client：

```sh
.venv/bin/python scripts/run_evimem_validation.py plan \
  --data data/evimem_validation_20261104/locomo_gpt5_development \
  --budgets 7
```

小规模联通与格式检查（会调用模型；其结果不能用于随后宣称同题独立测试）：

```sh
.venv/bin/python scripts/run_evimem_validation.py run \
  --data data/evimem_validation_20261104/locomo_gpt5_development \
  --output data/evimem_validation_runs/gpt52_locomo_smoke \
  --limit 20 --budgets 7 --workers 2 --rpm 60
```

正式开发集完整链和基线，用新目录执行全部题目：

```sh
.venv/bin/python scripts/run_evimem_validation.py run \
  --data data/evimem_validation_20261104/locomo_gpt5_development \
  --output data/evimem_validation_runs/gpt52_locomo_full \
  --budgets 7 --workers 4 --rpm 60

.venv/bin/python scripts/run_evimem_validation.py score \
  --data data/evimem_validation_20261104/locomo_gpt5_development \
  --output data/evimem_validation_runs/gpt52_locomo_full --rpm 60

.venv/bin/python scripts/analyze_evimem_validation.py \
  data/evimem_validation_runs/gpt52_locomo_full --bootstrap-draws 50000
```

预算曲线在独立输出目录运行 `--budgets 1 3 7`。所有预算、模型、样本 ID、源码和提示词哈希进入 run identity；resume 必须使用原参数。程序共享 VAR/AR 和已评分的相同答案，不重复物理请求。变更模型、代码、协议或 case 集合需要新目录。

LongMemEval 外部候选验证使用相同命令，将 `--data` 换为 `longmemeval_gpt5_candidate`、`--output` 换新目录即可，输出保持 candidate。只有完成使用史确认、冻结声明并生成合格数据包后才使用 `--require-fresh`；目前该选项会正确拒绝候选包。

新模型协议重新绑定数据：

```sh
.venv/bin/python scripts/run_evimem_validation.py rebind \
  --data data/evimem_validation_20261104/locomo_gpt5_development \
  --protocol experiments/your_frozen_protocol.json \
  --output data/evimem_validation_20261104/your_protocol_development
```

## 结果与用量审计

每个 run 生成 `results.jsonl`、`scores.jsonl`、不可混用的 stage/request checkpoints、`physical_usage.json`，分析后生成 `RESULTS.md` 与 `report.json`。默认不对漏题、未完成或未评分结果报告完整分数。

`reader_usage` 是每个实验臂独立执行时的逻辑增量成本，`upstream_usage` 每题共享一次；不能把多个臂的逻辑费用之和当作实际账单。实际物理调用和失败尝试由 `physical_usage.json` 单独统计。缺少 usage 或原始延迟的缓存被标为成本未知，不能以零代替。

已生成不调用模型的计划：

- `artifacts/evimem_validation_gpt5_locomo_plan.json`
- `artifacts/evimem_validation_gpt5_longmemeval_plan.json`

单个 7 次上限的完整八臂设计，保守计数上界为 LoCoMo 79,440 个 Reader 请求、15,888 个 Judge 请求；106 题外部候选为 4,240 / 848。它们故意未扣除共享阶段、未路由问题和重复答案评分，所以不是实际调用量或费用预测。正式费用应以小规模联通检查的 token 记录和实际服务商单价估算。

离线验证覆盖完整生成→重启复用→评分→统计、gold 隔离、同预算上限、模型不匹配、缓存篡改、缺失计费信息及请求失败。所有测试使用模拟响应，没有产生可写入论文的新实验结论。
