# Enterprise fresh v21：32 个检索 worker，Embedding 批处理并行

入口为 `run_enterprise_fresh_v21_p32_e4.py`，调用冻结的完整 fresh v21 流程。检索模型为 `gpt-5.4-mini`，Embedding 模型为 `userprofile_gotchas`。

| 设置 | 原入口 | 新入口 |
| --- | ---: | ---: |
| Building prompts 题目 worker | 8 | 32 |
| 单次 Embedding 文本列表可同时请求的批数 | 1 | 4 |
| 整个进程的 Embedding 请求并发 | 原先受 8 个题目 worker 限制；共用索引首次构建为 1 | 显式限制为 32；共用索引首次构建为 4 |
| 每个 Embedding 请求的文本数 | 最多 8 | 最多 8 |
| Reader 并发 | 8 | 8 |

Embedding 请求完成顺序可以不同，返回向量仍按原始文本位置合并并使用原有归一化。共享索引仍只构建一次。各题检索、Reader、Judge 的模型和提示词、Top-10、thinking、预算、超时及重试政策沿用原方法。

32 是同时进行的题目数，不是每分钟请求数。一次检索可能有多次模型调用。程序没有固定 RPM 限速器，修改客户端并发不会提高服务端配额。[OpenAI Docs](https://developers.openai.com/api/docs/models/gpt-5.4-mini) 列出的该模型 Tier 1–5 RPM 分别为 500、5,000、5,000、10,000、30,000；内网网关的实际 RPM/TPM 需以网关配置或返回的配额信息为准，不能套用公开表推断。

## 切换运行

运行中的 ThreadPoolExecutor 不支持热调。若要立即使用新配置，需要停止旧进程并从一个新输出目录开始。本入口不复用旧运行的检索检查点。

代码包自带 `enterprise_fresh_v21_p32_e4_code/` 目录。在旧仓库根目录解压，会得到独立代码目录，不覆盖旧代码。原入口会在阶段之间核验代码清单，因此不要将新文件直接拷入旧入口正在使用的 `evaluation/`、`memory_modules/` 或根目录。

在旧仓库根目录执行以下命令；将 `DATA_ROOT` 改成实际完整数据集路径。如果旧任务还在运行，要切换时先在旧任务终端按 Ctrl+C，并等待进程退出。

```bash
export KEYS_FILE="$PWD/keys_pool/set_keys.sh"
export DATA_ROOT="$PWD/data/longmemeval-v2"
FRESH_RUN="$PWD/runs/enterprise_fresh_v21_p32_e4_$(date +%Y%m%d_%H%M%S)"

tar -xzf enterprise_fresh_v21_p32_e4_update_20260922.tar.gz
cd enterprise_fresh_v21_p32_e4_code
sha256sum -c ENTERPRISE_FRESH_V21_P32_E4_SHA256SUMS

python -u run_enterprise_fresh_v21_p32_e4.py \
  --data-root "$DATA_ROOT" --output-dir "$FRESH_RUN" --dry-run

set -o pipefail
python -u run_enterprise_fresh_v21_p32_e4.py \
  --data-root "$DATA_ROOT" --output-dir "$FRESH_RUN" \
  2>&1 | tee "${FRESH_RUN##*/}.log"
```

模型、配置和全量范围会打印两部分。先查看 `retrieval_parallelism` 的 `prompt_build_max_workers=32` 和 Embedding 参数，再查看原有完整计划中的 Reader 参数；Reader 的 8 并发是独立配置。正式开始后会看到 `Building prompts ... with 32 workers`。

`00_source/retrieval_runtime_policy.json` 记录本次并发设置，并纳入 source 阶段的文件哈希。顶层 `fresh_manifest.json` 的 `identity.source_argv` 记录 32 个检索 worker，代码哈希覆盖新的 launcher 和 Embedding 适配层。首次 source 结束后会恢复 Embedding 原实现，再运行后续修正阶段。

最终仍由顶层 `aggregated_metrics.json` 报告 Enterprise 211 题、拒答 56 题及普通 155 题的得分。方法仍按数据集拒答标签决定是否应用 v13/v17/v21 修正；并发调整不会把这套开发集分流方法变成不依赖题类标签的评测。

## 新增代码与离线测试

- `run_enterprise_fresh_v21_p32_e4.py`
- `evaluation/fresh_embedding_parallel.py`

原有 launcher 与冻结方法文件保持原字节。代码包包含运行依赖，不含密钥、数据集和实验输出。

```bash
python -m unittest tests.test_fresh_embedding_parallel \
  tests.test_enterprise_fresh_v21_p32_e4 \
  tests.test_fresh_enterprise_reader tests.test_fresh_enterprise_stages \
  tests.test_enterprise_fresh_v21 -q
```

验证仅使用模拟 Embedding/API 和合成问题，不启动真实模型负载；服务端能否稳定承受新并发仍取决于实际网关容量。
