# Enterprise：8 个检索 worker，5 个 key 各 40 RPM

入口 `run_enterprise_fresh_v21_p8_e4_rpm40.py`。用户确认有 5 个 key，各自对应 50 RPM 配额，独立配额合计为 250 RPM。本入口使用每 key 40 RPM、合计 200 RPM，并均匀发送请求，保留 20% 余量。

32 并发表示同时推进 32 道题。每道检索题包含多轮模型请求，HTTP 重试也增加请求量。若 32 个 worker 平均每 7.68 秒各发一次请求，就达到 250 RPM。单个 App 也可能先达到其 50 RPM 上限。因此 32 并发并不保证低于 250 RPM，必须对实际 HTTP 请求节流。

前一轮日志中的高速进度包含大量 `no agent-produced memory after 2 failed attempts`：题目两次请求失败后返回空证据，进度条仍增加。这不能作为检索提速的证据，也不能用来判断新方法在正常检索条件下的分数。

## 新策略

- Building prompts：8 个题目 worker。
- `gpt-5.4-mini`：实际发出的每个 HTTP 尝试都按最终 Authorization key 计数，包括 SDK 重试。
- 每 key 的相邻请求至少间隔 1.5 秒；全进程相邻检索请求至少间隔 0.3 秒。
- 配置要求 5 个不同的 key；正式开始时只验证数量，不打印 key。`--dry-run` 不加载凭证，不验证数量。
- 启动设置 60 秒冷却，可与本地索引/Embedding 预处理重叠。
- 收到 429 后，整个检索请求池共同冷却至少 60 秒；若 `Retry-After` 更长则遵守它。SDK 和整题的既有重试次数不增加。
- 既有尝试耗尽且最后状态为服务错误时，立即取消任务，阻止该题空证据检查点和后续 Reader/评分。先失败后成功的检索仍可接受；成功检索返回空证据也不被误判为服务失败。
- Embedding 保留最多 4 批同时请求、每批 8 条、全进程上限 32。Reader 保留 8 并发、thinking 和原有预算。

节流覆盖本进程的检索调用。若其他进程或机器共享同一 App，它们也消耗服务端配额；本地节流不能替其他进程限速。切换前停止上一轮任务，避免两轮争用同一组配额。

策略依据参见 [OpenAI Docs 的限速与重试说明](https://developers.openai.com/api/docs/guides/rate-limits)。内网网关以其实际 App 配额为准，官方模型 Tier 表不能代替该配额。

## 运行命令

先 Ctrl+C 停止旧任务，等待其进程退出。代码包会解压到独立的 `enterprise_fresh_v21_p8_rpm40_code/` 目录，不覆盖之前的代码。新入口使用新输出目录，从原始数据开始，不复用上轮 429 失败的检查点。

沿用当前已通过验证的 `DATA_ROOT` 和 `KEYS_FILE`。在解压前转成绝对路径：

```bash
export DATA_ROOT="$(realpath "$DATA_ROOT")"
export KEYS_FILE="$(realpath "$KEYS_FILE")"
FRESH_RUN="$PWD/runs/enterprise_fresh_v21_p8_rpm40_$(date +%Y%m%d_%H%M%S)"

tar -xzf enterprise_fresh_v21_p8_rpm40_update_20260922.tar.gz
cd enterprise_fresh_v21_p8_rpm40_code
sha256sum -c ENTERPRISE_FRESH_V21_P8_RPM40_SHA256SUMS

python -u run_enterprise_fresh_v21_p8_e4_rpm40.py \
  --data-root "$DATA_ROOT" --output-dir "$FRESH_RUN" --dry-run

set -o pipefail
python -u run_enterprise_fresh_v21_p8_e4_rpm40.py \
  --data-root "$DATA_ROOT" --output-dir "$FRESH_RUN" \
  2>&1 | tee "${FRESH_RUN##*/}.log"
```

启动计划的 `retrieval_parallelism` 会显示 8 workers、5 个 key、每 key 40 RPM、合计 200 RPM。60 秒冷却期间没有发出模型请求属于预期行为。

`00_source/retrieval_rate_policy.json`、`retrieval_rate_limit.jsonl`、`retrieval_rate_summary.json` 记录配置、逐请求等待、429 冷却和实际 60 秒窗口内峰值。只记录 `key_001` 等本次局部编号，不记录凭证、Authorization、提示词、响应正文或请求 URL。所有文件纳入 source 阶段哈希。

最终仍以顶层 `aggregated_metrics.json` 的 211/56/155 题结果为准。既有 v13/v17/v21 按数据集拒答标签应用修正的政策保留；本次是该开发集分流方法的重新检索验证。

## 新增代码

- `run_enterprise_fresh_v21_p8_e4_rpm40.py`
- `evaluation/fresh_retrieval_rate_limit.py`
- `evaluation/fresh_retrieval_failure_gate.py`

冻结旧文件保持原字节。新测试使用模拟 HTTP 和虚拟时间验证逐 key/全局节流、跨线程与事件循环、SDK 重试、全池冷却、失败检查点拦截及各适配层恢复；没有发起真实模型负载。
