# 将 v5 Reader 输出上限提高到 128k

新增 `run_enterprise_full_v11_128k.py`，仅调整本次讨论的 v5 阶段：

| 参数 | 原配置 | 新入口 |
| --- | ---: | ---: |
| v5 最大生成 tokens | 32768 | 131072（128 × 1024） |
| v5 SSE 累计响应字节上限 | 32 MiB | 128 MiB |
| v6/v9/v10/UNKNOWN 恢复生成额度 | 16384 | 16384 |
| Reader 并发 | 4 | 4 |
| Reader 请求绝对截止 | 450 秒 | 450 秒 |

thinking 继续显式开启，模型、Judge、提示词和选答规则沿用原配置。自部署请求实际使用的字段是 `max_tokens: 131072`。SSE 同时包含文本和事件元数据，其字节数不能直接当模型 token；相应提高接收上限用于避免旧字节限制先于新 token 上限截断。

## 同步和运行

这是增量更新，前提是远端已安装之前的全量 v11 代码包。新包只新增入口、本文档及校验清单，不覆盖正在运行任务使用的旧代码。把 `enterprise_full_v11_128k_update_20260920.tar.gz` 放到远端仓库根目录后：

```bash
tar -xzf enterprise_full_v11_128k_update_20260920.tar.gz
sha256sum -c ENTERPRISE_FULL_V11_128K_SHA256SUMS

export KEYS_FILE="$PWD/keys_pool/set_keys.sh"
python run_enterprise_full_v11_128k.py \
  --source-run runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050 \
  --output-dir runs/enterprise_full_v11_v5_128k_20260920 \
  --expected-questions 211 \
  --dry-run
```

如果凭证脚本在别处，替换 `KEYS_FILE`。应看到全部 211 题、v5 的 `max_completion_tokens: 131072` 和 `response_body_limit_bytes: 134217728`；预检不调用模型。

正式运行：

```bash
set -o pipefail
python -u run_enterprise_full_v11_128k.py \
  --source-run runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050 \
  --output-dir runs/enterprise_full_v11_v5_128k_20260920 \
  --expected-questions 211 \
  2>&1 | tee enterprise_full_v11_v5_128k_20260920.log
```

预算改变会改变运行身份，必须使用上面的新输出目录。此命令是新配置的全量运行，会重新生成候选，不会把旧 32768-token 阶段冒充 128k 阶段，也不是只补跑此前截断的 32 题。新配置执行中断后可用相同命令恢复。原来的 32k 任务仍使用原入口与原目录。

输出布局与原全量入口一致，最终指标在新目录的 `aggregated_metrics.json`，最终答案在 `predictions.jsonl`。方法身份为 `enterprise_full_saved_evidence_v11_v5_128k`，各阶段均绑定新入口与原全量入口的代码校验值。

## 时间限制

131072 是允许生成的上限，不会强迫模型生成到这个长度。部署支持这个额度也不代表所有请求都能在 500 秒内生成完；客户端仍在 450 秒截止。因此，提高额度可能让部分原先刚超过 32k 的答案完成，也可能把长请求从 `output_token_limit` 变成 `client_timeout`，不能保证消除全部失败。

输入与输出还需共同满足部署上下文限制。这里沿用用户说明的 256k 上下文能力，未擅自放宽上下文或部署超时；本地预检验证客户端构造和保存源完整性，不是服务端接收额度的实测证明。
