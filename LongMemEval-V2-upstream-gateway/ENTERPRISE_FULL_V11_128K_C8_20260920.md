# Enterprise 全量 v11：v5 128k，Reader 并发 8

新增入口 `run_enterprise_full_v11_128k_c8.py`。各阶段串行执行，每个阶段的 Reader 请求并发上限为 8；这是单个客户端进程的总并发。v5/v6/v9/v10/UNKNOWN 恢复都使用这个上限。

| 参数 | 本入口配置 |
| --- | --- |
| Reader 模型 | 从源运行读取；当前源为 `userprofile_reader_2` |
| thinking | 显式 `chat_template_kwargs.enable_thinking=true` |
| Reader 并发 | 8 |
| v5 最大生成 tokens | 131072 |
| v5 SSE 累计响应字节上限 | 134217728（128 MiB） |
| 后续阶段最大生成 tokens | 16384 |
| 后续阶段 SSE 累计响应字节上限 | 33554432（32 MiB） |
| Reader 请求超时设置 | 450 秒 |
| 每次执行中，每阶段、每题的 Reader 请求次数 | 至多 1；无即时自动重试 |
| 题目范围 | 源运行全部 211 题，204 题有可用保存证据 |

沿用已有提示词、选答规则、保存证据和 Judge 配置。Reader 并发调整不修改 Judge 的重试策略。客户端使用异步超时，取消和收尾可能让实际记录耗时超过 450 秒；这不是进程级硬截止。部署端 500 秒限制仍然存在，128k 只是允许的生成额度。

## 停止旧任务并启动

在旧任务的前台终端按一次 `Ctrl+C`，等待进程退出回到 shell，保留旧输出目录和日志。为避免新旧任务同时占用服务，可同时观察后端在途请求是否已结束；客户端断开是否会立即停止后端生成取决于部署实现。

把 `enterprise_full_v11_128k_c8_update_20260920.tar.gz` 传到远端仓库根目录。远端需要已经安装原全量 v11 包。这个更新包包含新 c8 入口，以及内容不变的 128k 入口，因此不用另行解压旧 128k 更新包。

```bash
tar -xzf enterprise_full_v11_128k_c8_update_20260920.tar.gz
sha256sum -c ENTERPRISE_FULL_V11_128K_C8_SHA256SUMS

export KEYS_FILE="$PWD/keys_pool/set_keys.sh"

python run_enterprise_full_v11_128k_c8.py \
  --source-run runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050 \
  --output-dir runs/enterprise_full_v11_v5_128k_c8_20260920 \
  --expected-questions 211 \
  --dry-run
```

校验通过后再正式启动。预检不调用模型、不创建运行目录，应显示 211 题、所有阶段 `concurrency: 8`，v5 为 `max_tokens: 131072`。

```bash
set -o pipefail
python -u run_enterprise_full_v11_128k_c8.py \
  --source-run runs/upstream_gateway_enterprise_semantic_top10_saved_focused_vision_20260912_081115_3186050 \
  --output-dir runs/enterprise_full_v11_v5_128k_c8_20260920 \
  --expected-questions 211 \
  2>&1 | tee -a enterprise_full_v11_v5_128k_c8_20260920.log
```

这次使用独立的新输出目录，重新进行全量生成。不能复用旧 32k 或 128k/c4 的输出目录，因为预算、并发或入口代码改变了运行身份。旧入口与旧结果保留。

新 c8 运行被中断后，使用相同命令、相同目录恢复；已完成阶段按校验值复用，包括该阶段已经记录的失败请求。尚未完成阶段会复用已完成答案并处理待完成请求。`tee -a` 追加日志，保留中断前记录。

最终指标为 `runs/enterprise_full_v11_v5_128k_c8_20260920/aggregated_metrics.json`，最终答案为同目录 `predictions.jsonl`。方法身份为 `enterprise_full_saved_evidence_v11_v5_128k_c8`，所有阶段绑定原 full、128k、c8 三个入口及所需代码的校验值。

并发 8 的实际吞吐和失败率需要运行观测。GPU 利用率低不等于所有客户端请求都正常；提高并发不会自动修复断流、连接错误或单请求超时。
