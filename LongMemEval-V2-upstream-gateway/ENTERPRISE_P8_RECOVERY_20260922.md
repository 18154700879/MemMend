# 从中断的 Building prompts 恢复

原日志表示同题的两次完整 Agent 尝试各达到 1200 秒，随后旧失败保护终止了整批。该时限包括多轮模型请求、工具调用、SDK 退避与本地限流等待；不是单个 HTTP 请求或 Reader 的时限。原日志没有逐题的限流等待分解，不能据此判断主要瓶颈。

将 `enterprise_p8_recovery_20260922.tar.gz` 放到远端仓库根目录，然后执行：

```bash
cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-ai-search/shisheng02/LongMemEval-V2-upstream-gateway
tar -xzf enterprise_p8_recovery_20260922.tar.gz
python -u resume_enterprise_p8_rpm40.py
```

入口不依赖旧终端变量，会在本仓库 `runs/` 下寻找有检查点且在 source 阶段中断的 p8/rpm40 运行。只有一个候选时自动选择；若有多个，错误中列出路径，使用 `--run-dir /绝对路径/result` 指定。`--project-root` 可用于从其他工作目录启动。凭证沿用旧 `launch.json` 记录的位置，或默认 `keys_pool/set_keys.sh`；可通过 `--keys-file` 指定。

单独检查、不运行模型：

```bash
python -u resume_enterprise_p8_rpm40.py --dry-run
```

恢复前验证原始数据与 211/56/155 题范围、原方法配置和代码哈希、每条检查点的哈希/题号/顺序/haystack，以及保存的消息和图片字节。检查通过后打印 `verified_checkpoints=N/211`。N 以实际落盘文件为准，可能与退出前的进度条不同。

## 恢复策略

- 成功检查点在原目录中复用，只提交缺少检查点的题。进度条显示本次待处理题目数。
- 检索仍为 8 workers，5 个 key 各 40 RPM；Embedding 每次最多 4 批并行。每次检索尝试的整体墙钟时限从 1200 秒提高到 3600 秒，仍保留原来的两次尝试和一次 SDK HTTP 重试。启动及 429 冷却策略不变。
- 3600 秒仍包括限流等待，不是扣除等待后的执行时限。新 `attempt_timing.jsonl` 分题/分尝试记录限流等待、请求次数及其余墙钟时间；其余时间包含网络、模型、工具、SDK 退避及清理，不能当作纯模型耗时。取消清理也可能令实际返回稍晚于时限。
- 单题耗尽超时时，不取消其他题；其他题继续完成并保存检查点。批次结束若仍有超时题，明确报告缺题并退出，禁止 Reader/评分。再次执行恢复命令，只补缺少检查点的题。
- 429、鉴权或连接等服务错误耗尽原重试后仍停止整个请求池，避免继续产生无效负载。
- 全部 211 个检查点完整后，严格 SSE Reader 才开始。Reader 仍为 8 并发、thinking 开启、450 秒截止；后续 v11→v13→v17→v21 使用原实现。

此入口只处理尚未进入 Reader/评分的 source 中断。不接受 p32 旧失败结果、已开始 Reader 的运行或后续阶段恢复。成功检索允许正常空证据，非服务错误仍按原方法处理；完整检查点不等于每题都检索到了证据。

## 保存与结果

原 `fresh_manifest.json` 和冻结代码保持原字节。恢复运行写独立的 `recovery_manifest.json`，记录原运行指纹、复用检查点、恢复代码、超时策略及各完成阶段哈希。成功结束以该 manifest 的 `outcome=complete` 和原输出目录顶层 `aggregated_metrics.json` 为准；旧 fresh manifest 仍记录初次中断。

每次恢复的诊断保存在 `result/recovery_history/invocation_*/`，包括逐次限流日志、逐 attempt 计时、延后处理的超时题号、原元数据快照。原生 resume 清理涉及的失败题轨迹和旧共享工作区会移入该目录，已完成题引用的图片先保存字节，再在原路径恢复。成功检查点不改写。控制台日志在 `result/recovery_launch_logs/launch_*/console.log`。

现有 v21 使用数据集拒答标签决定是否应用部分修正的评测政策保留；模型消息不包含这些标签。恢复保留先前同一次数据集运行中生成的检索结果，不复用旧答案或评分。

所有本地验证使用合成数据、模拟检索/Reader 或禁用网络的预检。未在本地调用真实模型，新的时间上限不能保证每题必然完成。
