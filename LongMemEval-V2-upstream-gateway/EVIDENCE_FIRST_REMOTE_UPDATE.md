# 远端更新与运行

**超时补丁：** 如果已开始运行并遇到大量 `attempt_timeout` / `missing_output_file`，
请使用新包 `semantic_top10_evidence_first_timeout_hotfix_20260910.tar.gz`，
按 [超时修复与续跑说明](EVIDENCE_FIRST_TIMEOUT_HOTFIX.md) 更新。下文保留首版包的部署记录。

补丁包：`semantic_top10_evidence_first_update_20260910.tar.gz`。
适用于已有 LongMemEval-V2 项目、完整数据和模型接口的实验服务器。
包内路径相对于项目根目录，包含当前配套运行代码；解压会覆盖对应源码文件。

## 本轮核心文件

```text
memory_modules/action_timing.py
memory_modules/evidence_first.py
memory_modules/complete_evidence.py
memory_modules/agentrunbook_c_v2.py
evaluation/run_eval.py
run_navigation_mode_foreground.sh
run_evidence_first_foreground.sh
```

如果远端和本机上一轮代码完全一致，核心更新就是以上 7 个文件。
如果远端仍是较早的 semantic_top10 版本，推荐解压完整包：包内还带有匹配的
`memory_modules/`、评测 harness、断点恢复、数据适配、Python 依赖声明、相关测试和说明。
完整文件及 SHA-256 列在 `EVIDENCE_FIRST_UPDATE_SHA256SUMS`。
包内不包含数据集、模型、密钥、运行结果或 `.git`。

## 解压和验证

先进入远端项目根目录，再执行以下命令；将压缩包路径替换成实际上传位置。
在没有正在运行的评测进程时更新源码，避免一次实验混用不同版本。

```bash
cd /path/to/LongMemEval-V2-upstream-gateway
tar -xzf /path/to/semantic_top10_evidence_first_update_20260910.tar.gz
sha256sum -c EVIDENCE_FIRST_UPDATE_SHA256SUMS

# 激活原来运行 semantic_top10 的 Python 3.11 环境
python -m unittest tests.test_evidence_first tests.test_complete_evidence -q
```

本轮没有新增第三方 Python 依赖。已有环境若缺少依赖，使用包内声明补齐：

```bash
python -m pip install -r requirements.txt
```

## 启动完整评测

默认读取 `data/longmemeval-v2` 和 `keys_pool/set_keys.sh`。
如在其他位置，可设置 `DATA_ROOT=/absolute/path/to/data`、`KEYS_FILE=/absolute/path/to/set_keys.sh`。
launcher 使用 PATH 中的 `python3`，应与刚才测试的 Python 环境一致。

```bash
# Enterprise：211 题，先运行这一组
DOMAIN=enterprise bash run_evidence_first_foreground.sh

# Enterprise 完成后，运行 Web：240 题
DOMAIN=web bash run_evidence_first_foreground.sh
```

新结果位于 `runs/upstream_gateway_<domain>_semantic_top10_evidence_first_<timestamp>_<pid>/`。
开始新方法时不要设置 `RESUME=1` 或指向旧 semantic_top10 的 `RUN_DIR`。
只恢复已经启动过的 evidence-first 运行：

```bash
DOMAIN=enterprise RESUME=1 RUN_DIR=/absolute/path/to/evidence_first_run \
  bash run_evidence_first_foreground.sh
```

若需要调整并发与重试，可使用以下统一设置；做新的 A/B 对照时两组必须使用同样设置：

```bash
export PROMPT_WORKERS=5
export RETRIEVAL_TIMEOUT_SECONDS=1200
export RETRIEVAL_MAX_ATTEMPTS=2
export RETRIEVAL_API_MAX_RETRIES=1
```

只启动新方法即可完成本轮探索。需要严格同配置 A 对照时，另运行：

```bash
DOMAIN=enterprise NAVIGATION_MODE=semantic_top10 READER_EVIDENCE_MODE=agent_spans \
  bash run_navigation_mode_foreground.sh
DOMAIN=web NAVIGATION_MODE=semantic_top10 READER_EVIDENCE_MODE=agent_spans \
  bash run_navigation_mode_foreground.sh
```

实现与验证说明见 `EVIDENCE_FIRST_20260910.md`。当前尚无新版准确率结果，
完成 211 + 240 题后再报告 Combined 分数。
