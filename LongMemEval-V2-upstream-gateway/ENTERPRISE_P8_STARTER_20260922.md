# 新终端启动 RPM40 评估

将 `start_enterprise_p8_rpm40.py` 放到远端 `LongMemEval-V2-upstream-gateway` 仓库根目录，使用之前装好依赖的 Python 环境：

```bash
cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-ai-search/shisheng02/LongMemEval-V2-upstream-gateway
python -u start_enterprise_p8_rpm40.py
```

此命令自行完成路径检查、预检及正式运行，不依赖终端中的 `DATA_ROOT`、`KEYS_FILE` 或 `FRESH_RUN`。脚本从当前目录定位已有的 `enterprise_fresh_v21_p8_rpm40_code/`，依次检查本仓库与相邻 `LongMemEval-V2` 的 `data/longmemeval-v2`，凭证文件默认使用本仓库的 `keys_pool/set_keys.sh`。非标准位置可通过 `--project-root`、`--data-root`、`--keys-file` 显式指定。

每次启动通过 `mkdtemp` 原子创建唯一的 `runs/enterprise_fresh_v21_p8_rpm40_随机后缀/` 父目录，交给评估程序的是其中尚不存在的 `result/` 路径。旧入口仍负责创建 `result/`。预检返回错误，或预检意外创建了 `result/` 时，脚本会停止。使用 `--dry-run` 仅运行预检，不读取凭证或调用模型，但会创建父目录和启动日志。

启动时会打印 `[fresh-start] output_dir=.../result` 和 `output_exists_before_preflight=false`。同一父目录的 `console.log` 保存终端输出，`launch.json` 保存非敏感路径和评估参数。凭证脚本的输出被抑制，不保存凭证值或环境变量清单。凭证脚本在独立的位置参数作用域中加载，其 `set --` 或 `shift` 不会覆盖评估入口参数。

检索 8 并发、5 个 key 各 40 RPM、Embedding 4 批并行和 Reader 8 并发均由原 RPM40 入口负责。此脚本不修改评估方法，不覆盖或续跑旧结果。若旧任务仍运行，应先停止它再启动新任务，以免争用同一组配额。

原错误只表明评估入口解析到的输出路径已经存在。空字符串输出参数会解析成当前目录；相同 traceback 也可能由重复使用旧输出路径造成。现场具体原因需要实际 argv 或路径日志确认，不能仅凭 traceback 确定。
