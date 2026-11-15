# Web medium v21：完整运行与合并计分

`start_web_medium_p8_rpm40.py` 从 Web medium 原始轨迹重新检索，按
source → Web v11 → v13 → v17 → v21 运行全部 **240 题**（72 道拒答、168 道普通题）。
代码位于独立的 `web_fresh_v21_medium_p8_rpm40_code/`，不读取旧 Web v11
结果或 small 结果。Enterprise medium 也必须单独完成；只有两个 medium v21
运行均完成后，才能计算 451 题的总分。

## 远端启动

把 `web_fresh_v21_medium_p8_rpm40_20261008.tar.gz` 放到远端项目目录，执行：

```bash
cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-ai-search/shisheng02/LongMemEval-V2-upstream-gateway
conda activate tool_rubrics
sha256sum -c web_fresh_v21_medium_p8_rpm40_20261008.tar.gz.sha256
tar -xzf web_fresh_v21_medium_p8_rpm40_20261008.tar.gz
sha256sum -c WEB_MEDIUM_P8_RPM40_SHA256SUMS
python -u start_web_medium_p8_rpm40.py
```

长时间运行可在最后一行改用后台命令：

```bash
nohup python -u start_web_medium_p8_rpm40.py > web_medium_launcher.log 2>&1 < /dev/null &
```

启动器先做不请求模型的预检，然后从 `keys_pool/set_keys.sh` 加载凭证。
它每次自动分配新的 `runs/web_fresh_v21_medium_p8_rpm40_<随机后缀>/`，
其中 `console.log` 为日志，`launch.json` 为启动信息，`result/` 为运行产物。
不要预先创建 `result/`，也不要把已有运行目录当作新运行覆盖。

只做预检：

```bash
python -u start_web_medium_p8_rpm40.py --dry-run
```

默认寻找 `data/longmemeval-v2`，其次寻找相邻的
`../LongMemEval-V2/data/longmemeval-v2`。如数据或凭证位于别处：

```bash
python -u start_web_medium_p8_rpm40.py \
  --data-root /absolute/path/to/longmemeval-v2 \
  --keys-file /absolute/path/to/set_keys.sh
```

预检要求 `questions.jsonl`、`trajectories.jsonl`、
`haystacks/lme_v2_medium.json`，以及全部选中 Web 轨迹的截图和题图。
启动日志应显示 `domain=web`、`tier=medium` 和 240/72/168 的题集。

检索使用 `gpt-5.4-mini`、8 题并发；5 个独立 key 各限 40 RPM，
合计限 200 RPM。每次检索 attempt 上限为 3600 秒，最多 2 次。
Reader 为 8 并发、450 秒上限；v11 与后续纠错沿用冻结实验的预算和 Judge。
服务端响应与模型多轮推理仍可能使单题耗时达到数分钟。
如果 Enterprise medium 与 Web medium 共用这 5 个 key，请顺序运行；
两个各限 40 RPM 的作业同时运行会合计到每个 key 80 RPM，超过报告的 50 RPM 配额。

Web 源检索若在 Reader 开始前中断，保留原 `result/` 与提示 checkpoint，
用同一份未改动的 Web 代码先做只读恢复预检，再恢复缺失的题：

```bash
python -u resume_web_medium_p8_rpm40.py --run-dir /absolute/path/to/web_medium_run/result --dry-run
python -u resume_web_medium_p8_rpm40.py --run-dir /absolute/path/to/web_medium_run/result
```

恢复入口只接受源阶段中断、尚未开始 Reader/评分的运行，并核对原始数据、
代码、图片和已有提示 checkpoint；它不会覆盖一个已完成的运行。
现有的 `resume_enterprise_p8_rpm40.py` 只适用于 Enterprise small，
不能用于 Enterprise medium。

## 合并 Enterprise 与 Web medium

先分别确认两个运行的 `result/fresh_manifest.json`（若经过恢复，则为
`result/recovery_manifest.json`）均已完成。使用两个运行的真实 `result/`
路径执行：

```bash
python combine_fresh_medium_v21.py \
  --enterprise-result /absolute/path/to/enterprise_medium_run/result \
  --web-result /absolute/path/to/web_medium_run/result \
  --output-dir /absolute/path/to/new_combined_result
```

合并器逐题验证 211+240 的完整覆盖、medium 原始数据一致、五阶段完成态、
v21 的拒答应用规则、结果文件哈希与指标，然后写出
`combined_metrics.json` 和 `combined_predictions.jsonl`。旧 Web v11、small、
未完成或被修改的产物会被拒绝。省略 `--output-dir` 可只在终端打印指标。

本实验的 v13/v17/v21 是 Enterprise 结构规则向 Web 的原样迁移；
其中部分候选条件针对 ServiceNow 控件，Web 题不满足时会跳过，
因此 Web v21 可能与 Web v11 接近。最终纠错只应用于数据集标记的拒答题，
普通题保留本轮 Web v11 的答案；这属于分层开发实验口径，
不是端到端标签盲评估。没有真实 medium 运行产物前，不报告总分。
