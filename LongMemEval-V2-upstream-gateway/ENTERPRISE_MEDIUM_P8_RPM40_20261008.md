# Enterprise v21：medium 全流程

入口为 `start_enterprise_medium_p8_rpm40.py`，实现位于独立目录
`enterprise_fresh_v21_medium_p8_rpm40_code/`。从 medium 原始 haystack 重新检索，
运行 source → v11 → v13 → v17 → v21；不读取 small 的检索或答案。

## 远端启动

把 `enterprise_fresh_v21_medium_p8_rpm40_20261008.tar.gz` 放到远端项目目录后执行：

```bash
cd /mnt/dolphinfs/ssd_pool/docker/user/hadoop-ai-search/shisheng02/LongMemEval-V2-upstream-gateway
conda activate tool_rubrics
tar -xzf enterprise_fresh_v21_medium_p8_rpm40_20261008.tar.gz
python -u start_enterprise_medium_p8_rpm40.py
```

启动器自动检查数据、读取 `keys_pool/set_keys.sh`、生成新的输出目录并保存日志，
无需上次终端中的变量。正式调用会先执行一次无模型请求的预检。
只检查而不开始实验：

```bash
python -u start_enterprise_medium_p8_rpm40.py --dry-run
```

默认依次寻找 `data/longmemeval-v2` 和相邻的
`../LongMemEval-V2/data/longmemeval-v2`。数据目录须包含：

- `questions.jsonl`
- `trajectories.jsonl`
- **`haystacks/lme_v2_medium.json`**
- medium 中 Enterprise 轨迹引用的截图，以及问题图片

也可显式指定真实数据目录和凭证脚本：

```bash
python -u start_enterprise_medium_p8_rpm40.py \
  --data-root /absolute/path/to/longmemeval-v2 \
  --keys-file /absolute/path/to/set_keys.sh
```

启动打印 `tier=medium`，预检 JSON 中 `cohort.tier` 为 `medium`。
medium 改变检索轨迹池；题集仍为 Enterprise 211 题，56 道拒答、155 道普通题。

## 参数与输出

- 检索模型：`gpt-5.4-mini`，`xhigh`；8 道题并发。
- 5 个独立 key，每个限制 40 RPM，总计 200 RPM；HTTP 重试也通过限速器。
- 初始冷却 60 秒；429 触发共享冷却，遵守更长的 Retry-After。
- 完整检索 attempt 上限 **3600 秒**，最多 2 次，HTTP retry 为 1。
  3600 秒沿用上次 small 恢复运行的设置；原始 fresh 入口是 1200 秒。
- Embedding、Reader、Judge 和后续 v11/v13/v17/v21 的方法与冻结包一致。
  Reader 8 并发，450 秒截止；v11/v5 输出预算 131072，其余修正阶段 16384。
- 保留原有按数据集拒答类别应用修正的开发实验口径。

每次启动建立 `runs/enterprise_fresh_v21_medium_p8_rpm40_<唯一后缀>/`，
其中 `console.log` 是日志，`launch.json` 是启动参数，`result/` 是结果。
最终读取该目录中的 `result/aggregated_metrics.json`。
运行 manifest 绑定 medium haystack 的哈希和实际 source 参数；最终指标也写入 `tier=medium`。
small 的 156/211 开发结果不作为 medium 的历史达标阈值。

原 small 代码和已有结果不会被本包替换。这个入口启动全新实验；
原 `resume_enterprise_p8_rpm40.py` 验证的是 small，不能直接用于 medium。
如服务失败中断，请保留 medium 运行目录及已有 checkpoints。

## 本地核验范围

只使用合成数据和模拟阶段进行离线核验，没有调用模型、加载实际 key 或运行真实 medium 评估。
核验覆盖 medium 数据选择与哈希、缺失图片、实际参数解析、全阶段结果汇总，以及启动器预检。

```bash
cd enterprise_fresh_v21_medium_p8_rpm40_code
python -m unittest tests.test_medium_entry -q
```
