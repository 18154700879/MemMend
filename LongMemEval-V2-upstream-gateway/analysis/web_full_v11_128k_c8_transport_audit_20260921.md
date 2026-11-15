# Web v11 128k/c8 传输与时间审计

运行指纹：0acb4eef7088335558c10a0567a7ff6c29efb8dd391eab3c399ab633dad52a19。只读审计 1812 个导入文件，前后哈希相同。使用逐次调用、阶段manifest、聚合指标和随包日志；没有模型调用或重评分。

日历时间：2026-09-21T06:44:40.446069+00:00 至 2026-09-21T09:38:06.244911+00:00，共 10405.799 秒（173.43 分钟）。Reader墙钟累计 163.55 分钟，评分 6.61 分钟。未发现隔夜空档。

| 阶段 | 请求数 | 状态 | Reader秒 | 评分秒 | 准备秒 | 局部并发峰值/均值 |
|---|---:|---|---:|---:|---:|---|
| v5 | 233 | ok=179, client_timeout=51, upstream_error=3 | 4594.580 | 161.894 | 8.986 | 8/7.70 |
| v6 | 233 | ok=185, client_timeout=32, upstream_error=1, output_token_limit=15 | 4136.689 | 152.009 | 13.243 | 8/7.69 |
| v9 | 65 | ok=63, output_token_limit=1, stream_incomplete=1 | 406.271 | 49.562 | 32.217 | 8/6.79 |
| v10 | 88 | ok=81, output_token_limit=7 | 675.224 | 31.402 | 75.095 | 8/7.19 |
| recovery | 0 | 零请求 | 0.037 | 1.601 | 0.549 | 0/N/A |

619次调用合计：{'ok': 508, 'client_timeout': 83, 'upstream_error': 4, 'output_token_limit': 23, 'stream_incomplete': 1}。五阶段各一次invocation，全部resume=false；每条调用round=1、attempt=1，无记录内重试。恢复阶段仅选中6题，全部缺保存来源，故没有模型请求。

83次超时占累计请求时长 49.9%。这里累计请求时长为并发任务之和（74804.082秒），不能与日历时间相加。

| 阶段/状态 | 次数 | 耗时p50/p95/max秒 | 首字节p50/p95秒 | 零final数 | completion p50/max（有usage） |
|---|---:|---|---|---:|---|
| v5/client_timeout | 51 | 450.00/450.00/450.00 | 2.66/5.79 | 51 | unknown |
| v5/ok | 179 | 40.82/216.89/391.17 | 3.13/13.18 | 0 | 1403/11690 |
| v5/upstream_error | 3 | 6.66/11.11/11.60 | 6.66/11.11 | 3 | unknown |
| v6/client_timeout | 32 | 450.00/450.00/450.00 | 3.19/12.35 | 32 | unknown |
| v6/ok | 185 | 47.93/232.25/413.01 | 3.33/13.54 | 0 | 1353/11894 |
| v6/output_token_limit | 15 | 143.48/440.49/440.99 | 3.59/8.28 | 15 | 16384/16384 |
| v6/upstream_error | 1 | 11.92/11.92/11.92 | 11.92/11.92 | 1 | unknown |
| v9/ok | 63 | 27.35/123.57/173.47 | 3.46/16.15 | 0 | 2056/10824 |
| v9/output_token_limit | 1 | 155.31/155.31/155.31 | 3.17/3.17 | 1 | 16384/16384 |
| v9/stream_incomplete | 1 | 17.55/17.55/17.55 | 2.83/2.83 | 1 | unknown |
| v10/ok | 81 | 36.74/104.34/166.53 | 4.04/16.95 | 0 | 3219/8939 |
| v10/output_token_limit | 7 | 181.87/200.87/208.26 | 3.37/14.11 | 7 | 16384/16384 |

83次超时均在配置的450秒客户端截止；并非部署端500秒触发。超时的首末字节、final/reasoning字符统计见JSON。88次调用缺usage；不能从SSE字节或字符推算已消耗token。v5的179条成功请求最高11690 completion tokens，没有成功请求用到超过旧32k的预算。

4次上游错误来自3题，均是HTTP200 SSE中的BadRequestError，已保存类别context_or_request_limit。0382ed92在v5/v6均被拒；3b8210a1在v5被拒、v6进入推理后超时；762d34b8在v5被拒、v6成功（prompt_tokens=139956）。这提示长输入与128k输出预留组合需要核对，但错误原文未保存、两阶段提示词不同，不能断言精确的服务端限制。

v9题e77d1287在17.546秒提前断流：没有DONE、没有finish、没有final，已收到4598个reasoning字符。它与450秒超时不是同一种错误。没有本次命中响应体上限的记录。

| 阶段外操作 | 耗时秒 |
|---|---:|
| v9_generation_snapshot_start → v9_generation_snapshot_ready | 0.423 |
| v10_generation_snapshots_start → v10_generation_snapshots_ready | 1.217 |
| v10_score_reference_binding_start → v10_score_reference_binding_ready | 1.295 |
| recovery_reference_validation_start → recovery_reference_validation_ready | 44.273 |

五阶段准备累计 130.091秒；上表快照/引用校验累计 47.208秒。把Reader、评分和这些准备时间从总时长扣除后剩 19.231秒，用于输出写盘、hash复核、切换等未单独计时操作；不能把剩余时间进一步精确分摊。

四个实际发请求阶段的局部重叠峰值均8，recovery零请求。全部请求记录模型userprofile_reader_2，thinking=true；v5=131072，其余=16384，450秒截止、无即时重试。所有wire_request_verified=false，因此参数吻合不能表述为已抓包验证，也不能据此证明四实例分配均衡或算力充足。

详细UTC阶段时间线、所有调用统计、usage、错误类别及本地源码哈希匹配见同名JSON。
