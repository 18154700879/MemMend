# LongMemEval-V2 Small：优先跑的五个任务

这是给远端 Agent 的执行交接稿，覆盖全部 451 题（Enterprise 211，Web 240）。按**五个实际任务**计：FULL、NSTR、NIV、ST-10、LA-10。FULL 是新消融的必要基线；NSTR 和 NIV 测 V21 结构修正及独立选择；ST-10 与 LA-10 单独构成论文 Label-aware 导航主张的配对对照。ST-10/LA-10 的初答分数不能直接与带 V11→V21 修订的 FULL 比较。

## 先完成一次性准备

在服务器定位 LongMemEval-V2-upstream-gateway、原始 Small 数据目录及现有凭据文件。不要输出密钥内容。锁定同一代码提交、questions.jsonl、trajectories.jsonl、haystacks/lme_v2_small.json 和截图文件；所有任务都用该冻结版本，按 Enterprise 211 + Web 240 核对唯一 (domain, question_id)。每个正式任务用全新的输出目录，先做无网络 dry-run 和少量题接线检查，再跑 451 题。五项顺序执行，不并发争用同一额度；Enterprise 旧 p8 启动器假设五把独立 key、每把 40 RPM，须与实际配额核对，Web 导航 shell 本身没有同等 RPM 守卫。

现有 run_enterprise_fresh_v21_p8_e4_rpm40.py **不是 FULL**：run_abstention_v12.py 的后续修正应用仍按数据集 abstention 标签分流。现有入口没有 --variant、NSTR、NIV 开关；Web Small 没有可直接使用的完整 fresh V21 总入口；combine_fresh_medium_v21.py 只认 Medium。请先实现并冻结新的 Small 包装器，例如 run_small_priority_v21.py，支持 --variant FULL|NSTR|NIV、--data-root、--output-dir、--full-run、--dry-run。下文三条 Python 命令针对这个**待新建**接口，不能直接对旧脚本执行。新的入口应保留每阶段身份、代码/输入哈希、请求和失败日志，并在根目录导出 predictions.jsonl、aggregated_metrics.json 与完成状态 manifest。

FULL 的 Enterprise 从 Small 原始输入重新运行 Semantic Top-10 + focused 来源、初答、V11、V13、V17、V21；Web 从 Small 原始输入重新运行预先冻结的 Semantic Top-10 来源与 Web V11，并明确以本轮新来源路径作为 run_web_full_v11_128k_c8.py 的 --source-run。Web 不运行 V13/V17/V21 是该组预先固定的域策略。先读取旧 Web V11 来源的 run_args.json 确认 Web 工具配置，再冻结新配置；不要把 Web Medium 的五阶段代码简单改名为 Small。两域不读任何历史答案或历史 Judge 分数。Enterprise 后续候选资格及应用必须只依赖题干、当前答案和原始证据；is_abstention_problem、question_type 的 -abs 后缀、eval_function、gold、Judge 分数只能在最终答案冻结后用于评分与分组。除去 v12 的应用分支，还要检查 v13/v17/v21 的选题及 label-bound 验证。做一次扰动测试：只改变基准题型/评分标签，运行时候选和最终答案身份必须不变。不能仅把 manifest 标志改成 label_blind_end_to_end=true。

建议先在服务器设置以下变量，路径由远端 Agent 填成真实绝对路径：

    export LME_ROOT=/absolute/path/to/LongMemEval-V2-upstream-gateway
    export LME_DATA=/absolute/path/to/longmemeval-v2
    export LME_KEYS=/absolute/path/to/set_keys.sh
    export LME_RUNS=/absolute/path/to/new_small_top5_runs
    cd "$LME_ROOT"

## 1. FULL：fresh、无基准标签路由

给远端 Agent：先实现上述包装器与标签扰动预检，并冻结两域模型、提示、Top-10、截图、来源预算、Reader 及 Judge、超时、重试、回退和限速策略。先打印 dry-run 的 211/240 覆盖、阶段图及模型参数，不发送请求。再正式跑 FULL；根目录分数只从本轮最终 predictions.jsonl 按唯一 (domain, question_id) 汇总，不能把历史 340/451、旧 Web 184/240、source 阶段分数填入。

    python -u run_small_priority_v21.py --variant FULL --data-root "$LME_DATA" --output-dir "$LME_RUNS/FULL" --dry-run
    KEYS_FILE="$LME_KEYS" python -u run_small_priority_v21.py --variant FULL --data-root "$LME_DATA" --output-dir "$LME_RUNS/FULL"

通过条件：全 451 题恰好一次最终答案；Enterprise 211、Web 240；所有阶段与输入文件哈希完整，manifest=complete；应用决策与基准标签扰动无关。报告 Overall、两域与四类准确率、改答/失败/回退、请求数、输入输出 tokens，以及 memory-query 和全流程耗时两个口径。

## 2. NSTR：删除 V21 结构候选阶段

给远端 Agent：在 FULL 完成后，只复用**本轮 FULL** 完整且哈希一致的来源、V11、V13、V17 检查点；Enterprise 以 V17 当前答案为最终答案，Web 保留同一 FULL Web V11 答案。不要读 2026-09 的 V17/V21 旧目录，也不要重新运行 V21 选择器。该消融位于链末端，正常情况下不需要新的模型请求；若包装器无法证明检查点身份相同，应拒绝派生而不是拼接。

    python -u run_small_priority_v21.py --variant NSTR --data-root "$LME_DATA" --full-run "$LME_RUNS/FULL" --output-dir "$LME_RUNS/NSTR" --dry-run
    python -u run_small_priority_v21.py --variant NSTR --data-root "$LME_DATA" --full-run "$LME_RUNS/FULL" --output-dir "$LME_RUNS/NSTR"

通过条件：451 题完整；Web 逐题答案与 FULL 完全一致；Enterprise 来源至 V17 的文件哈希与 FULL 相同；逐题报告相对 FULL 的错→对、对→错及净差。

## 3. NIV：删除后续阶段的独立选择器

给远端 Agent：以本轮 FULL 相同来源与 V11 当前答案起步。Enterprise V13/V17/V21 保留原候选生成、来源和格式准入；对准入的新候选直接采用，不调用这些阶段的独立 Reader 选择器；无有效候选或失败时保留当前答案。同题若有多个有效新候选，必须在见分数前冻结固定优先级，不能按 Judge 或 gold 选择。V11 的 V9/V10 比较和保护规则原样保留，Web 与 FULL 完全一致。若 V13 直接采纳改变当前答案，V17 和 V21 必须读取 NIV 的真实当前答案重新生成候选；不能复用 FULL 的旧下游结果。

    python -u run_small_priority_v21.py --variant NIV --data-root "$LME_DATA" --full-run "$LME_RUNS/FULL" --output-dir "$LME_RUNS/NIV" --dry-run
    KEYS_FILE="$LME_KEYS" python -u run_small_priority_v21.py --variant NIV --data-root "$LME_DATA" --full-run "$LME_RUNS/FULL" --output-dir "$LME_RUNS/NIV"

通过条件：451 题完整；Web 与 FULL 逐题相同；记录每次候选准入、直接采纳及保留原因；逐题报告相对 FULL 的错→对、对→错、净差、额外请求/tokens/耗时。

## 4. ST-10：语义导航初答

这是与 LA-10 配对的**导航专用**运行，不接 V11/V13/V17/V21。现有 run_navigation_mode_foreground.sh 支持此模式。两个导航任务必须使用同一 Controller、Embedding、Reader/Judge、Top-10、原始来源/截图、工具权限、回退、预算、并发和重试；两臂均显式关闭 focused（当前代码只允许 semantic_top10 使用 focused），保留 save-memory 工具和题图输入。先用固定少量题验证，再分别跑 Enterprise 与 Web 全量；shell 会在 stdout 打印自动生成的输出目录，须保存两个路径与 run_args.json。

    for domain in enterprise web; do
      DATA_ROOT="$LME_DATA" KEYS_FILE="$LME_KEYS" DOMAIN="$domain" \
      NAVIGATION_MODE=semantic_top10 READER_EVIDENCE_MODE=agent_spans \
      TOP10_FOCUSED_SEARCH=0 TOP10_MEMORY_OUTPUT_TOOL=1 TOP10_QUERY_IMAGE_INPUT=1 \
      PROMPT_WORKERS=4 RETRIEVAL_MAX_ATTEMPTS=2 RETRIEVAL_API_MAX_RETRIES=1 \
      bash run_navigation_mode_foreground.sh
    done

通过条件：211 + 240 题完整，保存每题 Top-10 候选 ID/顺序、实际来源、回退原因、最终初答及评分。合并两域时按 (domain, question_id)，不要与 FULL 做“导航增益”比较。

## 5. LA-10：Label-aware 导航初答

给远端 Agent：复制 ST-10 的全部设置，仅将 NAVIGATION_MODE 改为 label_aware_top10；仍关闭 focused。当前 LA 会改变候选及其标签/推荐跨度提示，因此 ST-10 对 LA-10 测的是**完整导航策略**，不能宣称只测排序分数，也不能由这一对分离 label matching 与 diversification。确保导航只用题干和轨迹来源，不用基准拒答标签。先同样做少量题接线检查，然后全量运行两域。

    for domain in enterprise web; do
      DATA_ROOT="$LME_DATA" KEYS_FILE="$LME_KEYS" DOMAIN="$domain" \
      NAVIGATION_MODE=label_aware_top10 READER_EVIDENCE_MODE=agent_spans \
      TOP10_FOCUSED_SEARCH=0 TOP10_MEMORY_OUTPUT_TOOL=1 TOP10_QUERY_IMAGE_INPUT=1 \
      PROMPT_WORKERS=4 RETRIEVAL_MAX_ATTEMPTS=2 RETRIEVAL_API_MAX_RETRIES=1 \
      bash run_navigation_mode_foreground.sh
    done

通过条件：451 题完整；与 ST-10 逐项比对除导航模式/生成候选提示外的配置，报告两域、四类及 Overall，逐题配对错→对/对→错、回退率和成本。若要进一步归因 label matching 或多样化，之后另跑 LA-NM/LA-ND。

## 交付与填写论文

每个任务结束给出真实命令、代码提交/哈希、输入三文件哈希、运行目录、manifest 状态、最终预测与指标路径、模型别名及可验证版本、请求/失败/429/回退统计、tokens 和两种耗时。FULL/NSTR/NIV 只彼此比较；ST-10/LA-10 只彼此比较。等五项逐题身份与配对差值通过核验后才填论文表；Small 开发记录 340/451 和 Medium 阶段诊断 322/451 均不充当新任务的分数。
