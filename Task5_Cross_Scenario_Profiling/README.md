# Task 5 · Cross-scenario profiling

Team 16 · Chen Yang (cy2882)

- [五页英文报告](Team16_Task5_Profiling.pdf) 可作为 Final Project 的分析章节。第 1–2 页是 Pump3 正式实验和复用分析，第 3 页对照 GPU 及服务端阶段，第 4 页分析 Chiller6，第 5 页解释业务行为与 PPS。
- [中文详解](REPORT_zh.md) 含实验口径、正式与诊断指标、两条故障时间线、评分解释和答辩时需要说明的限制。
- [figures](figures/) 内有 5 张 300 dpi 英文 PNG，可独立放进小组演示。图 1、2 为正式结果，图 3–5 为诊断分析。
- [tables](tables/) 保留所有派生 CSV，单位见列名。空值表示没有对应观测或分母为零。

本任务重新处理同学采集的 trace、逐请求记录和正式实验汇总，未启动新 GPU 测量。正式性能只引用 Pump3。Chiller6 的 experiment.json 描述了正式计划，当前附件没有相应 Team 主包，不能补造正式数字。可直接阅读本文件夹的报告、图和表，重跑脚本时需要原始目录。

## 本地复现

保持本目录与 `Chiller6_ScenarioA_Profiling`、`Pump3_ScenarioB_Profiling` 同级。Pump3 正式包位于后者的 `Pump3_ScenarioB_Team`。从本目录依次运行，数据分析只需 Python 3.10+ 标准库。绘图另需 NumPy 和 Matplotlib，已在本机 Anaconda 环境验证。

```powershell
python -B scripts/traces.py
python -B scripts/analyze.py
& "$env:USERPROFILE/anaconda3/python.exe" -B scripts/report.py
```

其他系统可用安装了 NumPy 和 Matplotlib 的 Python 执行第三条命令。脚本按自身路径定位输入，不改原始文件。请保留 Python 断言检查。报告文字为本次数据撰写，替换数据后需重新解读。中文报告为独立撰写的静态文档。

## 数据索引

| 输出表 | 原始文件或算法 |
|---|---|
| [GPU 窗口](tables/gpu_windows.csv)、[20 等分时间线](tables/gpu_timeline.csv) | 两组 index.json 和 cases/*/trace.pt.trace.json.gz。重算事件数、时长、区间并集、前缀内核调用栈关联。按 analysis/reviewed_kernel_categories.csv 分类并验证逐名称汇总。 |
| [诊断汇总](tables/diagnostic_replay.csv)、[诊断深度](tables/diagnostic_depth.csv) | diagnostics/request_results.jsonl 和 replay_benchmark_report.json。服务端阶段从 metrics_before_replay.txt、metrics_after_replay.txt 做差。 |
| [配对](tables/diagnostic_pairs.csv)、[敏感性](tables/diagnostic_sensitivity.csv) | 比对 session、clone、seq_idx、消息 SHA-256。用 case_config.original.json 中的 stop API 时间与请求起止时间求交集。 |
| [相同输入](tables/diagnostic_reuse.csv)、[设备采样](tables/resources.csv) | 先前相同请求的完成时间与当前请求开始时间比较。设备使用 resource_samples.csv 的样本算术均值和峰值。 |
| [正式比较](tables/pump3_comparison.csv)、[五次重复](tables/pump3_repeats.csv)、[分位置](tables/pump3_depth.csv) | Pump3 Team 的 evidence/{off,on}_c*.json、compare*.json 与 summary.csv。合并分位数采用原始 aggregate，按轮重算均值、样本 SD、精确 RPS 与跨轮组合范围。 |
| [固定历史](tables/fixed_history.csv)、[行为](tables/pump3_behavior.csv) | 两组 protocol/fixed.jsonl 第一条源会话的后续输入，及 Pump3 evidence/*_s3_*/ 下的 run_log.jsonl、score.json。最后一步没有后续输入，保留空值。 |

框架评分逻辑见 [score.py](../proactive-assetops-bench-main/framework/score.py) 和 [compare.py](../proactive-assetops-bench-main/framework/compare.py)。[中期报告](../Team16_MidPoint_Report.pptx) 用于确定研究目标。原始实验的采集范围与版本说明见 [场景 A](../Chiller6_ScenarioA_Profiling/README.md)、[场景 B](../Pump3_ScenarioB_Profiling/README.md) 和 [Pump3 正式实验](../Pump3_ScenarioB_Profiling/Pump3_ScenarioB_Team/README.md)。
