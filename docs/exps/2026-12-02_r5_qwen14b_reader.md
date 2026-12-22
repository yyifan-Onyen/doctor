# DoctorRSI r5：冻结阅读器换成 Qwen3-14B（`grounded-r5-*`、`grpo-r5-*`）

2026-12-02 用户决定：为统一两个项目并提速，所有 gpt-oss-20b 调用换成 Qwen3-14B（`Qwen3-14B-40c06982`，bf16，关闭 thinking）。训练配方、病例、划分、计分、选样规则与 [r4](2026-12-02_r4_grounded.md) 相同。

[作业入口 jobs.sh](../../drsi/grounded/jobs.sh) · 日志 RAID `tmp/drsi-logs-r5/` · 导出 `python3 docs/paper/naacl/scripts/export_qwen3_results.py --study r5`

## 改了什么

| 项目 | r4 | r5 |
|---|---|---|
| 阅读器（解析英文解释、训练草稿排序、盲评引文、参照医生） | gpt-oss-20b `6cee5e81`；盲评用 Harmony 推理 | Qwen3-14B `40c06982`，关闭 thinking，盲评直接作答 |
| 环境变量 | `DRSI_OSS` | `DRSI_READER_MODEL`（可指向 gpt-oss 复现 r4） |
| 阅读器 vLLM 显存份额 / 上下文 | 0.28 / 2,048 | 0.50 / 4,096 |
| 参照医生（代码中的 `20b` 臂） | gpt-oss-20b | Qwen3-14B |

主指标（结构化决策分）按隐藏病例键计分，不经过阅读器。

## 冒烟测试（4B，开发集 144 条，运行 `grounded-r5-smoke-4b`）

| | r4（gpt-oss-20b） | r5（Qwen3-14B） |
|---|---:|---:|
| 原始 4B 决策分 | 5.903 | 5.903（124/124 决策相同） |
| 原始 4B 英文解释分（prose） | 5.819 | 6.236 |
| 相同回复上阅读器标签一致 | — | 84 / 124；prose 分 Pearson 0.84 |
| 参照医生决策分 | 5.542 | 7.583 |
| 阅读器校准锚点（门槛 90%） | 17 / 24，未达标 | 13 / 24，未达标 |
| 开发集评测耗时 | — | 原始医生 13 秒，参照医生 20 秒 |

两版的锚点都未达门槛，英文解释分按协议标为探索性结果。
