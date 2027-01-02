# 实验记录索引

每次实验一份，文件名是“日期_主题.md”，失败的、停掉的也在内。新的排在前面。现在的计划见 [实验清单](../design/plan/experiments.md)，状态见 [progress.md](../progress.md)。

## 当前研究：训练模型写出要改得更少的治疗方案

| 日期 | 记录 | 问题 | 结局 |
| --- | --- | --- | --- |
| 01-02 | [training](2027-01-02_training.md) | 用 Break-or-Feed 训练，写出的方案是不是要改得更少：主实验和两个消融 | 在跑 |
| 12-31 | [stop](2026-12-31_stop.md) | 按作者要求停下所有实验 | 已停；作者 2027-01-02 同意继续 |
| 12-31 | [cleanup](2026-12-31_cleanup.md) | 清理代码前后，奖励算出来是否完全一样 | 完全一样 |
| 12-30 | [signals](2026-12-30_signals.md) | 用什么当奖励：在没训练的方案上，哪种奖励能找出要改得更少的一份 | 做完，选 Break-or-Feed |
| 12-30 | [revision-review](2026-12-30_revision-review.md) | 现在的方案要改多少才能用 | 做完，自动评委没有通过验收 |
| 12-30 | [reward-preference](2026-12-30_reward-preference.md) | 两种奖励各自偏向什么样的方案 | 做完 |
| 12-30 | [generic-items](2026-12-30_generic-items.md) | 通用评分条目自己会不会要求助长循环 | 做完，至少 31% 的病人会 |
| 12-30 | [prompt-only](2026-12-30_prompt-only.md) | 只把手册写进提示够不够 | 做完，不够 |
| 12-30 | [judge-check](2026-12-30_judge-check.md) | 检查评委 | 没有全过 |
| 12-30 | [test-measures](2026-12-30_test-measures.md) | 测试用的自动打分 | 做完 |
| 12-30 | [verl-two-steps](2026-12-30_verl-two-steps.md) | 训练代码试跑和计时 | 做完；8B 和评委同卡失败 |
| 12-30 | [baselines](2026-12-30_baselines.md) | SFT 的参考方案和通用评分条目 | 做完 |
| 12-30 | [people](2026-12-30_people.md) | 造病人和查重 | 做完 |
| 12-29 | [plan-pilot](2026-12-29_plan-pilot.md) | 一位病人写一份方案，第一次试做 | 做完，只用来定方向 |

正式训练还没有开始，所以没有训练后的记录。

## 停掉的研究

| 日期 | 记录 | 问题 | 结局 |
| --- | --- | --- | --- |
| 12-29 | [supervise](2026-12-29_supervise.md) | AI 督导能不能看出新手治疗师的错 | 没有通过，停 |
| 12-29 | [evolve](2026-12-29_evolve.md) | 用治疗记录让治疗师 agent 自我改进 | 16 个提案 0 个通过，停 |
| 12-28 | [course](2026-12-28_course.md) | 六次会谈的暴露治疗，第一批疗程 | 第一次检查没有通过，停 |
| 12-28 | [mgate](../exps/2026-12-28_mgate.md) | 第一版 MGate，三次会谈，两个病种 | 做完，预定的支持条件没有满足 |

它们的代码 2026-12-31 从主分支删掉，见标签 [`archive/pre-cleanup-2026-12-31`](https://github.com/yyifan-Onyen/doctor/tree/archive/pre-cleanup-2026-12-31)。要重现，就取出标签再跑记录里的命令。
[FROZEN.sha256](../exps/FROZEN.sha256) 是第一版 MGate 的校验值，也要在标签里核对：`git worktree add ../doctor-old archive/pre-cleanup-2026-12-31`，进去后 `sha256sum -c docs/exps/FROZEN.sha256`。删之前核对过，全部一致。主分支里现在只剩两份测试患者还能对上。

## 更早的研究

记录和代码都在标签 `archive/revisit-2026-12-28` 里，2026-12-28 换方向时从主分支移走，没有搬回来。

| 日期 | 记录 | 问题 | 结局 |
| --- | --- | --- | --- |
| 2026-12-28 | [revisit](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/revisit/README.md) | 访谈里最后一个问题的作用；同一文件夹里还有 15 篇分项记录 | 停，论文没有投 |
| 2026-12-05 | [main_table_stackA](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-12-05_main_table_stackA.md) | HarnessRSI 的主表 | 做完 |
| 2026-12-05 | [rq2_and_validation](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-12-05_rq2_and_validation.md) | HarnessRSI 的 RQ2 和核查 | 做完 |
| 2026-12-05 | [ablations_gpu01](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-12-05_ablations_gpu01.md) | HarnessRSI 的消融 | 做完 |
| 2026-12-05 | [paper_final](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-12-05_paper_final.md) | HarnessRSI 论文定稿时的核对 | 做完 |
| 2026-12-03 | [baselines_test_phase](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-12-03_baselines_test_phase.md) | HarnessRSI 的对照和测试安排 | 做完 |
| 2026-12-02 | [hrsi_pilot](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-12-02_hrsi_pilot.md) | HarnessRSI 试点；另有 [冒烟测试](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-12-02_hrsi_smoke.md)、[题池](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-12-02_hrsi_pools.md) | 做完 |
| 2026-12-02 | [hbench_setup](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-12-02_hbench_setup.md) | HealthBench 和 MAQuE 的评测管线；另有 [试跑](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-12-02_pilot.md) | 做完 |
| 2026-12-02 | [r5_qwen14b_reader](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-12-02_r5_qwen14b_reader.md) | DoctorRSI r5，换阅读器 | 取消 |
| 2026-12-02 | [r4_grounded](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-12-02_r4_grounded.md) | DoctorRSI r4，每轮 10 步 | 中途取消 |
| 2026-11-30 | [qwen3_grounded](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-11-30_qwen3_grounded.md) | DoctorRSI，Qwen3 成对证据 | 做完 |
| 2026-11-30 | [doctor_grounded_batch256](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-11-30_doctor_grounded_batch256.md) | DoctorRSI，大批量训练 | 暂停，没有恢复 |
| 2026-11-30 | [doctor_rsi](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-11-30_doctor_rsi.md) | DoctorRSI，自由问诊；另有 [消融](https://github.com/yyifan-Onyen/doctor/blob/archive/revisit-2026-12-28/docs/exps/2026-11-30_doctor_rsi_ablations.md) | 做完 |

## 有产物、没有找到记录的

在 RAID `runs/` 里有文件夹，在上面的记录里**没有找到**它们的名字。多是试跑或服务日志，没有补写，因为当时的设置已经无法核对：
`doctor-grounded-b256-v1`、`-v2`、`-v3`，`doctor-grounded-reader-pilot`，`grounded-qwen3-1p7b-pilot2`，`grounded-qwen3-4b-pilot`，`grpo-qwen3-1p7b-mb16`，`grpo-qwen3-4b-mb16`，`grpo-trl-smoke-1p7b`，`srv-*`。
`doctor-b256-parity`、`when-recalled` 只在标签里的代码中出现（`drsi/grounded/supplement/legacy_results.py`、`revisit/recall_frames.py`）。
