# 当前研究进度

**下一步。** harness RSI 方向的实验已全部结束，论文已定稿（见下一条）。剩下的事都需要作者来做：通读并决定投稿；录用后填写致谢。没有跑的实验（消融 A1、A3，MAQuE 上的 A2b，主表第 4、11–12、14 行）论文里已写明，只有在有新的 GPU 时间或恢复 API 时才需要补。旧方向（DoctorRSI 成对病例）不再继续，记录见下方历史条目。

**2026-12-05 · harness RSI 方向：论文定稿，占位符为零（已完成）。** [HarnessRSI.pdf](paper/acl_hrsi/HarnessRSI.pdf) 共 39 页，正文 8 页，编译无错误、无 Overfull、无未定义引用。开销表由运行日志求和生成：调用数、token、墙钟时间；GPU 小时没有计量，这一列删除；按 token 计 GEPA 与 ACE 用得比 HarnessRSI 多（MAQuE 每个迭代医生读入 20.0、65.7 对 10.5 百万提示 token），“匹配预算”改写为“匹配 rollout 预算”。病例框换成四个逐字摘录：完整门控唯一接受的编辑（规则里的医学例子是错的，门控只检验效果）、主迭代中进入确认后被拒的 3 个提案、只凭筛选接受的 2 条规则、无门控的 MAQuE harness。7 条待核实文献全部核到来源；按严格审稿人的读法收紧了 16 处说法，没有加强任何一处。本轮无新实验、无 GPU、无 API。[记录](exps/2026-12-05_paper_final.md)

**2026-12-05 · harness RSI 方向：消融、E1 与 J_same 核查完成并入论文（已完成）。** 五个消融迭代（种子 6221，各 3 轮）在 GPU 0–1 上学习 2 小时 19 分，随后在 A 栈测试。只凭筛选接受（A2b）的两条规则在新病例上没有增益，HealthBench 测试 −5.6（[−7.5, −3.7]）和 −3.3；无门控（A2a）MAQuE 覆盖率 −5.8、准确率 −4.6，HealthBench M-500 −2.5、Test-Hard +1.4（不显著）；从手写提示出发（A6）全门控在 MAQuE 接受了 1 条规则（全研究唯一一次），测试覆盖率比手写提示高 3.6，只到官方提示的水平，准确率无可检出变化。E1（答案敏感度）−2.6（[−8.7, 3.9]，74 例），仍分不开 Doctor-R1 与基座；J_same 评委 κ 0.77。全部属单次迭代的探索性结果；A1、A3 未跑。[消融记录](exps/2026-12-05_ablations_gpu01.md) · [RQ2 记录](exps/2026-12-05_rq2_and_validation.md)

**2026-12-05 · harness RSI 方向：RQ2 已入论文，§4.10 核查（J_beh）已做，消融在 GPU 0–1 上排队。** RQ2 的各项检查分不开 Doctor-R1 与基座（长度校正分 −0.8，[−1.8, 0.2]；风格移植 −1.3，[−6.9, 4.6]，只有 27 条有效改写）；评分随回复长度上升（每 1,000 字符 +3.0 分）；E1（ASI）因启动脚本缺陷未算，已安排补跑。消融缩减为 5 个迭代（Am43），`runs/hrsi/phase4_abl01.sh` 等 GPU 0–1 释放后自动开始。[记录](exps/2026-12-05_rq2_and_validation.md)

**2026-12-05 · harness RSI 方向：A 栈主表与论文 RQ1（已完成）。** 研究方向 12-02 起改为冻结权重的 harness RSI（Qwen3-8B，HealthBench + MAQuE，对照 Doctor-R1），计划见 [GOAL](../.agent/GOAL.md)。六个 HarnessRSI 迭代 72 个提案无一通过门控，冻结版本等于官方提示；A 栈测试中没有任何系统在主终点上显著高于未改动的基座，Doctor-R1 与基座无可检出差异（HealthBench −0.6，[−1.6, 0.4]）；MAQuE 准确率按 Am39 判定属探索性。论文（[acl_hrsi](paper/acl_hrsi/README.md)）按 S3 写成否定结果，33 页、正文 8 页，RQ2 与消融仍是占位；消融每个迭代至多 3 轮（Am41）。[主表、统计、数据异常与消融上限](exps/2026-12-05_main_table_stackA.md) · 此前的记录：[hbench 管线](exps/2026-12-02_hbench_setup.md) · [试点 P1](exps/2026-12-02_pilot.md) · [迭代池](exps/2026-12-02_hrsi_pools.md) · [冒烟测试](exps/2026-12-02_hrsi_smoke.md) · [试点 P2](exps/2026-12-02_hrsi_pilot.md) · [基线与测试阶段安排](exps/2026-12-03_baselines_test_phase.md)

**2026-12-01 · Qwen3 主表与消融（已完成）。** 在物理 GPU 4–7 上跑完 GOAL §4 的全部实验，论文表格与正文已更新。DoctorRSI 测试决策分 1.7B 1.99 → 4.35、4B 5.44 → 6.56，几乎全部来自问到两项目标属性（>99%），问到后的解释正确率与原始模型相同。重新采集只在 1.7B 上有用。4B 的 GRPO（8.17）与决策监督（8.31）把双胞胎全对率从 23% 提到 54%。[Qwen3 实验报告](exps/2026-11-30_qwen3_grounded.md) · [论文](paper/naacl/Doctor_RSI.pdf)

**2026-11-30 · 代码结构整理。** `stage3_eval/rsi` 移为顶层包 `drsi/`，LlamaFactory 移到 `third_party/`。TACT 时期的 `stage1_label/`、`stage2_train/` 及 `stage3_eval/` 其余部分原样移到 RAID `archive/tact-legacy-20261130/`。

**2026-11-30 · 成对证据使用（Qwen3-4B-Instruct-2507，暂停）。** 15:50（纽约）按用户要求暂停，保持现状作为历史附录。[大批量实验与后端复核](exps/2026-11-30_doctor_grounded_batch256.md)

**2026-11-30 · 自由问诊（Qwen3-4B-Instruct-2507，已完成）。** 原始 4B 4.69，一次性 SFT 7.98，第二轮 RSI 8.04；R2 相对原始的 3.40 分中 3.08 来自询问。论文附录保留该研究。[实验结果](exps/2026-11-30_doctor_rsi.md) · [消融与确认](exps/2026-11-30_doctor_rsi_ablations.md)
