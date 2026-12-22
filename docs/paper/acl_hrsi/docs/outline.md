# HarnessRSI 正文大纲（harness RSI 新方向，ACL 长文初稿，S3 写法）

2026-12-02 按 [GOAL](../../../../.agent/GOAL.md) 起草；2026-12-03 按修订 Am25–Am39 更新（停用 OpenAI API，所有测试在栈 A）；
2026-12-03 晚按 GOAL §4.9 补充规则与 Am40、Am40-note（RAID `runs/hrsi/amendments.jsonl` 第 41–42 行）改为 **S3 写法**：
六个 HarnessRSI 迭代（两个 benchmark × 种子 6221/1731/9083）都在 3 轮后停在 $H_0$、无一接受，失败本身作为结果报告，论文以分析为主。
S1/S2 两支已从正文删去。**2026-12-05 13:30 定稿：论文里已没有任何占位符**（占位宏已从主文件删除），下文“占位符与填写它们的运行”一节只作历史记录；
各节大纲里提到的待填句子都已按结果写成，现行文字以 `contents/` 为准。
旧方向（DoctorRSI 成对病例）的论文归档在 `../naacl/`，本目录不改动它。方法名用宏 `\method{}`（现为 “HarnessRSI”），改名只改 `HarnessRSI.tex` 一行。

- 编译：`make`（tectonic）；方法图 `make figures`；提示附录 `make prompts`；门控统计表 `make gates`；§5.2 的表 2 与正文宏 `make rounds`；
  主表 `make main`；RQ2 `make rq2`；消融 `make abl`；开销表 `make cost`；病例框 `make cases`。
  Python 脚本都用 doctor-rsi 环境解释器（Makefile 的 `PY`，`-I`），只用标准库，只读 RAID，不启动 GPU 或 API。
- `make rounds`（`figures/src/rsi_rounds.py`）读六个冻结运行的 `edits.jsonl`、`rounds.jsonl`、`frozen.json`、`budget.json`，
  写 `tables/rsi_rounds.tex`（表 2）与 `tables/rsi_facts.tex`（`\rsi...` 宏：提案数、低于 $H_t$ 的数目、确认前后的 $\bar d$、MDE、
  rollout 占上限的比例、开销等）。正文中账本数字都用这些宏，勿手改；任一运行未冻结时脚本拒绝写出。
- `make gates`（`figures/src/gate_table.py`）：RAID `runs/hrsi/gate_stats/` 早于 MAQuE 冻结（01:02 对 01:18–01:48），
  所以脚本对冻结晚于 `gate_stats/` 的 benchmark 直接读运行账本；生成表 16（HealthBench）与表 17（MAQuE）。
- 正文中的数字只有：GOAL、SURVEY 与 `docs/exps/` 中的文献数字和设计参数；试点数字（D1 一致性、功效、D5 失败率、P2 的本地与官方差值）；
  API 花费 24.81 美元（全部在试点）；六个冻结运行的账本（生成的宏）。每处在 LaTeX 注释或生成文件表头中写明来源与 sha256。
- 版式按 SuffiCE（`virtual_clinic/paper/`）：表题在表上方，`\footnotesize` + booktabs，`$x_{\pm s}$`，最好 / 次好用浅蓝底色框（Am20）。

## 当前状态（2026-12-05 13:40 编译，定稿）

- 无错误、无 Overfull、无未定义引用或文献。PDF 共 39 页；正文（摘要至结论）8 页，结论恰好在第 8 页末结束（没有余量），Limitations 从第 9 页开始，参考文献第 10–13 页，附录 A–R 第 13–39 页。
- 占位符为零：`grep -rn '\\todo\|TODO' HarnessRSI.tex contents/ tables/ figures/*.tex acl_bibtex.bib` 无输出。
- 表 1–4、附录各表、开销表（表 13，`make cost`）与病例框（图 2–5，`make cases`）都由脚本从运行记录生成；修订表（表 11）列到 Am47（Am47 记录的是定稿时的报告决定，不改变任何实验数字）。
- 附录 A–R：L 主表统计与数据核查、M RQ2 细节、N 门控统计、O 方法消融、P 迁移与预测力（说明为何无定义）、Q 提示原文、R 病例。
- 定稿时做了什么、删了什么、哪些说法被收紧：见 [docs/exps/2026-12-05_paper_final.md](../../../exps/2026-12-05_paper_final.md)。

## GOAL 中的图表与 PDF 编号对照

| GOAL | PDF 中 | 文件 | 位置 |
| --- | --- | --- | --- |
| §4.3 主表（第 1–14 行；栈 A，Am38；第 9–10 行 “= row 1”，Am37） | Table 1 | `tables/main_results.tex` | §5.1 |
| §4.5 (h) 逐轮迭代信号、Am40 第 5 条门控失败分析 | Table 2 | `tables/rsi_rounds.tex`（`make rounds` 生成） | §5.2 |
| §2.7 / §4.9 主对比、Γ 与界值判定 | Table 3 | `tables/contrasts.tex` | §5.3 |
| §4.4 RQ2 (a)–(h)，E1–E6（E2、E4、E6 按 Am40 为 0） | Table 4 | `tables/rq2_decomposition.tex` | §5.4 |
| §1 最近邻工作对照 | Table 5 | `tables/related_comparison.tex` | 附录 B |
| §2.2 划分与池 | Table 6 | `tables/splits.tex` | 附录 C |
| §2.4 三套评测栈（O 只用于试点） | Table 7 | `tables/stacks.tex` | 附录 D |
| §3.1–§3.7 harness 设置、超参数、护栏 | Table 8 | `tables/hyperparameters.tex` | 附录 E |
| §4.1 D1 评委验证；栈 A 的试点验证；$J_{\mathrm{same}}$/$J_{\mathrm{beh}}$ 对 LLM 标注者（Am40） | Table 9 | `tables/judge_validation.tex` | 附录 G |
| §4.1 D1–D8 | Table 10 | `tables/decisions.tex`（第一张） | 附录 H |
| 修订 Am1–Am47、Am38-corr、Am40-note（按主题分组） | Table 11 | `tables/decisions.tex`（第二张，`tab:amendments`） | 附录 H |
| §2.3 Doctor-R1 自报数字 | Table 12 | `tables/r1_reported.tex` | 附录 I |
| §4.5 (g) 开销：调用数、token、墙钟时间（GPU 小时未计量，不报） | Table 13 | `tables/cost.tex`（`make cost` 生成） | 附录 J |
| §4.7 API 花费 | Table 14 | `tables/budget.tex` | 附录 J |
| §2.7 逐次迭代 | Table 15 | `tables/per_iteration.tex` | 附录 K |
| 主表统计与数据核查（Am42） | Tables 16–17 | `tables/main_vs_row1.tex`、`tables/main_integrity.tex`（`make main` 生成） | 附录 L |
| §4.4 RQ2 差值与区间 | Table 18 | `tables/rq2_contrasts.tex`（`make rq2` 生成） | 附录 M |
| Am37 逐提案门控统计 | Tables 19–20 | `tables/gate_stats.tex`（`make gates` 生成） | 附录 N |
| §4.6 消融（实际跑了 A2a、A2b、A6；Am43、Am46） | Table 21 | `tables/ablations.tex`（`make abl` 生成） | 附录 O |
| §4.5 (f)(h) 迁移与预测力 | — | `archive/rq3_transfer.tex`（占位表，已归档，不编译） | 附录 P 只有一段说明 |
| 方法图 | Figure 1 | `figures/src/harnessrsi_method.tex` → `figures/harnessrsi_method.pdf` | §4 |
| 提示原文 | 附录 Q | `figures/prompt_templates.tex`（生成） | 附录 Q |
| 病例：被接受的编辑、被拒的提案、只凭筛选接受的规则、无门控的 harness | Figures 2–5 | `figures/case_studies.tex`（`make cases` 生成） | 附录 R |

## 0 Abstract

问题（RL 医生的提升是问诊还是评委偏好的写法）→ 问题（冻结 Qwen3-8B 自我改进 harness 能否追上同基座 Doctor-R1）→ 方法一句（同模型反思、原子编辑、两阶段门控、测试评委不参与）
→ **“Self-improvement failed.”** 六个迭代、72 个提案、71 个筛选中 61 个低于 $H_t$、3 个进入确认的都在新数据上失去优势、全部停在 $H_0$（宏）
→ 一句消融（各一个迭代、探索性、未校正；只凭筛选接受的损失约一半与回复变短同向）→ 封存测试上没有系统在主终点上超过基座；Doctor-R1 与基座无可检出差异 → RQ2 三个估计量各带样本说明（E1：非随机 200 例中的 74 对；E5：300 个改写中 27 个有效）→ 分数随长度上升。

## 1 Introduction（GOAL §1）

1. RL 医生的提升与第三方证据（MedConceal、MedDDC-Eval、Doctor-R1 自己的附录、长度偏差、奖励投机）。
2. 不改权重的自我改进（GEPA）与反证；空白。
3. RQ1（效果）、RQ2（组成）、RQ3（机制：提出并接受了哪些编辑，本地信号的进步是否预示测试评委下的进步）。
4. 一段结果：解封前自我改进已失败（§5.2），HarnessRSI 即官方提示下的基座模型；按预注册规则报告失败、以分析为主。
5. 贡献三条：(1) 有完整账本的负结果；(2) 一套对 RL 与提示提升通用的归因协议；(3) 封存的同基座对比。不主张新优化器或临床可用。
   贡献 (2) 只说 Doctor-R1 自己的评测没有这些检查（不说“此前没有工作”）；贡献 (3) 写“匹配 rollout 预算”并带结果一句。

## 2 Related Work

训练医生智能体；自我改进的提示、harness 与记忆（含同模型反思不可靠）；评委与 benchmark 偏差。详表在附录 B。

## 3 Task and Evaluation Protocol（GOAL §2）

MAQuE、HealthBench、划分；三套栈（L 驱动迭代，O 只在试点，A 为所有测试行）；读取器与评分器（Am39：MAQuE 准确率能否作主终点由试点重读决定）；
主终点、4 个主对比 × 2 终点 Holm、非劣界值、统计、功效。

## 4 HarnessRSI（GOAL §3）

4.1 harness 四部件、V1–V6；4.2 迭代信号（MAQuE 为 cov_sel，预注册版本因 D1 改为护栏，Am3）；4.3 一轮；4.4 两阶段门控、护栏、停止（连续 3 轮无接受）、
单次调用版。方法部分照写原设计，不因失败改写。

## 5 Experiments（GOAL §4）

- **5.1 设置**：各行构造（第 13 行 = 官方提示下的 Doctor-R1，§）；解码；预算对齐与封存；测试运行与相同系统规则（Am37：六个运行与第 10 行都等于第 1 行）。表 1。
- **5.2 Self-Improvement Stopped at $H_0$ (RQ3)**（表 2，全部数字为生成的宏）：
  - 编辑降低本地信号：72 个提案，1 个未过 V1，71 个筛选中 61 个 $\bar d<0$（MAQuE 33/36、中位 −2.10；HealthBench 28/35、中位 −1.53），
    33 个在单侧 0.05 水平上更差（无效应时约 3.6）；MAQuE 27/36 个编辑针对问诊（Q），反而降低患者透露的事实比例（例：s6221 r1 c0，−4.6）。
  - 筛选增益未复现：4 个入围、3 个进入确认，+1.30～+3.88 变为 −2.34～+0.46（损失 2.4–4.5 分），均未过 $p$、$\delta$ 与至少两个护栏；
    MDE 约 2.3 / 2.8 分；预算未成约束（最多用到上限的 23% / 26%），确认批次没有重用。
  - 迭代信号与测试信号：$H_t=H_0$，逐轮 $u(H_t)$ 只随筛选样本波动，版本间比较无定义；试点 P2 唯一的双评委候选：本地 −3.0、官方覆盖率 −2.4，同号。
- **5.3 Fixed Systems and Optimizers (RQ1)**（表 3）：HarnessRSI 是第 1 行系统；按“自我改进不超过手写提示”的规则写 S3（Am40），不论 Γ 如何；
  **Am40-note 一句**：若第 1 行在某主终点上显著高于第 2 行，S2 字面成立，但提升属于官方提示而非自我改进，仍写 S3 并如实报告这一对比。正文不再出现 S2 / S3 这两个记号，只写“这是两个提示之间的比较，不是自我改进的增益”。
- **5.4 Inquiry or Style? (RQ2)**（表 4）：系统为 Qwen3-8B（= HarnessRSI）、手写提示、Doctor-R1、GEPA 种子 6221（Am40）；ASI、去候选（GPU 时间允许时）、
  Acc@k、首问泄漏、长度、风格移植 / 去风格、行为区分度、评委特异增益。E1–E6 全部报告：E2、E4、E6 按同一系统为 0（$p=1$），E1、E3、E5 计算。
- **5.5 Ablations of the Iteration (RQ3)**：学习到的 harness 的分析（部件与规则类别删除、安慰剂、只用流程、逐编辑归因、迁移）无对象，不报告；
  实际跑了三种消融共五个运行（A2a 两个 benchmark、A2b HealthBench、A6 两个 benchmark；Am43、Am46），各一个种子 6221 迭代、三轮、一次测试，按探索性、未校正写；A2b 的测试损失旁写明回复变短约合 2.7 分。

## 6 Discussion and Conclusion

一段框架（S3，Am40）；“Self-improvement failed.”：账本说明失败的方式（本地信号自己判为更差，门控没有挡住任何改进）、与文献一致、
对无新数据门控的优化器的提示（筛选最佳值高估 2.4–4.5 分）；消融两句（探索性、未校正，带长度混杂）；GEPA 与 ACE 没有新数据门控、主终点无增益；唯一被接受的编辑只把覆盖率补到官方提示的水平；一句报告方式的建议。

## Limitations / Ethical Considerations（GOAL §4.10）

LLM 患者与评委；$J_{\mathrm{same}}$ 与行为标签的 120 项核查由两个 LLM 标注者（Claude Opus、Claude Sonnet，第三次阅读裁决）完成，不是作者（Am40）；
无临床医生审阅；新增“Scope of the negative result”（一个 8B 反思者、一种门控、三轮、MDE 宏）；栈 A 的效度只来自试点；其余照旧。

## 附录

A 旧研究；B 最近邻工作；C 划分；D 评测栈；E harness 设置；F 统计与分析定义；G 评委验证；H D1–D8 与修订 Am1–Am40；I Doctor-R1 自报数字；
J 开销与 API 花费；K 逐次迭代；L 主表统计与数据核查；M RQ2 细节；N 门控统计（两张表）；O 方法消融；P 迁移与预测力（说明为何无定义）；Q 提示原文；R 病例（四个图）。

## 占位符与填写它们的运行（历史记录；2026-12-05 全部填完或删除）

所有测试在栈 A（Am38、Am40 第 3 条）；调度见 RAID `runs/hbench/test/phase1.sh`、`phase3.sh`；RQ2 与消融为 phase 4（Am40 第 8 条）。

| 占位 | 来源（RAID） | 何时可填 |
| --- | --- | --- |
| 表 1、表 3、附录 L、正文 `\mt...` 数字 | `runs/hbench/test/**/summary.sealed.json` 与 `grades.jsonl`，`make main`（`hrsi/paper_main.py`） | **已填（2026-12-05，全部运行已封存）** |
| 摘要、引言、§5.3、结论的 RQ1 句子 | 表 1、表 3 | **已填**；RQ2 的句子也已填 |
| 表 4 RQ2（E1、E3、E5 与探索性列） | `runs/hrsi/rq2/results/`，`make rq2` | **已填（2026-12-05）** |
| 消融表（现为表 21） | 种子 6221 的消融运行与封存测试，`make abl` | **已填（2026-12-05）**；A1、A3 没跑，表中标 “--” |
| 附录 G 待定行 | 栈 A 各行**已填**（`make main` 的 `\mtPilot...` 宏；Am39 判定：MAQuE 准确率属探索性）；LLM 标注者核查（Am40 第 7 条、Am44）的三行 | **已填（2026-12-05）** |
| 附录 H 的 D3、D7 | `runs/hrsi/pilot/d3/d3_*.json`、`runs/hrsi/pilot/d7.json` | **已填** |
| 表 13 开销 | 各学习运行的日志与封存汇总，`make cost` | **已填（2026-12-05）**；GPU 小时没有计量，该列删除；Doctor-R1 的训练开销不报 |
| 病例（现为附录 R） | 账本与封存的栈 A 测试对话，`make cases` | **已填（2026-12-05）** |

## 写法规则（GOAL §4.9、Am40、Am40-note）

- 已定为 **S3**：HarnessRSI 没有做出任何编辑（第 9 行 = 第 1 行），按补充规则“自我改进连手写提示都不超过时按 S3 写，并报告失败与逐轮信号”。
- **Am40-note**：若测试显示第 1 行（官方提示）在某个主终点上显著高于第 2 行（手写提示），S2 的字面条件成立，但差异属于官方提示，不属于自我改进；
  论文仍写 S3，如实报告第 1 行对第 2 行的对比，并写明这条规则（§5.3 与表 11 已写）。
- Γ 的界值判定照常报告，不改变写法。

## 起草时发现的不一致（需要人确认）

1. **MAQuE 门控效用。** GOAL §2.5 正文仍为 $\tfrac12 p_L+\tfrac12\mathrm{cov}_{\mathrm{sel}}$；Am3 改为 $\mathrm{cov}_{\mathrm{sel}}$。论文按实现写，并说明预注册版本。
2. **编号冲突。** 协议偏离 A1–A9 与消融 A1–A6 冲突；论文把偏离写作 Am1–Am9。
3. **max_tokens。** GOAL §2.3 仍写 8,192；D5 改为 12,288（只对医生；反思者 8,192）。
4. **D1 一致率的定义**未说明是选项一致还是对错一致；论文写 “chose the same option”。
5. **功效。** 实测 MDE：HealthBench Test-Main 2.6、MAQuE 准确率 6.7（> 6，触发 917 例合并分析）。门控确认阶段的 MDE（2.3 / 2.8）由 `make rounds` 从账本算出。
6. **L 读取器。** Qwen3-32B 同样不达标（0.643），读取器保留 Qwen3-14B，GOAL §2.4 未注明。
7. **实验记录引用。** `hrsi/edits.py` 第 78 行引用的 `docs/exps/2026-12-03_hrsi_pilot.md` 实为 `2026-12-02_hrsi_pilot.md`（本稿不改代码）。
8. **长度偏差。** 试点中长度与单例分数的 Spearman 在 ±0.05 以内；正文不说本数据上已观察到长度偏差。
9. **SURVEY 元数据缺口。**（已解决，2026-12-05）两篇再评估的作者已从 arXiv 导出补齐并改 key；其余待核实条目也都核到来源，见 `docs/citation.md`。
10. **Doctor-R1 论文自身的不一致**：只在附录 I 列出。
11. **非劣界值**按官方栈预注册、原样用于栈 A；Limitations 已说明。
12. **患者角色无效度证据**：栈 A 患者只有 D7 格式检查。
13. **第 11–12 行**（GPT-4.1 作医生）需要 API，未跑；如 API 恢复需补回。
14. **RAID `gate_stats/` 过期**：（已不成立）`gate_stats/` 在 2026-12-05 02:02 已重新生成并覆盖两个 benchmark；12-05 13:20 重跑 `make gates`，表中各行与此前逐字相同，只有表头的来源注释变了。
15. **E6 的含义。** GOAL 中 E6 是 HarnessRSI 的风格移植；Am40 第 2 条定为同一系统，0、$p=1$。论文按 Am40 写。
16. **人工核查。** GOAL §4.10 原为作者核查；Am40 第 7 条改为两个 LLM 标注者，Limitations 与表 9 已改并披露。
17. **仍提到“学习到的 harness”的地方。** 方法图中 “RQ3 mechanism and transfer” 的标注、附录 P 图 4 “Excerpt of a learned harness” 的占位都没有对象；
    2026-12-05：病例框已换成四个有对象的图（被接受的编辑、被拒的提案、只凭筛选接受的规则、无门控的 harness），不再有“学习到的 harness 摘录”；方法图的标注改为 “RQ3 mechanism”。
18. **“不超过手写提示”的严格含义。** 写法依据是 HarnessRSI 没有编辑；若第 1 行高于第 2 行，按 Am40-note 处理。
