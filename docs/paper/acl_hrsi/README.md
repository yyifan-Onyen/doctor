# HarnessRSI 论文（harness RSI 新方向，ACL 长文初稿）

题目：*Asking, Listening, or Pleasing the Judge? Frozen-Weight Harness Self-Improvement versus Reinforcement Learning for Doctor Agents*。
目录结构和排版约定与参考稿件 [SuffiCE](/home/local/PARTNERS/yz646/virtual_clinic/paper/) 和姊妹稿 [PatientRSI](/home/local/PARTNERS/yz646/virtual_clinic/virtual_patient/docs/paper/) 一致（ACL 模板）。
[论文 PDF](HarnessRSI.pdf) · [主文件](HarnessRSI.tex) · [研究计划 GOAL](../../../.agent/GOAL.md) · [文献 SURVEY](../../../.agent/SURVEY.md) ·
[试点记录](../../exps/2026-12-02_hrsi_pilot.md) · [大纲、占位符与不一致清单](docs/outline.md)

2026-12-02 按 GOAL 起草，写到“只缺实验数字”为止：所有结果数字都是红色 `\todo{}`（“?”）或 `\todo{说明}`（方括号）；
结果段落按 GOAL §4.9 的三种情形各写一支（`\todo{S1: ...}`、`\todo{S2: ...}`、`\todo{S3: ...}`），测试解封后保留成立的一支。
2026-12-03 按修订 Am25–Am38 更新：OpenAI API 12-03 起停用，官方栈 O 只在试点中用过，所有测试行改在栈 A（gpt-oss-120b 担任全部角色）上测，
GPT-5 列与第 11–12 行（GPT-4.1 作医生）取消；相同系统规则（Am37）；逐提案门控统计（新附录 L）；API 花费定稿 24.81 美元，全部在试点。
2026-12-03 晚改为 S3 写法（GOAL §4.9 补充规则，Am40、Am40-note）：六个 HarnessRSI 迭代都在 3 轮后停在 $H_0$、无一接受，失败本身作为结果报告，论文以分析为主；
新增 §5.2（表 2，由 `make rounds` 从六个冻结运行的账本生成）；S1/S2 分支已删，S3 的结论句仍是 `\todo`。
2026-12-05 填入 A 栈主表：表 1、表 3、附录 L（新，主表统计与数据核查，表 15–17）和正文中所有 `\mt...` 数字由 `make main`（`hrsi/paper_main.py`）从封存的测试运行生成；
摘要、引言、§5.1、§5.3、结论、Limitations、附录 G/H 已按结果改写。结论是两条否定结果：HarnessRSI 没有接受任何编辑（等于第 1 行），
且没有任何系统在主终点上超过未改动的基座（Doctor-R1 与基座无可检出差异）；MAQuE 准确率按 Am39 判定属探索性。RQ2 与消融仍是 `\todo`。
记录：[docs/exps/2026-12-05_main_table_stackA.md](../../exps/2026-12-05_main_table_stackA.md)；修订 Am41（消融至多 3 轮）、Am42（拆封后确定的分析规则）。
2026-12-05 上午填入 RQ2：表 4、附录 M（新，RQ2 Details，差值表）和所有 `\rq...` 数字由 `make rq2`（`figures/src/rq2_table.py`）从 RAID `runs/hrsi/rq2/results/` 生成；
§5.4、摘要、引言、结论、Limitations、附录 G 的评委校验表已按结果改写。E1（ASI）与 J_same 核查待补跑（Am43、Am44），消融表改为实际要跑的五个迭代。
记录：[docs/exps/2026-12-05_rq2_and_validation.md](../../exps/2026-12-05_rq2_and_validation.md)。
2026-12-05 中午填入 E1（ASI 补跑）、J_same 核查与消融：消融表、`\ab...` 数字由 `make abl`（`figures/src/abl_table.py`）从 RAID `runs/hrsi/*-abl-*-s6221/` 的账本与封存测试生成（`tables/ablations.tex`、`tables/abl_facts.tex`）；
§5.5 重写，摘要、结论各加一句消融结论，引言贡献 (1) 限定为“从官方提示出发”，局限与附录 O（Method Ablations）按结果改写，决定表加 Am46。
记录：[docs/exps/2026-12-05_ablations_gpu01.md](../../exps/2026-12-05_ablations_gpu01.md)。
2026-12-05 下午定稿：占位符清零。参考文献逐条核实（7 条待核实条目全部核到来源，两条再评估论文改名为 `wang2026rethinking`、`nguyen2026where`，相关句子按摘要改写）；
开销表由 `make cost`（`figures/src/cost_table.py`）从运行日志生成，GPU 小时一列因没有计量而删除；病例框由 `make cases`（`figures/src/case_studies.py`）从账本与封存测试逐字生成；
相关工作表 EvoClinician 一格与 Ethics 的 AI 助手声明填好；按严格审稿人的读法通读并收紧措辞；正文为此删去约 20 行以保持 8 页。全程不用 GPU、不调用付费 API。
记录：[docs/exps/2026-12-05_paper_final.md](../../exps/2026-12-05_paper_final.md)；修订 Am47。
旧方向（DoctorRSI 成对病例）的论文在 [../naacl/](../naacl/)，本目录与它无关，也不改动它。

## 现状（2026-12-05 13:40 编译，定稿）

- `make` 无错误、无 Overfull、无未定义引用或文献；只有窄列表格、文献和提示附录中的 Underfull 提示。
- 共 39 页：正文（摘要至结论）8 页，结论恰好结束于第 8 页末（没有余量，正文再加一行就会溢出），Limitations 与 Ethics 在第 9–10 页，参考文献第 10–13 页，附录 A–R 第 13–39 页。
- **占位符为零**：`grep -rn '\\todo\|TODO' HarnessRSI.tex contents/ tables/ figures/*.tex acl_bibtex.bib` 没有输出（不分大小写的 `todo` 也没有）；`\todo` 宏已从主文件删除，
  生成脚本若再遇到待填的值会打印未定义的宏，编译直接失败。PDF 文本中没有 “TODO” 或 “[?]”。
- 开销表（表 13，附录 J）由 `make cost` 从运行日志求和生成：调用数、token（提示 / 生成）、墙钟时间，以及试点的 API 花费 24.81 美元。**没有测量的量不报**：GPU 小时与能耗没有计量
  （模型服务被并发运行共用，`servers.tsv` 的起止记录不全），这一列已删除；Doctor-R1 的训练开销不是我们的，不报；墙钟时间含排队，只在标题点名的两组内可比。
- 病例框（附录 R，图 2–5）由 `make cases` 从运行账本和封存测试逐字摘出，选例规则写在各图标题里：完整门控唯一接受的编辑（A6，MAQuE；规则里的例子在医学上是错的，门控检验的是效果不是内容）、
  主迭代中进入确认后被拒的 3 个提案（筛选与确认两组数字）、只凭筛选接受的 2 条规则（新病例上为负）与一条测试回复、无门控三轮后的 MAQuE harness（提示被改坏、打开候选问题模块）。
- 参考文献 50 条，全部有来源注释，原 7 条待核实条目都已核到来源（见 [docs/citation.md](docs/citation.md)）；`yue2025does` 因正文删句而不再被引用，已移出。
- 主表数字是 `tables/main_facts.tex` 里的宏（`\mt...`，`make main` 生成），账本数字是 `tables/rsi_facts.tex`（`\rsi...`，`make rounds`），RQ2 数字是 `tables/rq2_facts.tex`（`\rq...`，`make rq2`），消融数字是 `tables/abl_facts.tex`（`\ab...`，`make abl`），都勿手改；
  其余数字来自 GOAL、SURVEY、`docs/exps/` 与 RAID 中已定的记录，每处在 LaTeX 注释或生成文件的表头中写明来源。
- 第 9–10 行按 Am37 写作“= row 1”；第 13 行等于第 3 行（D3 在两个 benchmark 上都选了官方提示）；第 4、11–12、14 行没有测试运行。
- 消融（Am43、Am45、Am46）：只跑了 A2a（两个 benchmark）、A2b（HealthBench）、A6（两个 benchmark），各一个迭代、一次测试。凡提到消融的地方（摘要、§5.5、结论、Limitations、附录 O、表标题）都写明“各一个迭代、探索性、未校正”；
  A2b 的测试损失旁边写明回复变短（2,004 对 2,909 字符，按长度斜率约合 5.6 分中的 2.7 分）；MAQuE 无门控的 Test-X 没跑（表中 n.t.）；HealthBench A6 与第 2 行是同一个 harness（表中“= r2”）。
- 严格审稿式通读后的写法（详见 [docs/exps/2026-12-05_paper_final.md](../../exps/2026-12-05_paper_final.md)）：正文不含任何“HarnessRSI 有提升”的表述；份额估计量 ρ 在 §5.4 给出文字定义、附录 F 给出公式；
  E1 写明“200 个最小 case id 中的 74 对，非随机样本”，E5 写明“300 个改写中只有 27 个通过内容检查”，都紧挨着数字；“匹配预算”改为“匹配 rollout 预算”，并写明按 token 计 GEPA 与 ACE 用得更多；
  引言不再说“此前没有工作报告这些检查”，只说 Doctor-R1 自己的评测没有。

## 目录

| 位置 | 内容 |
|---|---|
| [HarnessRSI.tex](HarnessRSI.tex) | 主文件：SuffiCE 的宏包，另加 `newunicodechar`（规则渲染中的 “—”）、`\method`、`\hlfirst` / `\hlsecond`（SuffiCE 的浅蓝底色框，Am20）与记号宏（见 [docs/notation.md](docs/notation.md)）；依次 `\input` `contents/00`–`08`，`\appendix` 后接 `contents/10_appendix` |
| [contents/](contents/) | `00_abstract`、`01_introduction`（RQ1–3、贡献、三种写法）、`02_related_work`、`03_preliminaries`（MAQuE、HealthBench、划分、三套评测栈、读取器、终点与统计）、`04_method`（harness、迭代信号、一轮、两阶段门控、停止与复现、单次调用版）、`05_experiments`（设置、§5.2 自我改进停在 $H_0$、RQ1 固定系统与优化器、RQ2 问诊还是写法、RQ3 消融）、`06_conclusion`、`07_limitations`、`08_ethical_considerations`、`09_acknowledgments`（匿名期间不编译）、`10_appendix`（A–R） |
| [tables/](tables/) | 每表一个文件，booktabs、标题在表上方。正文：`main_results`（表 1，GOAL §4.3 第 1–14 行）、`rsi_rounds`（表 2，逐轮失败统计，`make rounds` 生成，勿手改）、`contrasts`（表 3，主对比）、`rq2_decomposition`（表 4，E1–E6）；`rsi_facts`（正文宏，生成）。附录：`ablations`（A1–A6）、`related_comparison`、`splits`、`stacks`、`hyperparameters`、`judge_validation`、`decisions`（表 10 D1–D8；表 11 修订 Am1–Am40 与 Am40-note，按主题分组）、`r1_reported`、`cost`（表 13，调用数、token 与墙钟时间，`make cost` 生成，勿手改）、`budget`（OpenAI API 花费明细，全部在试点）、`per_iteration`、`gate_stats`（逐提案门控统计，由 `make gates` 生成，勿手改）。迁移分析因 $H_t=H_0$ 无定义，它的占位表移到 [archive/rq3_transfer.tex](archive/rq3_transfer.tex)，不编译 |
| [figures/](figures/) | 方法图 `harnessrsi_method.pdf`（TikZ，源码 [figures/src/harnessrsi_method.tex](figures/src/harnessrsi_method.tex)）；[prompt_templates.tex](figures/prompt_templates.tex)（提示原文，由 [figures/src/prompt_templates.py](figures/src/prompt_templates.py) 生成，每个框标明文件与 sha）；[case_studies.tex](figures/case_studies.tex)（附录 R 的四个病例框，由 [figures/src/case_studies.py](figures/src/case_studies.py) 生成，勿手改；来源与选例规则在脚本头部）；[figures/src/cost_table.py](figures/src/cost_table.py)（生成 `tables/cost.tex`）；[figures/src/gate_table.py](figures/src/gate_table.py)（生成 `tables/gate_stats.tex`）；[figures/src/rsi_rounds.py](figures/src/rsi_rounds.py)（生成表 2 与 `tables/rsi_facts.tex`） |
| [docs/](docs/) | [大纲、GOAL 图表编号对照、占位符与运行的对应、三种写法、不一致清单](docs/outline.md)、[记号表](docs/notation.md)、[参考文献说明与核实结果](docs/citation.md)（中文） |
| [acl_bibtex.bib](acl_bibtex.bib) | 50 条，正好是被引用的条目；每条上方注释写明来源（官方 BibTeX 导出、SURVEY 行号加 arXiv 导出的作者表，或姊妹稿 bib）；没有待核实条目 |
| `acl.sty`、`acl_natbib.bst` | 从 SuffiCE 原样复制 |

## 构建

只用 CPU，不调用任何模型或 API；各生成目标只读 RAID 上的运行记录（`make main`、`make abl`、`make cost` 另在 RAID `runs/hrsi/paper_main/` 写缓存与 JSON）：

```bash
cd digital_doctor/docs/paper/acl_hrsi
make            # 先由 figures/src 重建方法图，再 tectonic -X compile HarnessRSI.tex
make figures    # 只重建方法图
make prompts    # hrsi/ 或 hbench/ 中的提示改动后重新生成 figures/prompt_templates.tex
make gates      # 重新生成 tables/gate_stats.tex（只读 RAID，标准库）
make rounds     # 从六个冻结运行的账本生成 tables/rsi_rounds.tex（表 2）与 tables/rsi_facts.tex（正文宏）
make main       # 从封存的 A 栈测试运行生成表 1、表 3、附录 L 各表与 tables/main_facts.tex（\mt... 宏）；需 numpy（doctor-rsi 环境），约 20 秒
make rq2        # 从 RAID runs/hrsi/rq2/results/ 生成表 4、附录 M 的差值表与 tables/rq2_facts.tex（\rq... 宏）
make abl        # 从消融运行的账本与封存测试生成 tables/ablations.tex 与 tables/abl_facts.tex（\ab... 宏）
make cost       # 从各学习运行的日志与封存测试汇总生成 tables/cost.tex（表 13）；首次约 1 分钟，之后读缓存
make cases      # 从账本与封存测试逐字生成 figures/case_studies.tex（附录 R）
make clean
```

Python 脚本都用 doctor-rsi 环境的解释器（Makefile 中的 `PY`，`-I`）运行，不用系统 Python。`make prompts`脚本只用 `ast` 解析代码、读取提示文件，不导入项目模块。生成的框标题含文件名与内容 sha 前 8 位，
提示改动后重跑即可看出哪些框变了。`make gates` 先运行 `hrsi/gate_report.py` 更新 `runs/hrsi/gate_stats/`（不在本目录做），
再生成表格：某个 benchmark 的三个迭代都冻结后才列出它的逐提案行；`gate_stats/` 早于冻结时直接读运行账本。表头注释写明源文件的 sha256。

## 改名

方法名只在 `HarnessRSI.tex` 中定义一次：`\newcommand{\method}{HarnessRSI}`。正文、表格和图注都用 `\method{}`；
方法图（`figures/src/harnessrsi_method.tex`）与 `docs/*.md` 中的名字需手动替换。GOAL §1 规定不用 MedicalRSI 或 MedRSI（已有同名工作）。

## 数字从哪里来

论文里已经没有占位符。再有运行封存或重跑后，按下面的对应重新生成，再 `make`，并检查正文是否仍在 8 页以内（现在没有余量）：

| 内容 | 命令 | 读什么 |
|---|---|---|
| 表 1、表 3、附录 L、`\mt...` | `make main` | 封存的 A 栈测试运行（`summary.sealed.json` 存在才计入） |
| 表 2、`\rsi...` | `make rounds` | 六个冻结迭代的账本 |
| 附录 N 逐提案门控统计 | `make gates` | `runs/hrsi/gate_stats/` 与冻结账本 |
| 表 4、附录 M、评委校验数字、`\rq...` | `make rq2` | `runs/hrsi/rq2/results/`、LLM 标注者一致性文件 |
| 消融表、`\ab...` | `make abl` | `runs/hrsi/*-abl-*-s6221/` 与其封存测试 |
| 开销表 | `make cost` | 各学习运行的 `budget.json`、`rollouts/*.jsonl`、`reflection_calls.jsonl`、`llm_calls.jsonl`，封存汇总的 `generate.calls` 与 `grade.calls`（测试侧患者、评委、读取器、评分器的调用数与 token），试点的 `cost_ledger.jsonl` |
| 病例框 | `make cases` | 消融与主迭代的 `edits.jsonl`、`harness/v*.json`、`replication.json`，封存测试的对话与评分 |

致谢（`contents/09_acknowledgments.tex`）在匿名期间不编译，录用后由作者填写。
