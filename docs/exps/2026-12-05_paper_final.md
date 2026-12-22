# 论文定稿：占位符清零、开销表、病例框、文献核实与严格通读（2026-12-05）

目的：协调者 12-05 下午的任务。把 [HarnessRSI.pdf](../paper/acl_hrsi/HarnessRSI.pdf) 写到没有任何占位符的状态。此时所有实验已经结束，GPU 0–7 归患者项目，OpenAI API 仍停用（`runs/hbench/NO_API`）。
本轮没有启动任何 GPU 作业，没有调用任何付费 API，没有新的实验数字；所有内容来自已有的运行目录、日志、修订账本，文献核实用公开网页（arXiv、ACL Anthology、Crossref、OpenAlex）。登记为修订 Am47。

## 结论（先读这里）

1. **论文已无占位符。** 39 页；正文（摘要至结论）8 页，恰好结束于第 8 页末，Limitations 从第 9 页顶开始；编译无错误、无 Overfull、无未定义引用或文献。
   `grep -rn '\\todo\|TODO' HarnessRSI.tex contents/ tables/ figures/*.tex acl_bibtex.bib` 没有输出；`\todo` 宏已从主文件删除。上一版剩 73 处：开销表 35、病例框 36、相关工作表 1、Ethics 1。
2. **开销表（表 13）只报测量过的量。** 调用数、token（提示 / 生成）、墙钟时间，按学习迭代和按测试病例给出，全部由日志求和。GPU 小时与能耗从未计量，这一列删除，不做估计；Doctor-R1 的训练开销不是我们的，不报。
3. **病例框（附录 R，图 2–5）逐字取自运行文件。** 完整门控唯一接受的那条编辑、主迭代里进入确认后被拒的 3 个提案、只凭筛选接受的 2 条规则、无门控三轮后的 MAQuE harness。选例规则写死在脚本里并写进图题。
4. **文献。** 原先待核实的是 7 条（不是 8 条，grep 多数了一行文件头注释），全部核到来源，没有一条因核不到而删除。两条再评估论文的 key 改为 `wang2026rethinking`、`nguyen2026where`，引用它们的句子按摘要改写。
5. **严格通读后收紧了 16 处说法**（见下表），没有加强任何一处。否定结果的写法不变：正文没有“HarnessRSI 有提升”的表述，唯一被完整门控接受的编辑写作“只把手写提示的 MAQuE 覆盖率补到官方提示的水平”。

## 命令

```bash
cd /home/local/PARTNERS/yz646/virtual_clinic/digital_doctor/docs/paper/acl_hrsi
make cost     # 新：figures/src/cost_table.py → tables/cost.tex，另写 RAID runs/hrsi/paper_main/cost_table.json 与缓存
make cases    # 新：figures/src/case_studies.py → figures/case_studies.tex
make abl      # 表题加“未校正”；数字与上一版逐字相同
make rq2      # 表 4 题注写明 E1 样本；数字与上一版逐字相同
make gates    # 去掉表头注释里的占位说明；各行与上一版逐字相同
make          # tectonic，约 7 秒
grep -rn '\\todo\|TODO' HarnessRSI.tex contents/ tables/ figures/*.tex acl_bibtex.bib   # 无输出
```

脚本都用 doctor-rsi 环境的解释器（`-I`），只用标准库，只读 RAID 上的运行记录。

## 1 参考文献

规则按 `virtual_patient/docs/paper/AGENTS.md`（字段不凭记忆；条目上方写 `% BibTeX source:` 与 `% Paper source:`；key 为第一作者姓 + 年份 + 题名首个实词）。逐条结果在 [docs/citation.md](../paper/acl_hrsi/docs/citation.md)。

| key | 来源 | 结果 |
|---|---|---|
| `gong2025dialogue` | arXiv 导出 2509.24958 | 补齐 5 位作者全名；按预印本引用 |
| `feng2025doctoragent` | arXiv 导出 2505.19630 | 引 v3 的题名；作者自述的 ICASSP 2026 录用在 arXiv 上无记录，**不写入** |
| `moll2026grasp` | ACL Anthology `2026.emnlp-main.452.bib` | 改为 EMNLP 2026 正式条目 |
| `wang2026rethinking`（原占位 key） | arXiv 导出 2607.12227 | 11 位作者；key 改名 |
| `nguyen2026where`（原占位 key） | arXiv 导出 2609.02889 | 补全副标题，6 位作者；key 改名 |
| `holm1979simple` | JSTOR 记录、OpenAlex、Wikipedia 引文模板三处一致 | 6(2):65–70；JSTOR、zbMATH、DBLP 拒绝自动访问，**没有拿到官方 BibTeX**，注释里如实写明 |
| `robertson2009probabilistic` | 出版物扉页与出版社目录；Crossref | 3(4):333–389；Crossref 导出写的 4(1-2):1–174 与扉页不符，按扉页并记录更正 |

另外：36 条条目的 `X and others` 换成 arXiv 导出的完整作者表（题名与第一作者逐条比对一致）；`yuksekgonul2025optimizing` 改用 Nature DOI 的导出；`yue2025does` 因正文删句不再被引用而移出（篇幅原因，不是核实失败），现共 50 条。

两篇再评估论文原先支持的两句话与摘要不符，已改：

- 引言原写“two re-evaluations find the gains of harness evolution overstated”。Wang 等的摘要说的是 harness 演化在 Terminal-Bench 2.1 上不敌等预算的简单测试时扩展、泛化有限（在长程游戏上有增益）；Nguyen 等说的是冻结 7B 模型在 ALFWorld 上相对原装 harness 的总体增益不显著（0.657 对 0.642）。现写“harness evolution failed to beat simple baselines on Terminal-Bench and ALFWorld”，附录 B 给出两句各自的限定。
- 结论原写“harness evolution plateaus（HASE；Nguyen 等）”。Nguyen 等没有这个说法，引用删去；HASE 的原话是“Under frozen weights, performance plateaus”，句子加上 frozen-weight。

## 2 开销表

脚本 `figures/src/cost_table.py`。读的文件：

- 第 9 行：`runs/hrsi/{maque,healthbench}-rsi-s{6221,1731,9083}/budget.json`；
- 第 5–8 行：`runs/hrsi/<bench>-{er-qwen3-8b,er-doctor-r1,gepa-s*,ace-s*}/` 的 `rollouts/*.jsonl`（逐 rollout 的 token）、`reflection_calls.jsonl`、`llm_calls.jsonl`、`rollout_count.json`、`run.json`；
- 推理：封存测试汇总 `summary.sealed.json` 的 `generate.calls` 与 `grade.calls`（MAQuE Test-ID、HealthBench Test-Hard）；
- API：`runs/hbench/pilot/cost_ledger.jsonl`（每个 key 取最新一条；正式账本不存在，脚本对此有断言）。

学习阶段，每个迭代（第 7–9 行为三个种子的均值；MAQuE / HealthBench）：

| 行 | rollout | 医生 token（百万，提示 / 生成） | 本地评委调用（千） | 优化器自身模型调用 | 墙钟（小时） |
|---|---|---|---|---|---|
| 5 Qwen3-8B + 检索 | 1,600 / 2,400 | 6.8 / 11.3；0.4 / 2.9 | 41.8 / 27.3 | — | 8.3 / 5.7 |
| 6 Doctor-R1 + 检索 | 1,600 / 2,400 | 7.0 / 11.1；0.4 / 3.0 | 42.3 / 27.3 | — | 8.3 / 5.7 |
| 7 GEPA | 1,946 / 3,102 | 20.0 / 16.8；3.5 / 3.8 | 51.6 / 36.2 | 24 / 17 | 13.4 / 7.8 |
| 8 ACE | 1,907 / 2,871 | 65.7 / 11.3；14.3 / 3.5 | 40.0 / 33.5 | 948 / 1,026 | 14.8 / 8.6 |
| 9 HarnessRSI | 1,888 / 2,984 | 10.5 / 15.4；0.9 / 3.2 | 48.7 / 34.3 | 3 / 3 | 2.2 / 1.2 |

推理阶段每个测试病例的调用数与 token（医生、患者、评委与读取器、评分器）见论文表 13 (b)；第 9 行等于第 1 行。API 花费 24.81 美元，全部在试点。

**没有测量、因此不报的量：**

- GPU 小时与能耗。模型服务被并发运行共用（第 9 行的六个迭代共用三个医生副本和两个评委副本；第 5–8 行的 16 个运行共用每个模型一个医生服务和一个评委服务），`runs/hrsi/servers.tsv` 的起止记录不全，无法把 GPU 时间分摊到方法上。表中这一列删除，标题写明。
- Doctor-R1 的训练开销（作者训练的，我们只用发布的权重）。

**读表时要注意的：**

- 墙钟时间含排队等待，只在上面两组内部可比；第 9 行的 2.2 小时与 GEPA 的 13.4 小时不能直接比。
- 预算只在 rollout 数上对齐。按 token 计，GEPA 与 ACE 用得比 HarnessRSI 多：MAQuE 每个迭代医生读入的提示 token 是 10.5、20.0、65.7 百万（ACE 的 playbook 在每个提示里）；ACE 每个迭代还调用反思者与整理者约 1,000 次。这对基线有利，不影响“基线也没有在主终点上超过基座”的结论。正文 §5.1 加了一句，摘要与贡献 (3) 的“matched budget”改为“matched rollout budget”。
- GEPA、ACE 有少数运行的 rollout 文件比 `rollout_count.json` 多 1–3 行（原因没有查）；表中 rollout 数取 `rollout_count.json`，token 按文件里的全部行求和，两者差不到千分之二。

## 3 病例框

脚本 `figures/src/case_studies.py`。引文逐字取自运行文件（只做 LaTeX 转义；摘录在轮次或段落边界处截断并注明省略了多少），数字取自同一批文件。病例都是 benchmark 条目（MAQuE、HealthBench），没有真实患者信息。

预注册的两种病例框都没有对象：“Doctor-R1 对 HarnessRSI、读取器判定不同的第一个 Test-ID 病例”（HarnessRSI 就是第 1 行）和“学习到的 harness 摘录”（主迭代没有接受任何编辑）。换成下面四个，选例规则写在图题里（Am47）：

| 图 | 内容 | 来源 | 选例规则 |
|---|---|---|---|
| 图 2 | 完整门控唯一接受的编辑（A6，MAQuE，种子 6221，第 2 轮，`r02-a0-e1`）及其反思者理由；MAQuE Test-ID 病例 22 的两段对话（第 2 行与 A6） | `runs/hrsi/maque-abl-A6-s6221/edits.jsonl`；`runs/hbench/test/mq-id-row2-s1.A`；`runs/hbench/test/learn/abl-mq-a6-s6221/mq-id-A` | case id 最小、且 A6 的对话里有“年龄和性别”问题而第 2 行（测试运行 1）没有的病例 |
| 图 3 | 六个主迭代中进入确认阶段的 3 个提案，各带筛选与确认两组数字 | `runs/hrsi/{healthbench-rsi-s9083,maque-rsi-s1731}/edits.jsonl` | 全部列出（有 `confirm` 记录的提案只有这 3 个） |
| 图 4 | 只凭筛选接受的 2 条规则（A2b，HealthBench）及其在 200 个新病例上的差值；M-500 一例的用户消息与两条回复的开头 | `runs/hrsi/healthbench-abl-A2b-s6221/{edits.jsonl,replication.json}`；`runs/hbench/test/learn/abl-hb-a2b-s6221/hb-main500`；`runs/hbench/test/hb-main-row1-s1{,.A}` | prompt id 排序最靠前、且 A2b 的回复询问用户所在地而第 1 行（测试运行 1）不问的一例（`05db3b22-…`） |
| 图 5 | 无门控（A2a）三轮后 MAQuE harness 的系统提示改动前后、两次流程编辑及其理由 | `runs/hrsi/maque-abl-A2a-s6221/{harness/v000.json,harness/v003.json,edits.jsonl}`；封存汇总 | 不选病例，展示 harness |

图中的数字：

- 被接受的规则：筛选 +1.9（100 例，p = 0.026），确认 +4.2（150 个新病例，p < 0.0001），11 个护栏全部通过。规则里的例子在医学上是错的（“neurofibromatosis in females”；神经纤维瘤病在女性中并不更常见），图题和 Ethics 都写明：门控检验的是编辑对信号的效果，不是编辑文字的内容。反思者给的理由里还把利什曼病与旅行史扯在一起，与年龄性别无关，原样引用。
- 用正则统计，A6 harness 的 500 段 Test-ID 对话里有 403 段问了年龄和性别；第 2 行 499 段里 39 段（手写提示本身也提到年龄和性别）；第 1 行 500 段里 245 段（官方提示列了人口学信息）。这与“规则只把覆盖率补到官方提示的水平”一致。病例 22 两段对话的诊断相同且都错，规则只多覆盖了一条事实（3/23 对 2/23）。
- 被拒的 3 个提案：HealthBench 种子 9083 第 3 轮 +3.9（p = 0.007）→ +0.5（p = 0.339）；同种子第 2 轮 +2.2（p = 0.102）→ −2.3（p = 0.970）；MAQuE 种子 1731 第 2 轮 +1.3（p = 0.153）→ −1.1（p = 0.886）。每个都是所在轮筛选最好的一个。
- A2b 的 2 条规则：筛选 +1.6（p = 0.159）、+2.3（p = 0.084）；在 200 个没参与筛选的校准病例上 −2.1、−0.6。用正则统计，A2b 的 500 条 M-500 回复里有 52 条询问所在地，第 1 行 6 条。所选一例中用户已经写明国家，回复仍再问一次，长度不到第 1 行的一半（1,876 对 4,870 字符），分数相近（63.5 对 65.1）。
- A2a：两次提示编辑留下一个残句，并把“If not”与它的条件隔开；两次流程编辑打开候选问题模块（每轮 5 个候选）。冻结的 harness 另有 6 条规则和 437 条经验。Test-ID 上每例 15.1 次医生调用（第 1 行 8.2），500 段问诊里 141 段撞到 10 问上限（第 1 行 89–95）。

这四个图是账本的例子，不是任何增益的证据；附录 R 的引导段写了这一句。

## 4 相关工作表与 Ethics

- EvoClinician 的“Reflector”一格：读了全文（arXiv:2601.22964v1 的 HTML 版）。Evolver 是独立的 agent；文中给出 Actor 用的四个底座，但没有写 Evolver 用哪个模型（附录 C.1 只要求运行时记录各角色的模型）。该格写“Evolver agent (model not stated)”。REVIEW_LOG 的 O8 随之关闭。
- AI 助手声明（Ethics）：写明用 Claude 写代码、运行实验与分析、起草和修改论文；两项评委核查（行为标签、同问判定）的 LLM 标注者也是 Claude 模型；没有人手工标注数据，没有临床医生审阅任何输出。
- Ethics 另改两处：原句“本文的一部分表明这类分数会奖励写法而非实质”超出了证据（正文自己写了“长度可能带有内容，仅凭这一点不能说明评委偏好写法”），改为“本文中 HealthBench 分数随回复长度上升”；“HarnessRSI 学到的 harness”改为“消融学到的 harness”（HarnessRSI 没有学到任何 harness），并补一句被接受的规则含有医学上错误的例子。

## 5 严格通读

按一个带敌意的审稿人的读法过了一遍。摘要、引言、结论里的数字全部是生成的宏（`\rsi...`、`\mt...`、`\rq...`、`\ab...`），与表同源；逐个打印核对过取值。收紧的说法：

| # | 位置 | 原来 | 现在 | 理由 |
|---|---|---|---|---|
| 1 | 引言贡献 (2) | “此前没有工作（包括 Doctor-R1）报告这些检查” | “Doctor-R1 自己的评测没有这些检查” | 长度校正在 HealthBench Professional 里就有，本文相关工作也引了；“没有工作”无法核实 |
| 2 | 引言 | 两篇再评估“发现 harness 演化的增益被高估” | “在 Terminal-Bench 与 ALFWorld 上没有胜过简单基线” | 与两篇摘要一致 |
| 3 | 引言 | GEPA“胜过 LoRA-GRPO” | “在 6 项任务中的 5 项上胜过” | SURVEY 的核对结果 |
| 4 | 结论 | “harness evolution plateaus（HASE；Nguyen）” | “frozen-weight harness evolution plateaus（HASE）” | Nguyen 等没有此说 |
| 5 | 结论 | Doctor-R1 与基座“indistinguishable” | “does not differ detectably” | 区间 [−1.6, 0.4]、[−4.6, 0.7] 不等于等价 |
| 6 | §5.3 | 手写提示“leaves accuracy unchanged”；GEPA 的 HealthBench“is unchanged” | “no detectable change” | 同上 |
| 7 | §5.3 | “手写提示低于 Doctor-R1 所达到的基座水平” | 删去，只留 Γ 的数值与界值判定 | “Doctor-R1 matches”是等价说法 |
| 8 | 摘要、贡献 (3)、§5.1 | “matched budget” | “matched rollout budget”，并写明按 token 计 GEPA 与 ACE 用得更多 | 开销表显示只有 rollout 数对齐 |
| 9 | 摘要、结论 | “单次消融迭代中……损失 5.6 分” | “探索性消融（各一个迭代，未校正）”，并在数字旁写“回复变短约合其中 2.7 分” | A2b 的长度混杂要紧挨着结果 |
| 10 | §5.5 | “五个预注册消融，各一个迭代” | “三种消融共五个运行，各一个迭代、一次测试；探索性，区间未校正”；A2b 后加一句长度（2,004 对 2,909 字符，约合 5.6 分中的 2.7 分） | 同上；“五个消融”与实际的三种不符 |
| 11 | 摘要、§5.4、表 4 题注 | E1“74 例”／“200 例中的 74 对” | “非随机的 200 例中的 74 例”／“200 个最小 case id 中的 74 对，非随机样本” | E1 样本说明要紧挨着数字 |
| 12 | 摘要、§5.4 | E5“27 valid rewrites”；“区间较宽” | “300 个改写中只有 27 个有效”；“是被筛过的子集，E5 只能松松地限定写法效应” | 同上 |
| 13 | §5.4、附录 F | “预注册的份额无定义”（正文没有说份额是什么） | 正文给出文字定义（移植或去风格的效应除以该系统的增益），附录 F 给出两个 ρ 的公式与含义，并说明 E5 是 ρ_style 的分子 | 估计量要么定义要么删 |
| 14 | 摘要 | “the local reader met one of three criteria” | “the test reader …” | 事实更正：没过两条标准的是测试读取器 gpt-oss-120b，不是本地栈的读取器 |
| 15 | §5.3、附录 B、图 1 | 正文出现未定义的记号“S2 / S3”；附录 B 留着“三种结果都能报告”；图 1 写“RQ3 mechanism and transfer” | 改成平实的句子；删去；改为“RQ3 mechanism” | 迁移实验没有对象；三种写法早已定为一种 |
| 16 | 消融表题注、Limitations | “Every difference is exploratory” | 加“区间与 p 值未校正”；Limitations 补 E1 样本、A2b 损失约一半与回复变短同向、被接受的规则含错误例子、预算只在 rollout 上对齐且未计量 GPU 小时 | 限定语与结果放在一起，Limitations 再说一遍 |

为了把这些加进去而正文仍是 8 页，删掉了约 20 行：摘要里方法句的细节与一处括号说明；引言里与相关工作重复的一句（评委偏好长答案、RL 会投机）和末尾与摘要重复的结果句（并入贡献 (3)）；§3 与 §5.3 里重复的“MAQuE 准确率属探索性”一段（合到 §3，数字不变）；§4 里静态检查的逐项名称（附录 E 有）；相关工作里“RL with verifiable rewards mainly sharpens sampling”半句；结论里对各基线结果的复述；几处零散词语。没有删任何限定语或数字。

## 数据里看着不对、值得记下的地方

1. **ACE 的医生提示 token 是 HarnessRSI 的 6 倍（MAQuE）到 16 倍（HealthBench）。** 每个提示里都带 playbook。所谓“匹配预算”只在 rollout 数上成立，论文已改口。
2. **第 1 行有一半的 MAQuE 对话本来就先问年龄和性别**（245/500，都是第一问），手写提示下几乎不问（39/499），尽管手写提示自己也把年龄和性别列在可考虑的信息里。A6 接受的规则没有补上提示漏写的内容，只是把提示里已有的一项变成了多数对话里的一问（403/500），测试覆盖率因此回到官方提示的水平；它“有效”并不说明反思者发现了新东西。
3. **被接受的规则里的医学例子是错的，反思者的理由也文不对题**，而它通过了全部静态检查和 11 个护栏。门控只看效果。
4. **`runs/hrsi/gate_stats/` 在 12-05 02:02 被重新生成过**（不是本轮做的）。重跑 `make gates` 后表中各行与上一版逐字相同，只有表头的来源注释变了。
5. **封存汇总里有测试侧患者、评委、评分器的 token**，第一版开销表只印了调用数，定稿时补上（表 13 (b)）。
6. 第 2 行测试运行 1 有 1 段生成失败的记录没有 `case_id`（500 条中 1 条，按 0 分计入主表），统计“问年龄性别”的比例时分母是 499。

## 没做的和留给人的

- 致谢（`contents/09_acknowledgments.tex`）匿名期间不编译，留给作者在录用后填写。
- 没有跑的实验仍然没有：消融 A1（更强的反思者）、A3（其他信号）、MAQuE 上的 A2b、MAQuE 无门控的 Test-X；主表第 4、11–12、14 行。论文里都写明了。
- Holm 1979 没有官方 BibTeX；如果投稿系统要求，可由能访问 JSTOR 的人导出替换。
- 没有提交 Git。

## 相关文件

- 论文：`docs/paper/acl_hrsi/HarnessRSI.pdf`；说明 `docs/paper/acl_hrsi/README.md`、`docs/outline.md`、`docs/citation.md`。
- 新脚本：`docs/paper/acl_hrsi/figures/src/cost_table.py`、`figures/src/case_studies.py`；Makefile 新目标 `cost`、`cases`。
- 归档：`docs/paper/acl_hrsi/archive/rq3_transfer.tex`（迁移实验的占位表，不编译）。
- RAID：`runs/hrsi/paper_main/cost_table.json`（开销表的数字）、`runs/hrsi/paper_main/cache/cost_rollouts.json`（缓存）、`runs/hrsi/amendments.jsonl`（Am47）。
