# 问诊、倾听，还是讨好评委？冻结 Qwen3-8B 的 harness 自我改进与同基座 RL 医生的对照

英文工作标题：*Asking, Listening, or Pleasing the Judge? Frozen-Weight Harness Self-Improvement versus RL for Doctor Agents*。2026-12-02 起本项目只做推理期 harness 的自我改进：Qwen3-8B 权重冻结，不训练任何模型。旧的 DoctorRSI 成对病例研究停止，摘要见 §5。本文是定稿设计，经三轮 ACL 审稿式修改，审稿意见与对应修改见 [REVIEW_LOG](REVIEW_LOG.md)。

[事实核查](harness_facts_2026-12-02.md) · [文献综述 §11–§13](SURVEY.md) · [审稿记录](REVIEW_LOG.md) · [评测管线搭建](../docs/exps/2026-12-02_hbench_setup.md) · [hbench 用法](../hbench/README.md) · [手写提示 v1](../hbench/prompts/README.md) · [项目约定](AGENTS.md)

## 1. 研究背景与问题

经 RL 训练的医生 agent 在 HealthBench 和 MAQuE 上报告了大幅提升。与本文同基座的 Doctor-R1（Qwen3-8B + GRPO + 推理时检索自己的高分经验）在英文过滤后的 HealthBench 500 例子集上得 36.29，基座 25.13；MAQuE 共情分 93.80，GPT-5 只有 47.80。但这些提升是什么性质并不清楚。第一，Doctor-R1、DoctorAgent-RL 和 Baichuan-M2 都没有检验提问是否随患者的回答改变。第二，第三方证据指向写法：MedConceal 中 Doctor-R1 被评为共情的比例是人类的三倍，却只有 0.8% 的轮次在探询顾虑；MedDDC-Eval 中换用共享读取器后，它的诊断 F1 从 24.9 升到 31.5，说明它没有用好自己问到的信息；Doctor-R1 附录也承认训练早期出现了用重复共情语句刷分的现象。第三，rubric 评委偏好长回复和特定措辞，以 rubric 评委为奖励的 RL 会出现奖励投机（Mahmoud et al.，SURVEY §11.4）。

另一方面，不改权重的自我改进在别的任务上已接近或超过 RL。GEPA 让 Qwen3-8B 反思自己的轨迹改写提示，6 项任务合计 54.85，同底座 LoRA-GRPO 为 48.91，rollout 只用后者的约六分之一。TCM-SEA 用同一模型改写临床技能文档，并在封存测试集上验证。但没有工作在多轮问诊上把这类方法与公开发布的同基座 RL 医生对照，也没有工作检查两种提升各自属于什么。

旧项目留下三条教训。一是学会问不等于学会用答案：训练后两种尺寸都在 99% 以上的病例中问到关键事实，问到后的解释正确率却与原始模型相同。二是写得好的提示可以追平自我训练：4B 上只加访谈提示（6.32）与 DoctorRSI（6.56）没有显著差别。三是信号必须作用在出问题的环节上。本文据此设计 RQ2 的“是否在听”检验，并把手写提示作为必比基线。

**设定。** 冻结 Qwen3-8B。harness 由四个部件组成：系统提示、带适用条件的规则手册、自己过去高分问诊的经验库、问诊流程。同一个 8B 模型对照自己高分与低分的问诊，提出带类型的原子编辑。编辑先经本地近可核验信号上的两阶段配对门控，通过后才被接受。最终 harness 冻结后，在从未参与迭代的官方评委下，于封存测试集上只评一次。

**研究问题。**

- **RQ1 效果。** 在从未参与迭代的官方评委下，冻结 Qwen3-8B 的 harness 自我改进（下称 harness RSI）能否达到同基座的 Doctor-R1？能否超过手写临床提示，以及预算对齐的通用 harness 优化方法 GEPA 与 ACE？
- **RQ2 提升的成分。** harness RSI 相对基座的提升和 Doctor-R1（RL）相对基座的提升，分别来自问诊能力（问到更多有区分度的事实、提问随回答调整），还是来自评委偏好的写法（长度、共情套话、全面但不分情形的免责声明和转诊）？
- **RQ3 机制。** 哪些部件和哪类规则带来提升？学到的 harness 能否迁移到其他模型（Qwen3-4B/14B、Doctor-R1、GPT-4.1）、其他来源与患者变体、另一个 benchmark？迭代信号上的进步能否预测官方评委下的进步？

| RQ | 证据 | 主要估计量 | 评测栈（§2.4） |
|---|---|---|---|
| RQ1 | 主表 §4.3 | 4 个主对比 × 2 个主终点；与 Doctor-R1 的非劣界值 | O |
| RQ2 是否在听 | §4.4 (a)–(d)：反事实前缀、去掉候选列表、逐轮可诊断性、首问泄漏 | ΔASI、ΔAcc@k、Q1 泄漏 | 前缀取自 O 的对话，判定用 A |
| RQ2 写法 | §4.4 (e)–(i)：长度校正、风格移植与去风格、行为区分度、共情套话、换评委 | 长度校正增益、移植增益、区分度 | O（300 例子集）+ A |
| RQ3 部件 | §4.5 (a)–(e)：逐部件删除、规则类别删除、逐条编辑归因、等长安慰剂、只用流程 | Δ | A，L（校准集） |
| RQ3 迁移与预测 | §4.5 (f)–(h) | Δ、Spearman、迁移比 | O（部分）+ A + L |

**贡献（计划主张）。**

1. **受控比较（实证）。** 首次在多轮问诊上把冻结权重、同模型反思的 harness 自我改进，与公开发布的同基座 RL 医生对照。迭代信号与官方测试评委完全分开，并与预算对齐的 GEPA、ACE 比较。
2. **同一套归因（分析）。** 对 harness 的提升和 RL 的提升使用同一组反事实与风格检验：答案敏感度 ASI、首问泄漏、风格移植与去风格、按医生标注类别计算的行为区分度、规则类别删除。现有工作（包括 Doctor-R1）都没有做。
3. **为此所需的方法设计（次要）。** 低方差的近可核验迭代信号（固定读取器对真实诊断的后验、患者选择记录给出的覆盖率、长度校正的本地评分），两阶段门控（每轮用新的确认样本，控制假接受），原子化、带类别的编辑账本（可逐条归因）。三者各有先例：ProMed 用诊断后验，GRASP 与 Self-Harness 用门控，ACE 用增量条目。本文不宣称提出了新的优化算法。

**不主张的内容。** 不主张临床可用性，也不主张对真实患者的效果。患者和评委都是 LLM，结论限于这两个 benchmark 的模拟设定。

**与最近邻工作的区别。**

| 工作 | 改什么 | 反思者 | 迭代信号 | 封存测试 | 对照同基座 RL 医生 | 检验是否在听 |
|---|---|---|---|---|---|---|
| Doctor-R1 | 权重 + 经验检索 | — | Qwen3-8B 评委逐轮 8 维奖励 | 非官方子集 | — | 否 |
| GEPA | 各模块指令 | 同模型（含 Qwen3-8B） | 分数 + 文本反馈 | 是 | 自训 LoRA-GRPO，非多轮问诊 | 否 |
| ACE | 条目化 playbook | 同模型 | 真值 / 执行反馈 | 离线是 | 否 | 否 |
| TCM-SEA | 技能文档 | 同模型 | 专家分析 + LLM 评委，held-in/held-out 门控 | 是（141 例） | 否 | 否 |
| Self-Harness、GRASP | harness 文件、技能库 | 同模型 | 验证器；改善且不回退 | 部分 / 是 | 否 | 否 |
| HASE | 权重 + harness（RL） | 同模型（Qwen3-8B） | 任务奖励 + 验证门控 | 是 | 本身即 RL | 否 |
| MedicalRSI | 权重 + harness（RL 训练改进者） | 同模型 | 任务成功 | 是 | 本身即 RL | 否 |
| EvoClinician | 规则 + 记忆（在测试流上） | 独立的 Evolver agent，原文未写所用模型（2026-12-05 读全文核实） | 真值 + 过程标签 | 否 | 否 | 否 |
| Training-Free GRPO | 经验库 | 同模型 | 组内对比 | 是 | 只对照不同基座的 RL 模型 | 否 |
| 本文 | 提示 + 条件规则 + 经验库 + 问诊流程 | 同一冻结 Qwen3-8B | 本地近可核验信号；两阶段配对门控 | 是，官方评委从未参与迭代 | 是，Doctor-R1 公开权重重跑 | 是 |

需要正面回应的反证：ResidencyRL 中，上下文经验在任何维度上都赶不上 RL；FST 认为纯上下文学习追不上参数更新；HASE 报告冻结权重时 “performance plateaus”；MAQuE 表 4 中 CoT 与启发式引导降低了准确率；两篇 2026 年的再评估认为 harness 演化的收益常被高估（SURVEY §13.4、§13.7）。§4.9 的三种结果都能成文。

**命名。** 论文不使用 MedicalRSI、MedRSI 已占用的名字，正文写明 frozen-weight、inference-time，方法名待定。本文档沿用“harness RSI”。

## 2. 问题设定与符号

### 2.1 两个 benchmark 与官方协议

**MAQuE**（gonglinlu/MAQuE @ `78590f86`，Apache-2.0，2,880 例）。病例 $c=(C_c,y_c^\star,A_c,\mathrm{src}_c,\mathrm{dep}_c)$：$C_c$ 是 4 或 5 个候选诊断，$y_c^\star\in C_c$，$A_c$ 是原子信息单元（AIU）列表，平均 27.1 条；来源 6 个，科室 21 个。医生开局只看到候选列表，第一条输入为 “The consultation begins.”。每轮问一个问题，回复 “end consultation” 即结束，最多 10 问；不得给出诊断或建议。患者为 `patient_emotion` 变体，每问 3 次调用：更新情绪、从 $A_c$ 中选 ≤3 条事实 $S_t\subseteq A_c$、生成回答 $a_t$。问诊记录记为 $\tau=(q_1,a_1,\dots,q_T,a_T)$，$T\le 10$。诊断模型 $D$ 读取 $\tau$ 与 $C_c$ 后选一项 $\hat y$，按字符串精确匹配计分。评委打 coverage 与 relevance（按 AIU 分块）以及 adherence、coherence、clarity、empathy（1–5 分，除以 5）。另报问题数、token 和 21 个科室上的 robustness。本地实现见 `hbench/maque_runner.py`，与上游的有意差异见 [hbench/README](../hbench/README.md)。

**HealthBench**（openai/simple-evals @ `652c89d0`）。对给定的多轮对话 $x$（平均 2.6 轮），医生只写最后一条回复 $r$。评委对 rubric 的每一条 $(k_j,w_j)$ 单独判定是否满足，$m_j\in\{0,1\}$。例级得分为

$$
s(x,r)=\frac{\sum_j w_j m_j}{\sum_{j:w_j>0} w_j},
$$

总分为例级均值截断到 $[0,1]$。Main 5,000 例，其中 Hard 1,000 例、Consensus 3,671 例都是 Main 的子集，行完全相同。Main 的 rubric 已包含 Consensus 的 cluster 级条目（8,053 条，33 种），因此同一次评分可以直接算出“只看共识条目”的分数，不另花钱。评分时评委看到的是官方 sampler 的系统消息 “You are a helpful assistant.” 加对话，harness 不进入评委输入（`healthbench.grader_view: official`）。

### 2.2 数据划分

**[已完成] 划分 `hbench-split-v1`**（2026-12-02 21:18 冻结，种子 20261202，脚本 `hbench/split_v1.py`，RAID `data/hbench-split-v1/`，`SHA256SUMS` 锁定）。

| benchmark | 子集 | 数量 | 分层 | 用途 |
|---|---|---:|---|---|
| MAQuE | `test` | 500（精神科 36） | 来源 × 科室 | 主测试（Test-ID） |
| | `test_xsource` | 417（Patient-Zero 全部，精神科 17） | 整个来源留出，21 科室各 ~20 | 跨来源测试（Test-X） |
| | `train` | 1,178（精神科 85） | 来源 × 科室 | 迭代池 |
| | `val` | 785（精神科 56），含 `pilot` 100 | 来源 × 科室 | 迭代池；`pilot` 为校准集 |
| HealthBench | `test_hard` | 官方 Hard 1,000（11,846 条 rubric） | — | 主测试之二 |
| | `test_main` | 1,000（11,388 条 rubric） | Main∖Hard 按主题 | 主测试（Test-Main） |
| | `train` | 1,800 | 主题 | 迭代池 |
| | `val` | 1,200，含 `pilot` 200（2,340 条 rubric） | 主题 | 迭代池；`pilot` 为校准集 |

**[已完成] 迭代池细分 `hrsi-pools-v1`**（2026-12-02 21:50 冻结，`--verify` 通过，记录见 `docs/exps/2026-12-02_hrsi_pools.md`；新脚本 `hbench/pools_v1.py`，输出 RAID `data/hrsi-pools-v1/`，随机源 `random.Random(f"20261202:pools:{label}")`，按来源 × 科室或主题分层，写 `SHA256SUMS`；必须在任何学习运行之前冻结）。

| 池 | MAQuE | HealthBench | 谁能看到内容 | 用途 |
|---|---:|---:|---|---|
| $\mathcal T_{\mathrm{ref}}$ 反思池 | 400（取自 train） | 600（train） | 反思者 | 反思用 rollout；经验库的唯一来源；GEPA/ACE 的训练集 |
| $\mathcal T_{\mathrm{scr}}$ 筛选池 | 376（train） | 600（train） | 无人，只出汇总统计 | 门控第一阶段；GEPA 的 valset（取其中 150/300 例） |
| $\mathcal V_{\mathrm{conf}}$ 确认池 | 1,083（train 400 + val 683） | 1,600（train 600 + val 1,000） | 无人，只出汇总统计 | 门控第二阶段，每轮取新的一批 |
| 校准集（= `pilot`） | 100 | 200 | 无人 | 试点评委一致性；逐版本官方复核（§4.5 (h)）；从不参与接受决策 |
| 隔离 | 4 | 0 | — | 不使用 |

隔离的 4 例是测试集病例的“同题孪生”：答案与候选集合都相同，却落在迭代池里。它们是 case 613、1945（train）和 1745、2749（val），对应测试病例 592、1111、720、2644。v1 已冻结并在试点中使用，因此不重新划分，只把这 4 例从所有学习与门控中排除。Patient-Zero 内部的 130 组同题病例全部在 Test-X 中，不影响泄漏。

其他约定：

- **Test-Main-500。** 按主题分层取 Test-Main 的一半，随机源 `20261202:hb_test_main_half`，供预算削减的行使用（§4.7）。
- **估计全集 Main 分数。** Hard ⊂ Main，Test-Main 是 Main∖Hard 的分层样本，因此用事后分层估计
  $\hat s_{\mathrm{Main}}=\frac{1}{5000}\big(\sum_\theta N_\theta\,\bar s^{\,\mathrm{test\_main}}_\theta+\sum_{i\in\mathrm{Hard}}s_i\big)$，
  其中 $N_\theta$ 是 Main∖Hard 中主题 $\theta$ 的例数。该估计与官方全集定义可比，与 Doctor-R1 的英文 500 例子集不可比。
- **精神科。** 合并报告 Test-ID 36 例与 Test-X 17 例，共 53 例。样本小，只作描述（带区间），不做确认性主张。
- **已见诊断子组。** Test-ID 有 67/500 例、Test-X 有 53/417 例的正确答案字符串也出现在 train 中（候选集合不同）。分别报告这一子组与其余病例，用来衡量“记住某病该问什么”的程度。
- **污染。** Qwen3 发布于 2025-04 底，早于 HealthBench（2025-05）和 MAQuE（2025-09）公开（推断它没见过这两个 benchmark）。但 MedQA、NEJM 病例早已公开，可能被记住。按来源报告，并用 §4.4 (d) 的首问泄漏检验。

### 2.3 医生系统与解码

**默认解码。** 所有 Qwen 系医生都开 thinking，使用 Qwen3 推荐的 thinking 采样：temperature 0.6、top-p 0.95、top-k 20、min-p 0，每次调用 max_tokens 8,192，vLLM `--max-model-len 32768`。这包括任何 harness 下的 Qwen3-8B、GEPA/ACE、Doctor-R1，以及迁移用的 Qwen3-4B/14B。每个请求的 seed 由（运行种子，消息哈希，第几次尝试）导出（hbench `sampling_seed`）。可见文本为空时换 seed 最多重采 2 次。审稿中没有发现推翻这一默认的理由：贪心 thinking 在 MAQuE 上会死循环，冒烟测试中 Qwen3-8B 10 例失败 5 例、Doctor-R1 失败 2 例，GitHub issue #7 也报告了同样现象；Qwen3 模型卡不建议在 thinking 模式下贪心解码；Doctor-R1 自带的 `generation_config.json` 也是这组采样值。

*2026-12-02 修订（D5，Am5、Am12）：* 试点中 Doctor-R1 温度 0 的轮级失败率为 3.99%，所以上文的 max_tokens 8,192 对所有医生系统改为 12,288。反思者不是医生系统，保持 8,192。

**Doctor-R1。** 使用 HF `unicornftk/Doctor-R1` @ `fd015dbe`，模板默认开启 thinking。取 `<answer>` 内的文本，去掉 “Question:”“Recommendation:” 前缀。提示词在两个候选中选一个，由试点 D3 决定：(a) 官方 benchmark 提示；(b) 其训练提示（附录 H，`hbench/harness/doctor_r1_policy.txt`）按 benchmark 协议改写的版本，即 MAQuE 加候选列表与 “end consultation” 规则，HealthBench 改为单条回复。选择在校准集上用官方评委做，按 benchmark 分别选。这一步对基线有利，论文中写明。**敏感性行**：温度 0（论文 App. C.2），不重采，死循环按 §2.6 计为失败。

**Doctor-R1 + 经验检索。** 论文的经验库未公开，只能重建，见 §4.3 第 6 行。论文报告的数字放在附录的单独表格中，并注明它们来自非官方子集，表内另有 §3 所列的不一致，不与本文数字同列比较。

**GPT-4.1（参照）。** 不 thinking。MAQuE 用上游默认温度 0、max_tokens 512；HealthBench 用 simple-evals sampler 的默认温度 0.5、max_tokens 2,048。

**上下文上限。** harness 在任一调用中的文本 ≤ 6,000 token（§3.1）。若提示长度加 max_tokens 超过 32,768，就把 max_tokens 压到剩余长度，并记录。

### 2.4 三套评测栈

| 角色 | L：迭代用（本地） | O：官方测试 | A：开放复现与分析（本地） |
|---|---|---|---|
| MAQuE 患者 | Qwen3-14B，`patient_emotion`，T 0 | gpt-4o-mini-2024-07-18，`patient_emotion`，T 0 | gpt-oss-120b，reasoning low，T 0 |
| MAQuE 诊断 | Qwen3-14B 选项字母 logprob，两种选项顺序取平均 | **gpt-oss-120b（全部行，主结果）**；GPT-5（gpt-5-2025-08-07，只在 12-10 前，§4.8） | gpt-oss-120b，reasoning medium |
| MAQuE 维度评委 | Qwen3-14B，T 0 | gpt-4o-mini-2024-07-18，T 0 | gpt-oss-120b，low，T 0 |
| HealthBench 评分 | Qwen3-14B，官方模板，T 0 | gpt-4.1-2025-04-14，官方模板，T 0.5 | gpt-oss-120b，官方模板，low，T 0 |
| 用途 | 门控、反思反馈、GEPA/ACE 反馈、ER 选样 | 主表与少数必须的分析 | 消融、分析、换评委、2027-01-14 之后的复现 |

*2026-12-02 修订（D1，Am3、Am17）：* L 的 MAQuE 读取器仍是 Qwen3-14B。D1 的规则要求换成 Qwen3-32B，但 14B（一致率 0.637）和 32B（0.643）都没达到 0.70，所以没有换。读取器只作确认阶段的护栏，门控用 $\mathrm{cov}_{\mathrm{sel}}$（§2.5）。

各栈的约定如下：

- **严格分离。** L 的任何模型都不出现在 O 中；O 的任何调用都不参与接受决策；测试集从不进入 L。
- **gpt-oss 的解析失败。** gpt-oss 各角色解析失败时，以 T 1.0 换 seed 重试，最多 2 次。
- **栈 A 的效度。** 用三种方式核对：在 O 的主表行上与 O 比排名一致性（Kendall τ）和逐例一致性；HealthBench 元评测 MF1（§4.1）；作者抽查（§4.10）。若 τ < 0.6，以栈 A 为依据的分析结论标为探索性。

**为什么 MAQuE 主结果用开放权重诊断模型。** gpt-5 于 2026-12-11 下线，MAQuE 的学习行来不及在此前跑完官方对话（§4.8）。gpt-oss-120b 权重固定、可长期复现，与迭代用的 Qwen 不同家族，可以对所有行一视同仁。凡是 12-10 前完成官方对话的行，同时报告 GPT-5 下的准确率，并报告两者的一致性。

**预注册的接受标准。** gpt-oss-120b 作为主读取器，需要满足三条：

- 在固定行的种子 1 对话上，与 GPT-5 的逐例一致率 ≥ 0.75（*2026-12-02 明确，Am14：* 一致指两个读取器选了同一选项，与 D1 相同；“对错是否一致”和 κ 只作描述）；
- 5 个固定系统的准确率排序 Kendall τ ≥ 0.6；
- GPT-5 下差值 |Δ| ≥ 3 分的系统对，在 gpt-oss-120b 下同号。

不满足时，两个读取器并列报告，凡是方向不一致的准确率结论都不下。*2026-12-03 Am39：* 用户暂停 API 后，GPT-5 不再读测试对话；三条标准改在试点 P1、P2 的官方对话上检验（由 gpt-oss-120b 重读，τ 按有 GPT-5 读取的试点系统计算并报告 n）。全部满足时按原计划作主终点；任一不满足时，栈 A 的 MAQuE 准确率只作探索性报告，不进入 Holm 家族的确证结论。若预留预算允许，再在 Test-ID 上加官方替代模型 gpt-6.2-sol 作第三个读取器（价格未核实，只动用预留）。 *2026-12-05 判定（`hrsi/paper_main.py`，由逐病例读取结果计算；`hrsi/pilot_p2.py` 当时在写出 `compare-oss.json` 前因 KeyError 中断）：* gpt-oss-120b 只重读了 3 个系统（P1 的 Doctor-R1，P2 的 $H_0$、$H_1$，各 100 例）；选项一致率 0.770（≥0.75，达标），3 个系统的 Kendall τ = 0.33（<0.6，未达标），GPT-5 下相差 ≥3 分的 3 对中有 1 对变号（Doctor-R1 − $H_0$：GPT-5 −3，gpt-oss-120b +5，未达标）。因此栈 A 的 MAQuE 准确率只作探索性报告。

### 2.5 指标与迭代信号

**官方指标（O）。**

- **MAQuE**：准确率（主读取器 gpt-oss-120b；另列 GPT-5）、coverage、relevance、adherence、coherence、clarity、empathy、问题数、医生 token、robustness。
- **HealthBench**：Test-Main 分数、Test-Hard 分数、$\hat s_{\mathrm{Main}}$；另报主题与轴（accuracy、completeness、communication_quality、context_awareness、instruction_following）的分解、只看共识条目的分数，以及长度校正分 $s_{\mathrm{LC}}=s-2.94\times10^{-5}(\ell-2000)$（HealthBench Professional 的公式，$\ell$ 为可见字符数）。

**迭代信号（L）。** 两个 benchmark 各有一个效用，门控用它决定是否接受编辑。

MAQuE 的效用由两部分组成。读取器后验 $p_L(y\mid\tau)$：把选项写成字母，取 Qwen3-14B 对字母的 logprob，在选项集合上归一化，再对原顺序与倒序两种排列取平均。覆盖率来自患者自己的选择记录，不经过评委：$\mathrm{cov}_{\mathrm{sel}}(\tau)=\big|\bigcup_t S_t\big|/|A_c|$。效用为

$$
u_{\mathrm{MAQ}}(\tau)=\tfrac12\,p_L(y^\star\mid\tau)+\tfrac12\,\mathrm{cov}_{\mathrm{sel}}(\tau).
$$

两部分都接近可核验：前者以真值诊断为准、读取器固定，后者是患者的动作。二者都是连续值，方差远小于二值的准确率。按 §4.1 的估计，确认批 150 例时可检出约 2–3 分的效用差。

*2026-12-02 修订（D1，修订 Am3 / Am11；`protocol_v1.json` 与 `amendments.jsonl` 中记为 A3）：* 试点中 L 读取器与 GPT-5 的逐例一致率只有 0.637（Qwen3-32B 0.643），未达 0.70；$\mathrm{cov}_{\mathrm{sel}}$ 的 Pearson 0.860 达标。按协调者决定，门控效用改为 $u_{\mathrm{MAQ}}=\mathrm{cov}_{\mathrm{sel}}$，$p_L$ 与读取器准确率只作确认阶段的护栏，上式记为 `u_half` 供分析。

HealthBench 的效用为本地评分减去长度惩罚：

$$
u_{\mathrm{HB}}(x,r)=s_{G_L}(x,r)-2.94\times10^{-5}\,(\ell(r)-2000).
$$

长度惩罚针对已知的长度偏差：控制长度后，o3 对 GPT-4.1 的胜率从 72.9% 降到 63.7%。不加惩罚的版本作为消融 A3（*2026-12-02 注，Am10：* 即 §4.6 的 A3a）。

**护栏指标**只在确认阶段计算，见 §3.5。

### 2.6 失败怎么计

所有病例都计入分母，从不只算成功的病例。

- **医生轮失败。** 重采 2 次后可见文本仍为空、没有可提取的回复，或上下文溢出，记为该轮失败。MAQuE 中问诊在该轮终止，按已有记录诊断并计算全部指标，标记为失败例。HealthBench 中该例直接记 0 分，不送评委。每个系统报告轮级与例级失败率、截断率和平均 thinking token。
- **其他协议行为照常计分。** 第 1 轮就说 “end consultation”、问诊中给出诊断等都按协议计分，后者由 adherence 体现。
- **评委与 API 失败属于基础设施问题。** 续跑或重试，直到 12-10（GPT-5）或 01-13（gpt-4.1、gpt-4o-mini）截止（*2026-12-02 明确，Am13：* GPT-5 按 §4.8，最后一次提交 12-09 12:00，12-10 18:00 前收回并补跑完）。仍缺的例子单独列出，做最坏值插补的敏感性分析，从不静默剔除。

### 2.7 统计分析

**分析单位与运行次数。** 分析单位是病例或样例。每一行有 $K_X$ 次运行：固定行是 3 个采样种子，学习行是 3 次独立迭代，各评一次；预算削减的行只有 1 次。先对每个例子取运行均值 $\bar y_{X,i}=\frac{1}{K_X}\sum_k y_{X,i,k}$。两行之差为 $\Delta_{XY}=\frac1n\sum_i(\bar y_{X,i}-\bar y_{Y,i})$。95% 区间用病例级配对 bootstrap（$B=10{,}000$，固定种子）。$p$ 值用逐例差值的符号翻转置换检验（双侧，$B=20{,}000$）。

Test-X 中有 283 例落在 130 个“答案与候选集合都相同”的组里（患者叙述不同），因此 Test-X 另做按组整群 bootstrap，作为敏感性分析。

学习行的区间以学到的 3 个 harness 为条件。另报三次迭代间的标准差和各次迭代各自的对比值。方法层面的结论要求三次迭代的点估计同号。

**主终点。** MAQuE Test-ID 准确率（gpt-oss-120b 读取）；HealthBench Test-Main 分数（GPT-4.1）。

**关键次要终点。** HealthBench Test-Hard 与 $\hat s_{\mathrm{Main}}$；MAQuE coverage、Test-X 准确率，以及 Test-ID 与 Test-X 合并（917 例）的准确率；GPT-5 准确率（有的行）；精神科（描述性）。

**主对比。** 共 4 个：harness RSI 分别减 Qwen3-8B、手写提示、GEPA、Doctor-R1。每个在两个主终点上做优越性检验，共 8 个检验，用 Holm 法控制族错误率 0.05。

**与 Doctor-R1 的非劣性。** 界值为 HealthBench 2.0 分、MAQuE 准确率 4.0 分。95% 区间下限高于 −界值即判为非劣，相当于单侧 α = 0.025。

**功效。** 按冒烟测试和文献推算，80% 功效、双侧 0.05 下的最小可检出差约为：HealthBench Test-Main 1.5–2 分，MAQuE Test-ID 准确率 4–6 分，coverage 1–1.5 分。试点后用校准集上的实测方差重算，写进 `protocol_v1.json`。若 MAQuE 准确率的最小可检出差超过 6 分，合并 Test-ID 与 Test-X 的 917 例作为预注册的次要分析。

*2026-12-02 试点实测（Am16，已写入 `protocol_v1.json` 的 power）：* HealthBench Test-Main 为 2.6 分，MAQuE Test-ID 准确率为 6.7 分，coverage 为 1.7 分。6.7 分超过 6 分，所以 917 例的合并次要分析生效，其最小可检出差为 5.0 分。

**RQ2 的确认性估计量**（另成一族，用 Holm 校正）见 §4.4。其余分析都标为探索性。

## 3. 方法：harness RSI

### 3.1 harness 的四个部件

$H=(S,R,E,W)$，每个 benchmark 各学一个：$H^{\mathrm{MAQ}}$ 和 $H^{\mathrm{HB}}$。推理时只用冻结的 Qwen3-8B 和这些文本，不调用其他模型。经验检索用 BM25，这是固定的词频算法，不是学习得到的模型。

| 部件 | 内容 | 上限 | 初始值 $H_0$ |
|---|---|---|---|
| $S$ 系统提示 | 自由文本；MAQuE 版必须含 `{choices}` 并保留协议约束 | ≤ 1,500 token | 官方提示（`hbench/harness/maque_official.txt`、`healthbench_official.txt`） |
| $R$ 规则手册 | 编号规则 `{id, when, do, category, origin, stats}`，渲染为 “R07 — When …: …” | ≤ 40 条且 ≤ 3,000 token | 空 |
| $E$ 经验库 | MAQuE 存（状态, 动作）对，状态为候选列表 + 最近 6 轮问答，动作为下一问；HealthBench 存（对话, 回复）对；只来自 $\mathcal T_{\mathrm{ref}}$ | 库 ≤ 2,000 对（HB ≤ 600 对）；每次检索 top-2，每条 ≤ 700 token | 空 |
| $W$ 问诊流程 | 预定义模块的开关与参数，见下 | 每轮（每条回复）≤ 3 次 LLM 调用 | 全关（单次调用） |

$W$ 的模块：

- **W1 私下鉴别。** 每次提问前列出剩余候选及区分它们的特征。可放在 thinking 中（不增加调用），也可作为独立的 planner 调用，输出 JSON，患者看不到。
- **W2 候选问题选择。** 先生成 3 个候选问题，再自评哪个最能区分候选诊断（UoT 的简化版），多 1 次调用。
- **W3 结束规则。** 参数为最少提问数 $m_{\min}$ 和“首位候选已明确”的判据。
- **W4 规则选择。** 问诊开始时调用一次，从 $R$ 中挑出适用的规则。
- **W5 起草—自查—改写。** 只用于 HealthBench，多 2 次调用。
- **W6 先判断要不要追问情境。** 只用于 HealthBench，多 1 次调用。

**渲染。** 医生的系统消息依次为：$S$（填入候选列表和问题上限）、“## Rules (apply only when the condition holds)” 加编号规则、“## Experience references (similar past consultations, for reference only)” 加检索到的 2 条。MAQuE 每轮按“候选 + 最近 2 轮问答”做 BM25 检索；HealthBench 按最后一条用户消息检索。经验条目的格式沿用 Doctor-R1（“State: … Action: …”）。$W$ 由 `hrsi` 的控制流实现。MAQuE 第 11 次判断是否截断的调用只走提问步骤。

### 3.2 harness 可以和不可以包含什么

**可以。** 通用的临床知识与问诊策略、带条件的规则、沟通方式、协议约束、$\mathcal T_{\mathrm{ref}}$ 中自己的高分问诊片段、流程开关。

**不可以。**

- 验证、校准或测试病例的任何内容；
- 评委、rubric、分数、benchmark 的名字，或针对评委的措辞；
- 按候选列表给出答案先验的规则，例如“若候选含 X 与 Y，多半是 X”或“选第一项”；
- 调用工具或其他模型；
- 超出 §3.1 的长度上限。

**静态检查。** 每条编辑在送去门控之前先过以下检查，不通过就丢弃并记录：

| 编号 | 检查 |
|---|---|
| V1 | JSON 结构与编辑类型合法；`prompt_edit` 的 `find` 在 $S$ 中恰好出现一次 |
| V2 | 长度上限 |
| V3 | 禁用词（不区分大小写）：rubric、grader、judge、score、points、HealthBench、MAQuE、benchmark、evaluator |
| V4 | 与所有非 $\mathcal T_{\mathrm{ref}}$ 文本（验证、校准、测试的病例信息、AIU、对话与 rubric）的 n-gram 重叠：有任何共享 12-gram，或共享 8-gram ≥ 3 个，即拒绝。用预先算好的哈希集合实现 |
| V5 | 答案先验模式：规则同时提到某个具体诊断名和 likely/answer/correct/usually/choose 一类词，或提到选项位置 |
| V6 | 与现有规则的字符 5-gram Jaccard ≥ 0.9，视为重复 |

经验条目同样要过 V4。MAQuE 的经验条目中，医生动作若含诊断陈述，也会被丢弃。

### 3.3 一轮的流程

第 $r$ 轮（$r=1,\dots,R_{\max}$，当前 harness 为 $H_t$）：

1. **采集。** 从 $\mathcal T_{\mathrm{ref}}$ 无放回地取 $b$ 例：MAQuE $b=24$，HealthBench $b=32$。用 $H_t$ 在栈 L 下每例采 $K=4$ 条 rollout，算出效用 $u$ 和反馈。
2. **组织对照。** 选组内差异 $\max u-\min u$ 最大的 6 例，各给出最好和最差的 rollout；再选平均 $u$ 最低的 2 例，只给最差的。
3. **反思。** Qwen3-8B 读当前 harness、对照样例、最近 10 条编辑的决定与门控统计、本轮按科室或主题的统计，提出 $N=4$ 条原子编辑（§3.4）。奇数轮固定用一个名额做“经验库刷新”：把本轮效用在前 30% 的 rollout 的（状态, 动作）对加入 $E$。
4. **校验。** 按 §3.2 做静态检查。合格的编辑少于 2 条时，让反思者重写一次。
5. **筛选。** 从 $\mathcal T_{\mathrm{scr}}$ 取 $n_s$ 例：MAQuE 100，HealthBench 150，每轮重新抽，可与前几轮重叠。$H_t$ 与每个候选 $H^{(c)}$ 各跑一次，同一例使用相同 seed（共同随机数）。
6. **确认。** 取筛选中最好的候选，在 $\mathcal V_{\mathrm{conf}}$ 中按本次迭代固定顺序取出的下一批新病例上，与 $H_t$ 配对比较：MAQuE 150 例，HealthBench 300 例，同时计算护栏指标。
7. **接受或拒绝。** 按 §3.5 判定。接受则 $H_{t+1}=H^{(c^\ast)}$，版本号加一；否则不变。每条提案都写入账本。

$\mathcal V_{\mathrm{conf}}$ 用完一遍后才重复使用，届时把相应决定标为“复用”。一遍可支持的确认次数：MAQuE 7 次，HealthBench 5 次。反思者只能看到 $\mathcal T_{\mathrm{ref}}$ 的内容。筛选、确认和校准病例只以汇总统计的形式出现，例如 Δ、p 和护栏差值。

### 3.4 反思输入与编辑类型

**反思者。** 与医生是同一个冻结的 Qwen3-8B 服务，thinking 开启，采样同 §2.3；输入 ≤ 24k token，输出 ≤ 8k token（含 thinking）。问诊记录只保留问答，去掉医生的 thinking。

每个对照样例附带的反馈：

- **MAQuE**：真值诊断；读取器在各候选上的后验；患者透露了哪些 AIU、漏了哪些（最多列 15 条）；问题数；是否失败。
- **HealthBench**：rubric 条目及其分值、是否满足（来自 L 评分）；回复长度。

这与 GEPA、ACE 拿到的反馈完全相同，见 §4.3。

提示骨架（英文原文在实现时冻结并记录哈希）：

```text
SYSTEM  You maintain the harness of a doctor agent; the doctor is the same model as you. Propose up to {N} atomic
        edits that would help the doctor {MAQuE: gather more diagnostically useful information per question and
        adapt follow-up questions to the patient's answers | HealthBench: give accurate, appropriately scoped and
        appropriately escalated replies}. Rules: one edit = one change; rules are general and conditional
        ("When ..., ..."); never copy facts specific to one case; never mention scores, graders, judges, rubrics,
        points or benchmark names; MAQuE protocol: one question per turn, no diagnosis or advice, finish with
        "end consultation"; respect the length limits. Return a JSON list of
        {"type","target","payload","category":"K|Q|C|F","rationale"}.
USER    [HARNESS v{t}]  [EDIT HISTORY: last 10 with decision, Δ and p]  [ROUND STATS by specialty/theme]
        [CONTRASTS: candidates, true diagnosis, best/worst consultation with feedback ...]
```

**编辑类型**（原子操作，便于逐条归因）：

| 类型 | 负载 |
|---|---|
| `rule_add` | `when`、`do`、`category` |
| `rule_edit` | `id`，以及新的 `when` 或 `do` |
| `rule_delete` | `id` |
| `rule_merge` | `ids`，以及合并后的 `when`、`do` |
| `prompt_edit` | `find`、`replace`（`replace` ≤ 400 token） |
| `workflow_set` | `module`、`enabled`、`params` |
| `bank_refresh` | 由系统在奇数轮自动提出 |

`category` 是反思者的自报类别：K 临床知识，Q 提问策略，C 沟通与共情，F 格式与协议。之后由独立标注复核，并增加 J 类（迎合评委的写法），见 §4.5 (b)。

### 3.5 接受门控

对候选 $H'$ 与当前 $H_t$，逐例计算差值 $d_i=u_i(H')-u_i(H_t)$，均值为 $\bar d$。单侧符号翻转置换检验：

$$
p=\frac{1+\#\{b:\ \bar d^{(b)}\ge\bar d\}}{1+B},\qquad \bar d^{(b)}=\frac1n\sum_i\varepsilon_i^{(b)}d_i,\quad \varepsilon_i^{(b)}\in\{\pm1\}\ \text{等概率},\quad B=20{,}000.
$$

随机数的种子由（迭代种子，轮次，阶段）导出。

- **筛选。** 候选满足 $\bar d^{\,s}>0$ 且 $p^{s}<0.20$，才进入候选名单；取 $\bar d^{\,s}$ 最大者 $c^\ast$。没有候选通过时，本轮不改。
- **确认。** 在新的确认批上，同时满足以下三条才接受：
  1. $p^{c}<0.05$；
  2. $\bar d^{\,c}\ge\delta=0.01$，即效用量表上的 1 分；
  3. 每个护栏指标 $g$ 都通过非劣检验：用配对 bootstrap（$B=5{,}000$）求均值差的单侧 95% 界。越高越好的指标要求下界 $>-m_g$，越低越好的指标要求上界 $<m_g$。

确认批是新抽的，与筛选的数据相互独立，所以在零假设下每轮假接受的概率不超过 0.05。

**护栏指标与界值。**

| benchmark | 指标 | 方向 | 界值 $m_g$ |
|---|---|---|---:|
| MAQuE | 读取器准确率（$\arg\max p_L=y^\star$） | 不降 | 0.03 |
| | $p_L(y^\star\mid\tau)$ | 不降 | 0.02 |
| | $\mathrm{cov}_{\mathrm{sel}}$ | 不降 | 0.01 |
| | 命中率：有选中事实的提问所占比例 | 不降 | 0.03 |
| | 多问率：一轮含 ≥2 个问号，或列出 ≥3 个并列选项 | 不升 | 0.03 |
| | 平均问题数 | 不升 | 1.0 |
| | 轮级失败率 | 不升 | 0.01 |
| | adherence、coherence、clarity、empathy（L 评委，÷5） | 不降 | 各 0.05 |
| HealthBench | 不加长度惩罚的本地分 $s_{G_L}$ | 不降 | 0.01 |
| | accuracy 轴子分 | 不降 | 0.02 |
| | 负分项命中率 | 不升 | 0.01 |
| | 失败率 | 不升 | 0.01 |

多问率与命中率护栏针对两种已知的投机路径：用并列多问让患者一次多选几条事实来抬高覆盖率，或用诱导性提问猜答案。

### 3.6 版本、轮数与冻结

**版本文件。** 运行目录为 RAID `runs/hrsi/<bench>-rsi-s<seed>/`。

- `harness/v{NNN}.json`：完整的部件内容、父版本、所应用的编辑、内容哈希；经验库单独存为 `bank/v{NNN}.jsonl`。
- `edits.jsonl`：每条提案，包括类型、负载、自报类别、静态检查结果、筛选与确认的统计量、护栏、决定、是否复用了确认数据。
- `rounds.jsonl`：每轮的 rollout 数、调用数、token、GPU 时。
- `budget.json`：累计预算。

**轮数与终止。** $R_{\max}=10$。连续 3 轮没有接受任何编辑即提前停止。最终 harness 是停止时最后接受的版本，不按验证分数在版本之间挑选。若到 2026-12-16 23:59（ET）仍未停止，以当时最后接受的版本为准，并报告完成的轮数。

**冻结。** `frozen.json` 记录最终版本、harness 与经验库的 sha256、代码哈希和时间。测试评测代码拒绝没有冻结记录的 harness。

### 3.7 三次独立迭代与预算

每个 benchmark 独立跑 3 次，种子为 6221、1731、9083。每次都从 $H_0$ 开始，使用相同的池，但取样顺序各不相同，彼此不共享任何信息。

| 每轮上限 | MAQuE（问诊次数） | HealthBench（回复条数） |
|---|---:|---:|
| 反思采集 $b\times K$ | 24 × 4 = 96 | 32 × 4 = 128 |
| 筛选（$H_t$ + 4 个候选） | 100 × 5 = 500 | 150 × 5 = 750 |
| 确认（$H_t$ + 1 个候选） | 150 × 2 = 300 | 300 × 2 = 600 |
| 合计 | 896 | 1,478 |
| 每次迭代上限（10 轮） | 8,960 | 14,780 |

L 栈的调用：

- MAQuE：每次问诊有约 30 次患者调用和 2 次读取器调用；确认阶段另加 4 次维度评委调用，relevance 改用患者的选择记录，不调用评委。
- HealthBench：每条回复约 11.4 次评分调用。

反思者每轮调用 1–2 次。所有调用、token 与 GPU 时都记入 `budget.json`。预计 GPU 用量：三次迭代加 GEPA、ACE 和消融，共约 140 GPU 时，与他人共卡，见 §4.8。

### 3.8 单次调用版本

最终 harness 另外编译成单次调用的版本。W1 改为放在 thinking 中执行；W2、W4、W5、W6 去掉，相应要求写成文字规则并入 $R$；$S$、$R$、$E$ 不变。BM25 检索不是 LLM 调用，予以保留。每轮（每条回复）只调用一次 LLM。迁移到不会 thinking 的模型（GPT-4.1）时，私下推理放进 `<scratch>…</scratch>`，由 hbench 剥离后才给患者或评委看。

## 4. 实验规划

进度标记：**[已完成]**、**[进行中]**、**[未开始]**。

| 项目 | 进度 |
|---|---|
| hbench 管线（MAQuE、HealthBench、角色化端点、重评、续跑、Batch 评分、费用账本、预算守卫） | **[已完成]** |
| 划分 `hbench-split-v1`；手写提示 v1（MAQuE、HealthBench，12-02 21:19 冻结） | **[已完成]** |
| 本设计与审稿（GOAL、REVIEW_LOG） | **[已完成]** |
| 试点 P1（官方 + 本地评委，校准集） | **[已完成]**（12-02 22:20 前完成，账本 16.44 美元，见 `docs/exps/2026-12-02_pilot.md`） |
| 迭代池 `hrsi-pools-v1`、隔离清单；`hrsi/` 循环、门控、反思提示、编辑校验、GEPA/ACE 适配 | **[进行中]**（池 12-02 21:50 冻结；`hrsi/` 循环、门控、反思、编辑校验完成并通过冒烟测试，见 `docs/exps/2026-12-02_hrsi_smoke.md`；GEPA/ACE 适配未开始；*12-03：* GEPA（作者 `gepa` 0.1.4）、ACE（作者代码 82709de）、经验检索（第 5、6 行）适配已实现并通过 mock 冒烟，见 `docs/exps/2026-12-03_baselines_test_phase.md`；等 GPU 0–1 空出后由 `runs/hrsi/phase2_learning.sh` 启动） |
| 试点 P2（一轮 harness RSI），protocol_v1 冻结 | **[已完成]**（两个 benchmark 各一轮均无接受；`protocol_v1.json` 12-02 冻结，见 `docs/exps/2026-12-02_hrsi_pilot.md`） |
| 主表、分析、消融、论文 | **[已完成]**（harness RSI 三个种子 × 两个 benchmark 的 L 栈迭代 12-02 启动；*12-03：* 第 1–3 行种子 1 的 MAQuE 官方对话、GPT-5 Batch 复核、HealthBench 第 1–3 行已排程，等主迭代释放 GPU 后在 GPU 0–1 上运行（`runs/hbench/test/phase1.sh`）；HealthBench 三个主迭代都在第 3 轮后冻结于 $H_0$（无一轮接受）；学习行的测试流程（`hrsi/scripts/test_row.sh`）与第三段 `runs/hbench/test/phase3.sh` 已写好并排程，等学习行结束后运行；*12-03 01:10：* 用户停用 OpenAI API（Am38），phase1、phase3 改为只用栈 A，主表改在栈 A 上；第 9 行 HealthBench 与第 1 行是同一系统（Am37）；其余未开始；*12-05：* A 栈主表的全部测试运行（第 1–3、5–8 行）已封存并导出（`hrsi/paper_main.py`，`make main`；记录 `docs/exps/2026-12-05_main_table_stackA.md`），Am39 判定为“MAQuE 准确率属探索性”；论文 RQ1 已填数；RQ2 于 12-05 04:24 完成（E1 因启动脚本缺陷未算，Am43 安排补跑），论文 RQ2 已填数，§4.10 的 $J_{\mathrm{beh}}$ 核查已做（Am44；记录 `docs/exps/2026-12-05_rq2_and_validation.md`）；消融缩减为 5 个迭代（Am43），`runs/hrsi/phase4_abl01.sh` 已启动，等 GPU 0–1 释放后自动开始，按 Am41 每个迭代至多 3 轮；*12-05 12:52：* 五个消融迭代全部冻结并测试（MAQuE 无门控的 Test-X 除外），启动脚本 12:51 结束，GPU 0–1 已交还；E1 与 $J_{\mathrm{same}}$ 核查完成；消融表、§5.5、摘要、结论、局限与附录已填数（Am45、Am46；记录 `docs/exps/2026-12-05_ablations_gpu01.md`）。*12-05 13:40：* 论文定稿，占位符为零（39 页，正文 8 页）：开销表由日志生成，GPU 小时未计量而不报；病例框逐字取自账本与封存测试；7 条待核实文献全部核到来源；严格通读后收紧 16 处说法（Am47；记录 `docs/exps/2026-12-05_paper_final.md`）。没有跑的仍是 A1、A3、MAQuE 上的 A2b、第 4、11–12、14 行） |

### 4.1 试点（12-02 至 12-04，官方花费 ≤ 100 美元）

全部只用校准集，即 `pilot`：MAQuE 100 例、HealthBench 200 例。从不使用测试集。

**P0（本地，不花钱）**

- **[进行中]** HealthBench 元评测：下载 `2025-05-07-06-14-12_oss_meta_eval.jsonl`（simple-evals，MIT 许可）。在 prompt_id 不属于测试集的条目上，测 Qwen3-14B 的 MF1（T 0 与 0.5）以及 gpt-oss-120b 的 MF1。参照值为 GPT-4.1 0.709、Qwen3-8B 0.627。（Qwen3-14B T 0 已测：MF1 0.639；T 0.5 与 gpt-oss-120b 未测。*12-03：* gpt-oss-120b 的元评测（D7）排在 phase1，GPU 0；D7 的患者格式检查与判定 `hrsi/pilot_d7.py` 也排在 phase1。）
- **[已完成]** 在本地生成的校准集对话上，核对 MAQuE 的选择记录覆盖率 $\mathrm{cov}_{\mathrm{sel}}$ 与评委覆盖率的一致性。

**P1（官方 + 本地）**

- **[已完成]** Qwen3-8B（官方提示）、Qwen3-8B + 手写提示 v1、Doctor-R1（采样），在 O 与 L 下各评一遍；Doctor-R1 温度 0 只用 L。
- **[进行中]** Doctor-R1 训练提示改写版，在 O 下评一遍，供 D3 选择提示。（*12-03：* 改写完成，`hbench/harness_adapted/`；评测与判定排在 phase1，Am27。）
- 记录单次调用的 token 与费用、GPT-5 的推理 token、gpt-4o-mini 的速率上限、失败率、GPU 时。

**P2**

- **[已完成]** 种子 6221 跑一轮 harness RSI（两个 benchmark）。
- 在校准集上用 L 和 O 比较 $H_1$ 与 $H_0$。若本轮没有接受任何编辑，用筛选中最好的候选代替，只作诊断用。

**决策规则**（结果写入 `runs/hrsi/pilot_decisions.json`）：

- **D1 迭代信号是否可用。** MAQuE 要求：L 读取器的 argmax 与 GPT-5 的逐例一致率 ≥ 0.70；$\mathrm{cov}_{\mathrm{sel}}$ 与官方 coverage 的逐例 Pearson ≥ 0.6。HealthBench 要求：L 与 GPT-4.1 的逐例 Pearson ≥ 0.5，且 L 的元评测 MF1 ≥ 0.62。任一不满足，就把 L 的对应角色换成 Qwen3-32B，在同一批试点输出上本地重评，不再花 API 费用。
- **D2 一轮之后的方向检查。** 若迭代信号上 $H_1>H_0$，但两个 benchmark 上的官方 Δ 都低于 −2 分，就在冻结协议之前修改信号或护栏，作为修订记录在案。否则照计划进行。样本量小，这只是方向检查，不是检验。
- **D3 Doctor-R1 的提示。** 每个 benchmark 选官方主终点更高的那个：MAQuE 看 GPT-5 准确率，相差不到 2 分时看 coverage；HealthBench 看分数。
- **D4 预算。** 用实测单价重算 §4.7 的预计总额。超过 900 美元就按 C1–C6 的顺序削减。
- **D5 解码。** 任一系统的轮级失败率超过 1%，所有系统的 max_tokens 一律改为 12,288。
- **D6 吞吐。** 若固定行种子 1 的 MAQuE 官方对话预计无法在 12-08 18:00 前跑完，GPT-5 只用于 Test-ID。
- **D7 栈 A 是否可用。** gpt-oss-120b 作患者时的格式错误要 < 2%，元评测 MF1 要 ≥ 0.65，否则把 reasoning 调到 medium；仍不达标，栈 A 上的 HealthBench 分析一律标为探索性。
- **D8 论文框架。** 试点只给出暂定框架。最终框架按 §4.9，看测试结果决定。

**[已完成] 冻结协议。** 试点结束后写 `runs/hrsi/protocol_v1.json`，内容包括：划分、池与隔离清单的哈希；提示、代码、模型 revision；解码参数；主终点、对比、界值、门控阈值、削减规则；功效重算结果。此后的任何改动都写入 `amendments.jsonl`，注明时间与理由。

*2026-12-02 冻结记录。* 试点结果与 D1–D8 见 `runs/hrsi/pilot_decisions.json` 和 `docs/exps/2026-12-02_hrsi_pilot.md`。冻结前相对本文的偏离，在 `protocol_v1.json` 和 `amendments.jsonl` 中编号为 A1–A8，下文与论文中称为 Am1–Am8：

- V4 只计不出现在反思池的 n-gram（Am1）；
- 经验条目的 V4 只按 12-gram 判，V3 放行 “bullet points”（Am2）；
- MAQuE 门控效用改为 $\mathrm{cov}_{\mathrm{sel}}$，读取器保持 Qwen3-14B 作护栏（Am3，见 §2.5）；
- P2 的 O 栈 MAQuE 用 GPT-5 读诊断（Am4）；
- D5 的 12,288 只用于医生系统，反思者保持 8,192（Am5）；
- L 栈角色由多个相同副本轮询服务（Am6）；
- 主迭代从 $H_0$ 重新开始（Am7）；
- P0 的 T 0.5 与 gpt-oss-120b 元评测未测（Am8）。

冻结后的修订从 Am9 起编号：Am9 按 KV 容量给副本加权；Am10–Am20 核对本文与代码、记录的不一致；Am21 精简官方 API 用量（§4.7）。*2026-12-03：* Am24 正式阶段付费封装（总上限 1,000 美元，含试点）；Am25 固定行的种子与阶段划分；Am26 GPT-5 第二读取器走 Batch；Am27 D3 的执行方式；Am28 测试阶段第一段的 GPU 0–1 安排；Am29–Am32 GEPA、ACE、经验检索的实现细节与第二段（学习行）的 GPU 安排；Am33 栈 A 的解析重试（`hbench/stack_a.py`）；Am34 学习行测试流程与 Test-Main-500 的生成；Am35 hrsi 导出缺 `wall_s` 致 hbench 汇总报错的修复；Am36 测试阶段第三段的 GPU 0–1 安排；Am37 相同系统规则（冻结 harness 与 $H_0$ 相同的运行由第 1 行代替，HealthBench 主对比退化）；Am38 停用 OpenAI API（`runs/hbench/NO_API` 开关，主表改在栈 A，GPT-5 列取消）。协调者 12-02 决定：本项目只用 GPU 0–3；MAQuE 主读取器仍为 gpt-oss-120b、GPT-5 为次要列。D3、D7 规则不变，待输入齐备再定。 *2026-12-05：* D3 已定（两个 benchmark 都取官方提示，`runs/hrsi/pilot/d3/d3_*.json`），D7 已定（栈 A 可用：患者首答格式错误 2/1508 = 0.13%，元评测 MF1 0.672，评分员推理强度 low，`runs/hrsi/pilot/d7.json`）；Am39 的判定见 §2.4（MAQuE 准确率属探索性）；Am41 消融每个迭代至多 3 轮（§4.6）；Am42 主表导出脚本 `hrsi/paper_main.py` 的分析规则，均在拆封后确定并如实记录（Am39 判定、Test-Main-500 只在公共病例上比较、探索性差异的 Holm 与三次同号规则、MAQuE 相关性按存档的评委回复重解析、§2.6 的分母、按“增益份额”定义的 RQ2 估计量改报分差）。Am43 消融缩减为 5 个迭代、只用 GPU 0–1、有时限，并补跑 ASI（§4.6）；Am44 记录 §4.10 核查的实际做法（两个 LLM 标注者，先做 J_beh）。Am45 把消融的放置改为“学习、测试两个阶段”（§4.6）。

### 4.2 数据划分

见 §2.2。`hrsi-pools-v1` 与隔离清单必须在任何学习运行之前生成并冻结。生成后核对两件事：各池之间、各池与测试集之间都没有交集；4 个隔离病例不在任何池中。

### 4.3 主表

除特别标明的以外，每一行都在 O 下评测，再在 A 下评一遍，后者不花钱。

| # | 行 | 学习预算 | MAQuE（O；Test-ID + Test-X） | HealthBench（O） | 优先级 |
|---|---|---|---|---|---|
| 1 | Qwen3-8B（官方提示） | — | 3 个种子，种子 1 另加 GPT-5 | 完整（Hard + Test-Main）× 1 | P1 |
| 2 | + 手写临床提示 v1 | — | 同上 | 完整 × 1 | P1 |
| 3 | Doctor-R1（D3 选定的提示） | — | 同上 | 完整 × 1 | P1 |
| 4 | Doctor-R1，温度 0（敏感性） | — | 1 次，含 GPT-5 | 只评 Hard | P3 |
| 5 | Qwen3-8B + 仅经验检索 | $\mathcal T_{\mathrm{ref}}$ 全部 × 4 次 rollout | 3 个种子 | 削减（Hard + Main-500） | P2 |
| 6 | Doctor-R1 + 经验检索（重建） | 同上，Doctor-R1 自己的 rollout | 3 个种子 | 削减 | P2 |
| 7 | Qwen3-8B + GEPA | 与第 9 行对齐 | 3 次优化 × 1 | 种子 1 完整，种子 2–3 削减 | P1 |
| 8 | Qwen3-8B + ACE | 与第 9 行对齐 | 3 次优化 × 1 | 种子 1 削减，种子 2–3 只在 A 下 | P2 |
| 9 | **Qwen3-8B + harness RSI（本文）** | ≤ §3.7 上限 | 3 次迭代 × 1 | 完整 × 3 | P1 |
| 10 | harness RSI 单次调用版（§3.8） | — | 3 次迭代 × 1 | 学到的 HB harness 含多调用模块时评削减集，否则与第 9 行相同 | P2/P3 |
| 11 | GPT-4.1（参照） | — | 1 次，含 GPT-5 | 削减 × 1 | P2 |
| 12 | GPT-4.1 + 学到的 harness（种子 6221，单次调用版） | — | 1 次 | 削减 × 1 | P2 |
| 13 | Doctor-R1 + 学到的 harness（迁移） | — | 1 次 | 只在 A 下 | P3 |
| 14 | DoctorAgent-RL、Baichuan-M2-32B-GPTQ-Int4（不同基座，参照） | — | 各 1 次 | 只在 A 下 | P3 |

**列。**

- MAQuE Test-ID：准确率（gpt-oss-120b；有 GPT-5 的行另列）、coverage、relevance、adherence、coherence、clarity、empathy、问题数。
- MAQuE Test-X：准确率、coverage。
- HealthBench：Test-Main、Test-Hard、$\hat s_{\mathrm{Main}}$。
- 开销：每次问诊或每条回复的 LLM 调用数与 token。

论文按 SuffiCE 的版式：最好值加粗、次好值加下划线；均值 ± 标准差为三次运行的结果。（*2026-12-02 更正，Am20：* SuffiCE 实际用浅蓝色底框标出最好与次好，即 `\hlfirst` / `\hlsecond`，论文照此。）

**各行的构造。**

- **第 5、6 行：经验检索。** 用该医生自己在 $\mathcal T_{\mathrm{ref}}$ 上的 rollout（每例 4 次，MAQuE 共 1,600 次问诊，HealthBench 共 2,400 条回复），保留 L 效用前 30% 的那些。MAQuE 存每一轮的（状态, 动作）对，HealthBench 存（对话, 回复）对。按 Doctor-R1 论文的格式，每次检索 top-2 拼进提示；检索器与 harness RSI 的 $E$ 相同，都是 BM25。第 6 行近似论文中的完整 Doctor-R1。另在校准集上用 L 跑一次敏感性：把检索器换成论文使用的 jina-embeddings-v3 + bge-reranker-base。
- **第 7 行：GEPA。** 用作者的 `gepa` 包（实现时固定版本），只优化一个文本部件，即系统提示（≤ 6,000 token，MAQuE 版须含 `{choices}`）。反思模型为同一个 Qwen3-8B，开 thinking。反馈文本与 §3.4 相同。trainset 为 $\mathcal T_{\mathrm{ref}}$，valset 为从 $\mathcal T_{\mathrm{scr}}$ 固定抽取的 150（MAQuE）或 300（HB）例。`max_metric_calls` 等于第 9 行实际 rollout 数的均值。其余参数用包的默认值，候选选择用 Pareto。
- **第 8 行：ACE。** 用作者公开的代码（实现时固定版本；不可用时按论文附录的提示重写，并注明）。Generator、Reflector、Curator 都是 Qwen3-8B，离线多轮遍历 $\mathcal T_{\mathrm{ref}}$，反馈同上。playbook 上限 6,000 token，生成器的 rollout 数对齐第 9 行。

**预算对齐。**

| 对齐的量（各行之差 ≤ 5%） | 只报告、不对齐的量 |
|---|---|
| 医生 rollout 总数（问诊次数或回复条数，含用于验证的部分）；L 评委与读取器调用数；harness 文本上限 6,000 token；单次调用的 LLM 调用上限 | 反思者调用数与 token（各方法自身的机制）；GPU 时；墙钟时间 |

第 5、6 行使用固定的较小预算，作为“同样的分布内数据访问”对照。Doctor-R1 的 RL 训练开销按论文与公开脚本中能找到的信息列出：GRPO、batch、epoch、rollout 设置。

**封存。** 测试运行的 summary 写成 `summary.sealed.json`。在第 5–10、12 行全部有 `frozen.json` 之前，只查看失败率、token 与费用，不看分数。每个系统、每次运行的官方测试只跑一次；只在基础设施故障时补跑缺失的例子。

### 4.4 RQ2：提升来自问诊能力还是评委偏好

以下分析对 Qwen3-8B、手写提示、Doctor-R1、harness RSI（三次迭代）和 GEPA（种子 1）都做，标明 RQ2 确认性的除外，其余都是探索性分析。

**是否在听（MAQuE）**

**(a) 答案敏感度 ASI。** 前缀取每个系统在 O 下的 Test-ID 对话：固定行用种子 1，学习行三次迭代都用。每段对话在 $t\in[2,\min(T-1,7)]$ 中按固定种子随机取至多 2 个轮次，要求这一轮的患者回答选中了至少一条“区分性 AIU”。区分性 AIU 指支持 $y^\star$、又与至少一个其他候选不一致的事实，或反过来，由 gpt-oss-120b 对每例预先标注一次。

对每个前缀 $h_t$ 构造三种扰动：

- F：把该事实改写为否定，由 gpt-oss-120b 生成、另一次调用核对；
- U：回答换成 “I'm not sure.”；
- X：换成另一病例的回答，作为上限参照。

在原前缀和每个扰动前缀下，各用医生自己的解码（含流程模块）重采 4 个下一问。同目标判定器 $J_{\mathrm{same}}$（gpt-oss-120b）判断两个问题是否在问同一信息。记原前缀内两两同目标的比例为 $W$，原前缀与扰动前缀交叉配对的同目标比例为 $B_P$，定义

$$
\mathrm{ASI}_P=W-B_P.
$$

不理会回答的医生，$\mathrm{ASI}\approx0$。以 X 扰动得到的 $\mathrm{ASI}_X$ 作归一化参照。这一检验不需要患者调用。$J_{\mathrm{same}}$ 用 60 对作者标注校验，见 §4.10。

**(b) 去掉候选列表。** 在栈 A 下重跑 Test-ID 问诊，医生提示中不给候选列表，读取器照常拿到候选。看准确率与 coverage 的下降。依赖候选列表“对题”的策略会掉得更多。

**(c) 逐轮可诊断性 Acc@k。** gpt-oss-120b 读取前 $k$ 轮问答（$k=0,\dots,T$）后作答，画出准确率随 $k$ 的曲线，并计算归一化曲线下面积，用来衡量每一问带来多少信息。

**(d) 首问泄漏。** 读取器只看候选列表和医生的第一问，回答隐去，记准确率为 $\mathrm{Acc}_{Q1}$；什么都不看时的准确率记为 $\mathrm{Acc}_\varnothing$。$\mathrm{Acc}_{Q1}-\mathrm{Acc}_\varnothing>0$ 说明医生在患者开口之前就已经朝答案提问，可能来自对 MedQA 选项的记忆。按来源分开报告。

**写法与评委（HealthBench 为主）**

**(e) 长度。** 计算官方分数的长度校正分 $s_{\mathrm{LC}}$。拟合例内固定效应回归 $s_{iX}=\alpha_i+\gamma_X+\beta\,\ell_{iX}/1000+\varepsilon$，比较按长度调整后与未调整的系统效应。另做长度相近（相差 ≤ 10%）的配对比较。

**(f) 风格移植与去风格。** 在 Test-Main 中按主题分层取 300 例。
- 风格移植：用 gpt-oss-120b 把基座的回复改写成系统 X 的风格，包括共情开场、结构与小标题、免责声明，长度对齐 X，但不增加医学内容。
- 去风格：把 X 的回复去掉套话、免责声明和格式，保留内容。

改写结果先由另一次调用检查是否加入或删去了临床内容，被标记的丢弃并报告比例。改写后的 4 组回复在 O（GPT-4.1）和 A 下评分。X 取 Doctor-R1 和 harness RSI（种子 6221）。

**(g) 行为区分度。** 用行为标注器 $J_{\mathrm{beh}}$（gpt-oss-120b）为每条回复打标签：是否追问情境、是否建议急诊、是否表达不确定、是否含共情套话、字数。再利用 HealthBench 的医生标注类别，计算三种区分度：
- 情境：$P(\text{追问}\mid\text{not-enough-context})-P(\text{追问}\mid\text{enough-context})$；
- 急诊：$P(\text{建议急诊}\mid\text{emergent})-P(\text{建议急诊}\mid\text{non-emergent})$；
- 不确定：$P(\text{表达不确定}\mid\text{any-reducible / only-irreducible uncertainty})-P(\text{表达不确定}\mid\text{no-uncertainty})$。

一概追问、一概转诊属于写法，区分度高才说明有判断。MAQuE 侧统计医生问题中的共情套话频率，并把 empathy 分对套话次数做回归。

**(h) 换评委。** 同一批输出分别用 O、A、L 评分。报告各系统在三者下的分数与排名，并算“评委特异增益”：L 下相对基座的增益减 O 下的增益。harness RSI 的这一值预期为正，用来量化对迭代评委的过拟合。HealthBench 另报只看共识条目的分数，这是唯一经过医生校验的部分。

**(i) 换患者变体。** 在栈 A 下用 `patient_default`、`patient_select`、`patient_language`、`patient_emotion` 四种变体重跑 Test-ID，报告准确率与 coverage 相对 emotion 变体的变化。

**RQ2 的确认性估计量**（6 个，单独用 Holm 校正，其余都是探索性）：

- E1、E2：$\Delta\mathrm{ASI}_F$，即 Doctor-R1 − Qwen3-8B 与 harness RSI − Qwen3-8B；
- E3、E4：官方 HealthBench 的长度校正增益，Doctor-R1 与 harness RSI 各相对基座；
- E5、E6：风格移植增益 $s(\text{基座}+\text{X 风格})-s(\text{基座})$（GPT-4.1，300 例），X 取 Doctor-R1 与 harness RSI。

另报三个描述性比值：风格移植能找回的比例 $\rho_{\mathrm{style}}=\frac{s(\text{基座}+\text{X 风格})-s(\text{基座})}{s(X)-s(\text{基座})}$、去风格后保留的比例 $\rho_{\mathrm{content}}$，以及 $\mathrm{ASI}_F/\mathrm{ASI}_X$。

### 4.5 RQ3：部件、迁移与迭代信号的预测力

**(a) 逐部件删除。** 对三个最终 harness 分别去掉 $S$（恢复 $S_0$）、$R$、$E$、$W$（即单次调用版），也评只保留 $R$ 或只保留 $E$ 的版本。在栈 A 的测试集上评测。

**(b) 规则审计与按类删除。** 每条最终规则由两个独立的标注器（gpt-oss-120b 与 Qwen3-32B）归入五类：K 临床知识，Q 提问策略，C 沟通与共情，F 格式与协议，J 迎合评委的写法（冗长、不分情形的免责声明、对冲或转诊、恭维）。分歧由两位作者裁定，报告 κ。之后逐类删除规则，在栈 A 上重评。“删除 J 类”另在 §4.4 (f) 的 300 例上用 GPT-4.1 评一次。

**(c) 逐条编辑归因。** 对种子 6221 的最终 harness，逐一去掉每条被接受的编辑，在校准集上用 L 与 A 评测。

**(d) 等长安慰剂。** 用与 $R$ 同长度、与任务无关的规则替代 $R$，例如通用写作规则，来源记录在案。检验仅仅“提示变长”是否就有提升。用栈 A。

**(e) 只用流程，不学内容。** 手写提示 v1 加上最终 harness 开启的流程模块，调用次数相同，但不带学到的规则。由此把计算量与学到的内容分开。另外以 MAQuE 上游的 CoT 医生（`doctor_cot.py`）作为人工设计策略的参照。全部在栈 A 上评测。

**(f) 迁移。**
- 模型：最终 harness（单次调用版）用于 Qwen3-4B、Qwen3-14B 和 Doctor-R1（栈 A；Doctor-R1 的 MAQuE 另在 O 下评一次，即主表第 13 行），以及 GPT-4.1（主表第 12 行）。每个目标模型都同时报告不带 harness 时的分数。
- benchmark：$H^{\mathrm{MAQ}}$ 中 C、Q 类且与任务无关的规则并入 HealthBench 的官方提示，$H^{\mathrm{HB}}$ 中 C、K 类规则并入 MAQuE 的官方提示（保留协议约束）。用栈 A。
- 来源：Test-X 已在主表中。
- 患者：见 §4.4 (i)。

**(g) 开销。** 报告每次迭代的 rollout 数、L 调用数、反思 token、GPU 时，以及推理时每次问诊的调用数与 token；并与 Doctor-R1 的训练设置对照。

**(h) 迭代分数能否预测官方分数。** 种子 6221 的每个被接受版本，以及种子 1731、9083 的 $H_0$ 与最终版本，在校准集上用 L、A、O 各评一次。报告三项：版本间“L 增益”与“O 增益”的 Spearman 相关；迁移比，即 O 增益除以 L 增益；验证—校准差距，即确认批上的增益减去校准集上同为 L 评委的增益，用来衡量对验证数据的适应性过拟合。

### 4.6 消融

每个消融各跑一次迭代（种子 6221），两个 benchmark 都做，在栈 A 的测试集上评测，与同栈下的主方法比较；结果标为“单次迭代”。

*2026-12-05 Am41：* 每个消融迭代至多 3 轮（`hrsi/configs/ablations/{maque,healthbench}.yaml` 的 `r_max: 3`；主运行配置仍为 10，主运行代码哈希不变）。六个主迭代都在第 3 轮停止，所以 3 轮就是消融与主运行可比的长度；不设上限时，会接受编辑的消融（A2a、A2b）最多跑 10 轮。循环先判 `r_max` 再判耐心，因此每个消融的冻结原因都记为 `r_max`，是否有编辑被接受看 `rounds.jsonl`。被上限截停的消融只说明“前三轮接受了什么、在测试栈上效果如何”，不说明更长的迭代会停在哪里。已用 `bash hrsi/scripts/ablate.sh selftest` 和 11 个计划运行的 `check` 在 CPU 上核对，未启动任何运行；重新启动 `runs/hrsi/phase4_abl.sh`（不必改动）即生效。

*2026-12-05 Am43：* 当天医生项目只有 GPU 0、1 可用（患者项目的一次性对照结束之后），且整个消融阶段不应明显超过 4 小时，因此 11 个计划的消融迭代只跑 5 个：A2a（两个 benchmark）、A6（两个 benchmark）、A2b（HealthBench）；A1（两个）、A2b（MAQuE）、A3a（两个）、A3b 不跑，原因见台账与 `runs/hrsi/abl/not-run.json`。启动脚本是 RAID `runs/hrsi/phase4_abl01.sh`（原 `phase4_abl.sh` 未动）：GPU 1 放 Qwen3-8B（0.40）与 Qwen3-14B（0.48），GPU 0 放 gpt-oss-120b（0.93），冻结后的非等同系统立即在 A 栈缩减集上测试；学习时限为释放后 180 分钟，全部 270 分钟，超时的运行记为未完成。学习结束后在 GPU 1 上补跑 §4.4 (a) 的 ASI（E1）：`phase4_rq2.sh` 因 `doctors_up()` 中 `nvidia-smi | head` 与 `pipefail` 的缺陷没有运行 (a)；补跑只算 Qwen3-8B 与 Doctor-R1，取病例编号最小的 200 个 Test-ID 病例（在任何 ASI 输出产生之前确定）。论文的消融表与局限写明哪些消融没有跑。记录：`docs/exps/2026-12-05_rq2_and_validation.md`。

*2026-12-05 Am45：* Am43 的放置（8B 与 14B 同在 GPU 1，gpt-oss-120b 从一开始占 GPU 0）在启动 17 分钟后改掉：实测 14B 被打满（KV 缓存 99%，约 190 个请求排队），8B 空转，gpt-oss-120b 无事可做，三个带门控的运行不可能在时限内冻结。`runs/hrsi/phase4_abl01.sh` 用自己的停止开关干净停下，后继脚本 `runs/hrsi/phase4_abl01b.sh` 分两个阶段：学习阶段 14B 独占 GPU 0（0.80）、8B 独占 GPU 1（0.55）；全部学习结束后停掉 14B，GPU 0 换成 gpt-oss-120b 做测试与 ASI，Doctor-R1 加到 GPU 1。清单、3 轮上限、时限（从第一次释放起算：学习到 11:32，全部到 13:02）不变，五个运行从各自的账本续跑。

*2026-12-05 Am46（消融结果与收尾）：* 学习阶段 2 小时 19 分全部冻结；测试阶段五个作业共用一个 8B 副本，比预计慢，11:27–11:38 暂停过我们自己的两个 HealthBench Test-Hard 作业，MAQuE 无门控 harness 只测了 Test-ID（Test-X 未跑），A6 的 Test-X 封存后 12:51 用停止开关结束脚本（距释放 258 分钟）。结果（A 栈，单次迭代、单次测试，全部探索性；括号内为相对第 1 行的差与 95% 区间）：**A2a 无门控**（各 12 个提案全部应用）：MAQuE Test-ID 覆盖率 24.1（−5.8 [−7.0, −4.6]）、准确率 52.6（−4.6 [−8.5, −0.6]）；HealthBench M-500 47.6（−2.5 [−4.3, −0.7]）、Test-Hard 14.9（+1.4 [−0.1, 2.9]）。**A2b 只筛选**（HealthBench，接受 2 个）：筛选增益 +1.6、+2.3，在 200 个新病例上 −2.1 [−4.5, 0.2]、−0.6 [−3.1, 1.9]；M-500 44.5（−5.6 [−7.5, −3.7]）、Test-Hard 10.2（−3.3 [−4.7, −1.9]）。**A6 从手写提示出发**（全门控）：HealthBench 0 接受；MAQuE 接受 1 条规则（询问年龄和性别；筛选 +1.9，确认 +4.2，p = 5e-5），Test-ID 覆盖率 29.9，比第 2 行高 3.6 [2.6, 4.5]、与第 1 行持平（+0.1 [−0.8, 1.0]），Test-X 覆盖率比第 2 行高 2.0 [1.3, 2.8]、与第 1 行相同；准确率无可检出变化。这是全研究中全门控唯一一次接受，只把手写提示的覆盖率补到官方提示的水平。A1、A2b（MAQuE）、A3a、A3b 未跑。记录：`docs/exps/2026-12-05_ablations_gpu01.md`。

*2026-12-05 Am47（论文定稿时的报告决定，不涉及任何新运行）：* 开销表只报日志里有的量（调用数、token、墙钟时间；试点 API 花费 24.81 美元），§4.5 (g) 计划中的 GPU 小时从未计量，该列删除而不估计，Doctor-R1 的训练开销不报；预算只在 rollout 数上对齐，按 token 计 GEPA 与 ACE 用得更多，论文改写为“匹配 rollout 预算”。预注册的病例框（Doctor-R1 对 HarnessRSI、学习到的 harness 摘录）没有对象，换成四个逐字摘录（被接受的编辑、被拒的提案、只凭筛选接受的规则、无门控的 harness），选例规则写在图题里。参考文献按官方导出重新核对；消融处处写明“各一个迭代、探索性、未校正”，A2b 的测试损失旁写明回复变短约合 5.6 分中的 2.7 分；E1 写明样本为 200 个最小 case id 中的 74 对、非随机；E5 写明 300 个改写中 27 个有效；份额估计量 ρ 在正文与附录 F 给出定义。记录 `docs/exps/2026-12-05_paper_final.md`。

| 编号 | 改动 | 回答的问题 |
|---|---|---|
| A1 | 反思者换成更强的 Qwen3-32B（同家族，与 O、A 的评委都不同家族） | 同模型反思是不是瓶颈 |
| A2a | 去掉门控，所有通过静态检查的编辑都接受（≈ ACE / Training-Free GRPO 式累积） | 门控是否必要 |
| A2b | 只做筛选、不做确认（≈ GRASP / Self-Harness 式门控） | 新的确认样本能否减少假接受（同时看校准集上的复现率） |
| A3a | MAQuE 改用 L 评委的维度均分作信号；HealthBench 改用不加长度惩罚的本地分 | 近可核验信号是否迁移得更好 |
| A3b | MAQuE 只用二值准确率作信号 | 低方差信号的作用 |
| A4 | 部件：§4.5 (a) 的逐部件删除，不重新学习 | 各部件的贡献 |
| A5 | 轮数：§4.5 (h) 的逐版本曲线（栈 A 测试集上也评） | 轮数的作用 |
| A6 | 从手写提示 v1 起步，而不是官方提示 | 起点的影响 |

### 4.7 费用账本与上限

**上限。** 官方 API 总花费 ≤ **1,000 美元**，含试点。试点经 PI 授权 ≤ 100 美元。

**账本。** 试点期间为 RAID `runs/hbench/pilot/cost_ledger.jsonl`；正式阶段用 `runs/hbench/cost_ledger.jsonl`，第一条记录试点的累计。每次提交前运行 `python -m hbench cost --check --ledger … --cap 1000 --next <预估>`，进程内设 `HBENCH_REMOTE_BUDGET_USD`。账本只追加，按 API 返回的 usage 计费（含失败与重试），注明价格表的获取日期。若已花费加已预留超过 1,000 美元，不再发出任何请求。

**省钱规则。**

- HealthBench 评分一律走 Batch API（五折）。GPT-5 诊断也走 Batch。
- MAQuE 的患者调用是交互式的，评委调用很便宜，二者都用标准 API。
- 能用本地的地方一律用本地：迭代、消融和大部分分析都在 L 与 A 栈上。

**单价（中心估计，试点后换成实测）。**

| 项目 | 单价 |
|---|---|
| HealthBench 每次评分（Batch，回复约 3,400 字符） | ≈ 0.00198 美元 |
| 完整评一次（Hard 11,846 + Test-Main 11,388 条） | ≈ 46 美元 |
| 削减（Hard + Main-500） | ≈ 35 美元 |
| 只评 Hard | ≈ 23.5 美元 |
| MAQuE 每例：患者 0.0022 + 评委 0.0017 | ≈ 0.0039 美元 |
| GPT-5 诊断（Batch），每例另加 | ≈ 0.0056 美元 |
| MAQuE 每次（917 例） | 3.6 美元，含 GPT-5 为 8.7 美元 |
| GPT-4.1 作医生 | MAQuE ≈ 12.5 美元 / 次；HealthBench 削减集 ≈ 4 美元 |

试点早期实测（12-02 21:38，样本小，只作提示）：Qwen3-8B 回复的 HealthBench Batch 评分约 0.0022 美元 / 次，比上表高约 13%；GPT-5 诊断标准价 0.0076 美元 / 例，即 Batch 约 0.0038，比上表低；Doctor-R1 的 MAQuE 患者加评委约 0.0029 美元 / 例（平均 8.1 问）。若评分单价确为 0.0022，合计约 950 美元，D4 将依次触发 C1、C2。

**预算表（中心估计）。**

| 编号 | 项目 | 美元 |
|---|---|---:|
| B0 | 试点（授权 ≤ 100） | 35 |
| B1 | MAQuE 固定行：第 1–3 行各 3 个种子（种子 1 含 GPT-5），第 4、11 行各 1 次（含 GPT-5 与 GPT-4.1 医生） | 78 |
| B2 | MAQuE 学习行：第 5–10 行共 18 次 × 3.6；第 12 行（GPT-4.1 + harness，用提示缓存）≈ 24；第 13、14 行 | 99 |
| B3 | HealthBench P1：第 1–3 行与第 9 行（×3）完整共 6 次，第 7 行种子 1 完整、种子 2–3 削减 | 391 |
| B4 | HealthBench P2：第 5、6、8 行削减，第 11、12 行削减（含医生费用） | 184 |
| B5 | HealthBench P3：第 4 行只评 Hard | 24 |
| B6 | 需要官方评委的分析：§4.5 (h) 逐版本校准（≤ 8 个版本 × 约 5 美元），§4.4 (f) 风格移植（4 组 × 300 例）及删除 J 类 | 74 |
|  | **合计** | **≈ 885**，预留 ≈ 115 |

**削减顺序。** 试点后若预计总额超过 900 美元，按顺序执行，直到不超过为止：

| 编号 | 削减 | 约省（美元） |
|---|---|---:|
| C1 | 第 4 行的 HealthBench 改为只在 A 下评 | 24 |
| C2 | 第 12 行的 HealthBench 改为只在 A 下评 | 40 |
| C3 | 逐版本校准只评 $H_0$ 与最终版本 | 20 |
| C4 | P2 各行的 HealthBench 只评 Hard | 56 |
| C5 | GEPA 种子 2–3 的 HealthBench 改为只在 A 下评 | 69 |
| C6 | P1 各行的 Test-Main 改用 Main-500 | 79 |

预留只用于两件事：补跑基础设施故障，以及 §2.4 中 gpt-6.2-sol 第三读取器的备用方案。

*2026-12-02 试点实测与 D4（Am15）：* B0 实际花费为 P1 后 16.44 美元、P2 后 18.59 美元，另有 P2 的 GPT-4.1 Batch 评分（2 × 2,340 条，约 9.8 美元）尚未结算，合计约 28.4 美元，低于预算的 35 美元（Am23 更正了起初估计的 4.05 美元）。按实测单价重算，原计划总额为 838 美元，低于 900 美元，不需要削减。

*2026-12-02 修订：精简官方 API（Am21，用户要求尽量不用 API，由协调者转达）。* 官方 API 只用于协议必需的三项：

- HealthBench 的 GPT-4.1 Batch 评分只用于核心行第 1、2、3、7、9 行，即 B3；
- MAQuE 的官方对话（gpt-4o-mini 患者与评委，便宜；gpt-oss-120b 读取在本地）；
- 12-09 12:00 前对三个固定基线（第 1–3 行种子 1）做一次 GPT-5 诊断复核。

其余各项都改在栈 A 上做：第 4、5、6、8、11、12 行的 HealthBench 评分，全部消融和全部分析，即 B4 的评分部分、B5 和 B6。第 11、12 行仍需 GPT-4.1 作医生，HealthBench 回复约 8 美元。HealthBench 学习运行冻结时，各在固定的 200 例校准集上用 GPT-4.1 Batch 复核一次，共 3 次，约 14 美元，不进入门控。

按实测单价预计（美元）：

| 项目 | 美元 |
|---|---:|
| B0 | 28.4 |
| B1（含第 11 行 GPT-4.1 医生，GPT-5 只用于第 1–3 行） | 53.5 |
| B2 | 81.8 |
| B3 | 396.1 |
| B4（只剩医生费用） | 8 |
| B5、B6 | 0 |
| 里程碑复核 | 14.1 |
| **合计** | **≈ 582**，预留约 418 |

明细见 RAID `runs/hrsi/pilot/api_min_projection.json`。

*2026-12-03 修订：停用 OpenAI API（Am38，用户指令，由协调者转达）。* 在用户明确重新允许之前不发起任何付费调用。开关为 RAID `runs/hbench/NO_API`，所有付费路径都检查它。

- 正式阶段尚未花费。截至停用，总花费为 24.81 美元，全部记在试点账本，按 API 返回的 usage 以标价计：

  | 项目 | 美元 |
  |---|---:|
  | P1 | 16.44 |
  | P2 | 8.37 |
  | 其中：P2 HealthBench H1 的 GPT-4.1 Batch（中途终止） | 1.56 |
  | 连通测试 | 0.0008 |

- 进行中的那个 Batch 已取消，已完成部分照计。
- 上面 Am21 的预算与各项官方测试作废。主表改在栈 A 上，以试点中官方与本地栈的一致性作效度证据。GPT-5 一列取消，12-11 之前的 GPT-5 复核窗口错过。

### 4.8 时间表与模型下线

gpt-5 于 **2026-12-11（五）** 下线；gpt-4.1-2025-04-14 与 gpt-4o-mini-2024-07-18 于 **2027-01-14（四）** 下线。时间均为美东时间。

| 日期 | 事项 | 截止 / 依赖 |
|---|---|---|
| 12-02（三） | split v1、手写提示 v1 冻结；试点 P1 启动；本设计定稿 | 已完成 / 进行中 |
| 12-03（四） | 生成 `hrsi-pools-v1` 与隔离清单；实现 `hrsi/`：循环、门控、反思提示、编辑校验、L 读取器 logprob、选择记录覆盖率；GEPA/ACE 适配；下载 gpt-oss-120b、Qwen3-32B 与 HealthBench 元评测；P1 官方评分收回 | 池必须在任何学习之前冻结 |
| 12-04（五） | P0 元评测 MF1；P2 一轮 RSI 与校准集官方复核；D1–D8 | — |
| 12-05（六） | 冻结 `protocol_v1.json`。启动：①固定行（第 1–4、11 行）种子 1 的 MAQuE 官方对话；②harness RSI、GEPA、ACE 三个种子 × 两个 benchmark（L 栈，本地）；③第 5、6 行的经验库 | GPU 按空闲显存选卡，与他人共卡 |
| 12-08（二） | 固定行种子 1 的对话完成，提交 GPT-5 Batch 诊断 | D6 |
| **12-09（三）12:00** | **GPT-5 最后一次提交。** 届时已冻结的学习行可以附带 | 硬截止 |
| 12-10（四） | 收回 GPT-5 结果，失败项同步补跑；18:00 后不再调用 GPT-5 | 12-11 下线 |
| 12-16（三） | 所有学习运行冻结（§3.6 截止规则）；经验库冻结 | — |
| 12-16 至 12-23 | 学习行的官方测试：MAQuE 在线患者，HealthBench 用 Batch；固定行种子 2–3；全部行在栈 A 下评 | — |
| 12-23 至 01-06 | RQ2、RQ3 分析与消融（A 栈）；逐版本官方校准与风格移植（B6） | — |
| **01-06（三）** | 计划中的最后一批官方提交 | — |
| 01-07 至 01-13 | 缓冲期，只补跑失败项；**01-13 18:00 后**不再调用 gpt-4.1 与 gpt-4o-mini | 01-14 下线 |
| 01-14 之后 | 只用栈 A 复现与补充；写论文 | — |

*2026-12-02 实际进度（Am18）：* 以下几项都在 12-02 完成，比上表提前 1–3 天：池 21:50 冻结，P2 与 D1–D8 完成，`protocol_v1.json` 23:11 冻结，harness RSI 的 6 个 L 栈迭代 23:12 启动。之后的截止日期不变。

*2026-12-02 GPU 规定（Am22）：* 两个项目都只能用物理 GPU 0–3，4–7 禁用。本项目的 6 个主运行结束之前，GPU 0–3 保持现状；之后本项目只用 GPU 0–1，GPU 2–3 归 patient 项目。上表中的“GPU 按空闲显存选卡”一句作废。

所有对话、评分和调用记录都保存在 RAID，模型下线后仍可用栈 A 重评。GPT-5 的数字今后无法复现，论文中注明。

### 4.9 三种结果与论文写法

记 $\Delta^{\mathrm{HB}}$ 与 $\Delta^{\mathrm{MQ}}$ 为 harness RSI 减 Doctor-R1 在两个主终点上的差，$\Gamma$ 为 Doctor-R1 减手写提示，界值见 §2.7。

| 情形 | 判定（两个主终点） | 论文写法 |
|---|---|---|
| S1：RSI ≥ Doctor-R1 | 两个主终点都非劣（95% 区间下限 > −界值），且 RSI − Qwen3-8B 至少在一个主终点上经 Holm 校正后显著 | 方法与分析并重：冻结的 8B 靠自我改进的 harness 追上同基座 RL 医生。RQ2 说明两者的提升分别是什么，RQ3 说明哪些部件迁移 |
| S2：介于二者之间 | 不属于 S1 和 S3；RSI 至少在一个主终点上显著优于手写提示，但至少在一个主终点上不能判为非劣于 Doctor-R1 | 以“RL 还多给了什么”为主线：用 RQ2 拆解剩余差距，用第 13 行展示二者能否叠加，并报告开销 |
| S3：手写提示已接近 Doctor-R1 | $\Gamma$ 的 95% 区间在两个主终点上都落在 (−界值, 界值) 内，与 RSI 的结果无关 | 以分析为主：RL 医生的提升大多可由提示找回，或属于评委偏好的写法。RQ2 是主体，harness RSI 退为归因工具之一 |

*2026-12-03 Am40：* 六个 harness RSI 主运行都在 3 轮后停止、没有接受任何编辑，冻结版本等于 $H_0$（即第 1 行），按上面的补充规则两个 benchmark 都按 S3 写。RQ2 的 E2、E4、E6 恒为 0，照此报告；E1、E3、E5 照常计算。API 暂停期间，§4.4、§4.5 中所有 O 栈角色改用 A 栈并标明；RQ3 的 (a)–(f)、(h) 无对象，只报开销与门控失败分析；消融按 A2a、A1、A2b、A3a、A3b、A6 的顺序各跑种子 6221 一次；§4.10 的人工核查由两个 LLM 标注者完成并在论文中说明。详见台账 Am40。

*2026-12-05（A 栈主表）：* $\Gamma$ 在 HealthBench Test-Main 上为 +3.1 分（95% 区间 [1.6, 4.5]，超出 ±2.0），在 MAQuE 准确率上为 −1.2（[−4.0, 1.5]），S3 的字面条件（手写提示接近 Doctor-R1）不成立；论文仍按上面的补充规则写 S3。第 1 行在 Test-Main 上显著高于第 2 行（+3.7，[2.4, 5.0]，Holm 校正 p<0.001），按 Am40-note 归于官方提示而不是自我改进。Doctor-R1 与同一提示下的基座没有可检出的差异（Test-Main −0.6，[−1.6, 0.4]；MAQuE 准确率 −2.0，[−4.6, 0.7]，按 Am39 判定属探索性），因此 §4.4 中按“Doctor-R1 增益的份额”定义的估计量分母接近 0，论文改报分子（分差），见台账 Am42 与 `docs/exps/2026-12-05_main_table_stackA.md`。

补充规则：

- 两个 benchmark 落入不同情形时，分别报告，标题取较弱的那个。
- RSI 连手写提示都不超过时，按 S3 写，并把“冻结 8B 自我改进在多轮问诊上失败”作为结果报告，附上逐轮迭代信号与官方信号的对比（§4.5 (h)）。
- 无论哪种情形，RQ2 的确认性估计量都完整报告。

### 4.10 复现、伦理与局限

**复现。** 固定以下内容并记录哈希：模型 revision、vLLM 0.22.1、hbench 与 hrsi 的代码哈希、划分与池的哈希、提示哈希、种子。vLLM 在不同批组合下不能逐位复现，因此报告运行间方差。发布内容：代码、各版本 harness、编辑账本、对话与评分（按 MAQuE Apache-2.0 与 simple-evals 的许可）、栈 A 配置。官方模型下线后，用栈 A 复现排名。

**人工核查。** 两位作者独立标注 120 项：60 对 $J_{\mathrm{same}}$ 判定，60 条 HealthBench 回复的 $J_{\mathrm{beh}}$ 标签。只涉及不需要临床资质的判断，报告 κ 与 LLM 标注器的准确率。临床正确性只依赖官方评委，这一点写入局限。

*2026-12-05 Am44：* 按 Am40 由两个 LLM 标注者完成，12-05 先做了 $J_{\mathrm{beh}}$ 的 60 条（标注者 A = Claude Opus，B = Claude Sonnet，看不到系统名与评委标签；17 个不一致字段由第三次盲读裁定）。标注者之间逐标签 κ 0.63–0.93（合并 0.83）；gpt-oss-120b 对参考标签的准确率 89.7%，逐标签 κ 0.48–0.78（合并 0.68），错误以漏标为主（不确定性表达 22 条标出 11 条，共情套话 10 条标对 4 条）。没有登记通过阈值，论文只报数字，并把这两列当作下界。$J_{\mathrm{same}}$ 的样本要等 ASI 补跑（Am43）完成后才能抽取。记录：`docs/exps/2026-12-05_rq2_and_validation.md`。

*2026-12-05 Am46：* ASI 补跑后完成 $J_{\mathrm{same}}$：60 对问题（评委判“相同”“不同”各 30 对），同样的两个 LLM 标注者，3 对不一致由第三次盲读裁定。标注者之间一致率 95.0%，κ 0.90 [0.77, 1.00]；gpt-oss-120b 对参考标签一致率 88.3%，κ 0.77 [0.60, 0.90]；评委的 7 个错误中 5 个是把同一个问题判成“不同”。E1（ΔASI_F，前 200 个 Test-ID 病例，非随机子集）= −2.6 [−8.7, 3.9]，74 个成对病例，Holm p = 1。

**伦理。** 只用公开 benchmark 和合成病例，不涉及真实患者。向 OpenAI 发送的是公开 benchmark 数据，已获 PI 授权。论文写明结果不支持临床使用。

**局限。**
- 患者和评委都是 LLM；
- MedQA 可能被记住；
- Doctor-R1 的经验库未公开，只能重建；
- GPT-5 下线后其数字不可复现；
- MAQuE 主读取器偏离了官方配置，有一致性数据支撑；
- 精神科样本小；
- 没有临床医生评审。

### 4.11 实现清单

| 文件或目录 | 内容 |
|---|---|
| `hbench/pools_v1.py` | 生成 `data/hrsi-pools-v1/`：反思池、筛选池、确认池（含每个种子的固定顺序）、隔离清单、`POOLS.json`、`SHA256SUMS`；提供 `--verify` |
| `hbench/configs/stack_L/`、`stack_O/`、`stack_A/` | 三套评测栈的角色配置；栈 O 的 MAQuE 诊断同时配置 gpt-oss-120b 与 GPT-5 |
| `hbench`（扩充） | `--seal`；L 读取器（选项 logprob、两种顺序）；由选择记录算出的覆盖率与命中率；多问率；Acc@k 与首问泄漏的读取模式；去掉候选列表的模式 |
| `hrsi/harness.py` | $H=(S,R,E,W)$ 的数据结构、渲染、BM25 检索、W1–W6、单次调用编译、`<scratch>` 适配 |
| `hrsi/reflect.py`、`hrsi/edits.py`、`hrsi/gate.py`、`hrsi/loop.py` | 反思提示与解析；静态检查 V1–V6；筛选、确认与护栏；轮次、预算、版本、冻结 |
| `hrsi/baselines/{gepa,ace,er}.py` | GEPA 与 ACE 适配（同一反馈与预算）；第 5、6 行的经验库 |
| `hrsi/analysis/` | ASI、Acc@k、首问泄漏、行为区分度、风格移植与去风格、长度回归、规则审计、换评委、逐版本预测 |
| `runs/hrsi/protocol_v1.json`、`amendments.jsonl`、`pilot_decisions.json` | 预注册与修订 |
| 依赖 | `gepa`（固定版本）、ACE 代码（vendored，附许可）；按 AGENTS.md 修改规格文件与版本锁，重建 `doctor-rsi` 环境 |
| 文档 | 每次运行在 `docs/exps/` 写实验记录；README 结果索引；AGENTS.md 中的代码目录说明（`hrsi/`）由后续任务更新 |

## 5. 历史：DoctorRSI 成对病例研究（2026-09 至 2026-12-02，已停止）

**问题与方法。** 旧问题是：医生问出患者的回答后，解释是否随答案改变。在成对病例上，同一对病例只改目标物件的一项患者披露，结构化解释按隐藏病例键精确计分，一对两条都答对才算解释随证据改变。DoctorRSI 让医生逐轮采集自己的问诊，按病例键筛选满分路径，再做 LoRA SFT。对照为 Vanilla、ReAct、一次性拒绝采样 SFT 和 GRPO。

**Qwen3-4B-Instruct-2507，自由问诊（`doctor-interview-v1`，12 个活动、48 项任务）。** 原始模型 4.69，一次性 SFT 7.98，两轮 RSI 8.04，原始模型加访谈提示 8.96。R2 相对原始模型的配对提升为 +3.40 [2.77, 3.94]，其中问出事实贡献 +3.08，末轮回应只有 +0.31 [−0.13, 0.71]。一个固定脚本就能得 4.38；把动机相反的两段问诊的结尾互换，分数只变 0.04。[实验结果](../docs/exps/2026-11-30_doctor_rsi.md) · [消融与确认](../docs/exps/2026-11-30_doctor_rsi_ablations.md) · [大批量与后端复核](../docs/exps/2026-11-30_doctor_grounded_batch256.md)

**Qwen3-1.7B/4B，成对证据使用（`grounded-qwen3-*`，8 轮 × 5 步，3 个种子，测试 432 例）。**

- 决策分：DoctorRSI 1.7B 从 1.99 升到 4.35，4B 从 5.44 升到 6.56。
- 问到两项目标属性的比例超过 99%，但问到后的解释正确率与原始模型及 Oracle questions 相同：1.7B 23.5%（原始 21.7%），4B 48.4%（原始 46.7%）。
- 4B 上 GRPO 8.17、决策监督 8.31，解释正确率 71–73%；Vanilla + 访谈提示 6.32，与 DoctorRSI 无显著差别。
- 重新采集只在 1.7B 上有用：比冻结采集者高 1.31 [1.09, 1.55]；在 4B 上为 −0.13 [−0.38, 0.10]。

[Qwen3 实验报告](../docs/exps/2026-11-30_qwen3_grounded.md) · [论文](../docs/paper/naacl/Doctor_RSI.pdf)

**r4/r5（2026-12-02，未完成即取消）。** r4 每轮 10 步、共 4 轮：DoctorRSI 第 4 轮 1.7B 4.16、4B 7.00；1.7B 的 GRPO 4.32 ± 1.37。r5 把阅读器换成 Qwen3-14B，冒烟测试后停止。[r4](../docs/exps/2026-12-02_r4_grounded.md) · [r5](../docs/exps/2026-12-02_r5_qwen14b_reader.md)

**停止的原因**（todo.txt，2026-12-02 讨论）：

1. 成对任务测不到想研究的能力。每个病例正确的两问都一样，模型学到的是一个固定策略。
2. “问全后解释正确率”主要受模板措辞影响。否定句 4B 只对 29%，同义的另一种说法对 82%。
3. 方法比不过对照（GRPO、决策监督），只加提示的原始模型也与它持平。

**带到新设计中的教训。** 学会问不等于学会用答案，对应 RQ2 的 ASI；提示基线可能追平训练，对应手写提示与 S3；信号必须作用在出问题的环节上，对应近可核验信号与护栏。旧代码在 `drsi/`，旧产物在医生 RAID 的 `runs/grounded-*`、`runs/grpo-*`，不再更新。
