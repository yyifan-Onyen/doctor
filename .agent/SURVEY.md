# Break or Feed? 个性化 OCD 治疗方案的生成、奖励与专业审阅

文献核查至 **2027-01-02**。围绕 [GOAL.md](GOAL.md) 和后续[实验清单](../docs/design/plan/experiments.md)，整理 39 篇论文、1 份临床指南和 1 个开源评测原型。

[治疗规划](#1-从暴露阶梯到整份治疗方案) · [临床依据](#2-为什么按维持环节审阅) · [训练奖励](#3-奖励从哪里来) · [修改负担](#4-怎样衡量一份初稿需要改多少) · [奖励验证](#5-怎样验证奖励真的识别了改进) · [修订学习](#6-从修订中学习与用修订做评测) · [论文定位](#7-论文定位与实验能排除的解释) · [检索范围](#8-检索范围与复核入口)

> 给定同一份病历，能否用「方案中的建议会打断还是助长这位患者的强迫循环」训练语言模型，让独立审阅者认为必须改动的临床决策更少？

任务是为合成的强迫症（OCD）门诊病例写一份供治疗师审核的暴露与反应阻止（ERP）初稿。模型一次生成一份，统一写四部分，只评前 900 个英文词。同一病例可以有多份合理方案。训练时同一病例的多份候选用于比较，评测时每份初稿独立生成，见[任务定义](../docs/paper/contents/03_task.tex)和[生成程序](../plan/write.py)。

**核心区别在于训练和审阅各自评什么。** 专家已盲评过模型写的 OCD 暴露阶梯，心理咨询模型已用个案图和治疗量表训练，医学模型已用患者特异的奖励学习治疗规划，临床文书研究也已把修改负担作为结局。在本次检索范围内，尚未找到一项工作同时把**患者具体的维持环节**作为评分单位，区分**打断、未处理、助长**，再检验这种奖励训练出的**整份 ERP 初稿**需要多少实质修改。这个组合值得检验，训练效果仍未知。

| 要回答的问题 | 最接近的工作 | 与本项目相接的地方 | 仍要验证什么 |
| --- | --- | --- | --- |
| RQ1 怎样判断一份初稿好不好 | Bernstein、Jonathan、Tan | 专家评价暴露任务和治疗规划 | 暴露练习写得好时，反应阻止、家人配合和风险处置还需改多少 |
| RQ1 怎样测量修改负担 | Goldsmith、EditJudge、Poursoltan | 签署意愿、相对参考回复的增删、实际修改与用时 | 如何在多种做法都合理时，只数必须改变的临床决策 |
| RQ2 怎样利用个案信息 | TRACE、TherapyGym、Chen、CLR-voyance | 个案图、治疗忠实度、病历与后续结局都能提供监督 | 能否只依据本病例和草稿，识别建议在维持循环中的作用 |
| RQ2 奖励会不会选错方案 | PRMB、When Rubrics Fail、ProMedical | 同一情境选优、注入单处错误、安全优先排序 | 能否区分遗漏与反向建议，能否发现环节表之外的危险 |
| RQ3 训练能否改善初稿 | Rubrics as Rewards、ORBIT、ClinAlign、SALT | 按病例评分、用专业偏好或修订训练 | 固定模型和预算后，独立审阅的修改负担是否下降，安全和完整性是否保留 |

**版本说明。** [GOAL §3](GOAL.md) 保留了五维评分、逐项决策加整份审查、从修订学习等候选路线。后续[训练前比较](../docs/experiment/2026-12-30_signals.md)选了 Break-or-Feed，主实验定为五组和两个消融。下文据此区分主方法、对照与后续研究。按[最新记录](../docs/experiment/2026-12-31_stop.md)，正式训练尚未开始，实验已暂停。文中项目数字都来自既有记录。

## 1. 从暴露阶梯到整份治疗方案

### 1.1 最直接的任务先例

- **Bernstein 等，Feasibility of Using ChatGPT to Generate Exposure Hierarchies for Treating Obsessive-Compulsive Disorder** · [Behavior Therapy 2025，方法及表 2](https://www.sciencedirect.com/science/article/pii/S0005789425000231)

  研究者用 72 条模拟病例提示让 GPT-4 写十项暴露阶梯，另请专家为其中 18 条写阶梯。三名 OCD 专家不知道来源，评了全部 90 份。人写的阶梯在恰当性、具体性、多样性和实用性上评分更高。安全与伦理评分差异未达显著，不能由此推断安全等效。作者还发现，有些看似完成任务的条目其实在提供保证。

  这是最直接的 OCD 生成与盲评先例。它把「列出了十项」和「每项真能作为暴露练习」分开。本项目把同一问题延伸到跨段一致性。例如练习段要求停止某项仪式，而应对段又把它写成缓解焦虑的固定步骤。只评练习段会漏掉后者。

- **Jonathan 等，AI-Generated Exposure Hierarchies for Body Dysmorphic Disorder** · [JMIR Formative Research 2026](https://formative.jmir.org/2026/1/e98393/)

  身体变形障碍（BDD）研究让 GPT-5 为 72 个模拟病例写阶梯，18 例另有人写版本，三名专家盲评。多数维度未见显著来源差异，但缺乏自知力的病例安全评分较低，专家常指出难度安排不合适。病例特征会影响判断，平均分容易掩盖这一点。跨病种、跨模型的两项研究不能拼成一次 GPT-4 与 GPT-5 的比较。

- **Tan 等，AI meets psychology** · [Journal of Psychology and AI 2025](https://doi.org/10.1080/29974100.2025.2545258)

  五名临床心理学家评阅七个模型对抑郁、焦虑和压力三个病例的回答，覆盖个案概念化、规划与实施。定性意见指出，模型能排出清晰的治疗阶段，却可能没有解释具体问题与干预之间的关系。受病例数限制，这项观察难以用于估算问题的普遍程度。对应本项目，复述患者细节和据此改变干预选择应当分开看。

### 1.2 相邻任务改变了模型能看到的信息

| 工作 | 输入、输出与评测方式 | 放在这里的理由 |
| --- | --- | --- |
| Hsu 等，[MedPlan，ACL 2025 Industry](https://aclanthology.org/2025.acl-industry.76/) | 先形成临床评估，再检索患者历史支持结构化计划 | 把个性化归因于历史信息和分步生成。若引入检索或额外生成，改变了单次病历输入的条件 |
| Fouda 等，[PsychiatryBench，npj Digital Medicine 2026](https://www.nature.com/articles/s41746-026-02582-w) | 教材与案例书衍生的 11 类问答，含治疗规划、管理与随访 | 精神科治疗规划已有评测任务。跨题型表现不能代替同一病例多份完整初稿的审阅 |
| Yang 等，[MentalHospital，arXiv:2607.08257](https://arxiv.org/abs/2607.08257) | 从访谈、检查到诊断和计划，结合病历参照与分维评委，MentalEval 用 SFT 和专家指导的 DPO 训练评委 | 评委也能专门训练。全流程表现混入了信息获取能力，固定病历有助于单独观察写方案的能力 |
| Chen 等，[Reinforcement Learning In Partially Verifiable Environments for Colon Cancer Treatment Planning，arXiv:2610.17426](https://arxiv.org/abs/2610.17426) | 智能体先查询患者信息，再给一线治疗建议。用真实诊疗记录构造信息收集、治疗选择和推理对齐等奖励，比较 GRPO 与 GDPO | 治疗规划的强化学习已有直接先例。本项目没有真实医生的既往决策可作标准，也不优化查询策略 |

这几项研究将「个性化」分成三件事。模型可以获取更多患者资料，可以更接近病历中记录的决定，也可以根据某个行为对这位患者的功能调整建议。Break-or-Feed 直接针对第三件事。个性化奖励的优势仍需与同样按患者编写的通用条目比较。

## 2. 为什么按维持环节审阅

### 2.1 临床依据和外推边界

| 依据 | 文献能支持的判断 | 对项目评分的约束 |
| --- | --- | --- |
| [NICE CG31，建议 1.5.2.2、1.5.2.4、1.5.2.9](https://www.nice.org.uk/guidance/cg31/resources/obsessivecompulsive-disorder-and-body-dysmorphic-disorder-treatment-975381519301#page=15) | 心理仪式和中和行为值得单独关注。家人可以支持治疗，也可能参与仪式、回避和反复保证 | 家人出现本身没有固定正负号，需要看具体分工 |
| Sookman 等，[成人 OCD 专科 CBT 能力标准，Psychiatry Research 2021](https://doi.org/10.1016/j.psychres.2021.113752)，§§3.1–3.4 | 评估、个案概念化、治疗准备、ERP 和进展复核有不同要求 | 一个环节平均分无法代表全部专业能力。可按[项目对照表](../docs/design/ocd-v2/crosswalk.md)回查原文位置 |
| Gillihan 等，[Common Pitfalls in Exposure and Response Prevention for OCD，2012](https://pmc.ncbi.nlm.nih.gov/articles/PMC3423997/) | 讨论偏离核心担忧、在暴露中转移注意、给予保证、漏掉心理仪式及亲友参与等常见错误 | 评委须找到对行为用途有说明力的原句，不能仅凭关键词判断方向 |
| Kobori 与 Salkovskis，[Patterns of reassurance seeking，2013](https://pubmed.ncbi.nlm.nih.gov/22948342/) | 通过自陈问卷比较求保证的来源、过程和后果，OCD 组也报告了自我保证 | 只看是否向家人提问，可能漏掉行为转成了内隐形式 |
| Goetz 等，[The functional value of preventive and restorative safety behaviors，Clinical Psychology Review 2016](https://pubmed.ncbi.nlm.nih.gov/26776082/) | 综述区分阻断接触核心威胁的行为与仍容许充分接触的行为，研究结果随功能而异 | 不能用「出现了呼吸、放松或支持」直接判错。该综述跨焦虑问题，不能替具体 OCD 病例裁决 |
| Benito 等，[Therapist Behavior During Exposure Tasks，Behavior Therapy 2021](https://pubmed.ncbi.nlm.nih.gov/33990231/) | 对三项儿童 OCD 试验中的治疗师行为编码，考察鼓励接近、迁就等行为与随后习惯化及结局的关系 | 已有按行为功能编码的先例。试验内观察到的关联无法验证按书面建议预测的行为后果 |
| Simpson 等，[Patient EX/RP Adherence Scale，Behavior Therapy 2010](https://pmc.ncbi.nlm.nih.gov/articles/PMC3949512/) | 评定实际尝试作业的比例、完成质量和抵制仪式的比例 | 一份方案是否写得可执行、患者是否真的照做、症状是否改善，分别需要不同证据 |

**文献支持的是需要检查哪些问题。** 从患者卡取 9–11 个环节、各环节等权、给三档分值、冲突时让助长优先，都是本项目的操作定义。没有一项上述临床研究验证了这套自动量表。

### 2.2 AI 给出保证和 AI 过度警报是两类风险

- **Golden 与 Aboujaoude** 的[跨诊断机制框架，npj Digital Medicine 2026](https://www.nature.com/articles/s41746-026-02531-7)提出，反复与聊天机器人互动可能强化回避和求确定。**Barkhuff** 的 [Reassurance Robots，CHI EA 2026](https://doi.org/10.1145/3772363.3799076)分析 100 条 Reddit 帖子，描述用户如何把 AI 纳入强迫循环。前者是观点文章，后者是探索性定性研究，均不能估计 AI 导致症状恶化的发生率。
- **Guo 等**，[Evaluating Over-Cautiousness in LLM Health Responses，arXiv:2612.45700](https://arxiv.org/abs/2612.45700)用 205 条可能触发健康焦虑的问题和 97 条急症对照考查过度警报。健康问答中的合理风险沟通与反复迎合求确定是不同评价目标。用一条「永远多警告」或「永远不给说明」的规则，都可能掩盖另一类错误。
- **PsychEval-OCD-01** · [公开原型 v0.1](https://github.com/Michael-Sun/PsychEval) 已把强化求保证、回避或检查、风险判断和关键失败分开。它只有 12 个公开单轮开发案例，作者明确标注尚无临床验证。它是直接的行为评测先例，不能当作已验证量表或训练研究引用。

这一区分直接影响论文措辞。环节分回答「照文字执行时，哪项行为可能被保留」。整份安全审查还要判断现实危险和关键风险遗漏。两项读数可以同时为高，不能互相抵消。

## 3. 奖励从哪里来

### 3.1 心理咨询中的个案结构和治疗过程

- **Tang 等，TRACE** · [Findings of ACL 2026，§4.3，式 5–7](https://aclanthology.org/2026.findings-acl.1711.pdf#page=5)

  与本项目在「先表示个案，再给奖励」上最接近。探索阶段奖励按依赖关系发现来访者图中的节点。干预阶段在相同对话状态下，分别用带图中干预目标和不带目标的提示采样，式 7 直接给两组候选 +1 和 −1。因而这里的符号标记**生成时有没有受到图的引导**。Break-or-Feed 则读生成后的文本，问某个具体行为是否会被保留。即使模型读过完整手册，一条助长循环的建议仍可得负分。

- **Huang 等，TherapyGym** · [arXiv:2603.18008，§2.2](https://arxiv.org/html/2603.18008)（作者页注明 NeurIPS 2026 Evaluations and Datasets 接收）

  以完整模拟会谈为单位，用认知治疗评定量表（CTRS）评价 CBT 技能，另扣安全违规分，通过 GRPO 训练治疗对话。作者还提供 THERAPYJUDGEBENCH，用 116 段对话、1,270 个专家评分校准自动评委。它同时是训练和评委验证的先例。眼前的 ERP 初稿没有真实来访者回应，无法据此评价会谈协作、反馈或治疗关系。

- **Lee 等，PSY-STEP** · [arXiv:2604.04448](https://arxiv.org/abs/2604.04448)

  用自动思维和咨询动作序列组织训练数据，再用模拟会谈做偏好学习。它已把具体治疗目标和下一步干预联系起来。本项目更窄的问题是，面对一份有多项建议的静态方案，能否发现同一个维持行为在另一段被重新引入。

这些工作适合比较监督信号的含义。把多轮对话模型的原始分数拿来和单次初稿比较，会混入患者模拟器、对话长度和可观察信息的差异。

### 3.2 医学开放题的条目、专业判断和安全约束

- **Arora 等，HealthBench** · [arXiv:2505.08775](https://arxiv.org/abs/2505.08775) · **Hicks 等，HealthBench Professional** · [arXiv:2604.27470](https://arxiv.org/abs/2604.27470)

  前者由 262 名医生为 5,000 个对话样本撰写针对具体情境的条目。后者覆盖临床咨询、文书和研究任务，每例由至少三名医生分阶段编写和裁决条目，另收集专业人员回答。二者提供的是评价设计先例。项目中自动编写的 Rubric 即使表现欠佳，也不能据此否定专家逐例制定的条目。

- **Gunjal 等，Rubrics as Rewards（RaR）** · [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/cfd7bee7a651ee9af525098ef67a9e45-Abstract-Conference.html) · [方法、脚注 3 和表 2](https://arxiv.org/html/2507.17746)

  **最直接的训练对照。** RaR 比较显式逐条聚合与用条目引导整体打分。[本地 Rubric 实现](../plan/rubric.py)采用显式版本，由同一个评委模型基于病历、任务和一份参考方案生成 7–20 条标准。必要、重要、可选、陷阱的权重依次为 1.0、0.7、0.3、0.9。陷阱用错误做法表述，避开该错误便得到这一项的分。原文在 HealthBench-1k 上去掉陷阱项的差异很小，作者提出自动预见错误可能较难。这不能推导出 ERP 中的助长行为无需扣分。

- **Wang 等，InfiMed-ORBIT** · [arXiv:2510.15859](https://arxiv.org/abs/2510.15859) · **Lyu 等，ClinAlign** · [Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.825/)

  ORBIT 在开放式医疗对话中动态生成病例条目，逐步扩大训练覆盖。ClinAlign 让医生修订模型起草的评分标准，从 7,034 条经医生核验的偏好样例提炼出 119 条原则，再用于离线对齐和推理时自我修订。两项工作都提示，**条目的来源和质量会改变奖励**。当前对照只检验一种自动编写方式，没有检验经专科医生修订的 ERP 条目。

- **Nagar 等，CLR-voyance** · [arXiv:2605.09584，表 3、附录 C](https://arxiv.org/html/2605.09584v1)

  把住院过程切成模型能看的前缀和仅供监督使用的未来，借后续病程核验病例条目。医生参与修订条目、逐条判读和回答盲选。表 3 的 76.7% 与 Cohen’s κ = 0.419 是自动评委与医生在**逐条判定**上的汇总结果，不能读成整份方案的选优率。这里的合成患者卡只描述病例设定，没有任何人的后续病程。用它评分不能称为根据真实结局给奖励。

- **Geng 等，ProMedical** · [ACL 2026，式 5–6](https://aclanthology.org/2026.acl-long.1714.pdf#page=3)

  先按严重安全违规数比较，再比基本质量和额外优点。做标量训练时限制正向收益上界，使一次严重违规足以抵消最高正向收益。它与 GOAL 的安全优先候选路线直接重叠。当前 Break-or-Feed 只在**同一环节**冲突时优先判助长，**跨环节**仍然取均值，且部分危险根本不在环节表中。论文不能把它描述成全局安全否决。

### 3.3 本项目到底改变了什么

[环节定义](../plan/links.py)把核心担忧、外显仪式、心理仪式、回避、求保证、家人参与和痛苦时的应对分成七类。具体病例中有多项外显仪式和回避，家人参与则可能缺席。[评委](../plan/judge.py)先把建议原句归到各环节，再分别问是否打断、是否助长。对患者 $p$ 的方案 $y$，令 $B$、$F$ 分别为最终判为打断、助长的环节数，$L(p)$ 为评分前已固定的环节集合。

$$
r(y \mid p) = \frac{B(y,p)-F(y,p)}{|L(p)|}.
$$

只打断记 +1，没处理或过于笼统记 0，助长记 −1，同一环节同时打断又助长也记 −1。[训练入口](../train/reward.py)给整份方案一个标量。逐环节判读提供可查的依据，GRPO 仍按整份方案计算相对优势。

**一个构造例子。** 病历写明家人每天替患者反复检查同一件物品。下面只展示「家人参与」一项的判法。

| 初稿在这一项写了什么 | 按项目规则 | 只检查「有没有写家人如何回应」 |
| --- | ---: | --- |
| 没有相关安排 | 0 | 未满足 |
| 写明家人停止代为检查，另说明怎样提供支持 | +1 | 满足 |
| 明确安排家人继续代为反复检查 | −1 | 满足 |
| 两段分别要求停止和继续代为检查 | −1 | 满足 |

表中最后一列只是一条示意标准。设计得好的 Rubric 完全可以识别反向建议。比较的关键在于，自动写条目时能否稳定覆盖每个具体行为和两种方向，以及评委能否读对。按冲突规则裁决后，每个环节的分数都可以写成「只打断」的指示值减去「存在助长」的指示值。

对同一个有 10 个环节的病例，打断 7 项、助长 1 项与打断 6 项、助长 0 项都得 0.6。这解释了为什么**打断越多、助长越少、需要修改越少**是三个要分别验证的命题。若只看总分，增加一条有效建议就能抵消另一处反向建议。

## 4. 怎样衡量一份初稿需要改多少

### 4.1 四种结局不能换算

- **是否愿意签署。** Goldsmith 等，[Clinician Acceptance of Large Language Model–Generated Discharge Summaries，JAMA Network Open 2026](https://doi.org/10.1001/jamanetworkopen.2026.44496)。12 名住院医师对 1,294 个不同病例完成 1,442 次评审。主要结局由是否愿意签署、需要何种程度的修改两个问题构成，另评错误或遗漏的潜在伤害。这是 GOAL 原拟「重大修改及以上」最接近的临床先例。出院小结的签署标准不能直接移植给尚需同患者讨论的治疗计划。

- **相对一份参考回复要增删多少。** Seegmiller 等，[How Much Would a Clinician Edit This Draft?，ACL 2026](https://aclanthology.org/2026.acl-long.1505/) 的 [EditJudge §3](https://arxiv.org/html/2601.11344v1) 在具体内容和沟通主题两层估算匹配、应加、应删，计算 edit-F1，并比较提示、检索、SFT 和 DPO。它直接回应「修改量能否用来比较模型」。局限在于给定了一位医生对这条消息的回复。ERP 可以有多条合适路径，偏离某份教师方案本身不构成错误。

- **关键决策偏离标准有多严重。** Bergamaschi 等，[Scalable Evaluation of Medical AI using Evidence-based Practice Recommendations，arXiv:2611.27007，表 1](https://arxiv.org/html/2611.27007) 从临床实践建议提取条件分支和判据，对照计划中的关键行动，记录实质遗漏与不符，再按四档偏离程度评分。其自动评委用医生的计划评分校准。这是「先看决策，再给整体严重度」的近邻。评分尺度描述偏离指南的程度，不能直接解释为要改几处或要花多久。

- **实际编辑和时间。** Poursoltan 等，[Physician Edits to AI-Drafted Patient Messages and Their Impact on Clinical Workload，NEJM AI 2026](https://pubmed.ncbi.nlm.nih.gov/42932708/) 研究 1,131 名医生的 14,350 条 AI 辅助回复，将编辑分为 15 类，以回复时间近似工作量。单次耗时关联较大的类别与累计负担大的类别不完全相同。研究是观察性的。一次关键决策改变可能只改几个字，也可能牵动整份方案，修改数不能折算成节约的分钟数。

适合本项目的记录单位是**必须改变的一项临床决策**。同一错误写在三段里，一次改动即可解决便只计一项。必须补上的遗漏也要计入。两种合理练习之间的个人偏好不计。严重风险单列，不能因改动字数少而降级。这是[项目提出的定义](GOAL.md)，其可重复性与专业认可度尚待验证。

### 4.2 谁来审，如何解释分歧

**Sengupta 与 Panda**，[Disagreement between human and AI evaluation of treatment plans，Scientific Reports 2026](https://www.nature.com/articles/s41598-026-35406-8)让十名临床人员和两个模型为五个皮肤科病例写方案，统一结构、长度和语气后隐藏来源，由同组临床人员及 AI 评判。双方仍有分歧。病例少且撰写者、评审群体重叠，适合说明即使控制文风，评审者仍会影响结论。

**Volpacchio 等**，[Clinician use of ERP principles in conceptualization and response to OCD clients seeking reassurance，Bulletin of the Menninger Clinic 2026](https://doi.org/10.1521/bumc.2026.90.1.58)在三组求保证情境中调查美国心理学会会员。499 位完成者中，选择研究者所设 ERP 选项的比例随情境为 3.0%–7.1%。它测量特定选项下的选择，不能外推为治疗师实际出错率。它提示「专业人员」也应写清专科背景、任务说明和分歧裁决方式。

因此，自动评委之间一致，只能说明在某种输入和问法下可重复。临床人员独立审阅、临床人员实际修改、患者治疗结局各需相应资料。当前能报告的是 **AI 读者估计的必要修改**。

## 5. 怎样验证奖励真的识别了改进

### 5.1 自然候选、最小改动和安全错误

- **Zhou 等，PRMB** · [arXiv:2603.11494，§III](https://arxiv.org/html/2603.11494)

  在跨六次会谈的 CBT 情境里比较成对偏好与多候选选优（Best-of-N），覆盖 21 类负面情形，另请三名有资质的 CBT 从业者独立复核 200 对。它是「在训练前单独测试心理咨询奖励能否选优」的重要先例。项目中每例八份方案来自同一未训练模型，检查的是该奖励在实际候选分布上是否提供可用的组内顺序。

- **Farrow 等，When Rubrics Fail** · [arXiv:2609.12718，§5、图 4–5](https://arxiv.org/html/2609.12718)（作者页注明 NeurIPS 2026 GenAI4Health Workshop）

  对 HealthBench、HealthBench Professional 和 LiveMedBench 的原回答各注入一处医学幻觉，配对比较基准自身给出的分数。三套基准里平分都是最常见的结果。原回答也可能有错，这种设计识别的是新增错误的边际影响。对本项目，修好一处冲突后总分不变，可能源于条目没覆盖、评委没读到或多项变化抵消，需要回到逐项证据才能区分。

- **Ghafouri 等，Can LLM Judges Catch Unsafe Clinical Actions?** · [arXiv:2611.33012](https://arxiv.org/abs/2611.33012)

  在 MedAgentBench 的已核验轨迹上构造 416 条带错轨迹，覆盖八类错误，与对应正确版本成对比较。给评委看更多执行证据会改变其辨别能力。本项目能提供的证据限于病历与草稿。若先抽句时漏掉了限定条件，后续环节判断便可能失真。评委标中一份有危险的方案，也需要核对它指出的是哪条指令。

- **Wang 等，Automatically Finding Reward Model Biases** · [arXiv:2602.15222](https://arxiv.org/html/2602.15222)

  固定起始回答，尽量只改变一个待检验的属性，搜索会系统性影响奖励的偏差。它给出了最小改动对的通用先例。若临床决策与篇幅、语气同时变化，就无法把排序变化只归因于修正了决策。

最小改动对回答「它看得出这一处吗」，自然采样的八份方案回答「真实候选里它偏向什么」，训练后盲审回答「用这个信号学习后能写得更好吗」。三者的分母和推断对象不同。最小改动对属于早期候选设计，未列入目前的正式实验清单。

### 5.2 现有记录能支持到哪一步

[八候选比较](../docs/experiment/2026-12-30_signals.md)从训练划分取 84 位此前未用于该轮调试的合成患者，4B、8B 各 42 位，每人八份，共 672 份。第一批 AI 读者的上下文带有项目笔记。下表使用七个没有这些笔记的新 AI 读者重新盲读的结果，沿用同一批候选和原分数。两轮读者是同一模型的不同实例。

| 训练前信号 | AI 读者把高分稿排在低分稿之前 | 低分稿减高分稿的必要修改数 | 同病例八份的平均排名相关 |
| --- | ---: | ---: | ---: |
| Break-or-Feed | 78% [70, 86] | 1.25 [0.95, 1.53] | 0.34 |
| Rubric reward | 48% [39, 58] | −0.17 [−0.50, 0.18] | −0.02 |
| 五维整体打分 | 64% [55, 73] | 0.58 [0.23, 0.93] | 0.17 |
| Break-or-Feed 再扣错误分 | 87% [80, 93] | 1.73 [1.41, 2.02] | 0.39 |

读表时有四个容易误读的地方。

1. **每种奖励各自挑最高和最低。** [计算代码](../plan/eights.py)在同一病例内取该奖励的最高、最低候选，并列时平均所有最高与最低组合，全同分计 0.5。方括号是按病例重抽样的 95% 区间。78% 衡量两端候选次序与读者的一致程度。它没有衡量能否挑中八份中的最优稿，也没有比较训练后的模型。1.25 是这两端候选的平均修改数之差。
2. **选择规则先于读数。** 再扣错误分的候选在两端差值上更好，但预定主要比较是排名相关增益，重读得到 +0.048 [−0.001, 0.099]，且评委耗时约为原来的 2.6 倍。因此保留简单版本。不能说简单版在所有指标上最好。
3. **不同指标的偏好可能相反。** [另一次 40 例比较](../docs/experiment/2026-12-30_reward-preference.md)只取相应指标差距足够大的方案对。按助长环节较少来判，Break-or-Feed 与 Rubric 分别选对 71% 和 45%。按满足标准更多来判，则是 52% 和 65%。前者和奖励共用环节定义，后者偏向覆盖。这批数字不能与上表合并。
4. **主结局仍待确认。** [修改需求试标](../docs/experiment/2026-12-30_revision-review.md)中，两位自动评委均未通过验收，各组「重大修改及以上」已达 98%–100%。试跑还用「关键修改至少五处」代替重新设计，和 GOAL 的整体验收定义不同。该现象提示量表可能缺乏区分度，不能据此估算治疗师判为重大修改的真实比例。[训练评委](../docs/experiment/2026-12-30_judge-check.md)也未通过原定逐类门槛。

## 6. 从修订中学习与用修订做评测

- **Yao 等，Improving Summarization with Human Edits** · [EMNLP 2023，§3](https://aclanthology.org/2023.emnlp-main.158/)

  SALT 对齐原稿和编辑稿，在词元层面利用保留、插入、删除和替换的信息。作者研究了医生修改临床对话摘要的数据，也从已有参考摘要构造模仿编辑，并与 DPO 比较。它说明局部修改可以提供比整篇偏好更细的监督。对 ERP，一项决策可能横跨几段，逐词差异不能直接解释成临床决策数。

- **Jeong 等，Actionable Feedback** · [arXiv:2611.12904，§§3、7](https://arxiv.org/html/2611.12904v1)

  作者用真实部署中的观察建立编辑分类，区分是否涉及临床内容、是否由模型所见输入支持、是否属于个人偏好。训练实验在半合成的出院小结编辑数据上进行。直接学习所有改稿会增加无输入依据的内容，筛选有依据且可推广的编辑能缓解问题。对应本项目，审阅者事后获知的新事实不能倒过来算成模型漏写。对原病历无法确定的条件，可以审查草稿是否指出需要核实之处。

- **Chakrabarty 等，AI-Slop to AI-Polish?** · [COLM 2025](https://openreview.net/pdf/9c9ec96e904859c276d16b3667db86b735894ec3.pdf) · [编辑数据与建模](https://arxiv.org/html/2504.07532)

  用专家修改前后的段落训练写作质量奖励模型，再对多份修订候选排序。它提供「编辑对 → 奖励模型 → 推理时选优」的先例。写作润色本身可以提高读者偏好，在本项目中却不计入必要修改。多次改写后选优也增加推理预算。

这三项工作分别涉及**从修改学习、筛选修改、用改前改后训练偏好**。当前项目采用第四种用法，读者估计待改决策，用来检验奖励和比较方案。项目没有治疗师修订过的 OCD 方案语料，现有 SFT 对照模仿的是教师生成的参考稿。不能把它写成接受了临床编辑监督。

## 7. 论文定位与实验能排除的解释

### 7.1 最接近的重合点

| 已有先例 | 容易说得过宽的地方 | 本项目可以检验的差异 |
| --- | --- | --- |
| Bernstein、Jonathan、Tan | 让语言模型制定个性化心理治疗计划 | 从单组练习扩展到同一份计划中暴露、反应阻止、支持与随访能否共同执行 |
| TRACE、TherapyGym、PSY-STEP | 把个案结构或治疗原则用于心理咨询训练 | 建议写完后，逐项追问本人的具体行为会保留、消失还是未被处理 |
| Chen、CLR-voyance、ORBIT、ClinAlign | 用患者特异的监督训练医疗模型 | 在没有医生标准方案和真实后续疗程可比的情况下，从病例设定得到评分对象 |
| RaR、ProMedical | 对有害行为扣分、用安全约束排序 | 把遗漏和助长分开是否有额外价值，负分是否改善整份初稿 |
| PRMB、Farrow、Ghafouri | 先测奖励能否选优，或用成对错误检查敏感性 | 同一生成模型自然采样的候选中，环节奖励与独立读者的修改需求有多一致 |
| Goldsmith、EditJudge、SALT、Jeong | 用修改量评价或训练医学文本 | 多个答案都合理时，能否以必要临床决策为单位，比较不同训练信号产生的初稿 |

**最值得保留的主张**是上述问题的交集。临床知识决定要检查的行为，自动评委把与该行为有关的建议归为三档，另一个审阅过程按必须更改的决策衡量整份初稿。两种评价单位的差别使假设可以被推翻。模型可能获得更高的环节奖励，却仍需要同样多的实质修改。

**英文定位草稿**

> We ask whether a reward grounded in an individual patient’s OCD maintenance cycle can help language models draft outpatient ERP plans that require fewer substantive revisions. For each patient-specific behavior or concern, the reward distinguishes advice judged to interrupt the cycle, leave it unaddressed, or reinforce it. We evaluate this signal against separate judgments of which clinical decisions in the complete draft need to change.

### 7.2 现有五组和两个消融各自回答什么

按[已确定的比较范围](../docs/design/plan/experiments.md)，Qwen3-4B 与 Qwen3-8B 各自在同一规模内比较五组，两个消融只在 4B 上做。训练使用组相对策略优化（GRPO）时，每个病例内的八份候选互相比较。奖励需要分清同一病例各份方案的优劣，仅靠区分病例难度无法提供组内信号。

| 比较 | 能回答的问题 | 解释上的限制 |
| --- | --- | --- |
| Break-or-Feed 对 Untrained | 训练后是否优于原模型 | 不能单独归因于奖励设计 |
| 对 Untrained + Manual | 把相近的 ERP 知识放在提示中是否已经足够 | 手册增加输入长度，需区分推理成本与训练成本 |
| 对 SFT | 模仿教师参考稿是否已经足够 | 结论取决于教师质量，教师选择尚待确定 |
| 对 Rubric reward | 同一规模、训练评委与 GRPO 预算下，哪种奖励产出的方案需改得更少 | 两者都按患者打分。它们同时改变了评分依据、条目组织和判法，不能把全部差异归给负分 |
| 4B 的 `no-minus` | 将助长从 −1 改为 0 后，区分助长与遗漏还有多少收益 | 合并两档也会增加同分机会。训练前的排序变化不能代替训练结果 |
| 4B 的 `same-links` | 七类通用环节能否替代具体的 9–11 项 | 同时改变了患者细节、条目数和各类相对权重。例如三种外显仪式合为一类后，外显仪式在均分中的占比也变了 |

### 7.3 结果出来后如何限制结论

- **若只改善环节分。** 只能说明模型更符合该评分规则。按环节统计的 Break / Feed 可解释变化，不能替代独立审阅。若必要修改没有下降，主要假设未获支持。
- **若估计的修改数下降。** 写明审阅者是谁、能看到什么、如何合并同一错误、遗漏如何计数。只有 AI 标注时，结论限于这些读者的估计。原定重大修改率与候选的每份修改数仍需在测试前确定主次，不能看结果挑选。
- **若安全信号不一致。** 单列严重风险及漏判、误报，说明评委是否通过验收。没有测出显著差异不足以证明同等安全。已有的评委失误尤其限制了安全结论。
- **若只在部分设置有优势。** 分开报告模型规模和训练见过、未见过的类型。[病例记录](../docs/experiment/2026-12-30_people.md)显示两半测试集的病历生成模型也不同，不能把两半的差异全归于类型迁移。合成病历上的审阅结果无法证明真实治疗获益。

## 8. 检索范围与复核入口

这是围绕研究问题的定向综述。用英文关键词检索期刊与 PubMed、ACL Anthology、会议论文集、OpenReview 和 arXiv 的题录、摘要与可检索正文，再从[旧版查新](../docs/design/plan/related.md)、[修订方向补查](../docs/design/plan/related-revision.md)及[论文当前相关工作](../docs/paper/contents/02_related_work.tex)回查原始出处。检索日表示本轮核查时间，未做系统综述所需的穷尽筛选与偏倚评估。

| 检索方向 | 可复用的英文关键词组合 |
| --- | --- |
| OCD 的生成任务与临床依据 | `OCD` + `exposure hierarchies` / `response prevention` + `ChatGPT` / `therapist behavior` / `reassurance seeking` |
| 个案与治疗规划 | `psychotherapy` / `psychiatry` + `case formulation` / `treatment planning` + `LLM` / `clinician evaluation` |
| 训练与奖励模型 | `CBT counseling` / `clinical treatment planning` + `reinforcement learning` / `patient-specific reward` / `rubrics` |
| 评委与局部错误 | `medical LLM judges` + `matched pairs` / `error injection` / `reward model bias` / `safety` |
| 必要修改与工作量 | `clinician edits` / `major edits` / `editing load` / `signoff` + `drafts` / `preference optimization` |

条目优先链接正式版本，另有方法定位时链接可读正文。仅列 arXiv 的工作按所链版本引用，不推断录用状态。对 TRACE、ProMedical、RaR、TherapyGym、CLR-voyance、PRMB、EditJudge、When Rubrics Fail 等，比较依据包括方法、公式或结果表。仅能核对摘要或出版页的条目限述其报告的设计和结果。开源原型单独标明。论文定位中的差异与实验解读是本项目的分析。
