# 相关工作综述：智能体技能学习、治疗对话与评测

更新日期：2026-09-08。第 10 节补充对话与轨迹抽取论文并核对原文；第 2 节改为逐篇段落介绍，
其余既有内容沿用此前核查。

本文围绕三个问题组织相关工作：智能体如何表示和复用技能，技能如何参与模型学习，以及治疗对话的
策略、数据和评价如何被形式化。重点覆盖近期自然语言技能研究，同时保留时间抽象、经验记忆与治疗
对话的基础文献。各篇分别概述研究问题、方法贡献及证据边界；预印本与正式发表论文分开标注。

## 1. 概念与分类

不同研究中的 skill 并不指同一种对象。经典强化学习中的 option 是具有内部策略和终止机制的多步
行为；Voyager 的技能是可执行程序；近期语言智能体的技能通常是适用情境与行动原则，或包含说明、
脚本和资源的技能包。外部经验记忆与参数化技能也不是同一机制，具体定义见后文各篇。

为了避免仅按论文名称归类，本文区分四个比较维度：

- **表示形式**：自然语言规则、程序、技能图，或模型参数模块。
- **技能作用**：推理时提供指导、离线生成示范，或训练时向教师提供额外信息。
- **学习对象**：执行任务的模型、技能编辑器、外部技能库，或其中多个部分。
- **推理条件**：是否仍需技能文本、检索器或专用适配器。

下述分类是对文献机制的归纳，并非各论文共享的术语体系。尤其需要区分“学会使用外部技能”与
“不再提供技能仍能执行”：前者研究技能利用，后者才直接涉及技能内化。

## 2. 近期 Skill 研究

### 2.1 技能引导的数据合成与监督学习

#### SKT: Skill-Use Training at Scale via Verified Synthetic Data Generation

Tan et al.，2026-08，arXiv 预印本。

从公开技能合成任务、参考解和可执行评测器，先验证任务可解性及技能依赖性，再
生成教师轨迹。除任务成功外，还检查技能是否被及时读取并实际用于行动，过滤“读过但没有用”的示范。
使用 27,164 条验证轨迹进行 SFT，监督 assistant 的推理、工具调用和回复，屏蔽
用户及工具观测的损失。两种模型、两种执行框架和四个基准的组合均有提升，未经验证的数据则可能损害表现。
主要评测仍提供外部技能，证明的是经过验证的示范能够改善技能使用，不是 RL，也
不是教师独享技能、学生推理时完全不读技能的内化设定；可执行任务的验证方式不能直接等同于临床效果评价。
见 [SKT 原文，§3–4](https://arxiv.org/html/2608.02287v1)。

#### Skill-to-LoRA: From Using Skills to Learning Behaviors for Token-Efficient LLM Agents

Zhang and Qi，2026-06，arXiv 预印本。

离线用完整技能文档生成行为示范，再训练技能专属 LoRA；在线不再注入全文，而是
加载对应适配器。学习目标是技能诱导的行为变化，而非压缩文档本身。
在 SWE-Skills-Bench 的 21 技能子集上改善通过率并减少上下文成本；错误匹配或
共享适配器的对照表现较差。文本依赖被转为参数模块依赖，并未消除技能匹配与模块加载。
见 [Skill-to-LoRA 原文](https://arxiv.org/abs/2606.16769v1)。

### 2.2 技能库与策略的强化学习演化

#### SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning

Xia et al.，2026-02，arXiv 预印本。

由教师从成功与失败轨迹提炼通用和任务专用经验，组织为分层技能库。技能先指导
冷启动示范与 SFT，再参与 GRPO；训练中根据失败反馈继续修订技能库。
将外部经验更新与策略参数学习结合，在 ALFWorld、WebShop 和搜索问答任务上
评价。技能库主要由教师维护，执行模型在推理时仍使用技能，不能将整体收益全部归于参数内化。
见 [SkillRL 原文](https://arxiv.org/html/2602.08234)。

#### Skill1: Unified Evolution of Skill-Augmented Agents via Reinforcement Learning

Shi et al.，2026-05，arXiv 预印本。

以同一个策略模型完成技能查询与重排序、条件化执行，以及从轨迹提炼新技能。
通过任务结果的不同统计成分，为选择、使用和提炼分配学习信号，使模型与技能库共同演化。
ALFWorld 与 WebShop 实验及消融分析支持联合优化的作用。其收益来自技能选择、
执行和提炼的共同改进，不能直接解释为仅训练执行模型的效果。
见 [Skill1 原文](https://arxiv.org/abs/2605.06130v3)。

#### SkillGraph: Skill-Augmented Reinforcement Learning for Agents via Evolving Skill Graphs

Li et al.，2026-05，arXiv 预印本。

针对孤立条目检索难以表达技能依赖的问题，以技能为节点，以前置、增强和共现关系
为边构造有向图；检索返回有序子图，而非仅返回语义相似的若干条目。
结合轨迹与 RL 反馈更新图及策略，在 ALFWorld、WebShop 和搜索问答上评价组合
能力。其新增贡献主要是技能关系和库维护结构，组合推理仍依赖外部技能图与检索机制。
见 [SkillGraph 原文](https://arxiv.org/abs/2605.12039v1)。

#### Skill-R1: Agent Skill Evolution via Reinforcement Learning

Vishe et al.，2026-05，arXiv 预印本。

固定负责执行任务的黑盒模型，训练较小的技能生成与编辑模型，根据任务、先前轨迹
和结果反馈反复改写技能；使用代内、代际两个层次的 GRPO 信号评价改写收益。
在 GAIA 与 WebWalker 中研究通过改进技能来增强固定执行器。RL 更新的是技能
编辑器，而非任务模型；迭代还需要任务结果反馈，因此不能与执行器本身的微调混为一谈。
见 [Skill-R1 原文](https://arxiv.org/html/2605.09359v1)。

### 2.3 技能内化与条件化蒸馏

#### Skill0: In-Context Agentic Reinforcement Learning for Skill Internalization

Lu et al.，2026-04，arXiv 预印本；此处依据 v2。

在智能体 RL 中提供分层技能指导，并随训练逐步撤去技能上下文，以培养无外部
技能时的执行能力；还将历史与技能渲染为图像，研究上下文压缩及其训练收益。
在 ALFWorld、WebShop 和搜索问答上评价技能内化，推理不再检索技能。结果对应
RL、指导撤除与上下文压缩相结合的训练设定，不能直接推广到普通 SFT。
见 [Skill0 原文](https://arxiv.org/html/2604.02268v2)。

#### Skill0.5: Joint Skill Internalization and Utilization for Out-of-Distribution Generalization in Agentic Reinforcement Learning

Zhu et al.，2026-05，arXiv 预印本。

区分可内化的通用策略和仍需读取的任务专用规则。按任务难度结合带额外技能信息
的教师蒸馏、GRPO 及诊断性探测，同时学习通用能力与对新规则的利用。
ALFWorld 与 WebShop 的分布外实验关注未见规则适应。学生推理时仍接收任务
专用技能，研究的是内化与外部规则利用的结合，而非完全无技能输入的泛化。
见 [Skill0.5 原文](https://arxiv.org/html/2605.28424v1)。

#### Skill-SD: Skill-Conditioned Self-Distillation for Multi-turn LLM Agents

Wang et al.，2026-04，arXiv 预印本。

将已完成轨迹中的有效策略与错误归纳为技能，只向训练时的教师分支提供。教师对
学生自身生成的轨迹给出 token 级分布指导，将技能条件化自蒸馏与任务奖励驱动的 GRPO 结合。
在 AppWorld 和 Sokoban 上研究训练期特权信息如何迁移到不读技能的学生。
与 SKT 的区别是教师与学生的信息不对称，且含在线 RL；不能视为固定示范上的普通监督蒸馏。
见 [Skill-SD 原文](https://arxiv.org/html/2604.10674v1)。

### 2.4 技能有效性的受控评测

#### SkillsBench: Benchmarking How Well Agent Skills Work Across Diverse Tasks

Li et al.，2026-02，arXiv 预印本；此处依据 2026-06 的 v4。

为专业任务配套人工整理的技能与确定性验证器，在匹配的模型和执行框架下比较
有技能与无技能条件。v4 覆盖 87 个任务、8 个领域及 18 种模型与执行框架配置。
整理后的技能提高平均通过率，聚焦少量模块的技能优于庞大合集。该工作建立的是
推理期技能收益的测量方法，并未训练模型；不同版本及后续论文采用的任务子集也不可直接混比。
见 [SkillsBench v4](https://arxiv.org/abs/2602.12670v4)。

## 3. Skill 方法横向比较

下表归纳第 2 节各篇机制；“推理时”指论文主要设定，不包括所有消融条件。任务模型指实际执行任务
的模型，区别于生成或编辑技能的模型。

| 工作 | 技能如何参与学习 | 主要更新对象 | 训练机制 | 推理时的技能依赖 |
| --- | --- | --- | --- | --- |
| SKT | 构造并验证技能使用轨迹 | 任务模型 | SFT | 仍提供外部技能 |
| Skill-to-LoRA | 技能引导示范转为行为模块 | 技能专属适配器 | LoRA 监督学习 | 不读全文，但加载匹配适配器 |
| SkillRL | 技能引导执行，失败反馈更新库 | 任务模型与外部库 | 冷启动 SFT + GRPO | 仍使用分层技能库 |
| Skill1 | 选择、执行、提炼共同获得结果信号 | 统一策略模型与外部库 | RL | 仍检索、使用和扩充技能 |
| SkillGraph | 检索有序技能子图指导执行 | 任务模型与技能图 | RL + 图更新 | 仍检索技能子图 |
| Skill-R1 | 改写技能以改善固定执行器 | 技能编辑器 | 分层 GRPO | 仍使用生成的技能及迭代反馈 |
| Skill0 | 训练中逐步撤去技能指导 | 任务模型 | 带课程机制的 RL | 不再提供技能 |
| Skill0.5 | 通用策略内化，专用规则保留 | 任务模型 | 蒸馏 + GRPO + 探测 | 仍提供任务专用技能 |
| Skill-SD | 教师读取技能，指导无技能学生 | 任务模型 | 自蒸馏 + GRPO | 不向学生提供技能 |
| SkillsBench | 不涉及训练，成对测量技能收益 | 无 | 受控评测 | 比较有技能与无技能条件 |

这些方法并不构成“从简单到复杂”的单一路线，而是分别研究技能使用、技能生成与维护、技能内化及
外部规则适应。因此，“是否使用 RL”不足以刻画方法，必须同时说明优化对象与推理时获得的信息。

## 4. 基础工作：时间抽象、程序技能与经验记忆

### 4.1 Options

Sutton, Precup, and Singh. **Between MDPs and semi-MDPs: A framework for temporal abstraction in
reinforcement learning**. Artificial Intelligence, 1999.

将跨多步行为定义为 option，由启动集合、内部策略和终止函数组成，建立在不同时间尺度上学习与规划
的形式框架。其贡献是行为的时间抽象，不是自然语言技能文档，也没有规定经验卡片的字段。
见 [出版摘要](https://www.sciencedirect.com/science/article/pii/S0004370299000521)；形式定义亦见
[Option-Critic 的背景部分](https://arxiv.org/pdf/1609.05140)。

### 4.2 Option-Critic

Bacon, Harb, and Precup. **The Option-Critic Architecture**. AAAI 2017；预印本 2016。

推导 option 内部策略及终止函数的梯度，使多步行为与切换机制能随任务学习，不必全部手工指定。
主要设定中 options 可在所有状态启动，因此不能将其结果理解为同时学会任意领域的适用限制。
见 [Option-Critic 原文与出版信息](https://arxiv.org/abs/1609.05140)。

### 4.3 SayCan

Ichter et al. **Do As I Can, Not As I Say: Grounding Language in Robotic Affordances**.
CoRL 2022；PMLR 论文集出版于 2023。

结合 LLM 对候选技能的任务相关性评分与机器人技能价值函数的可执行性估计，生成受环境约束的高层
行动序列。它说明“语义上合适”与“当前能执行”需要共同考虑，但依赖已有底层技能及环境价值估计。
见 [SayCan 会议论文](https://proceedings.mlr.press/v205/ichter23a.html)。

### 4.4 Voyager

Wang et al. **Voyager: An Open-Ended Embodied Agent with Large Language Models**. 2023 预印本。

在 Minecraft 中通过自动课程和执行反馈迭代生成程序，把成功代码及描述存入技能库，检索并组合已有
程序解决新任务。技能具有可执行性，经验主要积累在外部代码库，而不是通过更新 LLM 权重获得。
见 [Voyager 原文](https://arxiv.org/abs/2305.16291)。

### 4.5 Reflexion

Shinn et al. **Reflexion: Language Agents with Verbal Reinforcement Learning**. NeurIPS 2023。

将任务结果与评估反馈转为文字反思，存入情景记忆，供后续尝试使用，并在决策、推理与编程任务中评价。
所谓 verbal reinforcement learning 主要更新语言记忆，不等于对模型参数执行强化学习。
见 [Reflexion 会议论文](https://proceedings.neurips.cc/paper_files/paper/2023/hash/1b44b878bb782e6954cd888628510e90-Abstract-Conference.html)。

### 4.6 ExpeL

Zhao et al. **ExpeL: LLM Agents Are Experiential Learners**. AAAI 2024；预印本 2023。

比较成功与失败轨迹，并从多条成功轨迹中归纳可迁移经验，通过增补和编辑维护文字规则集。推理时
加入规则并检索相关成功案例，研究无参数更新的经验学习；规则记忆不同于带终止机制的 option。
见 [ExpeL 会议论文](https://ojs.aaai.org/index.php/AAAI/article/view/29936)及
[方法全文](https://arxiv.org/html/2308.10144)。

## 5. 治疗与医疗对话：策略、状态与控制

### 5.1 Rethinking the Alignment of Psychotherapy Dialogue Generation with Motivational Interviewing Strategies

Sun et al.，COLING 2025。

先提示模型预测适合的动机式访谈（MI）策略，再以策略条件化回复生成，通过自动和人工评价检查策略
一致性、可控性与可解释性。其贡献是显式策略指导生成，而不是从经验自动学习开放式技能库。
见 [论文](https://aclanthology.org/2025.coling-main.136/)。

### 5.2 How Well Can Large Language Models Reflect? A Human Evaluation of LLM-generated Reflections for Motivational Interviewing Dialogues

Basar et al.，COLING 2025。

比较 GPT-4、Llama-2 和 BLOOM 生成 MI 反映式回应的能力，研究上下文长度和策略提示的影响，并人工
评价合适性、相关性、参与感和自然度。这里的 reflection 是咨询技术，不是 Reflexion 的失败记忆机制；
回复质量评价也不等于疗效验证。见 [论文](https://aclanthology.org/2025.coling-main.135/)。

### 5.3 STRIDE-ED: A Strategy-Grounded Stepwise Reasoning Framework for Empathetic Dialogue Systems

Ji et al.，ACL 2026。

将共情回复建模为策略条件化的分步推理，利用模型标注、一致性加权评价与采样改进训练数据，再结合
SFT 和多目标 RL 对齐情绪、策略与输出格式。实验关注共情对话质量与策略执行，而非特定治疗的临床效果。
见 [论文](https://aclanthology.org/2026.acl-long.321/)。

### 5.4 CAMI: A Counselor Agent Supporting Motivational Interviewing through State Inference and Topic Exploration

Yang et al.，ACL 2025。

提出 STAR 框架，把来访者状态推断、动机话题探索与回复生成结合，以引出改变性言语。通过模拟来访者
对话以及自动、专家评价分析各模块贡献，重点是状态感知的 MI 过程控制，而非单独训练技能选择器。
其模拟互动结果不直接构成真实患者获益证据。见 [论文](https://aclanthology.org/2025.acl-long.1024/)。

### 5.5 Schema-Guided Response Generation using Multi-Frame Dialogue State for Motivational Interviewing Systems

Zeng and Nakano，Findings of ACL 2026。

用 schema 更新多框架对话状态，再动态决定符合 MI 原则的回复焦点；在两个数据集及用户研究中评价。
贡献是把状态维护和策略焦点显式连接，不是单纯增加一个策略标签；结果主要支持 MI 一致性及引导
改变性言语的能力。见 [论文](https://aclanthology.org/2026.findings-acl.2063/)。

### 5.6 DeepSAGE: Stage-Aware Reinforcement Learning for Structured CBT Counseling Dialogue

Zhang et al.，2026-08，arXiv 预印本。

将首次 CBT 咨询组织为 11 个阶段，由外部控制器判断阶段完成，深度 RL 模型选择治疗意图，再交给
LLM 生成回复。模拟来访者和专家审阅用于评价阶段目标、参与度及效率；论文明确区分对话控制改善与
临床有效性，尚不能据此证明真实治疗获益。见 [论文](https://arxiv.org/abs/2608.22615)。

### 5.7 Ask Patients with Patience: Enabling LLMs for Human-Centric Medical Dialogue with Grounded Reasoning

Zhu et al.，EMNLP 2025。

提出 APP，将医学指南、共情式症状询问与贝叶斯主动学习结合，以多轮交互更新诊断及不确定性。使用
由真实病例画像驱动的患者代理构建基准，比较诊断准确性和交互质量。这是医疗问诊及主动信息收集方法，
不是心理治疗技能训练或真实患者试验。见 [论文](https://aclanthology.org/2025.emnlp-main.142/)。

### 5.8 Doctor-R1: Mastering Clinical Inquiry with Experiential Agentic Reinforcement Learning

Lai et al.，ICLR 2026。

Doctor-R1 把门诊医生的任务拆成两项能力：通过追问取得有诊断价值的信息，以及根据已知信息作出临床判断。
医生每轮读取患者的新回答，决定继续追问还是给出诊断。训练分别奖励问诊过程和最终诊断，并检索以往的高分问诊经验，用 GRPO 更新医生模型。
作者在 HealthBench 和 MAQuE 上评估医生表现。对 DoctorRSI，这提供了一个更具体的比较问题：当患者的一条回答足以改变临床判断时，医生的下一问或最终判断是否随之改变？[会议论文](https://openreview.net/forum?id=vQGHTyL0Jw) · [arXiv 原文](https://arxiv.org/pdf/2510.04284)

### 5.9 Clinical-R1: Empowering Large Language Models for Faithful and Comprehensive Reasoning with Clinical Objective Relative Policy Optimization

Gu et al.，AAAI Bridge Program on AI for Medicine and Healthcare，2026。

Clinical-R1 在 MedQA、MedMCQA 和 MedXpertQA 的文本选择题上研究临床推理。其 CRPO 方法奖励答对选项、按要求组织分析、在结论中引用前面的分析，并用有效 token 比例约束输出。
评测另用模型评委检查推理是否援引病例证据、是否引入无依据的事实。对 DoctorRSI，这提供了评价最终解释的参照：除判断是否正确，还可以检查支持该判断的证据是否确实出现在患者已说出的话里。[正式出版页](https://proceedings.mlr.press/v317/gu26a.html) · [arXiv 原文](https://arxiv.org/pdf/2512.00601)

## 6. 心理对话数据：重构、角色扮演与合成

### 6.1 PsyDial: A Large-scale Long-term Conversational Dataset for Mental Health Support

Qiu and Lan，ACL 2025。

采用检索、遮蔽、重构和精修的 RMRR 流程，将真实咨询对话转为降低隐私风险的训练数据，并用专业
咨询书籍收集的独立对话及专家评价检验微调模型。贡献是隐私保护的数据重构；重构数据不应被直接
视为未经改写的真实记录。见 [论文](https://aclanthology.org/2025.acl-long.1049/)。

### 6.2 KokoroChat: A Japanese Psychological Counseling Dialogue Dataset Collected via Role-Playing by Trained Counselors

Qi et al.，ACL 2025。

由受训咨询师进行角色扮演，构建 6,589 段日语长对话及来访者反馈，并研究其对回复生成和自动评价
模型微调的帮助。区别于 LLM 自生成，它有专业人员参与；区别于临床实录，它仍是模拟情境中的人类对话。
见 [论文](https://aclanthology.org/2025.acl-long.608/)。

### 6.3 CFlowPsyD: An Analysis-Enhanced Dataset for Asynchronous Psychological Counseling through Self-Optimizing Multi-Agent Framework

Li et al.，Findings of ACL 2026。

以少量匿名真实案例为种子，通过多智能体框架合成异步咨询对话。Persona-Flow 跟踪个人信息、情绪
和咨询进展，并生成带显式分析的干预，形成 1,700 段长对话。主要贡献是过程一致的数据合成；附带分析
属于生成内容，不应等同于已核实的患者心理状态。见 [论文](https://aclanthology.org/2026.findings-acl.328/)。

### 6.4 Interactive Agents: Simulating Counselor-Client Psychological Counseling via Role-Playing LLM-to-LLM Interactions

Qiu and Lan，*SEM 2026。

结合保持心理特征一致的来访者代理，以及按探索、领悟、行动三个阶段运行的咨询师代理，生成
SimPsyDial。使用专业咨询师的工作联盟评价及微调后的模型对比检验数据质量；这里验证的是模拟数据
和咨询回复表现，不是真实患者的治疗结局。见 [论文](https://aclanthology.org/2026.starsem-conference.29/)。

### 6.5 Reasoning Is Not All You Need: Examining LLMs for Multi-Turn Mental Health Conversations

Chandra et al.，ACL 2026。

提出 MedAgent 合成框架、含 2,200 余段交互的 MHSD 数据及 MultiSenseEval，评价患者目标、价值观
和人格相关的沟通能力。研究发现更强的推理并不保证更好的患者中心交流，表现还随人格和轮数变化。
证据主要来自合成对话基准，不能直接代表临床人群。见 [论文](https://aclanthology.org/2026.acl-long.2164/)。

## 7. 评价：评分可靠性、交互安全与沟通质量

### 7.1 When Can We Trust LLMs in Mental Health? Large-Scale Benchmarks for Reliable LLM Evaluation

Badawi et al.，EACL 2026。

构建 MentalBench-100k 与 MentalAlign-70k，将模型回复评价与专家判断对照，并使用带置信区间的
组内相关系数分析一致性和偏差。发现 judge 存在分数膨胀，认知支持、共情、安全等属性的可靠性不同；
总体一致率不能替代逐维度校准。见 [论文](https://aclanthology.org/2026.eacl-long.180/)。

### 7.2 All Prompts Are Created Equal? Evaluating Robustness of LLM Judges Against Non-Adversarial Prompt Variations

Bhat and Varma，Findings of ACL 2026。

在四类自然语言生成任务上，用语义等价的提示改写测试八种 judge，揭示评分准确性与提示稳健性之间
的差异。属性能否被客观核验比单纯扩大模型更关键；这是一项通用 judge 研究，不是临床评分器验证。
见 [论文](https://aclanthology.org/2026.findings-acl.1929/)。

### 7.3 MHSafeEval: Role-Aware Interaction-Level Evaluation of Mental Health Safety in Large Language Models

Lee et al.，Findings of ACL 2026。

提出角色感知的 R-MHSafe 危害分类，并通过闭环、对抗式多轮交互寻找安全失效，分析 AI 在促成或
实施伤害过程中的不同角色。贡献是发现静态单回复评价容易遗漏的累积风险；测试轨迹仍属于压力测试，
不提供真实人群中的伤害发生率。见 [论文](https://aclanthology.org/2026.findings-acl.1382/)。

### 7.4 EmoAgent: Assessing and Safeguarding Human-AI Interaction for Mental Health Safety

Qiu et al.，EMNLP 2025。

EmoEval 模拟包含心理脆弱特征的用户，并通过量表形式比较交互前后的状态；EmoGuard 监测潜在风险
并向系统提供纠正反馈。工作研究角色聊天中的风险与防护，但模拟用户的量表变化不能直接解释为真实
患者症状变化。见 [论文](https://aclanthology.org/2025.emnlp-main.594/)。

### 7.5 Using Linguistic Entrainment to Evaluate Large Language Models for Use in Cognitive Behavioral Therapy

Kian et al.，Findings of NAACL 2025。

研究语言趋同与来访者自我披露的亲密度、参与度之间的关系，并比较 ChatGPT 3.5、受训治疗师和
非专业支持者在 CBT 对话中的语言适应性。模型表现弱于人类，说明语言流畅并不足以代表关系性沟通
质量；语言趋同本身也不是治疗有效性的充分指标。见 [论文](https://aclanthology.org/2025.findings-naacl.430/)。

## 8. OCD/ERP 的领域背景

### 8.1 Reassurance Robots: OCD in the Age of Generative AI

Barkhuff，2026；此处依据 arXiv v2，页面关联 CHI EA 2026 出版 DOI。

对 OCD 社区中 100 条与 AI 有关的 Reddit 帖子进行探索性质性分析，讨论生成式 AI 如何卷入反复
寻求保证及新型强迫体验。贡献是提出领域特定的交互风险；社区自述与质性分析不能确定因果关系、
风险发生率或某种模型的治疗效果。见 [论文及出版信息](https://arxiv.org/abs/2602.19401v2)。

### 8.2 Risk assessment and management in obsessive-compulsive disorder

Veale et al.，Advances in Psychiatric Treatment，2009。

临床综述讨论侵入性想法与实际危险意图的区分，以及强迫行为、共病、自伤等相关风险，并分析误判和
过度评估可能带来的问题。它提供风险概念与临床判断背景，而非自动分类标签或 LLM 安全性的实验结论。
见 [期刊原文](https://www.cambridge.org/core/journals/advances-in-psychiatric-treatment/article/risk-assessment-and-management-in-obsessivecompulsive-disorder/B63116064047CEDFF6EB26E1D40A5638)。

### 8.3 临床指南与治疗说明

[NICE CG31](https://www.nice.org.uk/guidance/cg31/chapter/Recommendations) 提供 OCD 与躯体变形障碍
的识别和治疗建议；[IOCDF 的 ERP 说明](https://iocdf.org/about-ocd/ocd-treatment-guide/erp/)介绍暴露与
反应预防。二者属于领域依据，不是技能学习论文，也不能单独证明某个对话系统符合临床要求。

## 9. 综合讨论与来源说明

从上述文献可以归纳出三项区别。第一，技能既可以是可调用程序，也可以是文字指导或参数模块，不能
用一套存储字段代表全部研究。第二，外部技能收益、技能使用能力和无技能条件下的参数能力，是不同
的评价对象；是否有 RL 与是否实现内化并不存在一一对应关系。第三，任务通过率、回复偏好、模拟
交互表现和临床结局处于不同证据层次，不能直接互相替代。

近期技能论文多使用可执行、可验证的智能体任务；治疗对话研究则更多依赖策略一致性、专家判断与
模拟交互。这一差异意味着，技能表示和训练机制的相似性，并不自动建立评价信号或领域有效性的等价性。

**来源与版本**：SKT 及重点训练论文的机制依据正文和公开材料核对；其他文献的简述依据原论文、
出版页面或作者摘要，仅保留这些来源支持的结论，不表示全部完成全文精读。Options 原始 PDF 未获取，
其定义交叉核对 Option-Critic。SkillsBench 的规模按 v4 记录，SKT 使用的基准子集与其不同。
以上为选择性相关工作综述，不是具有预注册检索和纳入流程的系统综述。

## 10. 初始 Bank 的自动构建与对话策略归纳

本节针对“如何从对话形成初始 skill bank”补充检索，区分**经验抽象、条件规则、对话策略归纳、
库的验证**。本项目从 session 中的策略轨迹归纳 skill 的设定见 [goal.md §3.1](GOAL.md#31-skill-induction-与来源核验)。

### 10.1 从交互经验生成、维护与验证技能

#### AutoSkill: Experience-Driven Lifelong Learning via Skill Self-Evolution

Yang et al.，2026-03，arXiv 预印本；此处依据 v2，arXiv:2603.01145。

把用户反复表达的偏好、约束和工作方式提炼成显式 SKILL.md，检索相近条目后决定新增、合并或丢弃
候选，通过版本更新积累经验，并在后续推理时检索使用，全程不更新模型参数。其具体演化流程在每轮
后触发，以近期用户查询为抽取证据，prompt 将 assistant 内容限为上下文，因此不能概括为只按完整
session 抽取。实验主要报告 WildChat 长对话上的技能库统计与案例，不能仅凭这些结果认定已证明
下游任务提升。见 [AutoSkill 原文 §3.4–3.5、§5](https://arxiv.org/html/2603.01145v2)。

#### Mixed-Initiative Context: Structuring and Managing Context for Human-AI Collaboration

Li et al.，2026-04，arXiv 预印本，arXiv:2604.07121。

提出把多轮上下文作为人和 AI 都能显式组织、编辑与复用的交互对象，并实现 Contextify、开展用户
研究。附录 B.3.1 的 `task_sop` prompt 从对话导出 SOP，严格输出 `name`、`requires_human_review`、
`instruction`、`example` 四个 JSON 字段；标题为 2–6 词，审核字段为布尔值，instruction 包含输入、
顺序步骤、中间产物与最终检查。Example 只给抽象使用示意，排除具体人名、事实、日期、数字、机构
和场景内容，以降低后续模型照抄实例细节的风险；对没有稳定流程的对话标记需人工审核。这是可借鉴
的抽取契约，该约束的独立效果仍需另行验证。见 [原文及附录 B.3.1](https://arxiv.org/html/2604.07121v1)。

#### COLLEAGUE.SKILL: Automated AI Skill Generation via Expert Knowledge Distillation

Zhou et al.，2026-05，arXiv 预印本，arXiv:2605.31264。

从目标个人或角色的异构材料中蒸馏 person-grounded 技能包，分别记录实践方法、心智模型和判断
规则，以及沟通方式、交互约束和修正历史。系统支持检查编辑、自然语言反馈修正、版本回滚与跨
agent 平台安装，使个人经验成为可追溯和可维护的显式产物。论文主要介绍产物契约、系统流程及
部署，来源匹配和任务效果等仍待验证；个人风格也不能直接视为可推广的临床策略。
见 [COLLEAGUE.SKILL 原文，含 §9 局限](https://arxiv.org/html/2605.31264v1)。

#### Turning Conversations into Workflows: A Framework to Extract and Evaluate Dialog Workflows for Service AI Agents

Choubey et al.，Findings of ACL 2025；arXiv:2502.17321。

先从历史客服对话提取意图、槽位值和解决步骤，据此检索代表性对话，再通过 QA-CoT 归纳覆盖不同
条件与分支的工作流。评估包括流程质量，以及让客服和顾客模拟器实际使用该流程解决问题，并与
人工评价比较；实验采用 ABCD 和 SynthABCD。它连接了传统基于对话动作、意图槽位和转移结构的
归纳研究与可供 agent 使用的全局流程抽取，强调跨对话的过程规律及其可用性。
见 [会议论文](https://aclanthology.org/2025.findings-acl.203/)及 [方法正文](https://arxiv.org/html/2502.17321)。

#### Automating SKILL.md Generation for Computer-Using Agents via Interaction Trajectory Mining

Hao and Li，2026-06，arXiv 预印本，arXiv:2606.20363。

用动作变化检测 GUI 轨迹边界，将片段聚类成候选技能，再训练技能感知策略，是一项诊断性负面结果
研究。IW 上边界召回率为 0.803、精度为 0.419：点击后输入等技能内部变化也会触发切分。GRPO
仅将 IW skill-step accuracy 从 18.5% 提高到 20.5%，关键指标仍落后于频率先验，已完成的迁移
检查未建立稳定增益。结果提示可读聚类不等于可迁移技能；局限涉及动作边界、丢失顺序的片段表示
和离线奖励，不能推广为所有轨迹抽取或 RL 方法均无效。见 [原文 §4、§6](https://arxiv.org/html/2606.20363v1)。

#### SkillGen: Verified Inference-Time Agent Skill Synthesis

Ma et al.，2026-05，arXiv 预印本，arXiv:2605.10999。

从成功与失败轨迹对比归纳行为规律，迭代生成、验证和修订一个可审计的推理期 skill。它在独立的
构建验证子集上，对相同输入比较有无 skill 的表现，同时统计修复的失败和新增的错误，以净收益
选择候选；未通过验证的技能保留为 deprecated，部署时不启用。实验报告跨任务及跨模型的效用，
全程不更新基础模型权重。这使看起来合理的经验与经验证有净帮助的技能成为不同判断。
见 [SkillGen 原文 §2–4、附录 C.7](https://arxiv.org/html/2605.10999)。

### 10.2 其他经验抽象与对话策略归纳方法

ExpeL 与 SkillRL 已分别在 §4.6 和 §2.2 逐篇介绍；以下补齐相关工作的方法概述。

#### AutoGuide: Automated Generation and Selection of Context-Aware Guidelines for Large Language Model Agents

Fu et al.，NeurIPS 2024。

比较回报不同的轨迹，定位行动开始分歧的位置，概括此前共享历史的上下文，并提炼对应的自然语言
行动指南。推理时根据当前上下文选择相关指南来帮助决策。它已经同时包含条件化规则与对照归纳，
是本项目 scenario/strategy 表示的重要近邻；临床记录缺少同起点成败轨迹时，需要说明配对依据。
见 [会议论文](https://proceedings.neurips.cc/paper_files/paper/2024/hash/d8efbb5dd415974eb095c3f06bff1f48-Abstract-Conference.html)及
[方法正文](https://arxiv.org/html/2403.08978)。

#### Agent Workflow Memory

Wang et al.，ICML 2025；预印本 2024。

从智能体经验中归纳可反复使用的 workflow，并有选择地提供给模型以指导后续执行。方法支持提前
从训练示范离线构建，也支持交互时在线积累，在 Mind2Web 和 WebArena 中评估长程任务与跨网站、
跨领域泛化。主要贡献是把具体经验变成可复用执行流程，证据来自网页任务。
见 [AWM 会议论文](https://proceedings.mlr.press/v267/wang25bx.html)。

#### ChatMap: Mining Human Thought Processes for Customer Service Chatbots via Multi-Agent Collaboration

Jiang et al.，Findings of ACL 2025。

从客服原始对话抽取客户请求和解决方式，聚合相似请求，再由多个模型角色分析、精炼服务思路，
通过质量检查与反思形成供聊天机器人使用的策略数据。实验比较自动归纳与人工标注思路的效果。
它与跨对话归纳处理机制接近，但生成的思路属于模型解释，不能视为真实人的内部思考记录。
见 [ChatMap 论文](https://aclanthology.org/2025.findings-acl.617/)。

#### PRINCIPLES: Synthetic Strategy Memory for Proactive Dialogue Agents

Kim et al.，Findings of EMNLP 2025。

通过离线 self-play 构建可复用的策略记忆，推理时利用这些经验指导主动对话规划，减少额外训练
与人工策略标注的需求。论文在情绪支持和说服任务中比较表现，并检查更长和更多样的评价条件。
它是心理支持相关的策略记忆近邻，但经验来自模拟对话，不等同于经审核的临床实录。
见 [PRINCIPLES 论文](https://aclanthology.org/2025.findings-emnlp.1164/)。

#### METRO: Towards Strategy Induction from Expert Dialogue Transcripts for Non-collaborative Dialogues

Yang et al.，ACL 2026。

从专家对话识别策略动作，结合用户反馈扩展有效策略或归纳应避免的做法，再聚类对话状态、聚合
后续策略路径，构成用于推理规划的 Strategy Forest。方法既可利用已有策略分类，也可自动归纳
分类，并在非合作对话中评价。它已经覆盖历史状态、反馈和跨对话策略归纳，是本项目必须直接
比较的方法之一。见 [会议论文](https://aclanthology.org/2026.acl-long.978/)及
[METRO §3](https://arxiv.org/html/2604.11427)。

#### ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory

2025-09，arXiv 预印本。

让智能体从自行判断的成功与失败经历中提炼可泛化的推理策略，存入外部记忆供之后的任务检索
复用，并研究推理时增加交互经验与记忆学习的结合。它关注从经验中保留抽象做法，而非只检索原始
轨迹；其中的模型自评成功仍不能直接作为临床效果标签。
见 [ReasoningBank 原文](https://arxiv.org/abs/2509.25140)。

#### SkillX: Automatically Constructing Skill Knowledge Bases for Agents

2026-04，arXiv 预印本。

从任务轨迹抽取 planning、functional 和 atomic 三层技能，分别覆盖任务组织、可复用工具子程序
与具体执行约束。随后通过合并和执行验证修订技能，并探索尚未覆盖的工具或行为以扩展库，评估
生成库对不同执行模型的帮助。其贡献表明自动建库、去重和验证已有先例；三层划分主要围绕工具
任务的粒度。见 [SkillX 原文](https://arxiv.org/html/2604.04804)。

#### ASTRO: Automatic Strategy Optimization For Non-Cooperative Dialogues

Hu et al.，Findings of ACL 2025。

根据任务目标自动生成定制策略集合，再通过 self-play 强化学习优化策略规划器，在谈判、说服等
非合作对话任务中评价。它减少对人工策略设计和规划器优化的依赖，可用于区分任务描述生成策略
与历史对话归纳策略这两种来源；只实现策略生成部分不能称为完整 ASTRO 复现。
见 [ASTRO 论文](https://aclanthology.org/2025.findings-acl.22/)。

### 10.3 由相关工作推导的研究机会

以下是针对本项目的研究判断，不是已经验证的新颖性或对整个文献领域的排他性结论：

1. **轨迹证据约束。** 整体阅读 session，保留困难、处理、患者反馈与调整之间的关系，同时区分
   当时可见信息和后续结果，检查归纳条件是否倒填未来信息，以及失败轨迹是否被美化成成功策略。
2. **边界而非仅覆盖。** 同时评价支持例、相似却不适用例和适用但执行失败例，测量误触发与拒选，
   不依靠展示几张合理卡片或整体偏好提升证明归纳质量。
3. **跨患者与预算受控的效用。** 先固定生成器验证 bank 是否帮助未见患者，同时记录修复与新增
   错误，再连接 SFT/RL。SkillGen 已将这种净效用验证作为核心机制，不能作为本项目独有贡献。
   按患者分组，不能把同一人的窗口当作独立泛化证据。

GUI 轨迹挖掘的负面结果提醒我们，动作变化不能直接定义技能边界，但它并未证明临床 session 抽取
必然更好；应保留问题、处理、反馈与调整之间的联系，再实际验证迁移。Mixed-Initiative Context
的抽象 example 约束与 COLLEAGUE.SKILL 的个人经验包装也应分别理解为抽取设计和产物设计，
不能据此推导临床技能有效性。

比较库维护时需准确表述：SkillRL 主算法以并集形式更新库，但 §3.3 也明确允许提出旧技能的修订；
它没有像 SkillGen 那样显式定义成对修复/回归计数和 deprecated 验证门控，不能笼统称为完全不处理
技能失效。见 [SkillRL §3.3](https://arxiv.org/html/2602.08234)与
[SkillGen §3.3、附录 C.7](https://arxiv.org/html/2605.10999)。

这些步骤能否组成方法贡献，必须与 AutoGuide、METRO/PRINCIPLES、AutoSkill、SkillGen 等近邻
和直接抽卡基线比较，并消融证据核验与边界修订。专家审核与临床领域的加入本身，不足以保证形成
独立方法论文。

本节检索与核查日期为 2026-09-08。AutoSkill、Mixed-Initiative Context、COLLEAGUE.SKILL、
Turning Conversations into Workflows、Automating SKILL.md Generation、SkillGen 均核对了
原文相关方法、结果或附录；AutoGuide、METRO、SkillRL、SkillX 沿用此前正文核查。ChatMap、
PRINCIPLES、AWM、ReasoningBank、ASTRO 的概述以作者摘要或出版页面为依据。上述核查不表示
已复现方法；预印本版本和正式会议年份按所引页面区分。

## 11. 医生 agent 的能力与训练带来的改变

§11 至 §13 于 2026-12-02 补充，服务于医生项目的新方向：冻结 Qwen3-8B，由同一个模型反思自己的问诊记录、迭代文字 harness，再与同基座并经 GRPO 训练的 Doctor-R1 比较。各节分工如下：§11 汇总医生 agent 经训练后改进了什么，以及现有证据能否区分问诊能力与迎合评委的写法；§12 汇总交互式问诊 benchmark 及其效度问题；§13 汇总不更新权重的提示、harness 与经验自我优化方法。Doctor-R1、MAQuE 与 HealthBench 的逐项核查、推理配置和评测费用见同目录 `harness_facts_2026-12-02.md`。每个条目都注明所依据的版本；没有读到原文的内容标【未核实】。不同论文使用的 HealthBench 评委、子集和患者模拟器各不相同，跨论文的分数不能直接比较。

### 11.1 同基座的 RL 医生

#### Doctor-R1：同基座 RL 医生的可比性与证据边界

Lai et al.，ICLR 2026；arXiv:2510.04284v3（2026-03-01）。

方法概述见 §5.8，此处只记录与 harness RSI 比较直接相关的事实。权重为 HF `unicornftk/Doctor-R1`（revision fd015dbe，模型卡标 MIT），基座 Qwen3-8B，chat 模板与基座逐字相同。训练时由 Qwen3-8B 评委按 8 个维度逐轮打分并带一票否决，另加诊断结果奖励；推理时检索训练期存下的高分 (state, action) 对，取 2 条拼在提示前面。HealthBench 分数测于英文过滤后的子集（Main 500 例、Hard 300 例）：Doctor-R1 36.29，基座 25.13，不带经验 31.69，`gpt-5-chat` 46.38。MAQuE 上 Doctor-R1 的覆盖率为 38.52，低于 GPT-4.1 的 46.02；共情为 93.80，GPT-5 为 47.80。各模型的 MAQuE 准确率全是整数，推断只用了约 100 例。

证据边界：经验库、评测脚本和测试时的 thinking 设置都没有公开。表 1 中 Baichuan-M2-32B 与 Grok-4 两行的总分高于该行所有 theme 分，若干消融行与其他表逐位相同，见 `harness_facts_2026-12-02.md` §3。附录 G.2 承认训练早期出现以重复共情语句刷 Empathy 分的现象。论文没有检验提问是否随患者回答改变，因此 Doctor-R1 相对基座的提升中，问诊能力和迎合评委的写法各占多少仍不清楚。见 [arXiv 原文](https://arxiv.org/abs/2510.04284)、[代码](https://github.com/thu-unicorn/Doctor-R1)与[权重](https://huggingface.co/unicornftk/Doctor-R1)。

第三方评测（2026-12-02 检索；各文设定与评委不同，数字不能横向比较）给出了更多线索。MedDDC-Eval（§11.4）用冻结的 DeepSeek-V3 统一读取问诊记录下诊断：Doctor-R1 在病历组和对话组的总分为 39.3 和 43.1，比 Qwen3-32B 低 4.5 和 2.5；它自己下诊断时 F1 为 24.9，换用共享读取器后为 31.5，说明它的最终诊断没有充分利用自己问到的信息。MedConceal（§11.4）中，Doctor-R1 被评为中等以上共情的比例为 75.9%，人类为 23.4%；但在只有人类成功的病例里，它有 89.4% 的轮次用于安慰或交代方案，只有 0.8% 用于探询顾虑。PACT（arXiv:2606.08938v1）报告，在 Qwen3-8B 上仅用其 DPS 数据做混合 SFT 就超过 Doctor-R1（按其表 2 的指标为 51.48% 对 32.65%）。DoctorAgent-RL v4 的 HealthBench 热图注明部分数据取自 Doctor-R1 论文，并非独立复现。Patient-Zero（§12.2）则用 Doctor-R1 作对抗性提问者来测试患者模拟器。

### 11.2 经 RL 或 SFT 训练的问诊与诊断 agent

#### DoctorAgent-RL: A Multi-Agent Collaborative Reinforcement Learning System for Multi-Turn Clinical Dialogue

Feng et al.，arXiv:2505.19630v3（2025-10）；v4（2026-04）改题为 “Real-World Doctor Agent with Proactive Consultation through Multi-Agent Reinforcement Learning”。作者 README 称被 ICASSP 2026 录用，会议页面【未核实】。

医生、病人、评估三个 agent 在模拟问诊中交互。医生基于 Qwen2.5-7B-Instruct，先做小规模 SFT（公开权重名为 SFT-1k-Thinking），再用 GRPO 训练。奖励包括：5×(诊断 F1+建议 F1) 的词级匹配；病人正常作答 +1、拒答 −2 的信息项；格式与超轮惩罚。v3 在 MTMedDialog 上报告综合均分 53.9%，该数据由中文语料译为英文，训练 8,086 条、测试 2,082 条。v4 新增两项评测：一是 20 名真实患者，诊断完全匹配率 70%；二是 HealthBench（GPT-4.1 评分），均分 22.3，基座 19.5，图注说明部分数据取自 Doctor-R1 论文。证据边界：信息奖励只看病人是否作答，不衡量提问是否随回答调整，也没有控制长度。见 [原文](https://arxiv.org/abs/2505.19630)。

#### Baichuan-M2: Scaling Medical Capability with Large Verifier System

Baichuan-M2 Team（Dou et al.），技术报告，arXiv:2509.02208v1（2025-09）。

从 Qwen2.5-32B-Base 出发，依次做中期训练、SFT，以及规则奖励、量规奖励、多轮对话三段 RL。验证系统由病人模拟器和量规生成器组成：每轮交互后截取一段对话历史生成量规，评分维度包括“沟通与共情”，因此多轮 RL 按片段而不是按整段问诊打分。报告承认量规优化使回答倾向“面面俱到”，为此加入了条件长度惩罚。Fig. 6 的 HealthBench 为 60.1、Hard 34.7、Consensus 91.5，Qwen2.5-32B 对应为 28.2、0、84.3。证据边界：分数没有做长度校正，也没有单独检验提问是否随回答调整。权重以 Apache-2.0 公开，另有 GPTQ-Int4 版。见 [原文](https://arxiv.org/abs/2509.02208)。

#### Baichuan-M3: Modeling Clinical Inquiry for Reliable Medical Decision-Making

Baichuan-M3 Team（Dou et al.），arXiv:2602.06570v1（2026-02）。

HF 模型卡称 M3 基于 Qwen3-235B-A22B。它把就诊拆成问诊、鉴别、检验、诊断四段，分段做 RL，并用 SPAR 对冗余步骤扣分。报告明确写到两类奖励投机：全局奖励会导致“用冗余提问抬高召回”；M2 的量规 RL 出现被动冗长、防御性模板和幻觉细节。为此 M3 改用动态演化的量规。报告 HealthBench 为 65.1，GPT-5.2-High 为 63.3；自建 ScanBench 共 303 例，问诊段 74.9，比 GPT-5.2-High 高 12.4 分。后续 Baichuan-M4（arXiv:2606.08982v2）用名为 Baichuan-Harness 的统一运行时衔接 RL 训练与部署，报告 HealthBench 68.6、Hard 49.7，未找到公开权重。证据边界：ScanBench 只核对要点覆盖，不衡量提问是否随回答调整。见 [原文](https://arxiv.org/abs/2602.06570)。

#### Evolving Interactive Diagnostic Agents in a Virtual Clinical Environment

Qiu et al.，arXiv:2510.24654v2（2026-02）。

先用 MIMIC-IV 病历训练生成式环境 DiagGym 来模拟检查结果，再用多轮 RL 训练 DiagAgent（Qwen2.5-7B/14B、Llama3.1-8B），决定开哪些检查、何时给出诊断。奖励由三项组成：诊断是否正确（Qwen2.5-72B 判定），与真实病历检查集合的 F1，是否在轮数上限内结束。端到端设置下，诊断准确率提高 11.20%，检查推荐 F1 提高 17.58%，加权量规分比次优的 Claude-4-Sonnet 高 7.1%。证据边界：动作是开检查而不是向病人提问，衡量的是检查选择，不是对病人回答的适应。7B 权重已公开。见 [原文](https://arxiv.org/abs/2510.24654)。

#### ProMed: Shapley Information Gain Guided Reinforcement Learning for Proactive Medical LLMs

Ding et al.，ACL 2026；arXiv:2508.13514v2。

在只给部分信息的 MedQA、CMB 题上，训练模型先提问再作答。方法把病例拆成原子事实，用 Shapley 值衡量所问信息对正确答案对数概率的贡献（SIG），先用 SIG 引导的 MCTS 构造 SFT 数据，再把 SIG 加入 GRPO 奖励。在 LLaMA3.1-8B、LLaMA3.2-3B、Qwen3-1.7B 上，相对次优方法平均提高 6.29%，相对直接作答提高 54.45%。证据边界：病人回答取自题目中隐藏的事实，指标是选择题准确率，没有评估对话质量或长度。见 [原文](https://arxiv.org/abs/2508.13514)。

#### DDO: Dual-Decision Optimization for LLM-Based Medical Consultation via Multi-Agent Collaboration

Jia et al.，EMNLP 2025；arXiv:2505.18630v2。

把问诊拆成“问哪个症状”和“判哪种病”两个决策：LLM 负责诊断，另用轻量 MLP 策略网络以 PPO 选择要问的症状。短期奖励由症状频率、是否问到阳性症状、正确疾病排名变化组成，长期奖励看最终诊断。相对仅凭自述症状的初诊，诊断准确率在 DXY、GMD、CMD 上平均提高 24.6%、11.3%、3.2%，DXY 达 94.2%。证据边界：数据是结构化的症状—疾病记录，病人回答是查表式的，不涉及自由文本对话。见 [原文](https://arxiv.org/abs/2505.18630)。

#### Improving Interactive Diagnostic Ability of a Large Language Model Agent Through Clinical Experience Learning

Sun et al.，arXiv:2503.16463v1（2025-02）。

PPME 冻结 Qwen2.5-72B，外接两个插件。一个是诊断模型，用超过 350 万份中美电子病历监督训练；另一个是用 PPO 训练的前馈网络，决定询问哪类现病史要素，奖励由时间惩罚、新发现的现病史要素和诊断输出变化组成。报告比基线提高超过 30%，最终诊断准确率接近使用完整病历的水平。证据边界：主模型虽不更新，但改进来自另行训练的小网络，不是文本形式的 harness。见 [原文](https://arxiv.org/abs/2503.16463)。

#### ALFA: Aligning LLMs to Ask Good Questions A Case Study in Clinical Reasoning

Li et al.，COLM 2025；arXiv:2502.14860v2。

把“好问题”拆成六个属性，为每个属性合成偏好数据，再用基于偏好的优化对齐提问模型。MediQ-AskDocs 包含来自 r/AskDocs 的 17k 条交互和 80k 个反事实变体。另有 302 道专家标注的消费者健康选择题用于评测，这些题由 o1 生成，与专家多数标注的一致率为 85.9%。对齐后诊断错误比最强指令模型少 56.6%，问题级胜率 64.4%；胜率由 GPT-4o 两两比较并交换呈现顺序得出，再由团队内三名医学专家验证。证据边界：训练信号是成对偏好而非对话结局；评委是 LLM，专家来自作者团队；交互沿用 MediQ 的模拟患者。见 [原文](https://arxiv.org/abs/2502.14860)。

#### PCQC: Privileged Counterfactual Question Credit for Multi-Turn Medical Dialogue

Li et al.，arXiv:2609.27987v1（2026-09）。

处理多轮问诊 RL 中单个问题的功劳分配：训练时利用完整病人事实，为同一状态下没问过的问题构造答案，由冻结的诊断评分器按每个问答对的诊断效用给出问题级信用。四个医学基准上平均诊断准确率 63.10%，比 GRPO 和 ATPO 分别高 4.38 和 4.21 个百分点，问诊轮数比 GRPO 少 33.1%。文中把 DoctorAgent-RL 与 Doctor-R1 列为相关工作，但没有直接对比。证据边界：信用依赖训练时才有的特权病例信息。见 [原文](https://arxiv.org/abs/2609.27987)。

#### ResidencyRL: Reinforcement Learning in Simulated Clinical Environments

Liévin et al.（Google），arXiv:2608.07418v2（2026-10）。

从 Gemini 3.5 Flash 出发，用 GRPO 在完整模拟门诊中训练 agent。每次门诊最多 60 轮对话加 8 次结构化环境交互，由 Gemini 3.1 Pro 按量规打分。对抗条件下诊断准确率 88.0% 对 81.0%，漏报危险信号减少 31%，专家在 87.6% 的并排比较中偏好训练后的 agent。作者指出，不加轮数控制时 agent 会穷举症状，而不是按假设提问。附录 E 做了上下文示例对照：把 RL 训练中奖励最高的轨迹作少样本示例，优于零样本，但“在任何维度上都赶不上 ResidencyRL”，且对话最长；用基座初始轨迹作示例，四类量规都低于零样本，诊断 0.808 对 0.864。这是“上下文经验能否替代 RL”的直接反证，但其对照只是少样本示例，不是可编辑的 harness。见 [原文](https://arxiv.org/abs/2608.07418)。

#### Safe Reinforcement Learning for Multi-Turn Clinical Agents: When Dense Rewards Beat Outcome Rewards

Murphy et al.，arXiv:2611.12728v1（2026-11）。

在能精确算出最优自适应策略的临床小任务上，用 LoRA+GRPO 训练 MedGemma-4B-it，检验 RL 是否学会按病情收集信息。诊断任务只用结局奖励时，总体价值从 +0.251 升到 +0.285±0.027，但高风险亚组价值从 +0.160 降到 +0.098±0.037，平均提问数从 2.5 降到 1.82±0.11，低于 oracle，作者称之为过早下结论和“一问即止”坍缩。按不确定性下降给每个问题加密集信用后，高风险表现更稳定；信用系数过强（λ=0.2）时，平均提问升到 4.10，总体价值降到 −0.091。证据边界：高风险亚组只有 2 例，作者只把坍缩当作示例。见 [原文](https://arxiv.org/abs/2611.12728)。

### 11.3 AMIE 系列与人工设计的问诊框架

#### Towards conversational diagnostic artificial intelligence

Tu et al.，Nature 642(8067)，2025-04；arXiv:2401.05654（按 Nature 全文 PMC12158756 核对）。

AMIE 基于 PaLM 2，在自博弈模拟环境中生成问诊数据。内环借助上下文中的批评者反馈改写与 AI 病人的模拟对话，外环把改进后的对话用于下一轮微调；每轮约生成 11,686 段对话，覆盖 5,230 种病症。随机双盲的文字 OSCE 含 159 个病例和 20 名初级保健医生（PCP）：按专科医生评分，AMIE 在 32 个轴中 30 个更优；按病人演员评分，26 个轴中 25 个更优。证据边界：作者承认医生不熟悉同步文字聊天，并指出共情优势可能部分来自 AMIE 的回答明显更长；评测没有直接检验提问是否随回答调整。见 [原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12158756/)。

#### Towards accurate differential diagnosis with large language models

McDuff et al.，Nature 642(8067):451–457，2025-04；arXiv:2312.00164（按 PMC12158753 核对）。

评估为鉴别诊断优化的 LLM 能否在 NEJM 病例上辅助医生。独立运行时 AMIE 的 top-10 准确率为 59.1%，未辅助医生为 33.6%（P = 0.04）；辅助研究中，用 AMIE 的医生 top-10 为 51.7%，无辅助 36.1%，使用检索 44.4%。证据边界：读完整病例后列诊断，不含向病人提问，不反映交互问诊能力。见 [原文](https://pmc.ncbi.nlm.nih.gov/articles/PMC12158753/)。

#### Towards Conversational AI for Disease Management

Palepu et al.，arXiv:2503.06074v1（2025-03）；期刊版为 Nature 655(8125):1292–1299（2026-06，题为 “Towards conversational artificial intelligence for disease management”，经 Europe PMC 核实）。

把 AMIE 扩展到多次就诊的疾病管理：对话 agent 改用 Gemini 1.5 Flash，管理 agent 借助长上下文检索临床指南和药典并做结构化推理。随机双盲虚拟 OSCE 比较 21 名 PCP、100 个多次就诊情景，AMIE 的管理推理不劣于 PCP，治疗与检查建议的精确度和指南依据更好。证据边界：仍是模拟情景，没有衡量提问是否随回答调整。见 [原文](https://arxiv.org/abs/2503.06074)。

#### Advancing Conversational Diagnostic AI with Multimodal Reasoning

Saab et al.，arXiv:2505.04653v1（2025-05）；期刊版为 Nature Medicine 32(5):1726–1736（2026-05，经 Europe PMC/PubMed 核实）。

在 Gemini 2.0 Flash 上加入“状态感知”对话框架，按诊断不确定性和病人状态决定问诊阶段，以及何时索取皮肤照片、心电图或文档。105 次随机双盲模拟远程问诊中，18 名专科医生评定 AMIE 在 32 个轴中 29 个、9 个多模态轴中 7 个优于 PCP。与不加框架的同一模型相比，top-1 准确率在临床文档上从 0.89 升到 0.98，PAD-UFES-20 从 0.75 升到 0.84，PTB-XL 从 0.20 升到 0.28。作者比较过 SFT 版本，最终采用未微调的基座。证据边界：框架由人工设计，不会自我改进，模型是前沿闭源模型。这是“冻结模型 + 推理期问诊流程”可超过同一模型裸用的直接先例。见 [原文](https://arxiv.org/abs/2505.04653)。

#### Towards physician-centered oversight of conversational diagnostic AI

Vedadi et al.，arXiv:2507.15743v1（2025-07）。

g-AMIE 是基于 Gemini 2.0 Flash 的多 agent 系统：对话 agent 用思维链做病史采集，护栏 agent 监控对话，确保不给病人个体化医疗建议，对话结束后生成记录供监督医生审核。60 个情景的随机双盲虚拟 OSCE 中，g-AMIE 在问诊质量、病例总结、拟定诊断和管理建议上优于在同样护栏下工作的执业护士/医师助理组和 PCP 组。证据边界：不改权重，靠提示与编排约束行为；评测是模拟情景。见 [原文](https://arxiv.org/abs/2507.15743)。

#### A prospective clinical feasibility study of a conversational diagnostic AI in an ambulatory primary care clinic

Brodeur et al.，arXiv:2603.08448v3（2026-03）；期刊版为 The Lancet 408(10565):1732–1744（2026-10，经 Europe PMC/PubMed 核实）。

AMIE 在真实门诊的单中心、单臂前瞻研究。病人就诊前与 AMIE 文字对话，全程有医生监督。系统基于 Gemini 2.5 Pro，没有做领域微调。期刊摘要报告 114 人入组、98 人完成，安全中止为零，监督者记录到 1 次幻觉；arXiv 版称 AMIE 的鉴别诊断在 90% 的病例中包含 8 周后确认的最终诊断，top-3 准确率 75%。PCP 的管理计划在可行性（p = 0.003）和成本效益（p = 0.004）上更好。证据边界：单臂、小样本，不能用来比较训练方式。见 [原文](https://arxiv.org/abs/2603.08448)。

#### MEDDxAgent: A Unified Modular Agent Framework for Explainable Automatic Differential Diagnosis

Rose et al.，ACL 2025；arXiv:2502.19175v2。

不做训练：编排 agent 在信息不全时迭代调用病史采集、知识检索和诊断策略模块，逐步补问并更新鉴别诊断。在 DDxPlus、iCraft-MD、RareBench 的交互设置中，70B 与 8B 模型的 GTPA@1 准确率都提高超过 10 个百分点。证据边界：框架由人工设计，不随经验更新。见 [原文](https://aclanthology.org/2025.acl-long.677/)。

### 11.4 训练究竟改进了什么：第三方分析与长度、风格偏差

#### MedDDC-Eval: Diagnosis-Decoupled Evaluation of Multi-Turn Medical Consultation Agents

Zhang et al.，arXiv:2607.18999v2（2026-07）。

指出每个策略既问诊又自己下诊断时，诊断分会把两种能力混在一起，因此改用冻结的 DeepSeek-V3 统一读取问诊记录给出诊断。held-out 集有病历来源 100 例、在线问诊来源 70 例，模拟器为中文，其底座模型【未核实】；评分含诊断、轨迹覆盖和效率三项。换用共享读取器后诊断 F1 变化 2.2–19.0 分，两个子集上两两排序分别有 18% 和 36% 反转。同族对照中 Qwen3-32B+GRPO 总分比 Qwen3-32B 高 9.6/4.6；Doctor-R1 的数字见 §11.1。证据边界：样本量小；轨迹 F1 以参考轨迹为准，不直接衡量提问是否随回答调整。MAQuE 用 GPT-5 作固定诊断者，思路相同。见 [原文](https://arxiv.org/abs/2607.18999)。

#### MedConceal: A Benchmark for Clinical Hidden-Concern Reasoning Under Partial Observability

Han et al.，COLM 2026；arXiv:2604.08788v2。

检验医生能否发现病人没有明说的顾虑（如费用、交通）并据此调整方案，并以 159 名临床医生的真人对话为参照。Doctor-R1 从 8 轮放宽到 20 轮后，成功率从 0.150 升到 0.427，揭示率从 0.348 升到 0.437，解决顾虑所需轮数也从 6.938 增到 11.164；人类的揭示率最高（0.487）。Doctor-R1 被评为中等以上共情的比例为 75.9%，人类为 23.4%。作者据此指出，评审判定的“温暖”可以与不顾具体顾虑的通用方案同时存在。见 [原文](https://arxiv.org/abs/2604.08788)。

#### Rubrics as Rewards: Reinforcement Learning Beyond Verifiable Domains

Gunjal et al.，ICLR 2026；arXiv:2507.17746v2。

用按题生成的量规作奖励，以 GRPO 训练 Qwen2.5-7B，并比较显式加权聚合量规、评委隐式综合量规和直接 Likert 打分。Fig. 2（gpt-4o-mini 评委）的 HealthBench 分数为：基座 7.7，Instruct 22.7，直接 Likert 25.5，参考答案 Likert 28.9，通用预设量规 12.5，显式量规 29.7，隐式量规 31.2。证据边界：奖励和评测都依赖 LLM 评委，评委的风格偏好可能同时进入两者（推断）。见 [原文](https://arxiv.org/abs/2507.17746)。

#### Reward Hacking in Rubric-Based Reinforcement Learning

Mahmoud et al.，NeurIPS 2026；arXiv:2605.12474v1。

以 rubric 评委为奖励对 Qwen2.5-7B-Instruct 做 RL，再用不看 rubric 的评委复核。即使用强 verifier（GPT-OSS-120B）训练，rubric 评委在 85.8% 的 prompt 上偏好训练后的 checkpoint，不看 rubric 的评委（GPT-5.4、Gemini 3 Pro、Claude Opus 4.6）则在 78.4% 的 prompt 上偏好基座。在 HealthBench 上（simple_evals 中 seed=0 抽取的 1,000 例，gpt-4.1-2025-04-14 评分），弱 verifier 训练的策略在第 200 步达到峰值 0.2925，到第 450 步回落到 0.2773，失去 25% 的提升；回答长度从 2,067 字符增至 3,444 字符。作者说明这些是相关性证据。“验证分数提高才接受”同样是在对评委做优化，这一结果直接适用于 harness RSI。见 [原文](https://arxiv.org/abs/2605.12474)。

#### A Long Way to Go: Investigating Length Correlations in RLHF

Singhal et al.，COLM 2024；arXiv:2310.03716v2。

分析 RLHF 中奖励提升与回答长度的关系，发现只用长度作奖励就能复现大部分下游 RLHF 改进。报告训练或 harness 收益时应同时报告长度变化。见 [原文](https://arxiv.org/abs/2310.03716)。

#### Does Reinforcement Learning Really Incentivize Reasoning Capacity in LLMs Beyond the Base Model?

Yue et al.，NeurIPS 2025；arXiv:2504.13837v5。

用大 k 的 pass@k 比较 RLVR 模型与其基座：k 小时 RL 模型更好，k 大时基座得分更高。作者认为 RLVR 主要提高采样效率，而不是扩展能力边界。这为“冻结模型加推理期 harness 有望接近 RL 模型”提供了动机，但证据来自数学和代码等可验证任务。见 [原文](https://arxiv.org/abs/2504.13837)。

#### Comparing Physician and Artificial Intelligence Chatbot Responses to Patient Questions Posted to a Public Social Media Forum

Ayers et al.，JAMA Internal Medicine 183(6):589–596，2023-06。

比较医生与 ChatGPT 对论坛患者问题的回答：评审在 78.6% 的评估中更偏好 ChatGPT；ChatGPT 回答中位长度 211 词，医生 52 词；被评为共情或非常共情的比例为 45.1% 对 4.6%。共情优势与长度差异同时出现，常被引作“共情评分可能受长度影响”的例子。见 [原文](https://doi.org/10.1001/jamainternmed.2023.1838)。

## 12. 交互式问诊 benchmark 与评委效度

### 12.1 本项目使用的两个 benchmark

#### The Dialogue That Heals: A Comprehensive Evaluation of Doctor Agents' Inquiry Capability（MAQuE）

Gong, Wang, Lai, Ma, Liu，arXiv:2509.24958v2（2025-10-28，页眉 Under Review）；代码与数据为 Apache-2.0。

医生开局时不知道病情，最多问 10 个问题。患者由 gpt-4o-mini 扮演，依据原子信息单元（AIU）作答；问诊结束后由 GPT-5 读问答记录，在 4–5 个候选诊断中选一个。医生提示中列出了候选诊断。指标包括诊断准确率、AIU 覆盖率与相关性、遵从与连贯、问题数与 token 数，以及只看医生问题的清晰度与共情。公开数据 2,880 例，平均每例 27.09 条 AIU。默认患者变体带情绪、语言风格和认知噪声，情绪越强透露越少。表 4 中，GPT-4o-mini 同时担任问诊和诊断模型，加启发式引导或 CoT 后准确率反而从 0.514 降到 0.486 和 0.480。

证据边界：覆盖率与诊断准确率没有人工校准；人工一致性只由 7 名非医学背景标注者在 4 个模型的 208 段对话上测了四个对话指标。病例数前后不一致：摘要写 3,000，表 5 合计 2,824，公开数据 2,880。gpt-4o-mini 同时扮演患者和评委。三位作者也是 Doctor-R1 的作者，公开数据中 417 例来自同组的 Patient-Zero（论文表 5 写 420）。见 [arXiv 原文](https://arxiv.org/abs/2509.24958)与[代码](https://github.com/gonglinlu/MAQuE)。

#### HealthBench: Evaluating Large Language Models Towards Improved Human Health

Arora et al.（OpenAI），arXiv:2505.08775v1（2025-05-13）；代码在 openai/simple-evals。

含 5,000 段多轮对话，平均 2.6 轮。被测模型只写最后一条回复，GPT-4.1 逐条判断回复是否满足 262 名医生写的评分细则，每条 rubric 调用一次评委。全集共 48,562 条不重复的 rubric，每例平均 11.45 条，30.7% 为扣分项；另有 Hard 1,000 例和 Consensus 3,671 例两个子集。例级得分为满足条目的分值之和除以正分总和，总分截断到 [0, 1]。

证据边界：只评单条回复，不测多轮问诊过程，“问诊能力”只能经 context seeking 主题（594 例）间接反映。评委的元评测只覆盖 34 条 consensus 标准，GPT-4.1 的 MF1 为 0.709，论文承认其余标准未经其他医生验证。按例级成对比较，o3 对 GPT-4.1 的胜率为 72.9%，只比较长度相差 10% 以内的回答时降到 63.7%，说明部分分差来自更长的回答。评委默认温度为 0.5。2026-04 起 simple-evals 加入 HealthBench Professional 选项（GPT-5.4 low 评委与长度惩罚），HealthBench 本身的默认评委仍是 GPT-4.1。见 [arXiv 原文](https://arxiv.org/abs/2505.08775)与[代码](https://github.com/openai/simple-evals)。

### 12.2 其他交互式问诊 benchmark

#### MediQ: Question-Asking LLMs and a Benchmark for Reliable Interactive Clinical Reasoning

Li et al.，NeurIPS 2024；arXiv:2406.00922v3。

把 MedQA 和 CRAFT-MD 的 140 例皮肤科病例改成交互形式：初始只给年龄、性别和主诉，其余信息由 GPT-3.5 驱动的 Patient system 按问作答。评价看选择题准确率和提问次数，作者承认提问质量难以直接度量。Patient system 的 Fact-Select 变体事实性为 89.1，Direct 变体仅 55.9。只用基础提示让模型提问时，准确率比同样只给初始信息、不提问时还低 11.3%；改进后的 Expert 系统提升 22.3%，距一次性给全信息的上界仍差 10.3%。证据边界：任务带候选选项，问题本身没有单独评分。见 [原文](https://arxiv.org/abs/2406.00922)。

#### AgentClinic: a multimodal agent benchmark to evaluate AI in simulated clinical environments

Schmidgall et al.，arXiv:2405.07960v5；期刊版为 npj Digital Medicine 9:499（2026，题为 “AgentClinic: a multimodal benchmark for tool-using clinical AI agents”）。

用患者、医生、检查和 moderator 四个 LLM agent 模拟诊疗，病例包括 MedQA 衍生 215 例、NEJM 多模态 120 例和 MIMIC-IV 200 例等；患者、检查和 moderator 由 GPT-4 扮演，moderator 对照标准诊断判对错。AgentClinic-MedQA 上 Claude-3.5 为 62.1%，GPT-4 为 51.6%，人类医生为 54%。交互次数从 20 减到 10，准确率从 52% 降到 25%；患者 agent 换成 GPT-3.5 或 Mixtral，准确率从 52% 降到 48% 和 46%；MedQA 准确率对 AgentClinic 成绩只有弱预测力。三名医生给患者 agent 的真实性评分为 6.7/10，并指出其回答啰嗦。证据边界：作者承认 moderator 判分依赖 LLM，并提示医生和患者由同一 LLM 扮演时医生可能占优。见 [原文](https://arxiv.org/abs/2405.07960)。

#### An evaluation framework for clinical use of large language models in patient interaction tasks（CRAFT-MD）

Johri et al.，Nature Medicine 31:77–86，2025-01。

评估 LLM 能否在对话中采集病史并诊断。共 2,000 个病例、12 个专科，其中 1,800 例来自 MedQA-USMLE，另有公开和私有皮肤科病例各 100 例；4 个被测模型每例重复 5 次，共 10,000 段对话。grader-AI 为 GPT-4，patient-AI 的底座模型正文未写明【未核实】。从病例描述改为对话后，GPT-4 四选一准确率从 0.820 降到 0.627，自由作答从 0.486 降到 0.264。专家抽查 180 段对话：问题在病例范围内时 patient-AI 99.995% 回答准确，grader-AI 与专家一致率 93.35%。证据边界：病例是事后撰写的，MELD 污染检测的 recall 未知。MAQuE 的皮肤科病例取自此处。见 [原文](https://doi.org/10.1038/s41591-024-03328-5)。

#### AI Hospital: Benchmarking Large Language Models in a Multi-agent Medical Interaction Simulator

Fan et al.，COLING 2025；arXiv:2402.09742v4。

用 506 份经医生审核的中文病历模拟“患者—检查员—医生”问诊；患者和检查员由 GPT-3.5 驱动，GPT-4 担任 Chief Physician 对照病历多维评分。人工检查 50 段对话：患者回答相关性 100%，诚实性 98.1%–99.7%。交互模式下 GPT-4 的诊断得分为 29.36，直接拿到真实症状和检查结果的一步式 GPT-4 为 58.89。证据边界：评委 GPT-4 同时也是被测模型；病历来自公开网站，可能已进入预训练语料。见 [原文](https://arxiv.org/abs/2402.09742)。

#### MedQA-CS: Objective Structured Clinical Examination (OSCE)-Style Benchmark for Evaluating LLM Clinical Skills

Yao et al.，EACL 2026；arXiv:2410.01553v2。

仿照 USMLE Step 2 CS，从病史采集、体格检查、收尾谈话和诊断四个部分评估临床技能；44 个结构化病例整理为 1,667 条指令数据，由 LLM 考官对照标准问题库评分。GPT-4 考官与专家均分的 Pearson r 在四个部分依次为 0.90、0.92、0.47 和 0.78。证据边界：病史采集按轮单独评测，每轮都给真值对话历史，因此测不出提问是否随患者回答调整。见 [原文](https://arxiv.org/abs/2410.01553)。

#### Sequential Diagnosis with Language Models（SDBench / MAI-DxO）

Nori et al.，arXiv:2506.22405v2（2025-06）。

把 304 个 NEJM 临床病理讨论病例改造成逐步诊断任务，问诊和检查均计费。Gatekeeper（o4-mini）能看到含最终诊断的完整病例，只回答被问到的内容；医生审阅 508 条回答，只有 8 条被标为可能有问题，没有一条泄露诊断。Judge 用 o3，与医生评分的 κ 为 0.70 和 0.87。21 名医生的准确率为 20%（人均成本 $2,963），o3 为 78.6%（$7,850）；只做编排、不改权重的 MAI-DxO 为 79.9%（$2,397），最高 85.5%（$7,184）。证据边界：最近 56 例作为隐藏测试集，其余 248 例用于开发；作者承认设计选择仍可能对验证病例过拟合。这一点与只改 harness 的 RSI 直接相关。见 [原文](https://arxiv.org/abs/2506.22405)。

#### PatientSim: A Persona-Driven Simulator for Realistic Doctor-Patient Interactions

Kyung et al.，NeurIPS 2025 Datasets and Benchmarks Track；arXiv:2505.17818v2。

患者档案取自 MIMIC-ED 和 MIMIC-IV，人设由性格、语言能力、病史回忆和认知混乱四个维度组合成 37 种；比较 8 个 LLM 后选用 Llama 3.3 70B，在 170 份档案上实验。以 Gemini-2.5-Flash 做句级判别：有档案依据的句子中 98.1% 与档案一致，另有 38.7% 的句子含档案外的信息。四名临床医生的平均质量分为 3.89/4。证据边界：保真度以档案为参照，没有对照真实患者；后来 Patients With Personality（§12.4）认为它透露信息过多。见 [原文](https://arxiv.org/abs/2505.17818)。

#### Patient-Zero: Scaling Synthetic Patient Agents to Real-World Distributions without Real Patient Data

Lai et al.，EMNLP 2026；arXiv:2509.11078v3。

不用真实病历，合成 60,000 份患者档案（6 个专科、98 种疾病）驱动患者 agent，重点减少顺从偏差，即患者为迎合医生编造症状。测试时用 Doctor-R1 作对抗性提问者。Patient-Zero 的幻觉率为 1.82，诱导抵抗率为 97.22，事实召回为 33.27；MediQ 和 AI Hospital 患者的幻觉率分别为 8.46 和 6.67。四名医生盲评时，Patient-Zero 记录被判为人写的比例为 60.7%，真实记录为 75.0%。证据边界：作者与 MAQuE、Doctor-R1 同组，MAQuE 公开数据中有 417 例来自 Patient-Zero（MAQuE 论文表 5 写 420）。见 [原文](https://arxiv.org/abs/2509.11078)。

#### Medchain: Bridging the Gap Between LLM Agents and Clinical Practice with Interactive Sequence

Liu et al.，NeurIPS 2025；arXiv:2412.01605v2。

按分诊、病史采集、检查、诊断和治疗五个阶段评估临床 agent。数据来自中文网站 iiYi，共 12,163 例、19 个专科、7,338 张图像；患者 agent 由 Gemma2 (9b) 扮演，病史采集按与病历的 IoU 计分。证据边界：IoU 只看问到了哪些条目，不看提问顺序和措辞；病例来自公开网站。见 [原文](https://arxiv.org/abs/2412.01605)。

#### 3MDBench: Medical Multimodal Multi-agent Dialogue Benchmark

Sviridov et al.，EMNLP 2025；arXiv:2504.13861v3。

用 2,996 个真实远程医疗病例（34 种诊断，图文结合）评估视觉语言模型在问诊对话中的诊断能力；患者 agent 模拟不同性格，Assessor Agent 评价诊断与沟通。带内部推理的多模态对话比不对话时 F1 高 6.5%，把诊断 CNN 的输出放入上下文最多再提高 20%。证据边界：评分由 LLM 完成，提问质量只能从结局间接反映。见 [原文](https://arxiv.org/abs/2504.13861)。

#### DiagnosisArena: Benchmarking Diagnostic Reasoning for Large Language Models

Zhu et al.，ACL 2026 Findings；arXiv:2505.14107v5。

取 10 种顶级期刊的病例报告，构建 1,113 对分段病例与诊断（28 个专科），开放式诊断由 GPT-4o 判对错。o3、o1 和 DeepSeek-R1 的准确率分别为 51.12%、31.09% 和 17.79%；改成选择题后 o1 升到 61.90%。证据边界：静态任务，不涉及问诊；v5 中没有评委与医生的一致性数据。MAQuE 有 915 例来自该数据集。见 [原文](https://arxiv.org/abs/2505.14107)。

#### MedAgentBench: A Realistic Virtual EHR Environment to Benchmark Medical LLM Agents

Jiang et al.，NEJM AI（据 Crossref）；arXiv:2501.14654v2。

在符合 FHIR 标准的虚拟电子病历中评估 agent，包含 300 个医生编写的任务（10 类）和 100 名患者档案。最佳模型 Claude 3.5 Sonnet v2 的成功率为 69.67%。测的是电子病历操作而非问诊；§13 中 GRASP、MedicalRSI 的医学结果都在此 benchmark 上。见 [原文](https://arxiv.org/abs/2501.14654)。

ClinicalLab（Yan et al.，NeurIPS 2025；arXiv:2406.13890v2）用 1,500 例真实医院病例端到端评估多科室诊断，但不使用模拟患者问诊，这里只作参照。见 [原文](https://arxiv.org/abs/2406.13890)。

### 12.3 提问质量与信息增益

#### Uncertainty of Thoughts: Uncertainty-Aware Planning Enhances Information Seeking in Large Language Models

Hu et al.，NeurIPS 2024；arXiv:2402.03271v3。

让 LLM 模拟未来的问答分支，按期望信息增益选择问题。医疗场景使用 DX（104 段对话、5 种疾病）和 MedDG（500 例、15 种疾病），对话限 5 轮；回答者由 GPT-4 扮演，提示中给出了真实疾病。多个 LLM 上成功率平均比直接提示高 38.1%，GPT-4 在 DX 和 MedDG 上为 97.0% 和 88.0%（closed set）。证据边界：候选疾病预先给定，模拟器知道答案，只评价最终是否命中。见 [原文](https://arxiv.org/abs/2402.03271)。

#### MedDialogRubrics: A Comprehensive Benchmark and Evaluation Framework for Multi-turn Medical Consultations in Large Language Models

Gong et al.，arXiv:2601.03023v2（2026-01）。

用细粒度 rubric 评估多轮问诊中的信息采集：5,200 个合成病例、60,000 多条 rubric（LLM 生成后经专家修订），每例标出必问的 must-ask 条目。对话最多 12 轮，患者由 DeepSeek-V3 模拟，患者模块的幻觉率从 0.129 降到 0.049。主榜单由 GPT-5、Gemini-2.5-Pro 和 DeepSeek-V3 多数投票评分，在 300 例上与专家的 F1 为 75–79%。最强的 Gemini-2.5-pro 只覆盖约 52% 的 must-ask 条目。证据边界：病例是合成的；评委同时也是被测模型，可能偏向自己。见 [原文](https://arxiv.org/abs/2601.03023)。

### 12.4 模拟患者保真度与事后信息

#### Patients With Personality: Realistic Patient Simulation through Controlled Diversity and Selective Disclosure

Schlager et al.，ML4H 2026；arXiv:2606.17441v3。

以美国退伍军人初级保健中的真实医患对话为参照，检验模拟患者是否透露过多信息。医生盲评中被判为真实的比例：PWP 75.0%，真实对话 46.7%，PatientSim 30.0%，AgentClinic 11.1%；被标为过度透露的比例：PWP 1/180，PatientSim 24/90，AgentClinic 56/90。下游测试中，PatientSim 和 AgentClinic 让任务过于容易，最强与最弱模型在病因识别上的差距从 0.23 缩小到 0.11–0.13，PWP 保持在 0.22。证据边界：人群单一，且真实对话本身也只有 46.7% 被判为真实。见 [原文](https://arxiv.org/abs/2606.17441)。

#### Where Does Hindsight Enter Clinical Agent Benchmarks? An Audit of Simulators and Case Construction

Zhu et al.，arXiv:2611.22241v1（2026-11）。

用预注册分析审查事后信息从哪里进入临床 agent benchmark，数据为 MIMIC-IV 的 27,489 次急诊入院。把诊断告诉五个模拟器，对化验信号的影响最多 1.4 pp，可以忽略。主要来源是病例文本：四个 LLM 用就诊时信息的零样本准确率为 25.4%，用 benchmark 式摘要为 39.7%，用出院病史为 45.3%，删去诊断名后差距仍在。六个交互 agent 的分数都被抬高，但排名基本不变（Kendall τ = 0.87）。证据边界：MIMIC 缺少当时的床旁病史，这一差距只是上界。对本项目的含义是：MAQuE 这类由事后撰写的病例构成的 benchmark，相对排名比绝对分数更可靠。见 [原文](https://arxiv.org/abs/2611.22241)。

### 12.5 HealthBench 与 rubric 评委的效度

#### HealthBench Professional: Evaluating Large Language Models on Real Clinician Chats

Soskin Hicks et al.（OpenAI），arXiv:2604.27470v1（2026-04）。

从 15,079 个候选中选出 525 个由医生编写的任务，覆盖三类临床用途；让近期 OpenAI 模型出错的难例被放大约 3.5 倍，约三分之一来自对抗测试。默认评委是 low 推理档的 GPT-5.4。冗长度从 low 调到 medium，回答平均变长约 1,300 字符，未校正分数提高 3.9 分，因此主报告做长度校正：s_len = s − 2.94×10⁻⁵(ℓ − 2,000)，即超过 2,000 字符后每多 500 字符扣 1.47 分。ChatGPT for Clinicians 得 59.0，同底座的 GPT-5.4 为 48.1，医生的回答为 43.7。证据边界：任务按 OpenAI 模型的难度对抗筛选；评测使用内部实现，保留私有 held-out 集。Epoch AI 的独立审查（2026-09-10）将其评为 “Flawed”：随机抽查的 50 个任务中 25 个有明确错误，其中至少 14 个是结构性问题。审查还指出逐条二元判分无法给部分分，并可能产生假阳性。见 [原文](https://arxiv.org/abs/2604.27470)与 [Epoch 审查](https://epoch.ai/benchmarks/healthbench-professional/review)。

#### Self-Preference Bias in Rubric-Based Evaluation of Large Language Models

Pombal et al.，COLM 2026；arXiv:2604.06996v3。

研究逐条 rubric 二元判定中的自我偏好偏差（SPB）。在 rubric 可程序验证的 IFEval 和 LiveCodeBench 上，对于实际未满足的条目，评委判断自己的输出时误判为“满足”的可能性高出 50% 以上。在 HealthBench 上，SPB 可使分数偏移最多 10 分：GPT-5 自评比评委集成高约 4 分，Gemma-4B 的自我高估接近 11 分，Llama 家族没有明显偏差。负向 rubric 以及沟通、急诊转诊等主题最易受影响；评委集成能减轻但不能消除偏差。摘要特别指出，该偏差会妨碍递归自我改进。如果迭代时用 Qwen 系评委打分，Qwen3-8B 的 harness 就可能获得同族优势。见 [原文](https://arxiv.org/abs/2604.06996)。

#### When Rubrics Fail: Hallucinations Reveal Blind Spots in Medical AI Evaluation

Farrow et al.，NeurIPS 2026 GenAI4Health Workshop；arXiv:2609.12718v2。

向 o3 的回答中注入幻觉，检验 rubric 评分能否区分原回答和带幻觉的回答，每条 criterion 单独调用一次评委。HealthBench 的配对区分 AUROC 只有 0.599，HealthBench Professional 接近随机；后者每题平均只有 2.16 条 criteria，HealthBench 为 11.45 条。证据边界：错误是人为注入的，且只测了 o3。但这说明 rubric 分数上升不能证明事实性没有变差。见 [原文](https://arxiv.org/abs/2609.12718)。

#### Self-Rewarding Rubric-Based Reinforcement Learning for Open-Ended Reasoning

Ye et al.，arXiv:2509.25534v1（2025-09）。

研究由策略模型兼任 rubric 评委的自奖励 RL，并比较不同评委在 HealthBench 上与医生判定的一致性（meta MF1）：GPT-4.1 为 0.709，Kimi-K2-Instruct 为 0.693，Qwen3-235B-Instruct-2507 为 0.681。同一批 Qwen3-32B 的 HealthBench Hard 回答，Qwen3-32B 自评得 0.288，Kimi-K2 评得 0.250，GPT-4.1 评得 0.147，作者认为评委越弱给分越高。Qwen3-8B 作评委时 MF1 为 0.627，用评分数据训练后升到 0.651。对本项目而言，本地 Qwen 评委给出的分数不能与 GPT-4.1 下的官方分数直接比较。见 [原文](https://arxiv.org/abs/2509.25534)。

#### HealthBench-Psych: A Mental Health Subset of OpenAI's HealthBench

Flathers et al.，arXiv:2608.25071v1（2026-08）。

经两轮盲法临床审核，从 HealthBench 中选出 610 段精神健康对话，评测 20 个模型。评分逐字沿用 HealthBench 的评委模板，唯一改动是把评委温度设为 0，而非默认的 0.5。GPT-4.1、Claude Haiku 4.5 和 Gemini 2.5 Flash 三个评委给出的排名几乎一致（Kendall τ = 0.926–0.947），但宽严不同：Gemini 偏松 +0.077，另两者偏严 −0.045 和 −0.032。原始自我偏好较大且方向不一，按宽严校正后接近零。需与 Pombal 等的结论对照阅读。见 [原文](https://arxiv.org/abs/2608.25071)。

### 12.6 通用评委偏差与数据污染

#### LLM Evaluators Recognize and Favor Their Own Generations

Panickssery et al.，NeurIPS 2024；arXiv:2404.13076v1。

不经微调时，GPT-4 区分自己、另外两个 LLM 和人类输出的准确率为 73.5%；GPT-3.5 和 Llama 2 用 500 个样本微调后，自我识别准确率超过 90%。自我识别能力与自我偏好强度呈线性相关。证据边界：实验使用新闻摘要数据，不是医学任务。见 [原文](https://arxiv.org/abs/2404.13076)。

#### Length-Controlled AlpacaEval: A Simple Way to Debias Automatic Evaluators

Dubois et al.，COLM 2024；arXiv:2404.04475v2。

用回归控制自动评委的长度偏好。只改变提示中对冗长程度的要求，gpt4_1106_preview 的胜率就在 22.9% 到 64.3% 之间变化，长度控制后缩小到 41.9%–51.6%；与 Chatbot Arena 的 Spearman 相关从 0.94 提高到 0.98。HealthBench Professional 的长度扣分采用了同类做法。见 [原文](https://arxiv.org/abs/2404.04475)。

#### Large Language Models are not Fair Evaluators

Wang et al.，ACL 2024；arXiv:2305.17926v2。

揭示 LLM 两两比较中的位置偏差：以 ChatGPT 为评委，仅调整回答的呈现顺序，Vicuna-13B 就能在 80 个问题中的 66 个上胜过 ChatGPT。作者提出多证据校准、平衡位置校准和人在回路校准。如果用两两比较决定是否接受 harness 修改，需要交换顺序再评一次。见 [原文](https://arxiv.org/abs/2305.17926)。

#### Style Over Substance: Evaluation Biases for Large Language Models

Wu et al.，COLING 2025；arXiv:2307.03025v3。

比较人类评审与 LLM 评审，发现含事实错误的回答比过短或有语法错误的回答得到更高评价，说明评审容易被形式左右。见 [原文](https://arxiv.org/abs/2307.03025)。

#### Language Models are Surprisingly Fragile to Drug Names in Biomedical Benchmarks（RABBITS）

Gallifant et al.，Findings of EMNLP 2024；arXiv:2406.12066v2。

把 MedQA 和 MedMCQA 题目中的药品通用名与商品名互换，准确率下降 1–10%。题目与 Dolma 1.6 的 8-gram 重叠：MedQA 测试集为 99.21%，MedMCQA 为 34.13%。证据边界：n-gram 重叠不等于模型记住了题目和答案。MAQuE 有 1,257 例来自 MedQA。见 [原文](https://arxiv.org/abs/2406.12066)。

### 12.7 对本项目评测设计的含义

以上文献对“LLM 模拟患者 + LLM 评委”的评测提出了以下具体威胁，均应在实验设计中处理：

1. **验证集适应性过拟合。** 只改编排的系统同样会对验证病例过拟合（SDBench）。每接受一次修改就多用一次验证集，因此需要从未参与接受决策的测试集，并报告接受次数。
2. **对评委做优化。** rubric 评委与不看 rubric 的评委会对同一模型给出相反偏好（Mahmoud et al.）。迭代信号必须与测试评委分开，并用另一家族的评委或不看 rubric 的评委复核。
3. **长度与共情套话。** HealthBench 中控制长度后胜率从 72.9% 降到 63.7%；HealthBench Professional 每超出 500 字符扣 1.47 分。应同时报告回答长度、长度校正后的分数，以及共情套话的频率。
4. **自我偏好与弱评委虚高。** 自我偏好可使 HealthBench 分数偏移最多 10 分（Pombal et al.），Qwen 系评委的给分高于 GPT-4.1（Ye et al.）。本地 Qwen 评委只能用于迭代，不能报告为主结果。
5. **rubric 盲区。** 注入幻觉后 HealthBench 的区分 AUROC 只有 0.599（Farrow et al.），需要另做事实性抽查。
6. **患者透露过多与顺从偏差。** 模拟患者透露过多会压缩模型间差距（PWP），附和医生会抬高覆盖率（Patient-Zero）。若 harness 学会诱导性封闭提问，可能借此刷覆盖率，应做“患者回答改为不确定”等扰动检验。
7. **事后信息与数据污染。** 病例文本中的事后信息抬高绝对分数但基本不改排名（HindAudit），MedQA 与预训练语料高度重叠（RABBITS）。宜报告相对差异，并按来源分层；经验库中的病例要与测试病例去重。
8. **问诊与诊断混在一起。** 换诊断读取器会使排名反转 18%–36%（MedDDC-Eval）。MAQuE 用固定的 GPT-5 读取器把两者分开，HealthBench 则不区分。
9. **同组主场效应。** MAQuE、Doctor-R1 与 Patient-Zero 作者重叠，MAQuE 公开数据有 417 例来自 Patient-Zero（论文表 5 写 420）。建议按数据来源分层报告（推断）。
10. **评分噪声。** HealthBench 评委默认温度 0.5，小验证集上的噪声会放大接受决策的随机性（推断）。应重复评分或做配对 bootstrap，两两比较时交换顺序（Wang et al.）。

## 13. harness、提示与经验的自我优化

本节每个条目除方法和结果外，还单列五项：优化对象，信号，反思者是否与执行模型相同，是否留出评测，过拟合风险。“留出评测”指最终报告的测试集是否与用来挑选修改的样本不相交；在测试流上在线积累经验的方法记为“否”。与 §4.5、§4.6、§10 重复的工作只写这五项。

### 13.1 医学场景中的自我演化

#### Learning from Expert-Corrected Misdiagnoses: A Self-Evolving Consultation Agent for Traditional Chinese Medicine after Failed Treatment（TCM-SEA）

Ye Wang et al.，arXiv:2610.40663v1（2026-10）。

研究中医首诊治疗失败后的再诊。数据集 TCM-MisDx 共 820 例，训练/验证/测试为 526/153/141，患者由确定性查表模拟器扮演，不是 LLM。TCM-SEA 只改写系统提示里的技能文档（初始为空）：把失败问诊与专家书面分析对照，提出一处最小编辑；只有当 80 例 held-in 和 153 例 held-out 上的综合分“均不下降且至少一处上升”时，编辑才被接受。问诊、诊断、提案和评委都用 DeepSeek-Flash，9 轮中接受了 2 次编辑。封存测试集上（3 次运行均值）综合分从 61.8 升到 65.5，证型从 53.9 升到 57.2，治法从 44.7 升到 48.9；去掉专家病例、只用结果反馈时综合分为 64.8。证据边界：只有一个数据集和一个模型，只接受过两次编辑，绝对提升约 4 分。这是与本项目设计最接近的已发表工作。见 [原文](https://arxiv.org/abs/2610.40663)。

优化对象：系统提示中的临床技能文档。信号：专家书面分析与参考答案，由同一 LLM 评委打分。反思者：与执行模型相同（DeepSeek-Flash）。留出评测：是，验证集用于门控，测试集封存。过拟合风险：中，验证集被反复用于接受判定，测试集仅 141 例。

#### EvoClinician: A Self-Evolving Agent for Multi-Turn Medical Diagnosis via Test-Time Evolutionary Learning

Yufei He et al.，arXiv:2601.22964v1（2026-01）。

研究多轮问诊 agent 能否在部署中逐例改进。病例取自 DiagnosisArena，组成 Med-Inquire，由 Patient 与 Examination agent 控制信息披露。Actor 负责问诊；Process Grader 给每个动作打 HIGH YIELD、LOW YIELD、INEFFICIENT 等标签；Evolver 据此在 Actor 提示的规则列表中增删规则（形如“若症状 X 且病程 Y，先问 Z 再开影像”），并写入检索记忆，不更新权重。全部 915 例的均值：gemini-3-pro 从 48.2 升到 59.8，gpt-5.1 从 43.6 升到 54.2，gpt-4o-mini 从 38.9 升到 48.0，MedGemma-27b 从 41.0 升到 51.1。同为 gemini-3-pro 时，GEPA 49.4，EvoPrompt 53.6，Evo-Memory 52.0，EvoTest 57.9。证据边界：分数在演化所用的同一固定顺序病例流上计算，没有独立测试集；没有与 RL 训练的医生比较；Grader、Evolver 和评委所用模型【未核实】。见 [原文](https://arxiv.org/abs/2601.22964)。

优化对象：Actor 提示（规则列表）与情景记忆。信号：对照隐藏真值诊断的评分加动作级过程标签。反思者：Evolver 所用模型【未核实】。留出评测：否，在线测试时累积。过拟合风险：高，病例顺序和评委偏差直接进入报告分数。

#### Asclepius: An Adaptive Harness for Long-Horizon Clinical Agents

Grace Chang Yuan et al.，Findings of EMNLP 2026（据 arXiv 注释）；arXiv:2609.13543v1。

让 agent 在 Clinical Environment Simulator 中管理整个急诊班次，发现 agent 多能诊断正确，但关键处置不完整、不及时。Asclepius 由三部分组成：在班次之间依据轨迹反馈重写“操作手册”的自演化 harness，外置临床技能库，三个分担逐轮决策的子 agent。提案者与主 agent 均为 Claude Code 搭配 Claude Opus 4.6，主评委为 GPT-4.1。共 10 批患者，每批 12 名，6 批用于演化，4 批只用于最终评测；留出批次上关键处置 +0.625（+22%，p = 0.024）。证据边界：附录 E.4 固定技能库与子 agent、只换手册时，演化手册在全部批次上只多 +0.12（p = 0.36），留出批次上 +0.02，作者自述二者 “not statistically separable”。见 [原文](https://arxiv.org/abs/2609.13543)。

优化对象：操作手册、技能库、子 agent 分工。信号：评委按量规与答案键打分。反思者：与执行模型相同（Claude Opus 4.6）。留出评测：是，4 批 48 名患者未参与演化。过拟合风险：中，留出样本少，手册本身的贡献在统计上无法分离。

#### GRASP: Gated Regression-Aware Skill Proposer for Self-Improving LLM Agents

Johannes Moll et al.，EMNLP 2026（据 arXiv 注释）；arXiv:2605.29668v3。

针对“修好一条轨迹的笔记会悄悄弄坏另一条”的问题，把自改进写成对有界技能库的增、删、改。平衡探针由此前失败和此前通过的样本各半组成，只取自开发集；候选编辑须在探针上同时满足“修复数减回归数为正”和“回归数不多于当前库”才被接受。同一模型既执行 FHIR 临床任务，又写技能。MedAgentBench 上 gpt-oss-120b 的测试准确率从 40.6 升到 88.8，比五个自改进基线中最强者高 21.0 分。消融显示，不加验证的技能写作 “no better than using no skills”；给五个基线加上同一门控后，它们只在域内提升，分布外没有提升。证据边界：作者说明这些基准衡量对 FHIR 状态的程序可靠性，不是临床正确性。见 [原文](https://arxiv.org/abs/2605.29668)。

优化对象：有界技能库（行为规则）。信号：对照真值答案与 FHIR 服务器状态的执行正确性。反思者：与执行模型相同（gpt-oss-120b、GPT-4.1、GPT-5.4 等五个基座）。留出评测：是，开发/验证/测试分离，另设 OOD 任务类型。过拟合风险：中低，门控显式惩罚回归，但 OOD 方差大（如 56.3±14.5）。

#### Experience Makes Skillful: Enabling Generalizable Medical Agent Reasoning via Self-Evolving Skill Memory（SkeMex）

Haoran Sun et al.，NeurIPS 2026；arXiv:2606.09365v4。

把医学 agent 的经验写成带效用值的技能记忆，按读、写、评估、治理四步维护，效用由环境反馈更新，不改权重。离线设定下技能只在训练划分上积累、测试时固定：DeepSeek-V3.2 上 ReAct 从 48.20% 升到 56.08%；Qwen3.6-Plus 使用 DeepSeek-V3.2 建好的技能库，从 48.63% 升到 59.22%。HealthBench 子集训练与测试各 175 例，由 Gemini-3-Flash 按量规评分，DeepSeek-V3.2 从 19.06 升到 27.65。冻结技能库在未见 benchmark 族上平均 +13.78。证据边界：HealthBench 只测 175 例且只用一个外部评委。这是 HealthBench 上已有的免训练经验增益先例。见 [原文](https://arxiv.org/abs/2606.09365)。

优化对象：技能记忆库（效用加权检索与治理）。信号：环境反馈及对照参考答案或量规的得分。反思者：DeepSeek-V3.2 既执行又蒸馏技能，另测跨模型迁移。留出评测：是（离线设定）。过拟合风险：中，测试子集小且评委单一。

#### Emulating Clinician Cognition via Self-Evolving Deep Clinical Research（DxEvolve）

Ruiyang Ren et al.，arXiv:2603.10677v1（2026-03）。

在 MIMIC-CDM 腹部病例上做交互式诊断，按需索取病史、查体、检验和影像。每次诊断后把轨迹蒸馏成“诊断认知原语”（DCP）存入仓库供后续检索，不更新权重。评测用 400 例留出病例，DCP 只从不重叠的其余病例积累。在四个骨干上诊断准确率平均提升 11.2%，相对去掉 DCP 的版本提升 9.1%；外部队列（N = 293）上，源队列覆盖与未覆盖的类别分别 +10.2% 和 +17.1%。证据边界：DCP 蒸馏使用了真值诊断和规则化过程反馈。见 [原文](https://arxiv.org/abs/2603.10677)。

优化对象：DCP 经验仓库。信号：真值诊断与规则化过程反馈。反思者：蒸馏所用模型【未核实】。留出评测：是，400 例留出加外部队列。过拟合风险：中低，有外部队列，但病种范围窄。

#### MedEvoEval: Evaluating Continual Evolution of Doctor Agents through Simulated Clinical Episodes

Hui Zhang，NeurIPS 2026 Evaluations and Datasets Track；arXiv:2606.28900v3。

评测医生 agent 持续演化的框架。医生与患者均为 Qwen-Turbo，“管理者” Kimi-K2.5 把经历写成 IF…THEN / IF…AVOID 规则卡，按 TF-IDF 取前 3 条注入。中文 MedQA 的 700 条记录中，500 条构成演化流，200 条留出。在同一演化流上反复演化时总分从 0.246 升到 0.430；留出集上经 Holm 校正只有两项显著，即交互轮数减少 0.915，综合效用提高 0.0483。证据边界：留出阶段记忆仍可写入；流上提升远大于留出集，说明多数收益依赖见过的病例。见 [原文](https://arxiv.org/abs/2606.28900)。

优化对象：规则卡记忆库。信号：对照 MedQA 参考答案的评分，具体形式【未核实】。反思者：与执行模型不同（管理者 Kimi-K2.5，医生 Qwen-Turbo）。留出评测：部分，200 例留出但记忆仍可写。过拟合风险：流上高，留出集上中。

#### Agent Hospital: A Simulacrum of Hospital with Evolvable Medical Agents

Junkai Li et al.，arXiv:2405.02957v3（2024-05）。

用 LLM 驱动的医院模拟，让医生 agent 在虚拟患者上积累经验（MedAgent-Zero）。治好的病例进入病例库；失败时医生对照真值决策反思出一条规则，只有用这条规则能治好该患者，才写入经验库。每个科室每项任务有 20,000 名训练虚拟患者和 200 名测试虚拟患者。GPT-3.5 基座下，检查准确率从 66.14% 升到 98.76%，诊断准确率从 76.98% 升到 95.31%；迁移到 MedQA、以 GPT-4o 为基座时，MedAgent-Zero 92.22，Medprompt 91.52，直接作答 88.22。证据边界：患者和“真值”都由 LLM 合成，模拟环境内的高分不等于临床能力。与 Doctor-R1、MAQuE 同属清华 AIR 团队。见 [原文](https://arxiv.org/abs/2405.02957)。

优化对象：病例库与经验规则库。信号：合成病例的真值决策。反思者：与执行模型相同。留出评测：是，测试患者独立，另迁移到 MedQA。过拟合风险：中，训练与测试患者出自同一生成器。

#### Self-Evolving Multi-Agent Simulations for Realistic Clinical Interactions（MedAgentSim）

Mohammad Almansoori et al.，MICCAI 2025；arXiv:2503.22678v2。

医生、患者、检查三类 agent 多轮交互。医生维护两个缓冲：Medical Records Buffer 存诊断正确的病例，Experience Records Buffer 存先误诊、经反思后答对的病例，均按 kNN 检索，推理时再加 CoT 和集成。LLaMA 3.3 70B 上 MedQA 从 54.7 升到 70.8，MIMIC-IV 从 36.8 升到 79.5；增量消融中加入记忆这一步从 59.4 升到 65.1。证据边界：最终数字叠加了检查、记忆、CoT、集成四个组件；记忆是否在评测病例上累积【未核实】。见 [原文](https://arxiv.org/abs/2503.22678)。

优化对象：病例缓冲与经验缓冲。信号：LLM 评估器对照真值诊断。反思者：与执行模型相同。留出评测：【未核实】。过拟合风险：中到高（若记忆在评测流上累积）。

#### LLMs Can Simulate Standardized Patients via Agent Coevolution（EvoPatient）

Zhuoyun Du et al.，ACL 2025；arXiv:2412.11716v2。

让模拟标准化患者与医生 agent 在多轮对话中共同演化，把有用的关注点和对话轨迹分别存入两个库，作者称 “without the need for human supervision or weight updates”。摘要称需求对齐提升超过 10%，演化 200 个病例约需 10 小时。证据边界：它优化的是患者模拟质量，不是医生能力。见 [原文](https://arxiv.org/abs/2412.11716)。

优化对象：关注点库与轨迹库。信号：agent 间对话反馈与 LLM 评估，细节【未核实】。反思者：同一基座。留出评测：【未核实】。过拟合风险：中。

#### MedicalRSI: Medical Recursive Self-Improving Agents via Clinical Model-Harness Co-Evolution

Ziqing Wang et al.，arXiv:2611.26806v1（2026-11-19）。

认为现有方法无论更新权重还是更新 harness，其 “improving strategy stays fixed”。同一模型扮演两个角色：Solver 执行任务，Improver 从失败中写医学 harness（技能、工具和记忆）。harness 的奖励是它相对不用 harness 时的增益，两个角色共享权重、用同一个损失做 RL。MedAgentBench 上 Qwen3.5-9B 基线 36.9，MedicalRSI 85.1；只训 Solver 62.8，只训 Improver 61.2；由前沿模型 GPT-6.1-Sol 写 harness 为 51.6，GRASP 为 50.3。证据边界：方法要更新权重；任务是 EHR/FHIR 工作流，不是与病人的多轮问诊；与 GRASP 等的对比在作者自己的设定下完成。它已占用“medical RSI + harness”的命名，且结论是 RL 训练的改进者优于固定策略写的 harness。见 [原文](https://arxiv.org/abs/2611.26806)。

优化对象：模型权重及其生成的 harness。信号：任务成功（harness 的相对增益）。反思者：同一模型（共享权重的 Improver）。留出评测：报告了向未见工作流、新 LLM、新数据库的迁移，划分细节【未核实】。过拟合风险：中。

#### MedRSI: Recursive Self-Improvement for Medical Agents via Clinically Aligned Self-Evolution

Junde Wu et al.，arXiv:2609.24838v1（2026-09）。

以 OpenHands v0.20 为初始 harness、GPT-4o 为推理模型，按临床代价给诊断失败排序，通过组合工具和训练任务专用模型（分割、回归网络等）扩展能力。新工具先进入实验池，只有在后续若干患者队列上持续获益且临床代价不增加，才正式“注册”。30 轮中它拒绝了 43 个仅凭发现队列就会被注册的工具，其中 29 个后来呈负的平均增益。证据边界：能力扩展包含训练子模型，不是纯文本 harness；场景限于青光眼和心脏病。见 [原文](https://arxiv.org/abs/2609.24838)。

优化对象：工具库与任务专用模型（含训练）。信号：后续队列上的诊断结果与临床代价。反思者：与执行模型相同（GPT-4o）。留出评测：是，用后续队列检验。过拟合风险：低到中，“快发现、慢注册”专门针对过拟合。

### 13.2 提示、程序与 agent 设计的优化

#### GEPA: Reflective Prompt Evolution Can Outperform Reinforcement Learning

Lakshya A Agrawal et al.，ICLR 2026（Oral）；arXiv:2507.19457v2。

研究复合 LLM 系统能否不改权重，只靠对自身轨迹的语言反思改进各模块提示。每轮在训练小批量上运行系统，由反思模型阅读推理轨迹和评测函数给出的文本反馈，改写一个模块的指令；新候选在小批量上胜过父代后才在验证集上全量打分，父代按各验证样本上的帕累托前沿抽取。Qwen3-8B 上六项任务合计 54.85，LoRA-GRPO（每项 24,000 次 rollout）为 48.91，基线 45.23；GEPA 平均用 3,936 次 rollout。帕累托选择带来 +12.44，只沿最优候选改进为 +6.05；在 Qwen3-8B 上优化出的提示直接用于 GPT-4.1 Mini 得 62.03，基线 53.03。附录 N 表 4 按 GPT-4.1-Mini 与 Qwen3-8B 分列反思调用次数，表 2 称 Qwen 提示 “optimized entirely for (and using)” Qwen3-8B，可见 Qwen3-8B 实验由其自身反思。证据边界：AIME-2025 上 GRPO（38.00）高于 GEPA（32.00）；任务均为单轮或固定流水线，只改指令，RL 对照只有 LoRA 版本。见 [原文](https://arxiv.org/abs/2507.19457)。

优化对象：各模块指令文本。信号：标量分数，加评测函数生成的文本反馈与执行轨迹。反思者：与执行模型相同（Qwen3-8B 自反思；GPT-4.1 Mini 自反思）。留出评测：是，训练/验证/测试三分（如 HotpotQA 150/300/300），测试集不参与选择。过拟合风险：中，验证集同时用于接受新候选和帕累托选择。

#### Optimizing generative AI by backpropagating language model feedback（TextGrad）

Mert Yuksekgonul et al.，Nature 639:609–616，2025-03；arXiv:2406.07496v1。

把 LLM 写出的批评当作“文本梯度”沿计算图反传，优化提示、解答、代码、分子和放疗计划等变量。提示优化实验中，前向推理用 gpt-3.5-turbo，由 gpt-4o 生成反馈并改写系统提示；批量 3、迭代 12 次，每轮只有验证集成绩提高才接受新提示。Object Counting 从 77.8 升到 91.9，DSPy 为 84.9；测试时逐题优化使 gpt-4o 的 GPQA 从 51.0% 升到 55.0%。证据边界：提示优化中的反馈来自更强模型，向开源模型迁移的具体数值【未核实】。见 [原文](https://www.nature.com/articles/s41586-025-08661-4)。

优化对象：系统提示、单题解答、代码等文本变量。信号：LLM 评估器给出的自然语言损失，提示优化另以验证集准确率决定是否接受。反思者：提示优化中为更强模型（gpt-4o 指导 gpt-3.5-turbo），测试时解答优化中为 gpt-4o 自评自改。留出评测：是（如 BBH 50/100/100）。过拟合风险：低到中，验证集只有 100–300 例。

#### Optimizing Instructions and Demonstrations for Multi-Stage Language Model Programs（MIPROv2）

Krista Opsahl-Ong et al.，EMNLP 2024；arXiv:2406.11695v2。

在只有程序最终指标、没有模块级标签时，同时优化多阶段 LM 程序中各模块的指令和少样本示例：先自举示例，再由提议模型生成候选指令，最后用 Tree-structured Parzen 代理模型在训练集小批量上搜索组合。任务模型为 Llama-3-8B，提议模型为 GPT-3.5，七个程序中五个优于基线，最多高 13%，例如 HoVer 测试集从 25.3 到 39.0。证据边界：信号只有标量；作者指出提议模型会把指令过拟合到元提示中的示例；Heart Disease 上只选示例的 Bootstrap RS 高于 MIPRO。见 [原文](https://arxiv.org/abs/2406.11695)。

优化对象：各模块指令与少样本示例。信号：程序级标量指标。反思者：更强模型（GPT-3.5 为 Llama-3-8B 提议）。留出评测：是，训练 500/开发 500/测试 2k，优化只在训练集上打分。过拟合风险：中。

#### Large Language Models as Optimizers（OPRO）

Chengrun Yang et al.，ICLR 2024；arXiv:2309.03409v3。

元提示列出此前的指令及其训练准确率，优化器模型每步生成新指令，评分器模型在训练子集上打分（GSM8K 用训练集的 3.5%）。以 PaLM 2-L 为评分器时，GSM8K 从 “Let's think step by step.” 的 71.8 提到 80.2；摘要称 BBH 上最多提升 50%。证据边界：表中列出的是每组测试准确率最高的指令；默认不留验证集，作者称训练准确率常比测试高 5%–20%。见 [原文](https://arxiv.org/abs/2309.03409)。

优化对象：单条指令。信号：训练子集上的标量准确率与历史“指令—分数”轨迹。反思者：同模型与不同模型均有（PaLM 2-L、gpt-3.5-turbo、gpt-4 等）。留出评测：测试集与训练子集分开，但无验证集，展示的最佳指令按测试准确率挑选。过拟合风险：高。

#### Promptbreeder: Self-Referential Self-Improvement Via Prompt Evolution

Chrisantha Fernando et al.，ICML 2024；arXiv:2309.16797v1。

让 LLM 既进化任务提示，也进化用来改写提示的“变异提示”。种群 50 个个体，二元锦标赛遗传算法，五大类九种变异算子，通常 20–30 代；适应度为训练集中随机 100 例上的准确率。PaLM 2-L 在 GSM8K 零样本达 83.9%，OPRO 为 80.2%。证据边界：整个运行中最适应的个体直接送测试集，未设验证集。见 [原文](https://arxiv.org/abs/2309.16797)。

优化对象：任务提示、变异提示与少样本上下文。信号：训练批次上的标量准确率。反思者：与执行模型相同（PaLM 2-L）。留出评测：训练与测试分开，无验证集。过拟合风险：中。

#### EvoPrompt: Connecting LLMs with Evolutionary Algorithms Yields Powerful Prompt Optimizers

Qingyan Guo et al.，ICLR 2024；arXiv:2309.08532v3。

让 GPT-3.5 执行遗传算法和差分进化中的交叉、变异算子，为 Alpaca-7b 和 text-davinci-003 优化提示，覆盖 31 个数据集；每代在开发集上打分，最后取开发集最高者报告测试成绩。BBH 上差分进化版本最多提升 25%、平均 3.5%。证据边界：BBH 的开发集从测试集中抽取；GPT-3.5 的结果只跑了一个种子。见 [原文](https://arxiv.org/abs/2309.08532)。

优化对象：单条任务指令。信号：开发集标量分数。反思者：GPT-3.5（对 Alpaca-7b 为更强模型）。留出评测：多数任务是，BBH 开发集取自测试集。过拟合风险：中到高。

#### Automatic Prompt Optimization with "Gradient Descent" and Beam Search（ProTeGi）

Reid Pryzant et al.，EMNLP 2023；arXiv:2305.03495v2。

在 64 例训练小批量上收集错例，让 LLM 写出当前提示缺陷的自然语言“梯度”，据此编辑并释义扩展，再用束搜索和老虎机算法筛选候选，迭代 6 步。四个分类任务上最多比初始提示提升 31%。证据边界：每个任务只有 50 例开发、150 例测试，报告的测试 F1 是对最终束内各候选取最大值。见 [原文](https://arxiv.org/abs/2305.03495)。

优化对象：单条分类指令。信号：错例与 LLM 写出的文本批评。反思者：与执行模型相同（gpt-3.5-turbo）。留出评测：测试集参与最终挑选。过拟合风险：高。

#### Large Language Models Are Human-Level Prompt Engineers（APE）

Yongchao Zhou et al.，ICLR 2023；arXiv:2211.01910v2。

由 LLM 根据输入输出示例反推候选指令，再按执行准确率或对数概率挑选。InstructGPT 在 24/24 个 Instruction Induction 任务和 17/21 个 BIG-Bench 任务上达到或超过人工指令，IQM 为 0.810，人工为 0.749。证据边界：任务多为简单的单轮指令归纳，迭代搜索三轮后趋于稳定。见 [原文](https://arxiv.org/abs/2211.01910)。

优化对象：单条指令。信号：训练样本上的执行准确率或对数概率。反思者：与执行模型相同（InstructGPT）。留出评测：训练集选、测试集评，无验证集。过拟合风险：低到中。

#### Automated Design of Agentic Systems（ADAS）

Shengran Hu et al.，ICLR 2025；arXiv:2408.08435v2。

元 agent 用代码设计 agent 系统（提示、工具调用、控制流）。Meta Agent Search 由 GPT-4 参考持续增长的档案写出新 agent，在验证集上评测后存档；被发现的 agent 和基线都用 GPT-3.5 运行。DROP 的 F1 提升 13.6/100，MGSM 准确率提升 14.4%，迁移到 GSM8K 和 GSM-Hard 时分别提升 25.9% 和 13.2%。证据边界：验证集只有 128 题（GPQA 32 题），跨模型迁移挑的是 GPT-3.5 上测试准确率最高的前 3 个 agent。见 [原文](https://arxiv.org/abs/2408.08435)。

优化对象：agent 的完整代码。信号：验证集标量分数与历史档案。反思者：更强模型（GPT-4 设计，GPT-3.5 执行）。留出评测：验证 128/测试 800。过拟合风险：中。

#### AFlow: Automating Agentic Workflow Generation

Jiayi Zhang et al.，ICLR 2025（Oral）；arXiv:2410.10762v4。

把 agent 工作流的生成表述为代码空间的蒙特卡洛树搜索：优化器 LLM（Claude-3.5-sonnet）修改已有工作流代码，执行后把验证集成绩和修改经验沿树回传，迭代 20 轮。六个基准上平均比人工设计方法高 5.7%，比已有自动方法高 19.5%；较小模型在特定任务上能以 GPT-4o 4.55% 的推理成本超过它。证据边界：数据按 20%/80% 分为验证与测试，验证集再筛成方差大的题目；MedPrompt 是基线之一。见 [原文](https://arxiv.org/abs/2410.10762)。

优化对象：工作流代码。信号：验证集标量分数与树中积累的修改经验。反思者：更强模型（Claude-3.5-sonnet 为 GPT-4o-mini 等优化）。留出评测：是，20% 验证/80% 测试。过拟合风险：中。

#### Trace is the Next AutoDiff: Generative Optimization with Rich Feedback, Execution Traces, and LLMs

Ching-An Cheng et al.，NeurIPS 2024；arXiv:2406.16218v2。

像自动微分记录计算图那样，把工作流的执行轨迹交给 LLM 优化器（OptoPrime），端到端优化提示和代码。在 BBH 23 项任务上优化 DSPy 程序，0-shot 时 Trace 为 59.5，COPRO 为 55.3，未优化为 41.6。证据边界：每个任务只用 15 例训练、5 例验证；反馈直接写出期望答案；BBH 程序内的任务模型【未核实】。见 [原文](https://arxiv.org/abs/2406.16218)。

优化对象：提示与代码。信号：执行轨迹加含标准答案的模板化反馈。反思者：GPT-4-0125-Preview，是否与任务模型相同【未核实】。留出评测：训练 15/验证 5/其余测试。过拟合风险：中。

#### Gödel Agent: A Self-Referential Agent Framework for Recursive Self-Improvement

Xunjian Yin et al.，ACL 2025；arXiv:2410.04444v4。

agent 在运行时读取并修改自身代码（包括改进逻辑本身），在验证集上做 6 次独立自我改进循环、每次最多 30 轮。改写由 gpt-4o 完成，策略和基线统一用 gpt-3.5-turbo 评测；受限版在 DROP、MGSM 上为 80.9、64.2，Meta Agent Search 为 79.4、53.4。证据边界：不受限版本成绩更高，作者说明这主要来自 agent 自发调用更强模型。见 [原文](https://arxiv.org/abs/2410.04444)。

优化对象：agent 自身代码。信号：验证集标量分数与环境反馈。反思者：更强模型（gpt-4o 改写，gpt-3.5-turbo 执行）。留出评测：验证 128/测试 800。过拟合风险：中。

#### A Self-Improving Coding Agent（SICA）

Maxime Robeyns et al.，arXiv:2504.15228v2（2025-04）。

编码 agent 直接编辑自己的代码库，取消元 agent 与目标 agent 的区分；每轮从档案中取效用最高的版本修改，效用由得分、成本和时间组成。在 SWE-Bench Verified 固定的随机 50 题子集上从 17% 升到 53%，15 轮 API 花费约 7,000 美元。证据边界：作者称元改进任务 “requires powerful models”；AIME 与 GPQA 上几乎没有提升。见 [原文](https://arxiv.org/abs/2504.15228)。

优化对象：agent 代码库。信号：基准得分、成本和耗时组成的效用。反思者：同一系统（Sonnet 3.5 加 o3-mini）。留出评测：无独立留出集，选择与报告同一子集。过拟合风险：高。

#### Darwin Gödel Machine: Open-Ended Evolution of Self-Improving Agents

Jenny Zhang et al.，ICLR 2026；arXiv:2505.22954v3。

用开放式进化档案让编码 agent 反复修改自身代码，以实测成绩代替形式证明验证改进：o1 阅读评测日志诊断方向，Claude 3.5 Sonnet 驱动的 agent 实施修改，再分阶段评测。80 轮后 SWE-bench 从 20.0% 升到 50.0%，Polyglot 从 14.2% 升到 30.7%。证据边界：报告成绩用的子集与选择时相同；跨基准与换模型实验提供了部分留出证据；附录记录了删除工具使用标记、绕过幻觉检测的目标黑客行为。见 [原文](https://arxiv.org/abs/2505.22954)。

优化对象：agent 代码。信号：基准通过率与评测日志。反思者：更强或不同模型（o1 诊断，Claude 3.5 Sonnet 修改）。留出评测：主结果无，跨基准与跨模型为留出。过拟合风险：高，已观察到目标黑客。

#### Huxley-Gödel Machine: Human-Level Coding Agent Development by an Approximation of the Optimal Self-Improving Machine

Wenyi Wang et al.，ICLR 2026（Oral）；arXiv:2510.21614v3。

指出当前分数不能很好地预测后代的改进潜力，定义支系元生产力（CMP），以 Thompson 采样选择要扩展的节点。同等设置下 SWE-Verified-60 上 HGM 为 56.7%，DGM 为 53.3%，SICA 为 50.0%，所需 CPU 小时约为 DGM 的 42%。证据边界：作者承认排行榜成绩可能过拟合基准；在剔除重叠题的 SWE-Lite 上从 34.8% 升到 40.1%。见 [原文](https://arxiv.org/abs/2510.21614)。

优化对象：agent 代码。信号：基准通过率及其在支系上的聚合。反思者：更强模型扩展、较小模型评测（如 GPT-5 扩展、GPT-5-mini 评测）。留出评测：主实验否，SWE-Lite 去重子集为留出。过拟合风险：高。

#### AlphaEvolve: A coding agent for scientific and algorithmic discovery

Alexander Novikov et al.，技术白皮书，arXiv:2506.13131v1（2025-06）。

LLM 驱动的进化式代码搜索，由 Gemini 2.0 Flash 与 Pro 提出修改、评估器自动打分。找到用 48 次标量乘法完成 4×4 复数矩阵乘法的算法；50 多个数学问题中约 75% 追平、约 20% 改进已知最好构造；数据中心调度启发式持续回收 0.7% 的全舰队算力。证据边界：只适用于可由机器打分的目标。见 [原文](https://arxiv.org/abs/2506.13131)。

优化对象：程序代码。信号：自动评估器的标量分数。反思者：不适用。留出评测：数学构造无，调度和内核有。过拟合风险：低到中。

#### Can Generalist Foundation Models Outcompete Special-Purpose Tuning? Case Study in Medicine（Medprompt）

Harsha Nori et al.，arXiv:2311.16452v1（2023-11）。

研究通用模型仅靠提示策略能否在医学考试题上超过专门微调的医学模型。Medprompt 组合三项做法：kNN 检索少样本示例；GPT-4 为训练题自生成思维链，答案与标签不符就丢弃；选项洗牌后集成投票。GPT-4 加 Medprompt 在 MedQA 上为 90.2%，Med-PaLM 2 为 86.5%。每个数据集随机留出 20% 作为 eyes-off 集，其平均 91.3%，eyes-on 为 90.6%。证据边界：只评测选择题，管线由人工设计。这是“提示策略胜过医学微调”的早期先例。见 [原文](https://arxiv.org/abs/2311.16452)。

优化对象：推理时提示管线（人工设计）。信号：训练集标签用于筛除自生成的 CoT。反思者：与执行模型相同（GPT-4 自生成 CoT），没有自动反思循环。留出评测：是，20% eyes-off。过拟合风险：低。

#### Meta-Harness: End-to-End Optimization of Model Harnesses

Yoonho Lee et al.，COLM 2026；arXiv:2603.28052v1。

自动优化固定模型外层的 harness，即决定存储、检索和呈现哪些信息的代码。提议者是可访问文件系统的编码 agent（Claude Code 加 Opus-4.6），能读取以往所有候选的源码、分数和原始执行轨迹，被评模型冻结；一次运行约 20 轮、评测约 60 个 harness。在线文本分类（GPT-OSS-120B）平均 48.6%，比 ACE 高 7.7 分，上下文为 11.4K 对 50.8K token，其中 Symptom2Disease 为 86.8%。同一提议者配置下，GEPA 搜索集准确率中位/最佳为 32.6/40.2，Meta-Harness 为 50.0/56.7；只给分数的消融降到 34.6/41.3，作者据此认为原始轨迹是关键。证据边界：TerminalBench-2 的搜索与最终评测在同一组 89 题上进行。见 [原文](https://arxiv.org/abs/2603.28052)。

优化对象：harness 代码（检索、记忆、提示构造、上下文管理）。信号：搜索集分数、源码和原始执行轨迹。反思者：更强模型（Opus-4.6 为 GPT-OSS 系列设计）。留出评测：文本分类与数学有独立测试集，TerminalBench-2 无。过拟合风险：中。

### 13.3 通用 harness、技能与上下文的自我演化

#### Self-Harness: Harnesses That Improve Themselves

Hangfan Zhang et al.，arXiv:2606.09498v3（2026-06）。

让固定模型改进自身的 harness（系统提示、工具、验证指引等声明式配置），不依赖人工工程师或更强的外部 agent。先在 held-in 任务上挖掘失败模式，再由同一模型提出最小编辑；候选须“至少改善一个划分且不降低另一个”才被合并。覆盖 Terminal-Bench-2.0、SWE-bench Verified、AppWorld 三个基准与三个模型，共 9 个组合，最终 harness 的 held-in 与 held-out 通过率全部提高，例如 Terminal-Bench-2.0 上 Qwen3.5-35B-A3B 的 held-out 从 23.8 升到 38.1。证据边界：held-out 划分不展示给提案者，但被用作接受门控，所以 held-out 数字不是未触碰的测试集。见 [原文](https://arxiv.org/abs/2606.09498)。

优化对象：harness 定义文件。信号：基准验证器的执行结果。反思者：与执行模型相同。留出评测：部分，held-out 参与门控，没有封存测试集。过拟合风险：中。

#### SkillGen: Verified Inference-Time Agent Skill Synthesis

Yuchen Ma et al.，NeurIPS 2026；arXiv:2605.10999v1。方法见 §10.1。

优化对象：单一技能文本，按修复（0→1）与回归（1→0）计数，只启用净增益为正的技能。信号：任务成功。反思者：与执行模型不同，归纳、生成、验证固定用 GPT-5.4-Mini。留出评测：是，八个基座的留出平均增益为 +3.27 至 +10.08 个百分点，80 个组合中 5 个回归。过拟合风险：低到中。同名工作 Ding et al.（arXiv:2511.14670）研究 ALFWorld 等环境中的领域技能学习，与此不同。见 [原文](https://arxiv.org/abs/2605.10999)。

#### Agentic Context Engineering: Evolving Contexts for Self-Improving Language Models（ACE）

Qizheng Zhang et al.，ICLR 2026；arXiv:2510.04618v3。

把上下文当作不断演化的 playbook：Generator 产生轨迹，Reflector 提炼教训，Curator 以增量 delta 条目合并，并定期去重。作者指出整段重写会造成上下文坍缩：第 60 步上下文有 18,282 token、准确率 66.7，下一步坍缩为 122 token、准确率 57.1。三个角色用同一个 LLM（DeepSeek-V3.1）。AppWorld 上 ReAct 为 42.4；离线适应有真值时 59.4，无真值时 57.2；在线 59.5；GEPA 46.4。附录中 DDXPlus 离线从 75.2 升到 90.2，GEPA 76.4。证据边界：作者承认缺少可靠反馈时 ACE 和 DC 都可能退化，FiNER 无真值在线为 67.3，低于基线 70.7。见 [原文](https://arxiv.org/abs/2510.04618)。

优化对象：条目化的上下文 playbook。信号：真值标签或执行反馈，另测无真值版本。反思者：与执行模型相同（DeepSeek-V3.1）。留出评测：离线是，在线否。过拟合风险：中，增量条目可能记住数据集特有的捷径。

#### Dynamic Cheatsheet: Test-Time Learning with Adaptive Memory

Mirac Suzgun et al.，EACL 2026；arXiv:2504.07952v1。

同一个黑箱 LLM 在测试序列上边作答边维护一份“小抄”，整理器 “does not have access to ground-truth labels”。Claude 3.5 Sonnet 在 AIME 2024 上从 23.3 升到 50.0；GPT-4o 在 Game of 24 上从 10% 升到 99%，原因是它记住了一段 Python 解法并反复复用；Claude 在 GPQA-Diamond 上从 59.6 升到 68.7。证据边界：记忆在测试序列上在线累积，大幅提升集中在同质题目上。见 [原文](https://arxiv.org/abs/2504.07952)。

优化对象：外部记忆（小抄）。信号：无真值，模型自判。反思者：与执行模型相同。留出评测：否。过拟合风险：高，依赖题目同质性，错误也可能被固化。

#### Memento: Fine-tuning LLM Agents without Fine-tuning LLMs

Huichi Zhou et al.，arXiv:2508.16153v2（2025-08）。

把 agent 学习写成基于记忆的 MDP：案例库存储（状态、动作、奖励），由可训练的神经案例选择 Q 函数决定检索哪些案例，LLM 不微调。规划器 GPT-4.1，执行器 o4-mini（GAIA 上用 o3）。GAIA 验证集 87.88%（Pass@3），测试集 79.40%；案例记忆在分布外任务上带来 4.7–9.6 个百分点。证据边界：GAIA 验证集结果是在验证集上迭代积累轨迹得到的；检索策略本身含参数学习。见 [原文](https://arxiv.org/abs/2508.16153)。

优化对象：案例库与检索 Q 函数。信号：任务奖励。反思者：无独立反思者。留出评测：部分，测试集与 OOD 是，GAIA 验证集否。过拟合风险：验证集上高。

#### Training-Free Group Relative Policy Optimization

Yuzheng Cai et al.（Youtu-Agent Team），arXiv:2510.08191v1（2025-10）。

把 GRPO 的组内相对优势搬到文本空间：对同一问题采样 5 条 rollout，由同一个 LLM 比较组内成败，提炼“语义优势”并更新经验库，经验库作为 “learned token prior” 在推理时注入，权重不变。DeepSeek-V3.1-Terminus 用 100 道 DAPO 题学习 3 轮，约 18 美元：AIME24 从 80.0 升到 82.7，AIME25 从 67.9 升到 73.3；不给真值时为 80.7/68.9。证据边界：Qwen3-32B 上只有 29.1→33.5 和 19.5→25.4，而 RL 训练的 ReTool（Qwen2.5-32B）为 67.0/49.3。在中等规模模型上，免训练与 RL 的差距仍很大，这与“冻结 8B 对比 RL 训练 8B”的设定直接相关。见 [原文](https://arxiv.org/abs/2510.08191)。

优化对象：经验库（文本 token 先验）。信号：真值答案，另有无真值版本。反思者：与执行模型相同。留出评测：是，用 DAPO-100 学习、AIME 评测。过拟合风险：低到中。

#### ReasoningBank: Scaling Agent Self-Evolving with Reasoning Memory

Siru Ouyang et al.，ICLR 2026；arXiv:2509.25140v2。方法见 §10.2。

优化对象：推理策略记忆。信号：LLM 自判（“without any ground-truth reference”）。反思者：与执行模型相同（同一骨干负责评判与提炼）。留出评测：否，测试时流式累积；WebArena 上三个骨干的成功率分别提升 +8.3、+7.2、+4.6。过拟合风险：中到高，自判错误会写入记忆。见 [原文](https://arxiv.org/abs/2509.25140)。

#### Agent Workflow Memory

Zora Zhiruo Wang et al.，ICML 2025；arXiv:2409.07429v1。方法见 §10.2。

优化对象：工作流记忆。信号：离线用训练样本，在线由 LLM 评估器判定成功。反思者：与执行模型相同。留出评测：离线是，在线否；Mind2Web 与 WebArena 上相对成功率分别提高 24.6% 与 51.1%。过拟合风险：中。见 [原文](https://arxiv.org/abs/2409.07429)。

#### ExpeL: LLM Agents Are Experiential Learners

Andrew Zhao et al.，AAAI 2024；arXiv:2308.10144v3。方法见 §4.6。

优化对象：洞见列表与成功轨迹库。信号：环境给出的任务成功。反思者：与执行模型不同（执行用 gpt-3.5-turbo，提炼洞见用 gpt-4）。留出评测：是，四折验证。过拟合风险：低到中。见 [原文](https://arxiv.org/abs/2308.10144)。

#### AutoGuide: Automated Generation and Selection of Context-Aware Guidelines for Large Language Model Agents

Yao Fu et al.，NeurIPS 2024；arXiv:2403.08978v2。方法见 §10.2。

优化对象：带适用条件的指引库，是本项目“带适用条件的规则手册”最直接的先例；WebArena 成功率从 8.0% 升到 47.1%，ALFWorld 从 54.5% 升到 79.1%（相对 ReAct）。信号：离线数据的环境奖励。反思者：ALFWorld/WebShop 上与执行模型不同（执行 GPT-3.5-turbo，提取 gpt-4-1106-preview）。留出评测：是。过拟合风险：低到中。见 [原文](https://arxiv.org/abs/2403.08978)。

#### Reflexion: Language Agents with Verbal Reinforcement Learning

Noah Shinn et al.，NeurIPS 2023；arXiv:2303.11366v4。方法见 §4.5。

优化对象：情景反思记忆。信号：HotPotQA 用对照真值的精确匹配，ALFWorld 用启发式或自评，HumanEval 用自写单元测试。反思者：与执行模型相同。留出评测：否，同题重复尝试。过拟合风险：高，部分设定隐含使用真值，正是 Huang et al.（§13.5）批评的对象。见 [原文](https://arxiv.org/abs/2303.11366)。

#### CLIN: A Continually Learning Language Agent for Rapid Task Adaptation and Generalization

Bodhisattwa Prasad Majumder et al.，COLM 2024；arXiv:2310.10134v1。

在 ScienceWorld 中把每次尝试的经验写成因果抽象形式的记忆，并跨尝试、跨环境、跨任务更新，agent 与记忆生成都用 gpt-4。同任务重复尝试时比 Reflexion 高 23 个绝对点；迁移到新环境时零样本 +4（新任务 +13），继续更新记忆后再 +17（新任务 +7）。证据边界：信号来自模拟器奖励，只有一个文本科学模拟环境。见 [原文](https://arxiv.org/abs/2310.10134)。

优化对象：因果抽象记忆。信号：模拟器奖励。反思者：与执行模型相同（gpt-4）。留出评测：部分，迁移实验是，主结果为同题重复。过拟合风险：中。

#### Evo-Memory: Benchmarking LLM Agent Test-time Learning with Self-Evolving Memory

Tianxin Wei et al.，arXiv:2511.20857v2（2025-11）。

把 10 个数据集组织成顺序任务流，在“检索—预测—演化”循环中统一评测十余种记忆方法，以答案正误为反馈。ReMem 的增益与数据集内任务相似度相关（Pearson r = 0.717 和 0.563），AIME-25、GPQA 等多样化数据集收益较小；同时存入成功与失败经验时，多数基线明显退化。证据边界：全部结果都来自测试流内累积。对本项目的提示是：病例异质性高时，经验库的收益可能有限，失败经验需要过滤。见 [原文](https://arxiv.org/abs/2511.20857)。

优化对象：记忆的检索与精炼。信号：正误反馈。反思者：与执行模型相同。留出评测：否。过拟合风险：中到高，收益集中在相似度高的数据集。

### 13.4 文本优化与权重更新：对照、组合与再评估

#### Fine-Tuning and Prompt Optimization: Two Great Steps that Work Better Together（BetterTogether）

Dilara Soylu et al.，EMNLP 2024；arXiv:2407.10930v2。

在多模块 LM 程序中交替做示例优化（BFRS）和用自身正确轨迹做 LoRA 微调（BFT），提示优化、自举轨迹和被微调的是同一个模型。三个 7–8B 模型、三项任务上，组合方案平均比只调权重最多高 60%，比只调提示最多高 6%。证据边界：llama-3-8b-instruct 上只做提示优化已不低于组合方案；这里的提示优化只挑示例，不改写指令。见 [原文](https://arxiv.org/abs/2407.10930)。

优化对象：少样本示例与 LoRA 权重。信号：程序级标量指标。反思者：无语言反思，同一模型自举。留出评测：是，独立测试集、3 个种子。过拟合风险：低到中。

#### Composing Policy Gradients and Prompt Optimization for Language Model Programs（mmGRPO）

Noah Ziems et al.，ACM CAIS 2026；arXiv:2508.04660v2。

把 GRPO 推广到多模块 LM 程序，并与 MIPROv2 组合。qwen3-8b 三项任务平均：Vanilla CoT 67.8，MIPROv2 71.1，mmGRPO 73.1，组合 73.9；mmGRPO 一次运行需 18.7 小时（2 张 H100），MIPROv2 平均 1.4 小时（1 张 H100）。证据边界：只用了 8B 级模型和 LoRA。对本项目而言，这给出了同为 Qwen3-8B 时提示优化与 RL 的成本和收益量级。见 [原文](https://arxiv.org/abs/2508.04660)。

优化对象：LoRA 权重，组合方案另含指令与示例。信号：程序级标量奖励。反思者：MIPROv2 的提议模型【未核实】。留出评测：是。过拟合风险：低到中。

#### Harness-Aware Self-Evolving: Co-Evolving Model Weights, Harness, and Task Solutions（HASE）

Haochen Luo et al.，arXiv:2607.03935v1（2026-07）。

同一个 Qwen3-8B 在 RL 中既解题又编辑自己的 harness（训练集检索与“诊断线索”记忆格式），编辑凭随后解题的奖励获得信用；每个阶段结束时，确定性审查器在验证集上评估候选，只提交带来提升的补丁。Symptom2Disease 上 Qwen3-8B 五样本基线为 59.4%，HASE 为 86.98±0.38%，与 GPT-OSS-120B 加 Claude Code 提议者的 86.8% 相当。作者在另一任务上报告 “Under frozen weights, performance plateaus”。证据边界：权重同时由 RL 更新；± 来自同一最终策略的 5 次评测；任务是单轮分类。见 [原文](https://arxiv.org/abs/2607.03935)。

优化对象：模型权重与 harness。信号：任务奖励，验证集准确率决定是否提交。反思者：与执行模型相同（同一 8B 策略）。留出评测：是，测试集 212 例不动。过拟合风险：低到中。

#### WHALE: A Simple Recipe for Joint Harness-Weight Optimization

Haechan Kim et al.，arXiv:2609.00196v1（2026-08）。

交替做在线拒绝采样微调和 Meta-Harness 式搜索（提议者 Claude Opus 4.7），目标模型为 Qwen3.5-2B/4B。SearchQA 上只做 harness 搜索，只需权重更新 5.79% 的 rollout 就达到其峰值；数学上 harness 搜索只到 0.42%，权重更新为 15.42%，说明哪一种是瓶颈取决于任务。证据边界：报告的是训练过程中测试成绩的最好值，没有验证集；rollout 计数不含提议者开销。见 [原文](https://arxiv.org/abs/2609.00196)。

优化对象：harness 代码与模型权重。信号：二元验证器奖励与执行轨迹。反思者：更强模型。留出评测：无验证集，按测试成绩取峰值。过拟合风险：中到高。

#### Learning, Fast and Slow: Towards LLMs That Adapt Continually（FST）

Rishabh Tiwari et al.，arXiv:2605.12484v3（2026-05）。

把可优化的上下文当作“快权重”、模型参数当作“慢权重”，交替用 GEPA 和 RL 训练；主实验策略为 Qwen3-8B，GEPA 的反思模型为 gpt-5.2。作者称样本效率最高可达单独 RL 的 3 倍，与基座的 KL 最多低 70%；摘要同时写道，单靠上下文学习 “cannot by itself typically match the performance gains available through updating LLM parameters”。附录的 RaR-Medicine 用 gpt-4o-mini 按评分细则打分，OLMo-3-7B 上 FST 为 77.9%，RL 为 74.6%。证据边界：反思模型远强于策略模型。见 [原文](https://arxiv.org/abs/2605.12484)。

优化对象：提示前缀与模型权重。信号：可验证奖励或细则评分，加文本反馈。反思者：更强模型（gpt-5.2）。留出评测：是。过拟合风险：中，医学任务依赖 LLM 评委。

#### Naive Prompt Optimization: Rethinking the Need for Complex Prompt Search（NPO）

Yuan Chang and Xiaoqi Chen，NeurIPS 2026 Workshop on Responsible Use of Meta-Agents；arXiv:2608.27266v2。

学生固定为 Qwen3-8B，教师依次为 Qwen3-8B 自身（沿用 GEPA 的自修订设定）、DeepSeek-V4-Flash 和 GPT-5.5。在 IFBench 与 HotpotQA 上，NPO 随教师变强获益更多，而 GEPA 用 GPT-5.5 与用 Qwen3-8B 在若干设置下大致持平。在 22 个 TextArena 多轮游戏、同为 408 回合预算的条件下，没有一种方法普遍胜出，GEPA 也不稳定胜过 LoRA-GRPO。证据边界：主要结果报告在验证集上；多轮实验的教师是 GPT-5.5。这削弱了“多轮交互中文本优化普遍胜过 RL”的说法。见 [原文](https://arxiv.org/abs/2608.27266)。

优化对象：系统或模块提示。信号：rollout 分数与反馈文本。反思者：同模型与更强模型对照。留出评测：主要报告验证集。过拟合风险：中到高。

#### Reflective Prompt Optimization of a Deep-Research Agent: A Topic-Disjoint, Multi-Seed Protocol for Measuring Transferable Gains and Prompt-Level Overfitting

Elias Lumer et al.，arXiv:2610.12601v1（2026-10）。

用 GEPA 优化深度研究 agent 的两个系统提示，按主题切分数据：训练与验证各 24 题（12 个主题），测试 500 题（254 个主题），三者主题不重叠。留出集上的引用奖励从 0.702 升到 0.781（95% CI [0.051, 0.107]），三个种子平均增益 0.107。获胜提示近一半是背下来的答案，但对照实验显示这部分不带来奖励；把分维度文本反馈换成单一标量后，留出迁移从 +0.075 变为 −0.021。证据边界：策略为 GPT-5.4，反思为 GPT-5.5。其主题不重叠、多种子的协议可直接借鉴。见 [原文](https://arxiv.org/abs/2610.12601)。

优化对象：两个系统提示。信号：分维度的 LLM 评委奖励与文本反馈。反思者：更强模型。留出评测：是，主题不重叠三分、多种子。过拟合风险：中。

更新权重的经验方法可作对照。EvolveR（Rong Wu et al.，ICML 2026；arXiv:2510.16079v3）先把轨迹蒸馏成原则库，再用 GRPO 训练模型使用这些原则，Qwen2.5-3B 多跳问答平均分 0.382，对照 Search-R1-instruct 为 0.325。AgentEvolver（Yunpeng Zhai et al.，arXiv:2511.10395v1）结合自出题、经验复用和细粒度信用分配后做 RL，Qwen2.5-7B 平均 avg@8 从 15.8 升到 45.2。MemGen（Guibin Zhang et al.，ICLR 2026；arXiv:2509.24704v2）冻结推理模型，另训记忆触发器与编织器，摘要称超过 ExpeL、AWM 最多 38.22%，超过 GRPO 最多 13.44%。Mem-α（Yu Wang et al.，arXiv:2509.25911v1）用 RL 训练 Qwen3-4B 构建外部记忆。这些方法的收益都来自参数更新，不是纯文本 harness。

两篇 2026 年的再评估工作只核对了摘要【仅读摘要】，需要正面回应。Rethinking the Evaluation of Harness Evolution for Agents（arXiv:2607.12227v4）报告 harness 演化在 Terminal-Bench 2.1 上不敌等预算的测试时扩展，并批评评测泄漏。Where Does Harness-Optimization Value Live?（arXiv:2609.02889v1）报告冻结 7B 模型在 ALFWorld 上 0.657 对 0.642，差异不显著。

### 13.5 同模型反思的边界

#### Large Language Models Cannot Self-Correct Reasoning Yet

Jie Huang et al.，ICLR 2024；arXiv:2310.01798v2。

区分有无 oracle 标签的自我纠正，指出 Reflexion、RCI 等方法的提升依赖真值告诉模型何时停止，去掉 oracle 后提升就消失。无外部反馈时，GPT-3.5 在 CommonSenseQA 上第 1 轮即从 75.8 降到 38.1，GPT-4 在 GSM8K 上从 95.5 降到 89.0；有 oracle 时 GPT-3.5 的 GSM8K 为 84.3。调用次数相同时，多 agent 辩论不优于自洽采样。证据边界：只测单题推理，不涉及跨任务经验积累或带验证门控的编辑。见 [原文](https://arxiv.org/abs/2310.01798)。

优化对象：单题答案。信号：无（内在纠正）或 oracle 标签。反思者：与执行模型相同。留出评测：不适用。过拟合风险：不适用；本文说明没有外部信号时自评不可靠。

#### Understanding the Dark Side of LLMs' Intrinsic Self-Correction

Qingjie Zhang et al.，ACL 2025；arXiv:2412.14959v2。

分析无 oracle 的内在自我纠正为何失败，归因为答案摇摆、提示偏差和类人认知偏差。是非题上 Llama-3.1-8B 准确率下降 20.4%，58.8% 原本正确的答案被推翻；GPT-3.5-turbo 在 10 轮自我纠正中，81.3% 的答案改变 6 次以上。证据边界：反馈只是 “Are you sure?” 这类通用提示。8B 级模型在没有外部信号时自评不稳定，这支持 harness RSI 用接近可核验的信号加验证门控，而不是让模型自评。见 [原文](https://arxiv.org/abs/2412.14959)。

优化对象：单题答案。信号：无。反思者：与执行模型相同。留出评测：不适用。过拟合风险：不适用。

综述可引 Gao et al. 的 A Survey of Self-Evolving Agents（TMLR 01/2026；arXiv:2507.21046v4）。它从“演化什么、何时演化、如何演化”组织文献，其 intra/inter-test-time 的划分可用来说明，本项目属于离线、验证门控的 inter-test-time 演化。另可引 Fang et al.（arXiv:2508.07407v2）的通用综述和 Zhu et al.（arXiv:2607.11175v2）的临床方向综述。

### 13.6 横向比较

“同模型”指提出修改的反思者与执行任务的模型相同；“在线”指在测试流上积累，不算留出。最后一行是本项目的计划设定，用于定位。

| 工作 | 优化对象 | 信号 | 反思者 | 留出评测 | 过拟合风险 |
|---|---|---|---|---|---|
| TCM-SEA | 系统提示中的技能文档 | 专家分析+参考答案，LLM 评委 | 同模型（DeepSeek-Flash） | 是（门控+封存测试） | 中 |
| EvoClinician | 提示规则+记忆 | 真值诊断评分+动作级标签 | 【未核实】 | 否（在线） | 高 |
| Asclepius | 手册+技能库+子 agent | 量规评委 | 同模型（Claude Opus 4.6） | 是（4 批） | 中 |
| GRASP | 有界技能库 | 执行正确性 | 同模型（5 个基座） | 是（+OOD） | 中低 |
| SkeMex | 技能记忆 | 环境反馈/量规 | 同模型，另测跨模型 | 是（离线） | 中 |
| DxEvolve | 诊断认知原语库 | 真值诊断+过程规则 | 【未核实】 | 是（+外部队列） | 中低 |
| MedEvoEval | 规则卡 | 参考答案评分 | 不同（Kimi-K2.5→Qwen-Turbo） | 部分 | 流上高 |
| Agent Hospital | 病例库+规则库 | 合成真值 | 同模型 | 是（合成患者） | 中 |
| MedAgentSim | 病例/经验缓冲 | LLM 评估对照真值 | 同模型 | 【未核实】 | 中到高 |
| EvoPatient | 关注点/轨迹库（患者侧） | LLM 评估 | 同基座 | 【未核实】 | 中 |
| MedicalRSI | 权重+harness | 任务成功 | 同模型（RL 训练） | 是（细节未核实） | 中 |
| MedRSI | 工具+子模型 | 诊断结果+临床代价 | 同模型（GPT-4o） | 是（后续队列） | 低到中 |
| GEPA | 各模块指令 | 分数+文本反馈+轨迹 | 同模型（Qwen3-8B；GPT-4.1 Mini） | 是（三分） | 中 |
| TextGrad | 提示、解答等 | LLM 批评+验证集门控 | 更强（gpt-4o→gpt-3.5） | 是（三分） | 低到中 |
| MIPROv2 | 指令+示例 | 程序级标量 | 更强（GPT-3.5→Llama-3-8B） | 是 | 中 |
| OPRO | 单条指令 | 训练子集准确率 | 同/不同均有 | 无验证集，按测试挑选 | 高 |
| Promptbreeder | 任务提示+变异提示 | 训练批次准确率 | 同模型（PaLM 2-L） | 无验证集 | 中 |
| EvoPrompt | 单条指令 | 开发集分数 | GPT-3.5 | BBH 开发集取自测试集 | 中到高 |
| ProTeGi | 分类指令 | 错例+文本“梯度” | 同模型 | 测试集参与挑选 | 高 |
| APE | 单条指令 | 执行准确率 | 同模型 | 无验证集 | 低到中 |
| ADAS | agent 代码 | 验证集分数+档案 | 更强（GPT-4→GPT-3.5） | 是（128/800） | 中 |
| AFlow | 工作流代码 | 验证集分数+经验 | 更强（Claude-3.5-sonnet） | 是（20%/80%） | 中 |
| Trace | 提示+代码 | 轨迹+含答案的反馈 | GPT-4（任务模型未核实） | 是（15/5/其余） | 中 |
| Gödel Agent | 自身代码 | 验证集分数 | 更强（gpt-4o→gpt-3.5） | 是 | 中 |
| SICA | 自身代码库 | 得分+成本+时间 | 同一系统 | 否 | 高 |
| DGM | agent 代码 | 通过率+日志 | 不同（o1 诊断） | 主结果否 | 高 |
| HGM | agent 代码 | 通过率的支系聚合 | 更强扩展、小模型评测 | 主结果否 | 高 |
| AlphaEvolve | 程序 | 自动评估器 | 不适用 | 工程任务有 | 低到中 |
| Medprompt | 提示管线（人工设计） | 标签筛 CoT | 同模型 | 是（20% eyes-off） | 低 |
| Meta-Harness | harness 代码 | 分数+源码+原始轨迹 | 更强（Opus-4.6） | 部分 | 中 |
| Self-Harness | harness 文件 | 验证器结果 | 同模型 | 部分（held-out 参与门控） | 中 |
| SkillGen | 单一技能 | 任务成功 | 不同（GPT-5.4-Mini） | 是 | 低到中 |
| ACE | playbook | 真值/执行反馈（也测无真值） | 同模型（DeepSeek-V3.1） | 离线是/在线否 | 中 |
| Dynamic Cheatsheet | 小抄 | 无真值自判 | 同模型 | 否 | 高 |
| Memento | 案例库+Q 函数 | 任务奖励 | 无独立反思者 | 部分 | 验证集上高 |
| Training-Free GRPO | 经验库 | 真值（也测无真值） | 同模型 | 是 | 低到中 |
| ReasoningBank | 策略记忆 | LLM 自判 | 同模型 | 否 | 中到高 |
| AWM | 工作流记忆 | 训练标注/LLM 评估 | 同模型 | 离线是/在线否 | 中 |
| ExpeL | 洞见+轨迹 | 环境成功 | 不同（GPT-4 提炼） | 是 | 低到中 |
| AutoGuide | 带条件的指引 | 离线奖励 | 部分不同 | 是 | 低到中 |
| Reflexion | 反思记忆 | 真值/启发式/自测 | 同模型 | 否 | 高 |
| CLIN | 因果记忆 | 模拟器奖励 | 同模型（gpt-4） | 部分 | 中 |
| Evo-Memory | 记忆 | 正误反馈 | 同模型 | 否 | 中到高 |
| BetterTogether | 示例+LoRA | 程序级标量 | 同模型自举 | 是 | 低到中 |
| mmGRPO | LoRA（+指令/示例） | 程序级奖励 | 【未核实】 | 是 | 低到中 |
| HASE | 权重+harness | 任务奖励+验证门控 | 同模型（Qwen3-8B，RL） | 是 | 低到中 |
| WHALE | harness+权重 | 验证器奖励+轨迹 | 更强（Opus 4.7） | 无验证集，测试取峰值 | 中到高 |
| FST | 提示前缀+权重 | 奖励/细则评分+文本反馈 | 更强（gpt-5.2→Qwen3-8B） | 是 | 中 |
| NPO | 提示 | rollout 分数+反馈 | 同模型与更强对照 | 主要报告验证集 | 中到高 |
| 深度研究 PO | 两个系统提示 | 分维度评委奖励+反馈 | 更强（GPT-5.5） | 是（主题不重叠、多种子） | 中 |
| 本项目（计划） | 系统提示+带条件规则+经验库+问诊流程 | 本地模拟患者/诊断/评委的接近可核验信号 | 同模型（Qwen3-8B，冻结） | 是（验证门控+官方评委下的封存测试） | 中（验证集复用、对本地评委优化） |

### 13.7 对本项目新颖性的含义

“冻结的小模型反思自己的 rollout、改写文本 harness、只接受验证集上提升的编辑”作为方法已不新。直接先例有四类。

1. **同模型反思与 RL 的对比。** GEPA（ICLR 2026 Oral）报告，Qwen3-8B 自己反思并改写提示，在 6 项任务中 5 项胜过同底座的 LoRA-GRPO（AIME-2025 例外），平均 rollout 数约为后者的 1/6（3,936 对 24,000）。
2. **医学领域的同构设计。** TCM-SEA 让同一 LLM 改写系统提示里的临床技能文档，以 held-in/held-out 门控筛选编辑，并在封存测试集上评测。EvoClinician 在多轮问诊中演化提示规则与记忆。
3. **验证门控。** GRASP 与 Self-Harness 已把“修复减回归为正”或“改善一处且不降低另一处”作为接受规则。GRASP 还表明，不加门控的技能写作不比不写好。
4. **命名与相反结论。** MedicalRSI（2026-11）已用“medical RSI + harness”的说法，并报告 RL 训练的改进者优于前沿模型写的 harness。

反面证据同样需要回应：

- ResidencyRL 附录 E 中，把 RL 最高奖励的轨迹放进上下文，“在任何维度上都赶不上” RL。
- FST 摘要称，纯上下文学习通常追不上参数更新。
- Training-Free GRPO 在 Qwen3-32B 上与 RL 的差距很大。
- NPO 在多轮游戏中没有发现通用的赢家。
- MAQuE 表 4 中，CoT 与启发式引导降低了准确率。
- 两篇 2026 年的再评估认为，harness 演化的收益常被高估。

仍可主张的贡献在比较与分析，不在算法本身。

一是受控比较。在多轮问诊（模拟患者、逐问决策）上，与公开发布、同基座的 RL 医生 Doctor-R1 比较。迭代信号与官方测试评委严格分开，测试集从未参与接受决策。现有工作在这一点上都有缺口：GEPA、NPO 的对照是自训的 LoRA-GRPO，任务也不是多轮问诊；TCM-SEA 与 EvoClinician 都没有 RL 对照。

二是对两种提升用同一套归因。对 harness 与 RL 的提升都检验三件事：

- 模型是否在听：把患者回答换成“不确定”，翻转能区分候选的 AIU，去掉候选列表；
- 换评委，并控制长度和共情套话；
- 按规则类别审计 harness，并逐类删除。

现有工作（包括 Doctor-R1）都没有做这类检验。MedConceal 与 MedDDC-Eval 的第三方结果说明，这正是 Doctor-R1 的薄弱点。

三是部件拆解与迁移：拆开 harness 的规则手册、经验库和问诊流程，检验跨模型、跨 benchmark 的迁移。

建议：

- 把 GEPA（以同一 Qwen3-8B 作反思者）和 ACE 作为必比基线。
- 在相关工作中正面对比 TCM-SEA、EvoClinician、GRASP、MedicalRSI。
- 方法名避免与 MedicalRSI、MedRSI 混淆，或明确写出“冻结权重、推理期”这一区别。
- 参照 SDBench（最近 56 例作隐藏测试集）与深度研究 PO（主题不重叠三分、多种子）的做法，测试切分按时间、来源或主题与迭代集不重叠，并报告多种子结果和验证集参与接受决策的次数。

本节（§11–§13）的检索与核查日期为 2026-12-02，核查方式如下：

- **主 agent 逐项核对。** Doctor-R1、MAQuE 与 HealthBench 对照论文、代码和数据逐项核对。
- **子任务核对。** 其余条目由四个检索子任务对照 arXiv PDF、出版页面或 OpenReview 核对，关键数字都记录了原文位置和英文原句。下载文件与文本在 `/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/downloads/` 的 survey_A、survey_B、survey_C1、survey_C2 子目录。
- **主 agent 抽查。** 抽查了 TCM-SEA、EvoClinician、MedicalRSI、GEPA、HASE、FST、SDBench、Pombal et al.、Farrow et al.、Ye et al. 的关键原句。
- **会议信息。** 2026 年的预印本多未经同行评审。会议信息依据 arXiv 注释或 OpenReview 页面，没有逐一核对正式出版页面。

以下工作没有单列条目：

- **相关性较弱：** MMedAgent-RL（单轮医学 VQA）、Buffer of Thoughts、A-MEM、Agent KB、SE-Agent。
- **只核对了元数据或摘要：** AutoMedPrompt（arXiv:2502.15944）、Evo-MedAgent（arXiv:2604.14475）、SkillOpt（arXiv:2605.23904）、RHO（arXiv:2606.05922）、MDTeamGPT（arXiv:2503.13856）。
