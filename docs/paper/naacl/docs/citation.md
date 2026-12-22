# DoctorRSI 参考文献

## 一、Learning from Verified Model Outputs（§2.1）

**1. STaR: Bootstrapping Reasoning With Reasoning**（`zelikman2022star`）
- 简介：让模型为问题生成推理过程，只保留推出正确答案的推理并在其上微调，再用微调后的模型重新生成，反复迭代；对答错的问题还可以给出答案作提示，让模型补写推理。
- 引用原因：在模型自己生成、经答案验证的输出上训练，是 DoctorRSI“采集—按病例键筛选—SFT”循环的直接前身。（§2.1）

**2. Beyond Human Data: Scaling Self-Training for Problem-Solving with Language Models**（`singh2024selftraining`）
- 简介：提出 ReST^EM，按期望最大化的思路交替进行两步：采样大量解答并用二值验证反馈过滤，再在保留的解答上微调；在数学和代码任务上，模型自生成数据的效果可超过人类数据。
- 引用原因：与 STaR 一起代表“采样、验证、过滤、微调”的自训练家族，DoctorRSI 的逐轮重新采集属于这一类；正文据此指出问诊中问对问题即可得高奖励，需要成对病例才能检验答案是否被使用。（§2.1）

## 二、Experience Abstraction and Skill Induction（§2.2）

**3. AutoGuide: Automated Generation and Selection of Context-Aware Guidelines for Large Language Model Agents**（`NEURIPS2024_d8efbb5d`）
- 简介：从离线交互经验中自动抽取“在何种情境下应如何做”的条件化指导原则，测试时根据当前上下文检索并选择相关原则提供给 agent。
- 引用原因：代表把自然语言经验抽象成可复用指导的方法，对应 DoctorRSI 中显式编写的问诊提示 $P_{\mathrm{card}}$。（§2.2）

**4. Turning Conversations into Workflows: A Framework to Extract and Evaluate Dialog Workflows for Service AI Agents**（`choubey-etal-2025-turning`）
- 简介：从历史客服对话中抽取服务流程（workflow），并通过模拟客户与 agent 的交互评估抽取出的流程是否有用。
- 引用原因：代表对话领域中从历史对话归纳可复用流程，并在模拟交互中评估。（§2.2）

**5. METRO: Towards Strategy Induction from Expert Dialogue Transcripts for Non-collaborative Dialogues**（`yang-etal-2026-metro`）
- 简介：面向谈判、说服等非合作对话，从专家对话记录中归纳策略动作及其规划结构。
- 引用原因：代表从专家示范中归纳对话策略。（§2.2）

**6. PRINCIPLES: Synthetic Strategy Memory for Proactive Dialogue Agents**（`kim-etal-2025-principles`）
- 简介：通过合成的自我博弈对话构建策略记忆（principles），供主动型对话 agent 在推理时检索使用。
- 引用原因：代表用合成自我博弈而不是人类示范构建策略知识，与 DoctorRSI 只用模拟病例反馈的设定相关。（§2.2）

## 三、Skill-augmented Learning and Agent Behavior（§2.3）

**7. SKT: Skill-Use Training at Scale via Verified Synthetic Data Generation**（`tan2026sktskillusetrainingscale`）
- 简介：大规模合成使用技能的任务与轨迹，经过验证后用于监督微调，评测时外部技能文档仍然可用。
- 引用原因：代表用技能构造经验证的训练数据，对照 DoctorRSI 只在采集时使用问诊提示、评测时去掉提示的设计。（§2.3）

**8. SkillRL: Evolving Agents via Recursive Skill-Augmented Reinforcement Learning**（`xia2026skillrlevolvingagentsrecursive`）
- 简介：从 agent 的交互经验中发现技能并组成技能库，在强化学习过程中递归地演化技能库与策略。
- 引用原因：代表把技能发现与强化学习结合的方法。（§2.3）

**9. Skill-to-LoRA: From Using Skills to Learning Behaviors for Token-Efficient LLM Agents**（`zhang2026skilltolorausingskillslearning`）
- 简介：在借助技能文档生成的示范上训练技能专属的 LoRA adapter，推理时用对应 adapter 代替完整的技能文本，以节省 token。
- 引用原因：与 DoctorRSI 最接近的思路：把提示引出的行为训练进参数，再检验去掉提示后行为是否保留。（§2.3）

## 四、Strategy-grounded Therapeutic Dialogue（§2.4）

**10. Rethinking the Alignment of Psychotherapy Dialogue Generation with Motivational Interviewing Strategies**（`sun-etal-2025-rethinking`）
- 简介：先让 LLM 预测动机式访谈（MI）策略，再以预测的策略为条件生成心理治疗对话回复，以提高回复与 MI 策略的一致性。
- 引用原因：代表把对话上下文与治疗策略显式关联的工作。（§2.4）

**11. CAMI: A Counselor Agent Supporting Motivational Interviewing through State Inference and Topic Exploration**（`yang-etal-2025-cami`）
- 简介：一个支持动机式访谈的咨询师 agent，把来访者状态推断、话题探索和回复生成串联起来。
- 引用原因：同上，代表策略驱动的治疗性对话系统；正文据此说明 DoctorRSI 只操纵一条患者事实来隔离局部适应。（§2.4）

## 五、Evaluation of Mental-health Dialogue Systems（§2.5）

**12. Appendix C: Cognitive Therapy Rating Scale**（`beck2011ctrs`，收录于 *Cognitive Behavior Therapy: Basics and Beyond*，第 2 版）
- 简介：认知治疗评定量表，用行为锚定的条目分别评价治疗师的一般治疗技能与概念化、策略选择和技术实施。
- 引用原因：说明评估专业对话需要区分策略选择是否恰当与执行是否熟练；早期自由问诊研究的量表借鉴这一原则，但不声称等同于临床认证。（§2.5）

**13. When Can We Trust LLMs in Mental Health? Large-Scale Benchmarks for Reliable LLM Evaluation**（`badawi-etal-2026-trust`）
- 简介：构建心理健康对话的大规模评测基准，检验自动（LLM）评估与专家判断之间的一致性。
- 引用原因：说明心理健康对话的自动评估需要按维度校准，对应本文主指标不用学习型评审、英文回复分只作探索性报告的做法。（§2.5）

**14. MHSafeEval: Role-Aware Interaction-Level Evaluation of Mental Health Safety in Large Language Models**（`lee-etal-2026-mhsafeeval`）
- 简介：在多轮交互层面、区分角色地评估 LLM 在心理健康场景中的安全性，因为风险会跨轮次累积。
- 引用原因：代表交互层面的评估，对应 DoctorRSI 评估医生在三轮问诊中如何引出并使用信息。（§2.5）

**15. Interactive Evaluation for Medical LLMs via Task-oriented Dialogue System**（`liu-etal-2025-interactive`）
- 简介：用任务型对话系统对医疗 LLM 做交互式评测，衡量多轮问诊中的主动提问和最终诊断。
- 引用原因：代表已有的交互式诊断基准，它们衡量提问与诊断结果，但不检验同一动作的事实改变后解释是否改变。（§2.5）

**16. Strong Reasoning Isn't Enough: Evaluating Evidence Elicitation in Interactive Diagnosis**（`long-wei-2026-strong`）
- 简介：提出 EviMed，在交互式诊断中衡量模型对单条证据的引出与覆盖，指出推理能力强不等于会引出证据。
- 引用原因：代表证据覆盖类评估；正文据此说明成对结果能识别覆盖率检测不到的失败：问了两个相关问题，却给两位患者同样的解释。（§2.5）

## 六、模型、工具与基线（§3.5、§4.4、§5.1）

**17. gpt-oss-120b & gpt-oss-20b Model Card**（`openai2025gptoss`）
- 简介：OpenAI 发布的开放权重推理模型 gpt-oss-120b 与 gpt-oss-20b 的模型卡。
- 引用原因：冻结的 gpt-oss-20b 是本文的英文回复阅读器（训练阅读器和评测阅读器），也作为 “gpt-oss-20b doctor” 参照。（§3.5）

**18. LoRA: Low-Rank Adaptation of Large Language Models**（`hu2022lora`）
- 简介：冻结预训练权重，只在每层注入可训练的低秩分解矩阵，大幅减少微调参数量。
- 引用原因：DoctorRSI、固定采集者、一次性 SFT 和 GRPO 都训练 LoRA adapter（秩 16，$\alpha=32$，全部线性层），DoctorRSI 每轮从上一轮的 adapter 继续。（§4.4）

**19. Qwen3 Technical Report**（`yang2025qwen3`）
- 简介：介绍 Qwen3 系列稠密与 MoE 模型，在同一个模型中统一思考模式与非思考模式。
- 引用原因：本文的医生模型为原版 Qwen3-1.7B 和 Qwen3-4B，全程关闭思考。（§5.1）

**20. Efficient Memory Management for Large Language Model Serving with PagedAttention**（`kwon2023vllm`）
- 简介：提出 PagedAttention 和推理服务系统 vLLM，按页管理 KV cache，提高 LLM 服务的吞吐量。
- 引用原因：医生和阅读器的推理都用 vLLM 服务。（§5.1）

**21. LlamaFactory: Unified Efficient Fine-Tuning of 100+ Language Models**（`zheng-etal-2024-llamafactory`）
- 简介：统一的高效微调框架，支持上百种语言模型和 LoRA 等多种微调方法。
- 引用原因：DoctorRSI、固定采集者和一次性 SFT 的监督更新都用未改动的 LlamaFactory 完成；早期自由问诊研究的 LoRA 训练也用它。（§5.1、附录 G）

**22. ReAct: Synergizing Reasoning and Acting in Language Models**（`yao2023react`）
- 简介：让 LLM 交替生成推理（Thought）和动作（Action），在问答和交互决策任务上优于只推理或只行动。
- 引用原因：ReAct 基线：医生在每个提问、记录和回复动作前先写 Thought，思考只留在医生上下文中，解析与失败规则见附录 D。（§5.1）

**23. DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models**（`shao2024deepseekmath`）
- 简介：在大规模数学语料上继续预训练的开放模型，并提出 GRPO：用组内相对奖励代替价值网络来估计优势。
- 引用原因：GRPO 基线的出处；本文用 TRL 的 GRPOTrainer 实现，问题字母以组内标准化的 $S$、回复 token 以组内标准化的 $Q$ 为优势。（§5.1）

**24. Qwen2.5 Technical Report**（`qwen2025qwen25technicalreport`）
- 简介：介绍 Qwen2.5 系列模型，扩大了预训练数据规模并改进了后训练流程。
- 引用原因：正文目前未引用，保留在文献库中。（未引用）
