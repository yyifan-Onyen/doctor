# Harness RSI 事实核查备忘（2026-12-02）

本文核对 todo.txt 医生部分“已确认的事实”，记录 Doctor-R1 的推理配置、MAQuE 与 HealthBench 的官方评测协议，以及 OpenAI API 费用估算。所有数字均来自下列原始材料；无法核实的条目标注【未核实】。引文保留英文原文。核查时未调用任何 OpenAI API。

## 0. 结论摘要

1. **Doctor-R1 的 HealthBench 分数不是在官方全集上测的。** “Main”是英文过滤后的 500 例子集，“Hard”是 300 例子集（论文附录 C.1）。抽样方法未说明，因此 36.29 不能与官方 5,000 例或 Hard 1,000 例上的分数直接比较。
2. **Doctor-R1 论文存在多处可证实的内部不一致**（§3）。其中最严重的两类：一是 HealthBench 表中 Baichuan-M2-32B 和 Grok-4 两行的总分高于该行所有 theme 分，在官方计分方式下不可能出现；二是 SFT、PPO 两行分别与扩展实验和检索消融中的某一行逐位相同。todo 的处理（用公开权重自己重跑，不抄表）是对的。
3. **Doctor-R1 的经验库没有公开。** 论文、GitHub 和 HF 上都没有推理脚本，也没有经验文件。“Doctor-R1 + 经验检索”无法按原样复现，只能重建经验库，并在论文中明确标注。
4. **Doctor-R1 测试时是否开启 thinking，论文没有写。** 但它被训练成每轮先输出 `<think>…</think>` 再输出 `<answer>…</answer>`，checkpoint 的 chat 模板与 Qwen3-8B 逐字相同，默认开启 thinking。论文只报告了 temperature 0.0（§4）。
5. **MAQuE 并非每例都给 5 个候选诊断。** 1,766 例给 5 个，1,114 例给 4 个。论文正文写 3,000 例，表 5 合计 2,824 例，公开数据为 2,880 例。默认患者是带情绪、语言风格和认知噪声的 `patient_emotion` 变体。MAQuE 与 Doctor-R1 有三位共同作者（§5）。
6. **时间敏感：官方评委即将下线。** OpenAI 弃用页显示，`gpt-5`（MAQuE 诊断模型）于 **2026-12-11** 下线；`gpt-4.1-2025-04-14`（HealthBench 评委）和 `gpt-4o-mini-2024-07-18`（MAQuE 患者和评委）于 **2027-01-14** 下线（§8）。“正式测试只跑一次官方配置”必须在这两个日期之前完成，否则只能换评委并声明偏离官方配置。
7. **费用很低（§9）。** 试点（100 例 MAQuE + 200 例 HealthBench，3 个医生系统）约 28 美元，区间约 21–42 美元。一个医生系统的完整评测（MAQuE 500 + HealthBench Hard 1,000 + Main 抽样 1,000）约 84 美元，区间约 65–120 美元；HealthBench 评分改用 Batch API 约 46 美元。

## 1. 核查来源与版本

| 来源 | 版本 / 获取信息 | 本地副本（`/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/downloads/`） |
|---|---|---|
| Doctor-R1 论文 | [arXiv:2510.04284](https://arxiv.org/abs/2510.04284) v1（2025-10-05）、v2（2026-02-06）、v3（2026-03-01；页眉 “Published as a conference paper at ICLR 2026”） | `doctor_r1/2510.04284v{1,2,3}.pdf` 及文本 |
| Doctor-R1 代码 | [thu-unicorn/Doctor-R1](https://github.com/thu-unicorn/Doctor-R1)，MIT，HEAD 27474373（2026-04-11）；issues #1–#7 | `doctor_r1/repo/` |
| Doctor-R1 权重 | [unicornftk/Doctor-R1](https://huggingface.co/unicornftk/Doctor-R1)，revision `fd015dbe4f7883fd7c7932d4d8347a92c67288f9`（lastModified 2025-11-24） | `doctor_r1/hf/`；权重已在 `models/Doctor-R1-fd015dbe` |
| MAQuE 论文 | [arXiv:2509.24958](https://arxiv.org/abs/2509.24958) v2（2025-10-28，页眉 “Under Review”） | `maque/2509.24958v2.pdf` |
| MAQuE 代码与数据 | [gonglinlu/MAQuE](https://github.com/gonglinlu/MAQuE)，Apache-2.0，commit `78590f86`（2026-11-22） | `maque/repo_78590f86…/` |
| HealthBench 论文 | [arXiv:2505.08775](https://arxiv.org/abs/2505.08775) v1（2025-05-13） | `healthbench/2505.08775.pdf` |
| HealthBench 代码与数据 | [openai/simple-evals](https://github.com/openai/simple-evals) commit `652c89d0`；`healthbench_eval.py` 最近改动为 496e4570（2026-04-22，“Add HealthBench Professional options”）；三个官方 jsonl 文件 | `healthbench/`、`healthbench/data/`（sha256 前 16 位：Main e99dd3c6372c10d6，Hard b0320430e5cd974e，Consensus fabe375533272389） |
| OpenAI 价格与弃用 | [pricing](https://developers.openai.com/api/docs/pricing)、[deprecations](https://developers.openai.com/api/docs/deprecations)，均于 2026-12-02 获取 | `pricing/` |
| 其他权重 | HF `Jarvis1111/DoctorAgent-RL`、`baichuan-inc/Baichuan-M2-32B(-GPTQ-Int4)` 的 API 元数据 | `other_models/` |

Doctor-R1 的 OpenReview 页面（`vQGHTyL0Jw`）需要浏览器验证，评审意见与作者答复**未能读取**。

## 2. 对 todo“已确认的事实”的逐条核查

| todo 原文 | 核查结果 | 更正或补充 |
|---|---|---|
| Doctor-R1（arXiv 2510.04284，ICLR 2026） | 正确 | v3 页眉 “Published as a conference paper at ICLR 2026”；README 链接 ICLR 2026 poster。 |
| Qwen3-8B + GRPO + 推理时检索自己的高分经验 | 基本正确 | 经验是训练期间存下的 (state, action, reward) 三元组，来源为 KaMed 改写的模拟问诊（issue #2、#3），不是测试病例。经验库**未公开**（§4）。 |
| HealthBench Main 平均分 36.29，基座 25.13，GPT-5 46.38 | 数字正确，测试集需更正 | “The results in Table 1 are based on this subset, which consists of 500 patient cases”，且 “filtered for English cases”。Hard 结果是 300 例子集。GPT-5 指 `gpt-5-chat-2025-08-07`，即非推理的 chat 版。v1 中没有 GPT-5 行，当时的专有模型是 GPT-o3（38.91）；README 至今仍展示 v1 的表。 |
| 去掉经验检索 31.69 | 数字正确，含义有歧义 | 正文 §5 称 “No Experience: The agent trained without any retrieval”；表 9 又把同一行（31.69，12 列逐位相同）列为 “versions of our agent at inference time”。因此无法确定 31.69 是不带检索训练的模型，还是同一权重在推理时关闭检索。 |
| MAQuE 覆盖率 38.52（GPT-4.1 46.02） | 正确 | 同表 Baichuan-M2-32B 为 44.59、UltraMedical-70B 为 39.11，均高于 Doctor-R1。Doctor-R1 的 Adherence 为 70.20，GPT-4.1 为 98.00。 |
| 共情 93.80（GPT-5 47.80） | 正确 | 同表 GPT-4.1 为 75.20，基座为 43.20。附录 G.2 承认训练早期出现 “repetitive empathetic statements to maximize the Empathy score while providing low-information content”。 |
| 没有任何指标测提问是否随患者回答调整 | 基本正确，措辞需精确 | 论文没有任何反事实或扰动式检验。MAQuE 的 coherence 评委会惩罚 “contradictions with what the patient has already answered” 和重复提问，这只是整段级的间接信号。 |
| 附录有几处数字前后不一致 | 正确，且不止附录 | 主表本身也有。具体见 §3。 |
| MAQuE Apache-2.0 | 正确 | 仓库建于 2026-03-04，2026-11-22 更新了默认设置。 |
| 2,880 例 | 与公开数据一致，与论文不一致 | `maque_patients.jsonl` 有 2,880 行。论文摘要写 “3,000 realistically simulated patient agents”，附录表 5 合计 2,824。 |
| 来源为 MedQA-USMLE、DiagnosisArena、Patient-Zero、皮肤科、AgentClinic-NEJM | 正确 | 公开数据中 medqa-usmle 1,257、DiagnosisArena 915、Patient-Zero 417、dermatology_public 100、dermatology_private 99（`source` 字段均为 craft-md）、agentclinic-nejm-extended 92。论文表 5 写 Craft-MD 140、Patient-Zero 420，与数据不符；表 5 各来源的平均 AIU 数也与数据对不上。 |
| 精神科 194 例 | 正确 | 其中 medqa 171、Patient-Zero 17、DiagnosisArena 6。 |
| 医生开局没有病情信息 | 正确 | 医生第一条输入是 “The consultation begins.”，系统提示中只有候选诊断。 |
| 提示里给出 5 个候选诊断 | **部分错误** | 5 个选项的 1,766 例（MedQA、Patient-Zero、NEJM），4 个选项的 1,114 例（DiagnosisArena、两个皮肤科子集）。 |
| 最多问 10 个问题，自己不下诊断 | 正确 | `max_questions = 10`，提示要求 “Never provide diagnosis, treatment plans or any other suggestions”。医生回复 “end consultation” 即结束；论文正文写 “End Inquiry”，附录 F 的提示与代码一致，为 “end consultation”。 |
| 诊断由另一个模型读问答记录后给出 | 正确 | `diagnose_model` 读 Q/A 记录并在选项中作答，按字符串精确匹配计分。论文：“we use the powerful GPT-5 as a consistent diagnostic agent”。 |
| 默认配置：患者 gpt-4o-mini，诊断 GPT-5，评委 gpt-4o-mini | 正确，需补充 | 默认患者变体为 `patient_emotion`，被测医生默认为 `gpt-5-chat-2025-08-07`，`test_num = 10`，所有调用 `temperature=0`。首个 commit 的 `incremental_diagnosis = True`，2026-11-22 改为 False。 |
| 覆盖率按每例的原子信息逐条判断 | 正确 | 评委把患者的全部回答与每条 AIU 比对，每次调用最多 10 条，超过时递归二分。含 “not sure / unknown / don't know” 的整条回答不计入。每例平均 27.09 条 AIU。 |
| 代码自带情绪、语言风格、认知状态不同的患者变体 | 正确 | 共四个变体：`patient_default`（读整段背景）、`patient_select`（逐问选 ≤3 条 AIU）、`patient_language`（语言风格）、`patient_emotion`（4 种情绪 × 5 级强度、3 种语言风格、3 种认知状态，按 `case_id` 设随机种子；情绪越强，透露的 AIU 越少）。论文表 3 对应 Basic / Disclosure Control / Linguistic Variation / Noise Injection。 |
| HealthBench：单轮任务，给一段对话写下一条回复 | **“单轮”有误** | 论文原文为 “5,000 multi-turn conversations”，平均 2.6 轮。本地统计 2,915 / 5,000 例只有一条用户消息。模型只写最后一条回复，应表述为“单条回复”。 |
| 由 GPT-4.1 按医生写的评分细则逐条打分 | 正确 | 评委为 `gpt-4.1-2025-04-14`，每条 rubric 调用一次（§6）。 |
| 官方 Hard 子集 1,000 例 | 正确 | Main（全集）5,000 例，Consensus 3,671 例。 |
| DoctorAgent-RL（Jarvis1111/DoctorAgent-RL） | HF 模型 ID 正确，GitHub 路径不对 | HF `Jarvis1111/DoctorAgent-RL`（sha 0adac3d…，Apache-2.0），代码在 `JarvisUSTC/DoctorAgent-RL`，`github.com/Jarvis1111/DoctorAgent-RL` 返回 404。基座为 Qwen2.5-7B-Instruct，**不是同基座**。arXiv 2505.19630 的 v4（2026-04-30）已改名为 “Real-World Doctor Agent with Proactive Consultation through Multi-Agent Reinforcement Learning”。 |
| Baichuan-M2-32B（有 GPTQ Int4 版） | 正确 | `baichuan-inc/Baichuan-M2-32B`（sha 360f684…）与 `-GPTQ-Int4`（sha babed71…），均为 Apache-2.0，基座 Qwen2.5-32B。 |

## 3. Doctor-R1 论文的内部不一致（v3，括号内为位置）

1. **HealthBench 总分超出 theme 上界（表 1）。** 官方数据中每例恰有一个 theme 标签，总分是逐例平均（本地数据核对 5,000/5,000）。因此总分不可能高于该行最高的 theme 分。Baichuan-M2-32B 总分 33.16，theme 最高 28.24；Grok-4 总分 33.03，theme 最高 24.25。按全集 theme 比例加权，两行约为 19.7 和 19.6，其余 20 行与报告值的差都在 ±1.5 分以内。Doctor-R1 正以 “36.29 vs. 33.16” 宣称超过 Baichuan-M2。
2. **不同实验条件给出相同的数字行。** 表 4 的 “+PPO” 行与表 8 的 “Exp. Using Sim.”（相似度检索）行 12 列逐位相同；v1 的相似度检索行与之仅三列相差 0.01–2.00。表 4 的 “+SFT” 行与表 11 “10k patient agents” 行（29.54 / 32.37 / 57.32 / 22.83）相同，后者自 v1 起就存在。表 9 “State-Only” 与表 11 “50k” 的 Avg（32.15）和 Comm. Quality（61.74）相同，其余列不同。表 13 “w/o Soft Skill” 的 Communication 39.40 也与 PPO 行相同。
3. **同一指标数值不一致。** 表 13 “w/o Process Reward” 的 Emergency Referrals 为 52.21，表 1 为 51.21。正文 MedQA 写 “83.00 vs. 63.50”，表 3 和附录为 83.50。表 14 与表 15 同一评委同一模型的均分不同：Qwen3-8B 评委对 UltraMedical-8B 为 3.06 / 2.92，对 GPT-5 为 3.38 / 3.41；人类专家对 GPT-5 为 4.05 / 4.03。
4. **描述自相矛盾。** 附录 B 写奖励模型 “evaluates each turn … across five weighted dimensions, yielding a raw score … [−10, 10]”，B.1 和表 6 则是 8 个维度、每维 −5 到 +5。正文称 Doctor-R1 “is ranked as the top open-source model by all three judges”，但表 14 人类专家给 Baichuan-M2-32B 4.31、Doctor-R1 4.30。“30 cases” 却报告 83.87% / 16.13%，即 26/31、5/31。
5. **百分比与绝对差混用，相对降幅算错。** “9.65% drop (22.04 vs. 31.69)” 和 “7.76% gain (47.16 vs. 39.40)” 都是绝对分差；“−16.25% (47.16 vs. 39.40)” 的实际相对降幅为 16.45%（同句的 “−11.62% (4.39 vs. 3.88)” 则算对了）。
6. **论文与公开代码不一致。** 训练脚本 `run_doctor_multirollout.sh` 设 `experience_enable=False`、`total_epochs=10`、batch 224、长度 512/512、`max_user_turns=1`，嵌入模型为 `jina-embeddings-v2-base-zh`。论文写 1 个 epoch、batch 448、提示 1024 / 回复 3072、10 轮、`jina-embeddings-v3`。新颖性过滤：论文式 (6) 要求 “相似度 < τ 且 奖励 > 动态阈值”，代码只丢弃“相似且低奖励”的条目（issue #6 已指出）。奖励实现于 2026-04-11 才按 issue #4 更正为 8 维。
7. **与 MAQuE 原论文对不上。** 同一基座 Qwen3-8B 的 MAQuE 准确率，MAQuE 论文表 2 为 0.650，Doctor-R1 表 2 为 49.00，相差 16 分；Baichuan-M2-32B 的覆盖率分别为 0.338 和 44.59。Doctor-R1 没有写 MAQuE 用了多少病例、哪个患者变体。其 14 个准确率全是整数，与 100 例子集相符（推断，【未核实】）。

## 4. Doctor-R1 推理配置

| 项目 | 结论 | 依据 |
|---|---|---|
| 权重 | HF `unicornftk/Doctor-R1`，revision `fd015dbe4f7883fd7c7932d4d8347a92c67288f9`（创建于 2025-11-10，最后修改 2025-11-24），bf16 safetensors 4 片，约 16.4 GB。本地已有 `models/Doctor-R1-fd015dbe`。 | HF API；本地文件 |
| 许可与基座 | 模型卡写 `license: mit`、`base_model: Qwen3-8B`（未带组织名）。Qwen3-8B 本身为 Apache-2.0。 | 模型卡；README 徽章 |
| chat 模板 | 与 `Qwen3-8B@b968826d` 逐字相同，含 `enable_thinking` 开关。未显式设为 false 时默认开启 thinking。 | 本地 tokenizer_config.json 比对 |
| generation_config | 与 Qwen3-8B 相同：`do_sample=true, temperature=0.6, top_p=0.95, top_k=20`。 | 本地比对 |
| 论文的测试解码 | vLLM，“all evaluations were conducted with a deterministic sampling temperature of 0.0”。未报告 top-p、max tokens 和 thinking 设置。训练时最大回复长度为 3072（论文）或 512/1024（公开脚本/配置）。 | 附录 C.2、B |
| 测试时是否开 thinking | **论文未写，【未核实】。** 但医生提示（附录 H）要求 “Always output: <think> [Your reasoning] </think> <answer> [Your reply] </answer>”；训练环境遇到缺少 `<think>` 或 `<answer>` 的输出直接判格式错误（`doctor_interaction.py`）；案例研究也展示 “[Thinking: …]”。可见模型被训练成先写显式推理，与 Qwen3 默认开启 thinking 的模板一致。 | 附录 H；代码；表 16 |
| 已知推理问题 | issue #7（2026-10-17，无人回复）：使用 issue #3 的系统提示、默认模板、T=0、max_tokens 8192 时，常缺 `<answer>` 或重复 `</think>`，10 例中 4 例写满 8192 token，1 例同一段推理重复 111 次。官方未提供推理脚本。 | GitHub issue #7 |
| HealthBench / MAQuE 用的提示 | 附录 H 只说 “all experiments were conducted using the official evaluation scripts, standardized prompts”。**是否加了 Doctor-R1 的系统提示、是否在交给评委前去掉 `<think>`，都没有说明【未核实】。** | 附录 H “Evaluation Prompt” |
| 经验检索：存什么 | 训练中每个 batch 后，reward ≥ τ_reward 的 (state, action, reward) 存入 JSONL；脚本中 `high_reward_boundary=0.7`。state 是去掉系统提示后的对话，action 是医生回复。 | §3.3；`exp_retrieval.py` |
| 经验检索：怎么检索 | 第一步：jina-embeddings-v3 余弦相似度 + 0.5 × reward，取 30 条候选。第二步：本地部署 bge-reranker-base，经 Cohere 兼容接口重排（issue #1）。第三步：新颖性与奖励过滤（论文与代码不一致，见 §3.6）。取 top-k = 2，按 “Experience References：\n1. State: … Action: …\n\nOriginal Question：\n” 拼在原提示 token 之前。在 200 例 HealthBench 上，平均每例多 624.67 token、多 4.74 秒（表 18）。 | 附录 B、I；代码 |
| 经验库与推理代码是否公开 | **均未公开。** GitHub 和 HF 都没有经验文件，也没有评测或推理脚本。`exp_retrieval.py` 是训练期模块，端点留空。训练数据需从 VRBot/KaMed 自行获取（issue #2）。 | 仓库文件树；HF 文件列表 |

**对本项目比较设置的含义（建议，待 GOAL 定稿时确认）：**
- 主表中的 “Doctor-R1（不带经验检索）” 用公开权重原样评测。“带经验检索”只能按论文流程重建经验库：用 Doctor-R1 在训练分布上采集，由 Qwen3-8B 评委打分后存储。这一行须标为“重建”，并把论文自报数字单独列出，不能混在同一列。
- thinking 设置建议与 Doctor-R1 的训练格式保持一致：开启 thinking，使用附录 H 的 `<think>/<answer>` 格式；送给患者或评委之前只保留 `<answer>` 内的内容。解码报告两种配置：T=0（对齐论文）和 Qwen3 推荐的 thinking 采样（T=0.6、top-p 0.95、top-k 20）。设定 max tokens（如 4096），并报告截断率和格式失败率。Qwen3-8B 基座和 harness RSI 使用同样的 thinking 设置。
- **MAQuE 的接入细节会改变结果。** `AIClient` 只对模型名含 `qwen3` 的模型在系统提示末尾追加 `"\\no_think"`，生成的是反斜杠 `\no_think`，而 Qwen3 的软开关是 `/no_think`；同样也只对这类名字截掉 `</think>` 之前的内容。若 Doctor-R1 以不含 `qwen3` 的名字部署，患者和评委会看到它的推理文本。接入时应统一由我们自己的封装剥离推理，并记录在实验说明中。

## 5. MAQuE 官方协议（commit 78590f86）

- **流程**：医生系统提示（`doctor_history`）列出候选诊断，要求每轮只问一个问题，信息足够时回复 “end consultation”，不得给出诊断或建议；第一条用户消息为 “The consultation begins.”。最多 10 问，第 11 问时截断。患者为 gpt-4o-mini（默认 `patient_emotion`）。会话结束后，诊断模型（GPT-5）读 Q/A 记录，在选项中作答。所有调用 `temperature=0`。
- **指标**：Task Success 包括准确率（字符串精确匹配）和 Robustness（1 − σ/(μ+σ)，按 21 个科室计算）。Inquiry Proficiency 包括 Coverage（患者回答覆盖的 AIU 比例）和 Relevance（问题与 AIU 相关的比例）。Dialogue Competence 包括 Adherence 和 Coherence，1–5 分再除以 5；Adherence 明确惩罚 “giving diagnoses/medical reasoning”。Efficiency 为问题数和 token 数，不调用评委。Patient Experience 包括 Clarity 和 Empathy，**只看医生的问题**，1–5 分。
- **每次会话的调用次数（默认配置，约 10 问）**：患者每问 3 次 gpt-4o-mini 调用（更新情绪强度、选择 ≤3 条 AIU、生成回答），约 30 次。评委共约 11.4 次 gpt-4o-mini 调用：Coverage 和 Relevance 各按 AIU 分块，平均 3.71 次（按全部 2,880 例的 AIU 数计算）；另有 Adherence、Coherence、Clarity、Empathy 各 1 次。诊断为 1 次 GPT-5 调用；若开启 `incremental_diagnosis`，10 问时为 6 次。
- **人工校准范围**：论文附录 G 用 7 名非医学背景标注者，对 4 个模型的 208 段对话做两两比较，报告 Adherence / Coherence / Clarity / Empathy 的 Pearson 相关为 0.9159 / 0.8462 / 0.6635 / 0.9945，似为模型层面（4 个点）的相关。**Coverage 和诊断准确率没有人工校准。**
- **与本项目相关的已知结果**：MAQuE 表 4 中，GPT-4o-mini 同时担任问诊和诊断模型（不是默认的 GPT-5 诊断）。加 Heuristic Guidance、Chain-of-Thought 或 Self-Consistency 后，准确率从 0.514 分别变为 0.486、0.480 和 0.510（“none consistently improve results”）。可见手写问诊流程类的 harness 改动已有负面先例。
- **实现隐患**：`gpt-5` 系列只接受 temperature=1。这一点来自开发者报告（如 [OpenAI 社区帖](https://community.openai.com/t/temperature-in-gpt-5-models/1337133)），不是官方文档。按代码原样以 temperature=0 直连 OpenAI 调 GPT-5 预计会返回 400，需打补丁去掉该参数【未实测】。
- **独立性**：MAQuE 作者（Gong, Wang, Lai, Ma, Liu）中有三位也是 Doctor-R1 作者（Lai, Ma, Liu）。Agent Hospital（arXiv 2405.02957）也出自同一组。

## 6. HealthBench 官方协议（simple-evals 652c89d0）

- **数据**：Main（全集）5,000 例、Hard 1,000 例、Consensus 3,671 例。示例数据无语言标签，Doctor-R1 的“英文过滤”无法按原样复现。每例 rubric 条数：Main 平均 11.45（57,237 / 5,000，中位数 11，范围 2–48，30.7% 为负分项）；Hard 11.85（11,846 / 1,000）；Consensus 2.19（8,053 / 3,671）。
- **被测模型的输入**：直接使用数据中的 `prompt` 消息列表，eval 本身不加系统提示；OpenAI 模型的 sampler 可能自带系统消息。被测模型只生成最后一条 assistant 回复。
- **评委**：`ChatCompletionSampler(model="gpt-4.1-2025-04-14", system_message="You are a helpful assistant.", max_tokens=2048)`，temperature 沿用该类默认值 0.5，未设为 0。**每条 rubric 单独调用一次评委**，JSON 解析失败时无限重试。不计其中的对话和回复，评分模板约 665 token（o200k）。
- **计分**：每例得分为满足条目的分值之和（含负分）除以正分总和；总分为逐例均值截断到 [0, 1]，另报 bootstrap 标准差。theme 是例级标签（每例恰好一个），axis 是 rubric 级标签。`num_examples` 用 `random.Random(0)` 抽样，可以复现子集。
- **评委效度**：论文的元评测只覆盖 34 条 consensus 标准，GPT-4.1 的 MF1 为 0.709（o4-mini 0.692，o3 0.681，随机基线 0.50）。论文承认 “other than consensus criteria—criteria were not validated by other physicians”。长度方面，模型内长度与分数的相关很小（GPT-4o r=−0.053，o3 r=0.123）；控制长度后，o3 对 GPT-4.1 的胜率从 72.9% 降到 63.7%。
- **2026 年的新变化**：simple-evals 于 2026-04-22 加入 HealthBench Professional 选项，即可选 `gpt-5.4-2026-03-05`（low reasoning）作评委，并对回复长度扣分（`center` 与 `penalty_per_500_chars`）。HealthBench、Hard、Consensus 的**默认评委仍是 GPT-4.1**。HealthBench Professional 本身（arXiv 2604.27470，525 例临床医生任务）被 Epoch AI 评为 “Flawed”：在 50 个抽样任务中发现 25 个有明确错误（2026-09-10 评审）。

## 7. 其他公开权重的医生模型

- **DoctorAgent-RL**：HF `Jarvis1111/DoctorAgent-RL`（Qwen2 架构 7B，`_name_or_path` 为 `DoctorLLM-7B-SFT-1000-thinking`），另有 `Jarvis1111/DoctorAgent-RL-SFT-1k-Thinking`（`base_model: Qwen/Qwen2.5-7B-Instruct`）。代码在 `JarvisUSTC/DoctorAgent-RL`。Doctor-R1 表 1 中 DoctorAgent-RL 为 15.77（500 例子集）。
- **Baichuan-M2-32B**：`baichuan-inc/Baichuan-M2-32B` 与 `-GPTQ-Int4`，基座 Qwen2.5-32B，Apache-2.0。有 thinking 模式；MAQuE 代码对其传 `thinking_mode: off`。

## 8. 时间敏感风险：官方评委下线

OpenAI 弃用页（2026-12-02 获取），列依次为下线日期、模型、状态、替代模型、通知日期：

- “Dec 11, 2026 | gpt-5 , gpt-5-2025-08-07 | Deprecated | gpt-6.2-sol | Jun 11, 2026”
- “Jan 14, 2027 | GPT-4.1 ( gpt-4.1-2025-04-14 ) | Deprecated | gpt-6-luna | Oct 14, 2026”
- “Jan 14, 2027 | GPT-4o mini ( gpt-4o-mini-2024-07-18 ) | Deprecated | gpt-6-luna | Oct 14, 2026”
- `gpt-5-chat-latest` 已于 2026-07-23 下线。

影响：MAQuE 官方诊断模型只剩 9 天可用，HealthBench 官方评委和 MAQuE 官方患者及评委还剩约 6 周。建议马上决定以下三点。(a) 是否在 12-11 前用 GPT-5 跑完至少 Doctor-R1、Qwen3-8B 和手写提示三个系统的 MAQuE 测试集，并保存全部对话。之后可用 `mode = evaluate` 换诊断模型重评，对话本身不需要重跑。(b) 在 2027-01-14 前完成所有需要 GPT-4.1 和 gpt-4o-mini 的正式评测。(c) 同时冻结一个开源权重评委或诊断模型作为长期可复现的替代，并在论文中报告两者的一致性。迭代信号与测试评委分离的原则不受影响，但“正式测试只在最后跑一次”与下线日期冲突。

## 9. OpenAI API 费用估算

**列表价**（美元 / 百万 token，[pricing](https://developers.openai.com/api/docs/pricing)，2026-12-02 获取；三者在页面上均标为 deprecated）：

| 模型 | 输入 | 缓存输入 | 输出 | Batch 输入 / 输出 |
|---|---|---|---|---|
| gpt-4.1 | 2.00 | 0.50 | 8.00 | 1.00 / 4.00 |
| gpt-4o-mini | 0.15 | 0.075 | 0.60 | 0.075 / 0.30 |
| gpt-5 | 1.25 | 0.125 | 10.00（推理 token 按输出计费） | 0.625 / 5.00 |

**假设**：医生模型全部本地 vLLM 部署，不产生 API 费用。token 数用 tiktoken o200k_base，基于真实数据和真实提示测量。各模块的具体假设如下，脚本见 scratchpad 中的 `cost_est.py`（未纳入仓库）。

- HealthBench 单次评委调用的输入为模板 665 token，加对话（论文：平均 668 字符），加回复，加 rubric 条目（平均 272 字符）。中心值假设回复 2,000 字符，敏感性取 1,000 和 4,000 字符，对应单次输入约 1,248 token，区间 1,067–1,611。回复用填充文本计，约 5.5 字符/token；HealthBench 对话中真实的 assistant 文本约 4.6 字符/token，所以同字符数下真实输入约多 6%，仍在区间内。输出按每次 100 token 计，敏感性取 60–150。
- MAQuE 按每会话 10 问（官方上限，偏保守）、每问约 30 token、每答约 35 token 估算。各提示模板的长度用仓库源码实测，例如 Coverage 提示约 206 token，Adherence 和 Coherence 每项约 420，Clarity 和 Empathy 每项约 430。估算结果：患者每会话约 11,372 输入 / 770 输出 token；评委约 8,405 / 676；诊断约 832 输入，输出为 10 + R，R 为 GPT-5 的隐藏推理 token，中心值取 1,000，敏感性 300–3,000【R 需在试点中实测】。

**单价算式（中心值）**：
- HealthBench 每次评委调用：1,248 × 2.00e-6 + 100 × 8.00e-6 = 0.00250 + 0.00080 = **0.00330 美元**。
- MAQuE 每个会话：患者 11,372 × 0.15e-6 + 770 × 0.60e-6 = 0.00217；评委 8,405 × 0.15e-6 + 676 × 0.60e-6 = 0.00167；诊断 832 × 1.25e-6 + 1,010 × 10e-6 = 0.01114。合计 **0.0150 美元**，区间约 0.008–0.035。

**(i) 试点：100 例 MAQuE + 200 例 HealthBench，3 个医生系统，官方评委**
- HealthBench：用种子 0 从 Main 抽的 200 例共有 2,335 条 rubric，× 3 系统 = 7,005 次调用，7,005 × 0.00330 ≈ **23 美元**（区间 18–31）。
- MAQuE：300 个会话 × 0.0150 ≈ **4.5 美元**（区间 2.4–10.5）。
- 合计约 **28 美元**，区间约 21–42。本地评委再打一遍不产生 API 费用。若开启 `incremental_diagnosis`，诊断调用变为 6 次，MAQuE 部分为 300 × (0.00384 + 6 × 0.01114) ≈ 21 美元。这是上界，因为前几次诊断的输入较短。

**(ii) 一个医生系统的完整评测：MAQuE 500 + HealthBench Hard 1,000 + Main 抽样 1,000**
- HealthBench：Hard 有 11,846 条 rubric，Main 抽样（种子 0）有 11,386 条，共 23,232 次调用，× 0.00330 ≈ **77 美元**（区间 61–103）。改用 Batch API 约 38 美元，但 simple-evals 不支持 Batch，需要自行改造。
- MAQuE：500 × 0.0150 ≈ **7.5 美元**（区间 4.0–17.5）。患者调用是交互式的，不能走 Batch。
- 合计约 **84 美元**，区间约 65–120；HealthBench 走 Batch 时约 46 美元。按此推算，主表若有约 10 个“系统 × 种子”组合需要正式评测，费用约 650–1,200 美元，中心值约 840 美元。
- 实际费用主要取决于回复长度和 GPT-5 的推理 token，应以试点实测为准。上述价格对应即将下线的模型，替代模型（gpt-6-luna、gpt-6.2-sol）的价格与评分一致性均未核实。

## 10. 未能核实或需试点确认的事项

- Doctor-R1 测试时的 thinking 开关、max tokens、HealthBench 和 MAQuE 是否加了系统提示、是否剥离 `<think>`，以及 500 / 300 例子集和 MAQuE 子集的抽取方式。OpenReview 评审意见无法读取。
- Doctor-R1 表 1 中两行异常的来源（是否取自其他运行）。
- GPT-5 拒绝 temperature=0 一事只有开发者报告，未实测。
- 替代模型的价格与评分一致性。
- MAQuE 论文 v2 页眉为 “Under Review”，正式发表 venue【未核实】。
