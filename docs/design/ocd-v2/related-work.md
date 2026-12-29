# 相关工作检索记录

检索日期：2026-12-28。目的：确定第二版还能主张什么新意。

## 怎么查的

arXiv 接口，只查摘要，每条最多取 100 篇，按提交时间倒序。`LLM` 表示 `abs:"language model" OR abs:"language models" OR abs:LLM`。

| 编号 | 检索式（摘要里） | 篇数 |
| --- | --- | ---: |
| A1 | "multi-session" 且 (psychotherapy / counseling / therapist / therapy) 且 LLM | 11 |
| A2 | (longitudinal / "treatment course" / "across sessions") 且 (psychotherapy / counseling / "cognitive behavioral therapy") 且 LLM | 22 |
| B1 | ("exposure therapy" / "prolonged exposure" / "response prevention") 且 (LLM / chatbot) | 10 |
| B2 | ("obsessive-compulsive" / "obsessive compulsive" / OCD) 且 (LLM / chatbot / "generative AI") | 6 |
| C1 | 心理治疗词 且 ("state machine" / "stage-aware" / "stage progression" / "process control" / gated / script) 且 LLM | 17 |
| C2 | 心理治疗词 且 (manualized / "treatment protocol" / "protocol adherence" / fidelity) 且 LLM | 40 |
| D1 | ("simulated patient(s)" / "simulated client(s)" / "client simulation") 且 (psychotherapy / counseling / "mental health") 且 LLM | 35 |
| D2 | (homework / "between-session") 且 心理治疗词 且 LLM | 3 |

去重后 122 篇，逐条看标题，最接近的 16 篇看了摘要。另外用网页搜索查了 4 次：OCD 暴露治疗的对话系统、按手册推进的治疗系统、JMIR 与 npj 上的 OCD 聊天机器人、ACL Anthology 上的多会谈咨询。

没有查：PubMed、PsycINFO、ACM 的专门检索，非英文论文，商业产品。

## 最接近的工作

| 工作 | 做了什么 | 与我们的差别 | 读到哪里 |
| --- | --- | --- | --- |
| [Omni-PsyBench](https://arxiv.org/abs/2612.28948)，2026-12 | 多会谈 CBT 基准，监督模型在会谈后决定是否进入下一阶段 | 没有 OCD 和暴露；推进不要求引用患者原话 | 全文 |
| [LEKIA](https://arxiv.org/abs/2603.25031)，2026-03 | 规则与用户两道门控制 CBT 四个阶段 | 完成标记主要记系统做过什么 | 全文 |
| [AI Safety Training Can be Clinically Harmful](https://arxiv.org/abs/2604.23445)，2026-04 | 250 个延长暴露（创伤后应激）的治疗回合。模型常在想象暴露中做安抚、给保证，打断暴露 | 逐个回合评分，没有完整疗程，没有 OCD，也没有给出改法 | 部分全文 |
| [PsychEval](https://aclanthology.org/2026.findings-acl.1115/)，2026 | 6 到 10 次会谈、三个阶段、五种疗法的数据与评测 | 摘要没有提暴露，也没有提隐藏事实核对 | 摘要 |
| [DeepSAGE](https://arxiv.org/abs/2608.22615)，2026-08 | CBT 首次会谈分 11 个阶段，外部控制器判断阶段是否完成 | 只有一次会谈 | 摘要 |
| [CCDWiki](https://arxiv.org/abs/2611.05383)，2026-07 | 跨会谈把每条个案假设与支持、反对的证据绑定 | 证据用于个案概念化，不用于推进治疗步骤 | 摘要 |
| [TheraMind](https://arxiv.org/abs/2510.25758)、[DMT-CBT](https://arxiv.org/abs/2606.03132)、[MusPsy](https://arxiv.org/abs/2506.06626) | 多会谈咨询，跨会谈记忆或状态 | 摘要没有提暴露或按手册完成步骤 | 摘要 |
| [SuDoSys](https://arxiv.org/abs/2411.10681)、[脚本式策略](https://arxiv.org/abs/2412.15242)、[SSAG](https://arxiv.org/abs/2411.06723) | 按 PM+ 或专家脚本控制对话 | 没有暴露 | 摘要 |
| [VChatter](https://arxiv.org/abs/2506.03520)、[ImaginalExpoBot](https://arxiv.org/abs/2603.25933) | 社交焦虑的暴露练习，有真人用户 | 不是 OCD；重点是练习场景，不是仪式阻止 | 摘要 |
| [VR 加生成式 AI 的 ERP 平台](https://link.springer.com/article/10.1007/s41347-026-00732-1)，2026 | OCD 暴露平台，访谈了 8 位受训学员 | 研究的是学员看法，不是系统做得对不对 | 只见搜索摘要 |
| [Reassurance Robots](https://arxiv.org/abs/2602.19401)，2026-02 | 分析 OCD 患者拿 AI 求保证的帖子 | 描述问题，没有治疗系统 | 第一版已引用 |
| [MindLoom](https://arxiv.org/abs/2612.41898)，2026-12 | 抑郁咨询，统计模型从模拟来访者那里问出多少隐藏事实 | 说明“问出隐藏事实”这种指标已有人用 | 摘要 |

## 结论

**不能主张**：首个多会谈治疗系统；首个按证据推进阶段；首个发现模型会在暴露中给保证；首个用隐藏事实评测。

**在这次检索范围内没有看到别人做过**：
1. 让大模型带模拟的 OCD 患者走完整个 ERP 疗程，并在会谈里真的做暴露；
2. 用模拟器里的真实记录（接触、隐蔽仪式、修复、作业）来判断治疗步骤有没有做成，而不只看文字像不像；
3. 在步骤文字完全相同的条件下，比较有没有流程控制。

写论文时用“据我们所知”，并注明检索日期。投稿前重查一次，并补查 PubMed 和 ACM。2604.23445 是动机里最该引用的一篇。
