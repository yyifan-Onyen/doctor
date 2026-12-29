# E0　有没有人做过

2026-12-29 04:11。由两个 AI 代理检索和通读，关键原文由我抽查了四篇。PubMed、PMC、ACM 拒绝自动读取，没有查；OpenReview 和 ACL Anthology 只用网页搜索查过；商业培训软件可能漏掉。

## 结论

**没有找到用“患者做了但没说出口”的行为来检查督导的研究，E1 可以做。** 但两半各有人做过，“第一个”只能说得很窄。

- 督导这一半：[MyMentorLLM](https://arxiv.org/abs/2607.25667) 的督导只看逐字稿（"received only the completed transcript"），用患者的真实诊断给**受训者的诊断**打分（"scored against the patient's DSM-5-TR actual diagnosis"）。查的是诊断，不是会谈里发生的事，也没有直接查督导。
- 隐藏状态这一半：[MedConceal](https://arxiv.org/abs/2604.08788) 用模拟患者的内部状态判定干预成不成（"defined by the patient simulator's internal state rather than by a separate final judge"）。它考的是医生，不是督导。

可以用的说法（英文）：To our knowledge, the first test of an AI supervisor's verdict, error and turn against a rule-based record of the simulated patient's undisclosed behaviour, in exposure and response prevention.

## 最接近的工作

| 工作 | 标准答案从哪来 | 用到患者没说的事吗 | 主要数字 | 读了多少 |
| --- | --- | --- | --- | --- |
| [ETHICSCAFF](https://arxiv.org/abs/2508.09042) | 让 AI 新手故意犯指定的错，再由模型标出那一句 | 没有 | 类别 F1 94.4，定位 F1 74.2，完全一致只有 18.4；6 名学生 | 全文 |
| [ResistanceFeedback](https://arxiv.org/abs/2612.13159) | 两名标注者（κ = .76） | 没有 | 110 名咨询师随机分组：完整反馈有效（d = .80–1.01），只给分数看不出效果 | 全文 |
| [Scaling Therapy Supervision](https://arxiv.org/abs/2610.28772) | 两位督导给 30 段真实会谈打分（κ = .71） | 没有 | 平衡准确率 .72，κ = .46 | 全文 |
| [MyMentorLLM](https://arxiv.org/abs/2607.25667) | 患者的诊断 | 诊断是藏着的，但不是会谈里的行为 | 七种设置里五种反馈后诊断更准 | 全文 |
| [Louie 等](https://arxiv.org/abs/2505.02428)（CHI 2026） | 专家标注训练的分类器，加三位专家投票 | 没有 | 94 名新手；有反馈时反映和提问变好（d = .32–.39） | 大部分 |
| [PRACTICE 评估](https://aclanthology.org/2026.clpsych-1.24/) | 两位专家逐条判断 167 条反馈 | 患者有四个内部参数，但没给评审看 | 89.2% 有依据；52.4% 的反馈里至少一条没依据 | 正文 |
| [ACT 虚拟患者](https://arxiv.org/abs/2606.17786) | 一位督导给 49 段打分 | 没有 | 最好的 MAE 6.12，ρ = .57 | 正文 |
| [MedConceal](https://arxiv.org/abs/2604.08788) | 模拟患者的内部状态 | 有，但考的是医生 | 见原文 | 部分 |
| [LLMPatients](https://doi.org/10.3389/fdgth.2026.1920920) | 写进治疗师脚本的错误 | 没有 | 150 处错误认出 131 处，也误报了 150 处正常里的 62 处 | 部分 |
| [BEA 2026 辅导反馈](https://aclanthology.org/2026.bea-1.56/) | 知识图谱 | 错误在学生作业里看得见 | 10,836 对反馈 | 约三分之一 |

强迫症和暴露治疗：已有带强迫症特征的虚拟患者（[预印本](https://doi.org/10.21203/rs.3.rs-10679781/v1)，摘要）、练习暴露治疗的虚拟患者 [SET-VR](https://doi.org/10.2196/80087)（41 名临床人员，摘要）、写作暴露治疗的 AI 患者加顾问（[新闻页](https://hai.stanford.edu/news/to-practice-ptsd-treatment-therapists-are-using-ai-patients)）、真人评暴露质量的量表 [Exposure Guide](https://doi.org/10.1016/j.beth.2024.11.002)（368 段会谈，摘要）。没有找到针对 ERP 的 AI 督导。

## 不能说

第一个 AI 督导；第一个用模拟患者训练治疗师；第一个让错误标签自动得到、并标出回合；第一个用隐藏状态打分；第一个强迫症虚拟患者；第一个给暴露治疗反馈的 AI；第一个指出“听着好、其实不好”（ETHICSCAFF 摘要里就有）。

## 对设计的影响

审稿人最可能问的三件事，E1 要能回答：

1. **没有痕迹的事谁也看不出来，召回率只反映督导爱不爱报错。** 所以漏掉的强迫行为按话里有没有线索分开报；并在“说出的评分突降、没人问过”的回合里，比较真有强迫行为和自然下降时督导提醒的比例。两者一样高，就说明它只是在认突降。
2. **标准答案会不会就是埋进去的错误（那就和 ETHICSCAFF 一样）。** 我们没有指示治疗师犯错；同一个疏漏（突降后没问）有时毁了治疗，有时没有，取决于患者当时做了什么。在 840 段里，评分突降而没人问的有 694 次，其中 155 次（22%）背后真有没处理的强迫行为，539 次是自然下降。
3. **没有简单基线。** 前四篇都没有。我们有规则基线和“全报”基线。

正式测试时再加**成对会谈**：同一位患者、同一个起点，一段发生了强迫行为，一段没有。
