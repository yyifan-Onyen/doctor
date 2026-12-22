# HarnessRSI 记号表

记号与 [GOAL](../../../../.agent/GOAL.md) §2–§3 一致。正文宏定义在 `HarnessRSI.tex`：`\method`、`\Tref`、`\Tscr`、`\Vconf`、`\Ccal`、
`\covsel`、`\pL`、`\uMAQ`、`\uHB`、`\sLC`、`\sGL`、`\sMain`、`\ASI`、`\dbar`、`\stackL`、`\stackO`、`\stackA`、`\hlfirst`、`\hlsecond`。
与 GOAL 不同的写法见末节。

## Benchmark 与指标（§3）

| 记号 | 含义 |
| --- | --- |
| $c=(C_c,y^\star_c,A_c)$ | MAQuE 病例：候选诊断集（4 或 5 个）、真实诊断、原子信息单元（AIU）列表。GOAL 另含来源与科室 $\mathrm{src}_c,\mathrm{dep}_c$，正文省略。 |
| $S_t\subseteq A_c$ | 第 $t$ 问时患者从 $A_c$ 中选出的事实（≤ 3 条，`patient_emotion` 的选择记录）。 |
| $q_t,\ a_t,\ T$ | 第 $t$ 问、患者回答、问题数（$T\le10$）。 |
| $\tau$ | 问诊记录 $(q_1,a_1,\ldots,q_T,a_T)$。 |
| $\hat y$ | 读取器在 $C_c$ 中选出的诊断。 |
| $x,\ r$ | HealthBench 对话与医生写的最后一条回复。 |
| $(k_j,w_j),\ m_j$ | rubric 条目及其分值；评委判定是否满足（0/1）。 |
| $s(x,r)$ | HealthBench 单例分数（式 1）。 |
| $\ell(r)$ | 回复的可见字符数。 |
| $\sLC$ | 长度校正分 $s-2.94\times10^{-5}(\ell-2000)$（HealthBench Professional）。 |
| $\sMain$ | 由 Test-Hard 与 Test-Main 事后分层得到的全集 Main 估计（附录 C）。 |
| Test-ID / Test-X / Test-Main / Test-Hard | MAQuE 主测试 500 例 / Patient-Zero 跨来源 417 例 / HealthBench Main∖Hard 抽样 1,000 例 / 官方 Hard 1,000 例。 |
| $\Tref,\ \Tscr,\ \Vconf,\ \Ccal$ | 反思池、筛选池、确认池、校准集（MAQuE 400 / 376 / 1,083 / 100；HealthBench 600 / 600 / 1,600 / 200）。 |
| 栈 \stackL{} / \stackO{} / \stackA{} | 本地迭代栈（Qwen3-14B）/ 官方栈（gpt-4o-mini 患者与评委、GPT-5 读取器、GPT-4.1 评分器；只用于试点）/ 测试栈（gpt-oss-120b 担任全部角色；12-03 API 停用后所有行在此测试，Am38）。 |

## 方法（§4）

| 记号 | 含义 |
| --- | --- |
| $H=(S,R,E,W)$ | harness：系统提示、规则本、经验库、流程模块。$H^{\mathrm{MAQ}}$、$H^{\mathrm{HB}}$ 为两个 benchmark 各自的 harness。 |
| $H_0,\ H_t$ | 初始 harness（官方提示，其余为空或关闭）；第 $t$ 轮开始时的当前版本。 |
| W1–W6 | 私下鉴别诊断；候选问题与自选；结束规则（$m_{\min}$）；规则选择；起草–自查–改写；是否先追问情境。 |
| V1–V6 | 静态检查：结构、长度、禁用词、$n$-gram 重叠、答案先验、近重复。 |
| K / Q / C / F / J | 规则类别：临床知识、提问策略、沟通与共情、格式与协议；J（迎合评委）只在事后审计中由标注器给出，反思者不能自报。 |
| $p_L(y\mid\tau)$（`\pL`） | 本地读取器后验：Qwen3-14B 选项字母 logprob，选项集合内归一化，原序与倒序平均。 |
| $\mathrm{cov}_{\mathrm{sel}}(\tau)$（`\covsel`） | 选择记录覆盖率 $|\bigcup_t S_t|/|A_c|$。 |
| $u_{\mathrm{MAQ}}$、$u_{\mathrm{HB}}$ | 门控效用：MAQuE 为 $\mathrm{cov}_{\mathrm{sel}}$（式 2）；HealthBench 为 $s_{G_L}-2.94\times10^{-5}(\ell-2000)$（式 3）。 |
| $s_{G_L}$（`\sGL`） | 栈 L 评分器下的 HealthBench 分数。 |
| $b,\ K,\ N$ | 每轮反思采集的病例数（24 / 32）、每例 rollout 数（4）、每轮编辑数（4）。 |
| $n_s,\ n_c$ | 筛选与确认的病例数（MAQuE 100 / 150，HealthBench 150 / 300）。 |
| $d_i,\ \bar d$ | 候选与当前版本的逐例效用差及其均值。 |
| $B$ | 置换次数 20,000；护栏 bootstrap 5,000；测试对比 bootstrap 10,000。 |
| $\delta$ | 确认阶段的最小效应 0.01。 |
| $m_g$ | 护栏 $g$ 的非劣界值（附录 E 表）。 |
| $e^\ast$ | 筛选后进入确认的候选编辑。 |
| $R_{\max}$ | 每次迭代最多 10 轮；连续 3 轮无接受即停止。 |

## 分析（§5、附录 F）

| 记号 | 含义 |
| --- | --- |
| $\Delta_{XY}$ | 行 $X$ 与行 $Y$ 的逐例运行均值之差的平均。 |
| $\Gamma$ | Doctor-R1 减手写提示（决定 S3）。 |
| S1 / S2 / S3 | GOAL §4.9 的三种结果情形。 |
| $J_{\mathrm{same}}$ | 判断两个问题是否在问同一信息的判定器（gpt-oss-120b）。 |
| $W,\ B_P,\ \mathrm{ASI}_P$ | 原前缀内同目标率、原前缀与扰动前缀交叉同目标率、答案敏感度 $W-B_P$；$P\in\{F,U,X\}$（否定、不确定、换病例）。 |
| $\mathrm{Acc}@k$ | 读取前 $k$ 轮后的准确率。 |
| $\mathrm{Acc}_{Q1}-\mathrm{Acc}_{\varnothing}$ | 首问泄漏。 |
| $\rho_{\mathrm{style}},\ \rho_{\mathrm{content}}$ | 风格移植找回的比例、去风格后保留的比例。 |
| $J_{\mathrm{beh}}$ | 行为标注器（追问情境、建议急诊、表达不确定、共情套话）。 |
| E1–E6 | RQ2 的六个确认性估计量（单独一族 Holm）。 |
| $g_L(v),\ g_A(v)$ | 版本 $v$ 在校准集上相对 $H_0$ 的本地增益与栈 A 增益（预注册为官方增益 $g_O$，API 停用后改在栈 A）。 |
| A1–A6 | 消融（GOAL §4.6）。 |
| Am1–Am9 | 协议偏离与修订（协议文件中记作 A1–A9）。 |
| D1–D8 | 试点决策规则（GOAL §4.1）。 |

## 与 GOAL 的差别

1. 协议偏离写作 Am1–Am9，避免与消融 A1–A6 冲突。
2. GOAL 的 $u_{\mathrm{MAQ}}=\tfrac12 p_L+\tfrac12\mathrm{cov}_{\mathrm{sel}}$ 只作为“预注册版本”出现；正文效用为 $\mathrm{cov}_{\mathrm{sel}}$（Am3）。
3. 规则渲染中的破折号是 U+2014，tectonic 的 T1 Times 字体不含该字符，`HarnessRSI.tex` 用 `newunicodechar` 映射为 `\textemdash`。
