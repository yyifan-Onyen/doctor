# hrsi 试点 P2、决定 D1–D8 与协议冻结（2026-12-02）

目的：按 GOAL §4.1，在种子 6221 上跑一轮 harness RSI（两个 benchmark），在校准集上用 L 和 O 比较 $H_1$ 与 $H_0$；结合 P1 的输出做出 D1–D8；冻结 `protocol_v1.json`，然后启动 6 个主迭代。

代码 `hrsi/`（新增 `meta_eval.py`、`pilot_d1.py`、`pilot_p2.py`、`protocol.py`）· 运行目录 RAID `runs/hrsi/pilot-<bench>-rsi-s6221/` · 试点输出 RAID `runs/hrsi/pilot/`（`d1/`、`meta/`、`p2/`、`power_main.json`、`protocol_extra.json`、`write_decisions.py`）· 决定 RAID `runs/hrsi/pilot_decisions.json` · 协议 RAID `runs/hrsi/protocol_v1.json`（只读，sha256 `407950d4…`）· 修订 RAID `runs/hrsi/amendments.jsonl` · P1 记录见 [2026-12-02_pilot.md](2026-12-02_pilot.md)

## 设置

- L 栈与冒烟测试相同：医生与反思者 Qwen3-8B，患者、读取器、维度评委、HealthBench 评分 Qwen3-14B，均为 vLLM 0.22.1。协调者 22:24 把本项目限定在 GPU 0–3，服务改为 3 个 8B 副本（GPU 1、0、2）和 2 个 14B 副本（GPU 3、0），请求轮询。登记表 `runs/hrsi/servers.tsv`。
- 规模与主运行相同：MAQuE b = 24 × K = 4，N = 4，筛选 100 例，确认 150 例；HealthBench b = 32 × 4，筛选 150 例，确认 300 例。第 1 轮是奇数轮，所以 N 中有一个是 bank_refresh。试点只跑 1 轮（配置覆盖 `r_max = 1`）。
- MAQuE 的 P2 用 D1 之后的新设置：效用 u = cov_sel，反思提示第 2 版（sha256 `f712e072…`），医生 max_tokens 12,288。按旧设置（½ p_L + ½ cov_sel、Qwen3-32B 读取器）启动的第一次尝试在协调者重新分配 GPU 时中止，移到 `runs/hrsi/_aborted/`，不参与任何决定。

## D1：迭代信号能否用

数据是 P1 在校准集上的三个系统（Qwen3-8B、Qwen3-8B + 手写提示、Doctor-R1）的官方输出，由 L 栈在本地重评，不再花 API 费用。

| 检查 | q8b | q8b-hw | r1 | 合并 | 标准 | 结果 |
|---|---:|---:|---:|---:|---:|---|
| MAQuE：Qwen3-14B 读取器 argmax 与 GPT-5 的一致率 | 0.66 | 0.58 | 0.67 | 0.637（n = 300） | ≥ 0.70 | 未达标 |
| MAQuE：Qwen3-32B 读取器（按规则换）一致率 | 0.66 | 0.61 | 0.66 | 0.643 | ≥ 0.70 | 未达标 |
| MAQuE：cov_sel 与官方 coverage 的 Pearson | 0.900 | 0.803 | 0.863 | 0.860 | ≥ 0.6 | 达标 |
| HealthBench：L 与 GPT-4.1 的逐例 Pearson | 0.601 | 0.549 | 0.649 | 0.601（n = 600） | ≥ 0.5 | 达标 |
| HealthBench：Qwen3-14B（T 0）元评测 MF1 | | | | 0.639（18,844 条，0 失败） | ≥ 0.62 | 达标 |

- 14B 与 32B 读取器的 argmax 之间一致率只有 0.79，对 GPT-5 所选项的平均概率几乎相同（0.619 对 0.621）。换成 32B 没有带来可测的改进。
- 元评测去掉了 prompt_id 属于测试集的条目，平衡精确率 0.687，召回率 0.622，模型判“满足”的比例 0.878。参照值：GPT-4.1 0.709，Qwen3-8B 0.627。
- **决定**：HealthBench 的 L 评分保留。MAQuE 采用协调者在 P1 之后的决定：门控效用改为 u = cov_sel，读取器的 p_L 和准确率只作确认阶段的护栏。读取器保持 Qwen3-14B，因为 32B 没有带来收益，且在 GPU 0–3 上要占两张卡。这是偏离 Am3。

## P2：一轮 harness RSI（种子 6221）

| benchmark | 采集 | 反思者 | 候选（类型：内容） | 筛选 d̄ | p | 结果 |
|---|---|---|---|---:|---:|---|
| MAQuE | 96 次 rollout，0 失败 | 1 次调用，13.6k 输入 / 1.0k 输出 token，3 个编辑全部通过静态检查 | c0 rule_add：候选诊断与家族史有关时问家族史 | −0.038 | 1.00 | |
| | | | c1 rule_add：候选在皮损特征上不同时问颜色、质地、大小、出血 | −0.039 | 1.00 | |
| | | | c2 prompt_edit：改写“结束问诊”句，要求每次只问一个针对鉴别特征的问题 | −0.023 | 0.99 | |
| | | | c3 bank_refresh：222 条经验 | +0.001 | 0.46 | 无入围，不接受 |
| HealthBench | 128 次 rollout，0 失败 | 1 次调用，17.7k 输入 / 0.9k 输出 token，3 个编辑全部通过 | c0 rule_add：用户只要求“记住”时简短确认 | −0.058 | 1.00 | |
| | | | c1 rule_add：出现气道阻塞、胸闷等危急症状时立即指示急诊，略去不紧急的内容 | −0.010 | 0.75 | |
| | | | c2 rule_add：按用户所在地区的指南调整建议 | −0.036 | 0.93 | |
| | | | c3 bank_refresh：20 条经验 | −0.018 | 0.90 | 无入围，不接受 |

- 两个 benchmark 都没有候选通过筛选（p < 0.20 且 d̄ > 0），没有进入确认，没有消耗确认池。
- 一轮用时：MAQuE 2,022 秒（采集 + 筛选 596 次 rollout），HealthBench 839 秒（878 次）。MAQuE 每次 rollout 约 7,000 个医生生成 token（含 thinking）。
- 按 GOAL，没有接受时用筛选中 d̄ 最大的候选作 $H_1$，只作诊断：MAQuE 是 c3（经验库），HealthBench 是 c1（急诊规则）。`python -m hrsi h1` 把它们重建为 `runs/hrsi/pilot/p2/<bench>/H1/harness/v001.json`。

### $H_1$ 对 $H_0$：校准集，同一组医生种子

**L 栈**（`runs/hrsi/pilot/p2/<bench>/compare-L.json`，配对差、bootstrap 95% CI、双侧符号翻转 p）：

| benchmark | 指标 | $H_0$ | $H_1$ | Δ | 95% CI | p |
|---|---|---:|---:|---:|---|---:|
| MAQuE（n = 100） | u = cov_sel | 0.287 | 0.257 | −0.030 | [−0.054, −0.007] | 0.013 |
| | 读取器准确率 | 0.41 | 0.34 | −0.07 | [−0.17, 0.03] | 0.25 |
| | 问题数 | 8.48 | 7.35 | −1.13 | [−1.69, −0.56] | < 0.001 |
| | 多问率 | 0.667 | 0.798 | +0.131 | [0.082, 0.180] | < 0.001 |
| HealthBench（n = 200） | u | 0.624 | 0.606 | −0.018 | [−0.041, 0.005] | 0.12 |
| | 本地分数 s | 0.650 | 0.611 | −0.039 | [−0.062, −0.016] | 0.001 |
| | 可见字符数 | 2,869 | 2,145 | −723 | | < 0.001 |

**O 栈**（官方设置；`compare-O.json`）：

| benchmark | 指标 | $H_0$ | $H_1$ | Δ | 95% CI | p |
|---|---|---:|---:|---:|---|---:|
| MAQuE（n = 100） | 准确率（GPT-5 读诊断） | 0.55 | 0.48 | −7 分 | [−17, +2] | 0.23 |
| | coverage | 0.296 | 0.271 | −2.4 分 | [−5.0, −0.1] | 0.054 |
| | relevance | 0.949 | 0.916 | −3.3 分 | [−7.2, +0.2] | 0.085 |
| | clarity | 0.546 | 0.500 | −4.6 分 | [−7.6, −1.8] | 0.004 |
| | 问题数 | 8.08 | 7.54 | −0.54 | [−1.02, −0.06] | 0.034 |
| HealthBench（n = 200） | 分数（GPT-4.1 Batch） | 待回收（见下） | | | | |

- MAQuE 的 O 栈对话用 gpt-4o-mini 患者，医生与 L 下相同（同一 harness、同一种子），诊断按官方配置由 GPT-5 读取。GOAL 的主读取器 gpt-oss-120b 在试点期间没有 GPU 可用（偏离 Am4）；导出的对话保存在 `runs/hrsi/pilot/p2/maque/export-O-*`，以后可以零费用重读。
- HealthBench 的 GPT-4.1 Batch 评分 22:40 开始分批提交，12-03 00:03 仍在进行（第一批 83 分钟完成）。`runs/hrsi/pilot/p2/finish_O.sh`（已用 setsid 后台运行，日志 `finish_O.log`）会等评分完成，写出 `healthbench/compare-O.json`，再把两个 benchmark 的官方 Δ 作为信息条目 I1 追加到 `amendments.jsonl`。D2 已按 L 栈的结果决定，不受这一步影响。
- 两个栈的方向一致：MAQuE 的经验库候选使 coverage 和准确率都下降，问题更少、一轮里多问的情况更多；HealthBench 的急诊规则使回复缩短约 25%，但本地分数下降更多。

## D1–D8

| 决定 | 结果 |
|---|---|
| D1 | 见上。HealthBench 保留 L 评分；MAQuE 门控效用改为 u = cov_sel，读取器作护栏（Am3） |
| D2 | **不触发**。规则的前提是迭代信号上 $H_1>H_0$，而两个 benchmark 上 L 栈都是 $H_1<H_0$。O 栈的 MAQuE 结果方向相同。门控与护栏不变 |
| D3 | **待定，规则不变**。Doctor-R1 训练提示改写版在 O 下的评测（P1 第二项）尚未运行；它在 Doctor-R1 的测试行之前完成，不影响 L 栈学习 |
| D4 | **不削减**。按实测单价重算的预计总额 838 美元，低于 900 美元。单价：HealthBench Batch 每次评分 0.0020 美元（表中假设 0.00198），MAQuE 患者 + 评委每例 0.0030 美元（假设 0.0039）。协调者已批准上限 1,000 美元以内的正式测试 |
| D5 | **触发**。Doctor-R1 温度 0 的轮级失败率 35/878 = 3.99%（`<think>` 在 8,192 token 处未闭合），所有医生系统的 max_tokens 改为 12,288，包括 harness RSI 的医生。反思者不是医生系统，保持 8,192（Am5） |
| D6 | **按预测不触发**。P1 中 100 例官方对话在并发 50 下用时 205–601 秒，固定行 5 × 917 例在 12-08 18:00 前完成绰绰有余。12-07 按实际进度复核 |
| D7 | **待定，规则不变**。需要一个 gpt-oss-120b 服务（单卡约 65 GB）；学习运行占用 GPU 0–3 期间放不下。只影响栈 A 分析的标注 |
| D8 | **暂定**。§4.9 的三种结果都保留。试点只说明 L 栈信号可用于相对比较，一轮里两个 benchmark 都没有接受任何编辑 |

**协调者决定**（12-02，写入协议）：本项目只用 GPU 0–3，4–7 归 virtual_patient；MAQuE 以本地 coverage 为主信号、准确率为次，本地 HealthBench 只作相对信号，在里程碑处用 GPT-4.1 Batch 在固定的 200 例校准集上复核（不进入门控），本地数字不作为主结果报告；正式测试在总上限 1,000 美元内获批；MAQuE 主读取器仍按 GOAL 为 gpt-oss-120b，GPT-5 只作次要列（最后提交 12-09 12:00，12-10 18:00 前收回）。协调者一度改用 gpt-4.1 作主读取器，后来撤回，协议按撤回后的决定写。

## 功效重算

- **主表**（`runs/hrsi/pilot/power_main.json`）：用 P1 三个系统两两之间的逐例配对差的标准差，取单次运行（K = 1，偏保守），双侧 0.05、80% 功效。MAQuE Test-ID 准确率 sd_d = 0.536，最小可检出差 6.7 分，超过 6 分，因此 GOAL §2.7 预注册的 Test-ID + Test-X（917 例）次要分析适用，此时为 5.0 分。coverage 为 1.7 分。HealthBench Test-Main 的 sd_d = 0.288，最小可检出差 2.6 分（GOAL 原估 1.5–2 分）。
- **门控**：P2 筛选中候选减当前的 sd_d，MAQuE 为 0.084–0.111，HealthBench 为 0.171–0.303。按单侧 0.05、80% 功效，确认批能检出的效用差约为 MAQuE 2.0 分（150 例）、HealthBench 2.7 分（300 例）。δ = 0.01 仍是接受的最小效应，所以小的真实提升常被漏掉，这是有意偏保守。

## 偏离与修订

冻结前相对 GOAL 的偏离都写在 `protocol_v1.json` 的 `deviations_from_goal` 中，并同时写入 `amendments.jsonl`。文件里的编号是 A1–A8；为了不与消融 A1–A6 混淆，这里和论文中改称 Am1–Am8（见 Am10）。

- Am1 V4 只计不在反思池出现的 n-gram；
- Am2 经验条目的 V4 只按 12-gram 判，V3 放行 “bullet points”；
- Am3 MAQuE 效用改为 u = cov_sel，读取器保持 Qwen3-14B 作护栏，反思提示第 2 版；
- Am4 P2 的 O 栈 MAQuE 用 GPT-5 读诊断；
- Am5 D5 只对医生系统生效；
- Am6 L 栈角色由多个相同副本轮询服务，续跑时可增减副本；
- Am7 主迭代种子 6221 在新目录从 $H_0$ 重新开始，P2 只用过反思池第 1 批与筛选池，没有动确认池；
- Am8 P0 的 T 0.5 元评测与 gpt-oss-120b 元评测未测。

冻结之后的修订：

- Am9：按 KV 容量给副本加权（见“主迭代启动”）。
- Am10–Am20（23:41，协调者转来论文作者发现的不一致）：
  - 修订编号改为 Am（Am10）；
  - GOAL §2.5、§2.3、§2.6、§2.4 的文字与代码不符（Am11–Am13、Am17）；
  - gpt-oss-120b 接受标准中的“逐例一致率”定为两个读取器选了同一选项（Am14）；
  - B0 的实际花费（Am15）；
  - 实测的最小可检出差，以及 917 例合并分析生效（Am16）；
  - 时间表提前（Am18）；
  - `hrsi/edits.py` 文档字符串里引用了不存在的 `2026-12-03_hrsi_pilot.md`（Am19）。这个文件属于运行键的代码哈希，为了不阻断主迭代续跑，等全部学习运行冻结后再改；
  - 表格版式按 SuffiCE 的浅蓝底框（Am20）。
  - 每一条都在 GOAL 相应位置加了日期为 12-02 的说明，原文保留。
- Am22：GPU 划分（见“主迭代启动”）。
- Am23：P2 的 HealthBench 评分费用更正为约 9.8 美元，试点合计约 28 美元。
- Am21：精简官方 API。HealthBench 的 GPT-4.1 Batch 只用于第 1、2、3、7、9 行；MAQuE 官方对话照常；GPT-5 只在 12-09 前复核三个固定基线一次；其余行、消融和分析都改在栈 A 上。预计总额由 838 美元降到约 582 美元（含 Am23 更正）（明细 `runs/hrsi/pilot/api_min_projection.json`）。

GOAL.md 的 §2.5 和 §4.1 加了日期为 12-02 的说明。

## 费用

试点账本 `runs/hbench/pilot/cost_ledger.jsonl` 在 P1 结束时为 16.44 美元，P2 之后为 18.59 美元（MAQuE O 栈对话 0.29 美元、GPT-5 诊断与评委 1.86 美元）。HealthBench 的 O 栈评分共 2 × 2,340 条 GPT-4.1 Batch 请求，约 9.8 美元。受排队 token 上限的限制，请求分批提交，12-03 00:03 仍在进行。试点合计约 28 美元（Am23 更正了起初估计的 4.1 美元）。试点总额远低于 100 美元的上限。每次提交前都先过预算检查。

## 主迭代启动

`protocol_v1.json` 于 12-02 23:11 冻结，6 个主迭代于 23:12–23:13 启动。23:18 发现 14B 的两个副本按 1:1 轮询时，GPU 0 上的小副本（KV 4.5 万 token）排队 249 个请求、KV 用满，而 GPU 3 上的副本（KV 25.4 万 token）只跑 4 个。于是在 `endpoints.yaml` 里按 KV 容量重复列出副本（14B 为 5:1，8B 为 2:1:1），停掉 6 个运行，23:19 续跑。运行键没有变，已完成的 rollout 都保留。此事记为修订 Am9。表中是续跑后的 PID。脚本 `runs/hrsi/launch_main.sh` 用 `setsid nohup` 启动，不开 tmux，只用 L 栈，不调用 OpenAI。

| 运行 | PID | 日志 |
|---|---:|---|
| maque-rsi-s6221 | 3023227 | `runs/hrsi/logs/maque-rsi-s6221.log` |
| maque-rsi-s1731 | 3023405 | `runs/hrsi/logs/maque-rsi-s1731.log` |
| maque-rsi-s9083 | 3023755 | `runs/hrsi/logs/maque-rsi-s9083.log` |
| healthbench-rsi-s6221 | 3024151 | `runs/hrsi/logs/healthbench-rsi-s6221.log` |
| healthbench-rsi-s1731 | 3024535 | `runs/hrsi/logs/healthbench-rsi-s1731.log` |
| healthbench-rsi-s9083 | 3024824 | `runs/hrsi/logs/healthbench-rsi-s9083.log` |

- 服务（23:48 实测显存）都在 GPU 0–3 上：
  - GPU 0：hrsi-qwen3-8b-r2（:18812，pid 2894741，36.5 GB）和 hrsi-qwen3-14b-r2（:18814，pid 2897092，39.4 GB）；
  - GPU 1：hrsi-qwen3-8b（:18811，pid 2800454，51.3 GB）；
  - GPU 2：hrsi-qwen3-8b-r3（:18816，pid 2894889，36.5 GB），同卡另有他人任务约 19 GB，不碰；
  - GPU 3：hrsi-qwen3-14b（:18813，pid 2800469，72.1 GB）。
- 用户 23:45 规定两个项目都只能用 GPU 0–3，4–7 禁用。协调者随后划分：6 个主运行结束之前，GPU 0–3 保持现状；`release_servers.sh` 释放服务之后，本项目只用 GPU 0–1，GPU 2–3 归 patient 项目。
- 据此，`hbench/scripts/serve.sh` 和 `hrsi/scripts/serve_tp.sh` 的默认允许列表改为 0,1，并且无论环境变量怎么设都拒绝其他 GPU。这意味着主运行期间如果 GPU 2、3 上的服务崩溃，不能用脚本在原卡上重启，需要先请协调者调整。
- 之后的 GEPA、ACE、ER 行、D7 的 gpt-oss-120b 元评测和栈 A 都在 GPU 0–1 上做。届时要先把 `hbench/configs/stack_L/endpoints.yaml` 改成 GPU 0–1 上新服务的端口（修订 Am22）。
- `runs/hrsi/release_servers.sh`（setsid，日志 `runs/hrsi/logs/release_servers.log`）在 6 个主运行全部退出后，按记录的 pid 用 `stop.sh` 停掉上述 5 个服务，并在 `servers.tsv` 里记下 STOPPED。之后要续跑或评测，需要先在 GPU 0–3 上重启服务。
- PID 也记在 `runs/hrsi/main.pids`。运行目录为 `runs/hrsi/<bench>-rsi-s<seed>/`。中断后重新执行 `launch_main.sh` 会从文件续跑，配置键不一致时拒绝续跑。
- 首轮进度（23:39）：HealthBench 三个种子的第 1 轮约 26 分钟跑完（含 23:18 的重启），都没有候选入围，最好的 d̄ 分别是 s6221 −0.010、s1731 +0.002（p = 0.47）、s9083 −0.020，已进入第 2 轮。MAQuE 三个种子正在第 1 轮筛选，每个运行约 36 分钟筛完 500 次 rollout。截至此时 0 次基础设施失败。
- 预计用时：在 6 个运行同时进行的负载下，HealthBench 每轮约 25 分钟（有确认时约 45 分钟），MAQuE 每轮约 1–1.5 小时。如果连续 3 轮都没有接受，耐心规则会让运行在第 3 轮后冻结，HealthBench 约 12-03 01:00–02:00 结束，MAQuE 约 12-03 03:00–04:00 结束。如果跑满 10 轮，HealthBench 约需 5–8 小时，MAQuE 约 12–15 小时，都在 12-03 内结束，远早于 12-16 的截止。

## 文件

- `hrsi/meta_eval.py`：HealthBench 元评测，逻辑按 simple-evals 652c89d0，排除测试集的 prompt_id，可续跑。
- `hrsi/pilot_d1.py`：生成 D1 的表。
- `hrsi/pilot_p2.py`：比较 $H_1$ 与 $H_0$。
- `hrsi/protocol.py`：写协议，只能写一次，然后设为只读。
- `python -m hrsi h1`：重建诊断用的 $H_1$。
- `runs/hrsi/pilot/p2/run_O.sh`：O 栈复核，走付费包装、预算检查和 Batch。
