# 学习行基线实现与测试阶段安排（2026-12-03）

目的：按协调者 12-03 的四项新任务，在主迭代占用 GPU 0–3 期间只做 CPU 工作：实现 GEPA（第 7 行）、ACE（第 8 行）和经验检索（第 5、6 行）；排好固定行的官方测试与 GPT-5 复核；接通栈 A 的解析重试，写好学习行的冻结后测试流程。GPU 只用 0–1，且只在六个主迭代退出、`release_servers.sh` 停掉其服务之后使用。

代码 `hrsi/baselines/`（`common.py`、`gepa_row.py`、`ace_row.py`、`er_row.py`、`vendor/`）、`hrsi/testgen.py`、`hrsi/pilot_d3.py`、`hrsi/pilot_d7.py`、`hrsi/scripts/{baselines.sh,test_row.sh}`、`hbench/stack_a.py`、`hbench/maque_batch.py`、`hbench/scripts/{paid_formal.sh,hb_a.sh}`、`hbench/configs/{test,stack_O,stack_A}/`、`hbench/harness_adapted/` · 调度 RAID `runs/hbench/test/phase1.sh`、`runs/hrsi/phase2_learning.sh`、`runs/hbench/test/phase3.sh`（PID 记在 `runs/hbench/test/phase.pids`）· 修订 Am24–Am36（RAID `runs/hrsi/amendments.jsonl`）

## 状态（12-03 00:55）

- harness RSI 主迭代：HealthBench 三个种子都在第 3 轮后冻结，三轮都没有接受任何编辑，冻结版本就是 $H_0$。MAQuE 种子 6221、9083 已拒绝 2 轮，1731 拒绝 1 轮，每轮约 41 分钟。若之后都不接受，预计 12-03 01:30–01:45 全部退出；若有接受，最多跑到 $R_{\max}=10$，约 07:00–08:00。
- 三段调度都已启动并在等待：phase1（PID 3349399）等 `release_servers.sh` 写出 done；phase2_learning（PID 3309274）等 phase1 的 GPU 工作结束；phase3（PID 3357096）等学习行结束。
- 本记录只涉及学习阶段的事实，没有查看任何测试分数。测试运行全部封存（`--seal`）。

## 第 1 项：学习行（Am29–Am32）

**GEPA（第 7 行，Am29）。**

- 作者的 `gepa` 0.1.4 原样放进 `hrsi/baselines/vendor/gepa`，没有装进已冻结的环境。
- 只优化医生的系统提示这一个部件，harness 其余部分是 $H_0$。一次 metric call 就是一次 L 栈 rollout，分数为 u。
- 反思数据是 §3.4 的视图，按 Inputs / Generated Outputs / Feedback 切分。反思模型是 Qwen3-8B 反思者，用 GEPA 默认的 proposer 与提示。
- trainset 为 $\mathcal T_{\mathrm{ref}}$，valset 为 `gepa_val`（150 / 300），候选选择用 Pareto。
- `max_metric_calls` 等于第 9 行三个冻结主迭代实际 rollout 数的均值（`runs/hrsi/baselines_budget.json`），其余参数用包的默认值。
- MAQuE 候选若缺 `{choices}`，补一句固定说明。超过 6,000 token 的候选记 0 分，不跑 rollout。
- GEPA 在迭代之间检查预算，最多超出一次 valset 评估（约 2–3%）。

**ACE（第 8 行，Am30）。**

- 作者代码 82709de 原样放进 `vendor/ace`。原样使用的部分：Reflector、Curator、ComBEE 合并、playbook 工具函数。
- 它们的 LLM 调用经一个 OpenAI 客户端替身转给 L 栈的 Qwen3-8B 反思者。`python-dotenv` 被替换为空模块，ACE 的 `utils.py` 读不到项目的 `.env`。
- Generator 是带 playbook 的医生 harness rollout。正确性判定：MAQuE 看 L 读取器的 argmax，HealthBench 看 s ≥ 0.5。
- batch 与 harness RSI 相同（24 / 32），每 batch 最多 3 轮反思，训练数据增广 ×2，每 100 步在 `gepa_val` 上验证一次。
- 训练在 rollout 数加最后一次验证达到第 9 行预算时停止。

**经验检索（第 5、6 行，Am31）。**

- 医生用固定提示、不带 bank，在 $\mathcal T_{\mathrm{ref}}$ 每例跑 4 次 rollout：MAQuE 1,600 次，HealthBench 2,400 次。
- 按 u 保留前 30%，用 harness 自己的函数写成 bank 条目，检索与渲染同 harness 的 E（BM25，top 2）。
- 第 6 行的医生是 Doctor-R1，用 D3 选定的提示（`hbench/configs/stack_L/doctor.doctor-r1.yaml`，:18817）。
- 每个医生、每个 benchmark 只建一个 bank，三个测试种子各重采一次医生。
- jina-embeddings-v3 + bge-reranker 的敏感性分析还没做：环境里没有 sentence-transformers，以后只用 transformers 实现。

**mock 冒烟。** 用假 rollout 和假 LLM 在 CPU 上跑了一遍，脚本在会话 scratchpad 的 `bl/` 下，不保留。

- GEPA：两个 benchmark 都跑通。预算按 rollout 文件逐个累计，可以断点续跑。MAQuE 冻结版保留 `{choices}`。
- ACE：多轮反思、ADD 操作和 6,000 token 上限都起作用。验证在预算内。进程环境里没有 OPENAI_API_KEY。
- 经验检索：保留 30%，即 480 / 720 次 rollout。条目带来源信息，检索返回 2 条。
- 12-03 01:00 前后，三者的 `frozen.json` 改成与主迭代相同的格式（`content_sha256`、`harness_file`），测试流程按这个格式核对。改完后重跑 mock，全部通过。

**phase2_learning.sh（Am32）。**

- 先停 phase1 的服务，再把 `stack_L/endpoints.yaml` 改为每个模型一个副本（原版另存为 `endpoints.main-runs.yaml`）。
- GPU 1 跑 Qwen3-8B（:18811，0.92）；GPU 0 跑 Qwen3-14B（:18813，0.55）和 Doctor-R1（:18817，0.37）。
- 没有 `frozen.json` 的主迭代先续跑，然后写出第 9 行预算。
- 之后并行跑 ER 4 个 bank、GEPA 3 种子 × 2、ACE 3 种子 × 2，失败重试 3 次。
- 只有两张卡，吞吐约为主迭代的一半，预计 2–3 天，早于 12-16 截止。

## 第 2 项：固定行与 GPT-5（phase1，Am24–Am28）

- **付费封装（Am24）。** 所有付费调用走 `hbench/scripts/paid_formal.sh`。它把试点账本、正式账本、仍在运行的预留和本次预算加总，超过 1,000 美元就拒绝；只在子进程里从 `.env` 读 key，结束后把本运行的费用追加到正式账本。
- **种子与阶段（Am25）。**
  - 固定行的种子 s 就是医生的 `sampling_seed`。
  - MAQuE 每个运行分 generate 与 grade 两段，Test-ID、Test-X 分开跑。
  - HealthBench 第 1–3 行只跑种子 1。
  - MAQuE 种子 2–3 放到 phase3。
- **GPT-5（Am26）。** `hbench/maque_batch.py` 经 Batch API 复核第 1–3 行种子 1 的六组对话，请求与在线调用逐字节相同。配置 `stack_O/maque.diagnosis-gpt5.yaml` 只叠在基础配置上，用 GPT-5 的 API 默认参数。
- **D3（Am27）。** Doctor-R1 训练提示的改写版放在 `hbench/harness_adapted/`，按 P1 的设置在校准集上评测。MAQuE 用在线 GPT-5 读取，HealthBench 用 GPT-4.1 Batch。由 `hrsi/pilot_d3.py` 按原规则判定，写出 `runs/hrsi/pilot/d3/d3_<bench>.json`。
- **phase1 的 GPU 安排（Am28）。**
  - GPU 0：gpt-oss-120b（:18820，0.93）。
  - GPU 1：Qwen3-8B（:18801，0.46）与 Doctor-R1（:18802，0.46）。
  - 六条 lane 并行：d3、mq、gpt5、oss、hb、gpt41。
- **phase1 的两处修改（都在等待阶段重启 phase1，没有中断任何计算）。**
  - lane oss 加入 D7 患者格式检查：gpt-oss 患者，经 `hb_a.sh` 运行，之后由 `hrsi.pilot_d7` 判定。
  - P2 对话改为从新导出 `export-O-<h>.v2` 重读，见 Am35。
- **GPT-5 截止。** GPT-5 lane 在每组对话生成完后立即提交 Batch。生成在 phase1 开始后数小时内完成，远早于 12-09 12:00。

## 第 3 项：栈 O / 栈 A 与学习行测试流程（Am33–Am36）

**栈 A 的解析重试（Am33，`hbench/stack_a.py`）。**

- 不改动 hbench 与第三方代码，只包装 gpt-oss 的角色客户端。入口是 `python -m hbench.stack_a run …` 或 `hbench/scripts/hb_a.sh`。
- 情形一：judge、diagnosis、grader 角色的同一请求被基准代码重发（这是它们自带的解析失败重试）。第 1、2 次重发改为 T 1.0、换种子，之后原样发送。
- 情形二：基准代码没有重试、会静默兜底的三处，由这里检查格式，不合格时以 T 1.0、新种子重问，至多 2 次：
  - 患者情绪等级，须为 1–5 的整数；
  - 患者信息选择，非空回答须至少逐字包含一条列表项；
  - 诊断，须是候选之一。
- 重试在调用记录中标为 `|a-retry<n>`。`stack_A/healthbench.yaml` 的 `max_parse_retries` 相应改为 2。
- 已用假客户端测过三类校验与重发计数。

**D7。**

- MF1 来自 phase1 lane oss 的元评测：先用 reasoning low，MF1 < 0.65 时再测 medium。
- 患者格式错误率：在 MAQuE 校准集上让 gpt-oss 当患者、Qwen3-8B 当医生，统计第一次回答需要重试的比例。
- 判定由 `hrsi/pilot_d7.py` 写到 `runs/hrsi/pilot/d7.json`。栈 A 的 HealthBench 评分取 D7 选定的 reasoning effort。

**Test-Main-500（Am34）。**

- 按 §2.2 生成：`random.Random('20261202:hb_test_main_half')`，用 `split_v1` 的分层分配按主题取 Test-Main 的一半。
- 输出 RAID `data/hbench-split-v1-main500/`（只读，sha256 `8fb5ad05…`）。各主题恰为一半，取整差 ±1。
- 配置 `hbench/configs/test/healthbench.test-main500.yaml`。

**学习行测试流程（Am34，`hrsi/scripts/test_row.sh`，`python -m hrsi testgen`）。**

- testgen 读取运行的 `frozen.json`，核对 harness 内容哈希，用学习时的同一套机制在测试集上生成：S、规则、bank 检索、流程模块都走 `hrsi.harness`。读取器与评委不开。
- 生成结果导出为 hbench 格式，再由 hbench 的 grade 阶段在 O 或 A 下评分，并封存。
- 种子：第 7–9 行每次学习运行测一次，运行种子 6221 / 1731 / 9083 对应测试种子 1 / 2 / 3，与固定行的种子配对。第 5–6 行用测试种子 1–3。
- MAQuE：第 5–9 行都在 O 下测 Test-ID + Test-X。患者是 gpt-4o-mini，经 `paid_formal.sh`；读取器为 gpt-oss-120b，评委为 gpt-4o-mini。然后再在 A 下测一遍。
- HealthBench 按 Am21 只为第 9 行（完整 × 3）和第 7 行（种子 6221 完整，1731、9083 削减）付 GPT-4.1 Batch。第 5、6、8 行只在 A 下测削减集。第 7、9 行在 A 下再评同样的集合。削减集 = Test-Main-500 + Test-Hard。
- 已完成的步骤会跳过，未完成的续跑。grade 有失败记录时返回非零，交给调度重试。控制流已用桩脚本测过：跳过、续跑、失败重试、参数校验都正确。各配置组合已离线核对角色、模型与样本数。

**hrsi 导出缺字段（Am35）。**

- hbench 的汇总要读每条生成记录的 `wall_s`。hrsi 导出的记录没有这个字段，导致评分写完后汇总报 KeyError：不写 `stages.jsonl`，也不执行封存。
- P2 的 MAQuE 官方评分就是这样结束的。评分本身完整，`hrsi.pilot_p2` 直接读评分，结论不受影响。
- 现在 `export-maque` / `export-hb` 都带上 `wall_s` 和精简的调用记录。已用 P2 的真实记录离线验证，两个 benchmark 的汇总都能算出。
- 试点原有的导出目录保持不动。

**phase3（Am36，`runs/hbench/test/phase3.sh`）。**

- 等学习行结束后，停掉 phase2 的服务，然后起服务：

  | GPU | 服务 | 端口 | 显存比例 | 注册名 |
  |---|---|---|---|---|
  | 0 | gpt-oss-120b | :18820 | 0.93 | |
  | 1 | Qwen3-8B | :18811 | 0.55 | 同时注册为 `hrsi-qwen3-8b` 与 `qwen3-8b` |
  | 1 | Doctor-R1 | :18817 | 0.37 | 同时注册为 `hrsi-doctor-r1` 与 `doctor-r1` |

- 固定行的配置末尾加上 `hbench/configs/test/endpoints.phase3.yaml`，只改端口。
- 五条 lane：

  | lane | 内容 |
  |---|---|
  | q8b_mq | 第 5、7–9 行 MAQuE O → 第 1–2 行种子 2–3 MAQuE O → 各行 MAQuE A |
  | q8b_hb | 第 5、7–9 行 HealthBench 回复 + A 评分 |
  | r1 | 第 6 行 MAQuE O、第 3 行种子 2–3 MAQuE O、第 6 行 HealthBench A、MAQuE A |
  | gpt41 | 接在 phase1 的 GPT-4.1 队列之后，一次一个 Batch：先做 Am21 的三个里程碑检查（第 9 行 HealthBench 冻结 harness 在 200 例校准集上），再做第 7、9 行的 O 评分 |
  | a_fixed | 第 1–3 行种子 1 回复的 A 评分 |

## 计划的 GPU 用量（只用 0–1）

| 段 | 开始条件 | GPU 0 | GPU 1 | 预计时长 |
|---|---|---|---|---|
| phase1 | 主迭代退出（约 12-03 01:30–08:00） | gpt-oss-120b | Qwen3-8B + Doctor-R1 | 约 6–10 小时（GPU 部分） |
| phase2 学习行 | phase1 的 GPU lane 结束 | Qwen3-14B + Doctor-R1 | Qwen3-8B | 约 2–3 天 |
| phase3 测试 | 学习行结束 | gpt-oss-120b | Qwen3-8B + Doctor-R1 | 约 2–3 天（栈 A 的 MAQuE 排在最后） |

所有学习运行预计在 12-16 截止前完成。只用两张卡使吞吐减半，但没有占用 GPU 2/3。

## 费用预估

| 项目 | 美元 |
|---|---:|
| phase1：第 1–3 行 HealthBench O | 138 |
| phase1：MAQuE 种子 1 | 8 |
| phase1：GPT-5 | 约 11 |
| phase1：D3 | 约 6 |
| phase3：第 7、9 行 HealthBench O | 254 |
| phase3：里程碑检查 | 14 |
| phase3：MAQuE O（学习行与固定行种子 2–3） | 约 58 |
| 已花试点 | 28 |
| **合计** | **约 520**（上限 1,000） |

每次提交前由 `paid_formal.sh` 检查上限。

## 待办

- 经验检索的 jina-v3 + bge-reranker 敏感性分析：需在只有 transformers 的环境里实现。
- 第 10、12、13、14 行和 §4.4 的分析不在本轮范围内。
- 解封：在第 5–10、12 行全部有 `frozen.json` 之前不查看分数。

## 12-03 01:10 更新：停用 OpenAI API（Am38）与相同系统规则（Am37）

上文的栈 O 计划（phase1 的 GPT-5、GPT-4.1 与 gpt-4o-mini 步骤，phase3 的官方测试，费用预估）作废，保留原文以存档。两份旧调度脚本另存为 `runs/hbench/test/phase{1,3}.O-plan.sh.bak`，从未运行。

**用户指令（经协调者转达，00:55）。** 在用户明确重新允许之前，不发起任何新的付费调用。执行情况：

- **开关。** 00:55 建立 RAID `runs/hbench/NO_API`（只读）。只要这个文件存在，所有付费路径都会拒绝：
  - 付费封装 `paid_formal.sh`、`hb_paid.sh`、`hrsi_paid.sh` 在开始时和读取 key 之前各检查一次，退出码 5；
  - Python 入口（`hbench`、`hbench.maque_batch`、`hrsi`、`hrsi.baselines`、`hrsi.meta_eval`）经 `hbench/api_guard.py`：带 `HBENCH_ALLOW_REMOTE=1` 启动时直接拒绝；否则清掉 key 与远程开关，hbench 便拒绝构建任何远程角色；
  - Batch 的上传和提交（`hbench/openai_batch.py`）也拒绝。
- **测试。** 三个封装都拒绝且没有建目录；两个入口带远程开关时拒绝；不带开关时，远程角色在构建阶段就报 PermissionError；Batch 提交拒绝。
- **在途作业。** P2 的 HealthBench H1 GPT-4.1 Batch 评分进程在 00:52–00:55 之间被外部终止，不是本代理所为。批 12 仍在 OpenAI 端运行，已由 `runs/hbench/api_stop/cancel_and_account.py` 取消。这个脚本只发不计费的管理请求（列表、取消、查询、取结果文件），然后按结果文件里的 usage 把 H1 已产生的费用补记进试点账本，结果文件存进 run 目录的 `batch/`。取消时发现 hbench 自带的 cancel 请求缺 Content-Type 会被拒（HTTP 400），已修。
- **花费。** 取消的 Batch 只有一个：`batch_6b10fdb0edc48190ac68085603237cdd`，92 条中完成 88 条。该 key 下列出的 28 个 Batch 中，只有它未结束。
  - H1 的批 0–2 在 OpenAI 端失败，不计费；批 3–12 共 854 条评分，计 1.563946 美元，已补记。
  - 截至停用的总花费为 24.81 美元（P1 16.44，P2 8.37，连通测试 0.0008），正式阶段为 0。
  - Am38 起初把 P1 / P2 拆分算错，已追加更正 Am38-corr。
- **其他进程。** `finish_O.sh` 等的输入不会再来，本代理已停掉它；它本身不调 API。phase1、phase3 的旧驱动也已被外部终止。
- **改写后的 phase1、phase3。** 只用栈 A，已重新启动并在等待。phase2（栈 L）不变。
  - D3 改在栈 A 上比较两种提示：MAQuE 由 gpt-oss-120b 读准确率，HealthBench 用栈 A 评分。
  - 固定行与学习行的 MAQuE、HealthBench 全部用栈 A。
  - GPT-5 一列取消；12-11 之前约 30 美元的 GPT-5 复核窗口因此错过。
  - Am21 的里程碑复核取消。
  - 只读本地的 P2 / P1 重读保留，作为官方与本地一致性的证据。
  - D7 的元评测与患者格式检查保留。
- **论文。** 主表改在栈 A 上，用试点中官方与本地栈的一致性作为效度证据。

**相同系统规则（Am37）。**

- HealthBench 三个 harness RSI 运行都没有任何编辑通过门控（3 轮 × 3 个种子），冻结的 harness 与 $H_0$ 的内容哈希逐字节相同，即第 1 行系统。
- 因此“harness RSI − Qwen3-8B”在 HealthBench 上是退化的对比（按构造 Δ = 0），如实报告为“3 轮 × 3 种子无编辑通过门控”。
- 第 9 行的 HealthBench 数字取第 1 行同配对种子的数字，标为“identical system”。
- 官方提示的种子间方差来自栈 A：第 1 行 HealthBench 另跑种子 2、3。
- 同一规则用于 MAQuE，以及任何冻结时与 $H_0$ 相同的学习运行：不单独测试，由第 1 行同配对种子的运行代替。对照表见 `python -m hrsi.identical` 写出的 `runs/hrsi/identical_systems.json`，phase3 据此跳过。

**门控统计。** 每个提案的筛选与确认统计都已由循环记录：

- 筛选统计：n、d̄、SD、置换 p、是否入围；
- 确认统计：n、d̄、p；
- 护栏：各指标的界与是否通过；
- 决定与原因。

`python -m hrsi.gate_report` 把它们汇总到 RAID `runs/hrsi/gate_stats/`：每个运行一份 jsonl，另有 `proposals.csv` 和带源文件 sha256 的 `summary.json`。phase3 开始时会在全部主运行冻结后重写一次。

12-03 01:05 的汇总（MAQuE 仍在运行）：56 个提案，接受 0 个，各类决定如下：

| 决定 | 个数 |
|---|---:|
| 筛选拒绝 | 52 |
| 静态校验拒绝 | 1 |
| 确认拒绝 | 2 |
| 入围但非最佳 | 1 |

| 运行 | 提案数 | 最大筛选 d̄ | 最小筛选 p | 进入确认 |
|---|---:|---:|---:|---|
| HealthBench 6221 | 12 | −0.0095 | 0.72 | 无 |
| HealthBench 1731 | 12 | +0.0029 | 0.44 | 无 |
| HealthBench 9083 | 12 | +0.039 | 0.0068 | 2 个 |

HealthBench 9083 进入确认的两个提案：

| 轮次 | 确认 d̄ | 确认 p | 未过的护栏 |
|---:|---:|---:|---|
| 第 2 轮 | −0.023 | 0.97 | s、axis_accuracy |
| 第 3 轮 | +0.0046 | 0.34 | 三项 |
