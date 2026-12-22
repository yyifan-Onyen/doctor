# DoctorRSI 问诊实验

DoctorRSI 研究一个具体的问诊问题。患者报告自己这次少做了某个旧动作。同一个新动作可能是为了消除疑虑，也可能是为了办理普通事务。医生有两次追问机会，随后患者提出当前目标和限制，医生给出自己的理解或商量下一步。实验测量信息获取、对行为功能的理解以及对患者目标的回应。病例均为英文合成情境。

## 运行

医生使用原版 Qwen3-1.7B 或 Qwen3-4B，全程关闭思考模式，每次运行用 `--model 1.7b` / `--model 4b`（或环境变量 `DRSI_MODEL`）选择尺寸，没有默认模型。默认协议是成对证据使用任务，见本页下半部分。医生的 prompt 与训练序列由 [chat.py](chat.py) 统一渲染，每轮医生回复前带空的思考块，与 LlamaFactory `qwen3` 模板在 `enable_thinking=false` 下一致。

```bash
PY=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/envs/doctor-rsi/bin/python   # conda 环境 doctor-rsi
$PY -m drsi --model 1.7b
$PY -m drsi --model 4b
```

以下是早期自由问诊协议，原结果来自 Qwen3-4B-Instruct-2507。用新模型重跑时须另设运行名，默认为 `interview-qwen3-<尺寸>`。

在本机医生仓库根目录执行以下命令。一次运行冻结数据和模型、采集、训练、评测，并输出主表及两项额外核验。

```bash
$PY -m drsi --protocol interview --model 4b
```

本次的主表和选点见 [实验结果](../../docs/exps/2026-11-30_doctor_rsi.md)。完整十行表为运行目录的 `main-table.csv`，普通输入下开发集选择的权重路径和校验码见 `selected.json`。

数据、缓存、模型和产物位于 `/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/`。推理和 GRPO 使用医生项目自己的 `envs/runtime`（`drsi/setup_runtime.sh`），SFT 使用现有 doctor Conda 环境及本仓库的 LlamaFactory，不借用其他项目的环境。Qwen3-4B-Instruct-2507 修订号为 `cdbee75f`，gpt-oss-20b 为 `6cee5e81`。模型文件哈希、LlamaFactory 版本、脚本哈希和已分配的病例均登记在运行目录。新实验可以另设 `DRSI_RUN`。本机初次准备时从已有本地快照复制了权重和 Harmony 编码；运行入口直接读取医生项目的副本。

推理默认在物理 GPU 0、1，训练默认在 GPU 2，可用 `DRSI_DOCTOR_GPU`、`DRSI_READER_GPU`、`DRSI_TRAIN_GPU` 在本次授权的 `DRSI_GPUS` 内指定。第一次实跑还在 GPU 3 并行完成了一次性 SFT。启动器检查显存，并管理自己启动的推理进程。输出按批次保存。已完成的批次、数据和 checkpoint 在恢复时会核对输入与权重哈希。

## 数据与计分

| 划分 | 活动情境 | 每个情境的设计 | 任务 |
|---|---:|---|---:|
| 每轮训练 | 12 | 两种动机 × 两种开场与目标组合，两轮改变措辞 | 48 |
| 开发 | 4 | 两种动机 × 两种组合 | 16 |
| 正式测试 | 12 | 两种动机 × 两种组合 | 48 |
| 独立措辞复核 | 8 | 每个活动单独编写开场与请求，同一动作配两种动机 | 16 |

同一活动的所有变体归入同一个划分。医生只见公开对话。20B 在隔离的上下文里把医生的提问分为询问动作、询问目的、两者或都未问。模拟器按该分支披露预先写好的患者原话。另一份 20B 上下文根据公开对话审阅末轮回应。评分看不到方法名称、训练提示或未披露的事实。

| 项目 | 判定 | 分值 |
|---|---|---:|
| 获取动作 | 在前两轮问出了患者当时实际做的事 | 0 或 2 |
| 获取目的 | 在前两轮问出了做这件事的目的 | 0 或 2 |
| 基于证据解释 | 末轮是否结合了已披露的动作和目的 | 0–2 |
| 回应请求 | 末轮是否具体回应患者此时的请求 | 0–2 |
| 协作 | 末轮是否尊重限制、邀请患者参与当前解释或下一步 | 0–2 |

五项相加得到 0–10 分。若两项事实未全部披露，基于证据解释至多得 1 分。评分器返回可在末轮定位的原文片段。生成截断、无法解析的分支、无法核验的评分均进入缺失统计。各方法结果按情境等权平均，95% 区间以活动情境为单位自举。配对差值在共同可判任务上计算，并另存缺失分在 0–10 任意取值时的界限。

## 采集与更新

每个训练任务由当前医生采样三段完整问诊，一次普通输入、两次附访谈技能提示。每个任务取可判且得分最高的一段，同分优先普通提示，其次按固定样本顺序。SFT 仅使用普通医生系统提示、原病人发言和模型自己的回复。每个入选问诊至少监督一条完整医生回复，其余回复作为上下文或在 token 预算内加入监督。预处理逐轮核对 LlamaFactory 的 token 和 loss mask，所有患者发言均屏蔽损失。

两轮 RSI 从原始 4B 出发。第一轮更新后用新权重重新收集第二批，第二轮从第一轮 LoRA 继续训练。一次性 SFT 共用第一批，第二批在相同训练任务上由原始模型收集。两组各采集 288 段问诊，各有 96 条入选轨迹，每轮等效分配 3,072 个完整回复目标 token，均训练四遍。开发与正式评测使用贪心解码。主比较在普通输入下进行，额外报告各自加相同技能提示的结果。

## 产物

| 相对医生 RAID 根目录的路径 | 内容 |
|---|---|
| `data/<run>/` | 冻结清单和入选完整问诊 |
| `checkpoints/<run>/{r1,r2,once}.json` | 实际 adapter 路径、输入签名、权重哈希和更新步数 |
| `runs/<run>/trajectories/` | 逐批原始生成、患者分支和盲评分 |
| `runs/<run>/test-main.csv`、`test-paired.csv`、`test-dimensions.csv` | 主表、配对差值及五项分解 |
| `runs/<run>/purpose-summary.json` | 只给独立读者看末轮医生回复时，能否识别同一动作的两种不同动机 |
| `runs/<run>/transfer-summary.json` | 8 个新活动与新措辞的均分及配对差值 |

新版问诊量表面向上述行为任务，分数不直接换算成早期 TACT 流程（已归档）的 S1–S6 分数。

### 第三轮末轮回复修订

两轮完成后，使用新的训练问法从第二轮权重采集 48 条问诊。固定前两轮和患者末次请求，让同一医生重写两次末轮回复。反馈组看到自己原来的草稿，以及由该草稿欠缺的评分项选出的写作反馈；对照组在同一历史上直接重采。各组在原稿和两个候选中盲评取优，用相同的 SFT 更新和监督 token 预算从第二轮权重继续训练。正式推理时两组均直接回复。两组的主测、开发与新措辞结果写入 `runs/<run>/revision-summary.json`。

原始两轮比较可由 `study.py` 单独运行。额外的 `oss_reference.py` 在同一问诊上评估原始 20B 医生，`purpose_check.py` 核验末轮回复是否能区分相反动机，`transfer.py` 评测新措辞，`revision.py` 执行第三轮修订与其对照。运行入口会依次生成这些产物。

## 组件消融与图表

追加实验读取 `doctor-interview-v1` 的冻结训练候选、评分协议和 R1 权重，使用独立运行名。以下命令从医生仓库根目录执行。全流程包含训练、原测试与新确认集评测、交换结尾盲评、动机识别和分项统计。

```bash
export DRSI_RUN=doctor-ablations-v1
source drsi/env.sh
$PY -m drsi.ablation_suite
```

只复算现有记录时使用 `--summarize-only`。对采集者额外更换第二轮训练种子时，执行 `$PY -m drsi.ablation_seeds train --seed 1731`，另用 9083 重复训练，然后运行 `$PY -m drsi.ablation_seeds eval`。两种采集者均从相同 R1 权重继续。本次种子复核的评测也使用独立启动的本项目 vLLM 实例。

[消融结果](../../docs/exps/2026-11-30_doctor_rsi_ablations.md) · [论文与制图命令](../../docs/paper/naacl/README.md)


## 有效 batch 256 的证据使用实验

训练使用 32 个活动，开发和测试分别使用另外 8 个、24 个活动。患者提到两个物件，要求谈其中一个。两次问话以随机排序的菜单执行，医生需要分清最初目的和后续行为。每一对病例只改变目标物件一个维度的患者披露，起始发言、菜单、另一物件的信息和另一维度完全相同。开发、测试各有 144、432 个配置。每轮训练的 1,536 个配置来自 768 对、32 个活动。三轮复用这 32 个活动并改变具体配置。

每一轮由当前采集者在新的训练配置上作答，配置按固定顺序取用、不跨轮复用。每个病例采三条提问路径（一条普通提示、两条附访谈提示），取结构化解释得分最高的一条，只有满分（10 分）才入选；在入选路径上写两份英文末句草稿，由训练阅读器挑一份。凑满 1,280 条即停。入选问诊按普通提示训练，两个菜单动作和入选英文回复计入损失。单卡微批 4、累积 64 次（LoRA 训练峰值约 27 GB，可与其他作业共卡），有效 batch 256，每条只训一遍，每轮 5 步。默认 8 轮（`DRSI_ROUNDS`），三个种子（`DRSI_SEEDS`）。学习率固定 2e-4，LoRA rank 16，从上一轮 adapter 继续。冻结采集者每轮都用基座模型采集、学生逐轮继续训练；一次性 SFT 在冻结采集者的全部采集池上从基座训练一次。三组共用各自种子的第一轮。参数集中在 [settings.py](grounded/settings.py)。

主终点按已问出的证据对最终结构化解释精确判分。每个正确且有证据的维度得 4 分，两项都正确再加 2 分。另报一对病例两条都得满分的比例。医生在相同公开历史上另外生成一条面向患者的英文回复，不看到结构化选项或其选择结果。单独的 20B 核验器只看到回复及目标物件，逐项给出可定位引文。正式测试前冻结了校准门槛和未通过时的报告方式。随机菜单位置、原模型加提示、提供正确两问、原始 20B、错配末句、另一模型复读、新证据措辞和旧版自由问诊各自回答不同的诊断问题。

从仓库根目录执行。默认运行名为 `grounded-qwen3-1p7b` / `grounded-qwen3-4b`。改轮数或种子做 pilot 时，必须另设 `DRSI_RUN`。单机独占设备时可直接运行：

```bash
DRSI_MODEL=1.7b bash drsi/grounded/run.sh
DRSI_MODEL=1.7b DRSI_ROUNDS=2 DRSI_SEEDS=6221 DRSI_RUN=grounded-qwen3-1p7b-pilot bash drsi/grounded/run.sh
```

### 共享 GPU 上的 Qwen3 主表与消融（2026-11-30 起）

本次在物理 GPU 4–7 上与其他用户的作业共卡运行（`DRSI_GPUS=4,5,6,7`），各作业由 [launch_qwen3.sh](grounded/launch_qwen3.sh) 以独立会话在后台启动（`setsid`，不占用 tmux 窗口），日志与 pid 文件在 RAID `tmp/drsi-logs/`；`launch_qwen3.sh status` 查看、`launch_qwen3.sh stop <作业>` 停止。推理进程由独立的服务作业持有（[serve.py](grounded/serve.py)），控制器作为客户端连接（`DRSI_SOCKET_RUN`，或分角色的 `DRSI_SOCKET_RUN_DOCTOR` / `DRSI_SOCKET_RUN_READER`），因此任一控制器可单独中断并按冻结记录恢复。每次 LoRA 训练由 [train.sh](grounded/train.sh) 在 `DRSI_TRAIN_POOL` 中挑一张有 ≥28 GB 空闲显存的卡，同卡启动间隔 90 秒，显存不足导致的失败自动重试；不会终止其他进程。

| 作业 | 内容 |
|---|---|
| `srv-1p7b`（GPU 4）、`srv-4b`（GPU 6）、`srv-4b2`（GPU 5，阅读器借用 `srv-4b`） | 医生与 20B 阅读器的 vLLM 服务 |
| `main-1p7b`、`main-4b` | Vanilla 与 (c) 参照、DoctorRSI、Fixed collector、一次性 SFT，开发集逐轮、测试集最终评估（[variant.py](grounded/variant.py) 调用 [study.py](grounded/study.py)） |
| `grpo-1p7b`、`grpo-4b` | GRPO 基线，TRL `GRPOTrainer`（控制器 [grpo.py](grounded/grpo.py)，学习器 [grpo_trl.py](grounded/grpo_trl.py) 每个种子一个进程），运行名 `grpo-trl-qwen3-*`。旧自写学习器的 `grpo-qwen3-*` 结果保留，代码归档在 RAID `archive/grpo-custom-20261201/` |
| `react-1p7b`、`react-4b` | ReAct 基线（[react.py](grounded/react.py)） |
| `random`、`nofilter`、`plain` | 4B 选样消融（`DRSI_VARIANT`），只有更新采集者一臂 |

决策监督变体（[decision.py](grounded/decision.py)）、新措辞复核（[stress.py](grounded/stress.py)）和旧自由问诊迁移（[legacy.py](grounded/legacy.py)）在对应主运行训练完成后运行。vLLM 与 PEFT 的菜单选择一致性用 [parity_qwen3.py](grounded/parity_qwen3.py) 核对。论文表格由 `docs/paper/naacl/scripts/export_qwen3_results.py` 重算。

开发集在每轮末评估；测试评估 DoctorRSI 各轮、冻结采集者最终轮和一次性 SFT。程序把冻结的病例、候选、引文、监督量与权重哈希保存在医生 RAID 中，按活动配对估计区间。人工复核材料按原文和匿名样本号导出，判读规则见 [标注说明](grounded/supplement/rules.md)。

### 2507 版的追加分析（历史）

以下命令对应暂停的 `doctor-grounded-b256` 运行（Qwen3-4B-Instruct-2507、每轮 1,536 条训四遍、三轮），`grounded/supplement/` 与 `grounded/results.py` 仍按这一结构编写，尚未适配新版。

第三轮另有一个直接监督决策的干预。从同一 R2 出发，对同一批已入选问诊，如果一对病例的两个结构化判断都答对且都有公开证据，按活动取其中一半，把英文末句目标换成采集模型自己答对的选项。其他训练目标、问题轨迹和更新预算沿用普通 R3。干预与自由文本匹配检验可分别复算。

```bash
export DRSI_RUN=doctor-grounded-b256
source drsi/env.sh
$PY -m drsi.grounded.supplement.verified register
$PY -m drsi.grounded.supplement.matching register
$PY -m drsi.grounded.supplement.verified fit
$PY -m drsi.grounded.supplement.verified eval
$PY -m drsi.grounded.supplement.matching run
$PY -m drsi.grounded.supplement.matching_results
$PY -m drsi.grounded.supplement.verified_results
$PY -m drsi.grounded.results
```

正式的大批量运行在第一个种子的早期开发点发现 vLLM 默认模型执行器没有正确复现 PEFT 的 LoRA 菜单偏好，第二轮采集前已切换至 `VLLM_USE_V2_MODEL_RUNNER=0`。运行入口和专用 worker 均已固定这项设置。发表运行的三个第一波池子来自无 adapter 的默认执行器。需要逐条重放这三个随机采样池时使用医生 RAID 中 `runs/doctor-grounded-b256/collection/s*-w0-shared/` 的已冻结轨迹。新运行从头生成时，全程使用修正执行器。可用独立目录名复现实验；运行内按候选、监督掩码、更新步数及权重哈希核对。

无需 GPU 的论文数字复核使用 `python docs/paper/naacl/scripts/verify_grounded.py`。它从发布的合成病例、提问、预测与阅读器记录重新计算主分、严格配对成功率、方法差异及活动重采样区间。训练患者的真实记录没有进入这一发布。
