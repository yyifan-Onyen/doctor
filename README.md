# DoctorRSI

**[Benchmark 数据、测试划分和读取示例](data/README.md)** · [MAQuE](data/maque/) · [HealthBench](data/healthbench/) · [DoctorRSI 成对病例](data/doctor-grounded/)

医生模型问出患者的回答之后，解释是否随答案改变？本项目用成对模拟问诊研究这个问题：同一对病例只改目标物件的一项患者披露，结构化解释按隐藏病例键精确计分，一对两条都答对才算解释随证据改变。DoctorRSI 让医生逐轮采集自己的问诊、按病例键筛选、再用 LoRA SFT 训练自己，与 Vanilla、ReAct、一次性 SFT、GRPO 在相同预算下比较。医生为原版 Qwen3-1.7B / Qwen3-4B（关闭思考），阅读器为冻结的 gpt-oss-20b。[研究目标](.agent/GOAL.md) · [实验运行说明](drsi/README.md) · [Qwen3 实验报告](docs/exps/2026-11-30_qwen3_grounded.md) · [论文源码](docs/paper/naacl/Doctor_RSI.tex)

项目根目录为 `/home/local/PARTNERS/yz646/virtual_clinic/digital_doctor`，命令均从该目录运行。项目约定见 [AGENTS.md](.agent/AGENTS.md)。

```text
drsi/                       DoctorRSI：问诊协议、推理进程、采集、训练与评测
  grounded/                 成对证据使用任务（主实验）：病例、计分、DoctorRSI、SFT/GRPO/ReAct 基线、消融
  *.py                      早期自由问诊协议（迁移检查）与共用组件（chat 模板、推理进程、RPC）
third_party/LlamaFactory/   LoRA SFT 使用的上游 checkout，不直接修改
docs/                       进度、环境、实验报告与论文
  exps/                     每个日期 / 运行一篇实验报告
  paper/naacl/              论文 LaTeX、结果表、图和制表脚本
.agent/                     研究目标、文献综述与项目约定
```

公开的评测数据见 [data/](data/)。私有数据、模型、checkpoint 和运行产物保存在 `/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/`，不进入 Git。早期 TACT 流程（技能标注 `stage1_label/`、训练 `stage2_train/`、旧评测 `stage3_eval/`）已于 2026-11-30 移出仓库，原样存放在 RAID 的 `archive/tact-legacy-20261130/`。

## 结果索引（harness RSI 方向，2026-12-02 起）

| 日期 | 记录 | 内容 |
|---|---|---|
| 2026-12-05 | [论文定稿：占位符清零](docs/exps/2026-12-05_paper_final.md) | 论文 39 页、正文 8 页、占位符为零；开销表由日志生成（调用数、token、墙钟；GPU 小时未计量，不报）；病例框逐字取自账本与封存测试；7 条待核实文献全部核到来源；严格通读收紧 16 处说法；无新实验、无 GPU、无 API；Am47 |
| 2026-12-05 | [GPU 0–1 上的方法消融](docs/exps/2026-12-05_ablations_gpu01.md) | 只筛选即接受（A2b）HealthBench 测试 −5.6 / −3.3；无门控（A2a）MAQuE 覆盖率 −5.8、准确率 −4.6，HealthBench −2.5 / +1.4；从手写提示出发（A6）全门控在 MAQuE 接受 1 条规则，覆盖率 +3.6，只到官方提示的水平；均为单次迭代、探索性；Am45 / Am46 |
| 2026-12-05 | [RQ2 入论文、§4.10 核查与 GPU 0–1 消融安排](docs/exps/2026-12-05_rq2_and_validation.md) | RQ2 各项检查分不开 Doctor-R1 与基座（E1 −2.6，E3 −0.8，E5 −1.3，区间含 0）；评分随长度上升；J_beh 与 J_same 核查的 κ；读取器重读 7.9% 判定改变；Am43 / Am44 |
| 2026-12-05 | [A 栈主表、论文 RQ1 与消融上限](docs/exps/2026-12-05_main_table_stackA.md) | 主表（第 1–3、5–8 行）、与第 1 行的差及显著性、Am39 判定、数据异常、Am41 / Am42；论文在 [docs/paper/acl_hrsi/](docs/paper/acl_hrsi/README.md) |
| 2026-12-03 | [基线与测试阶段安排](docs/exps/2026-12-03_baselines_test_phase.md) | GEPA、ACE、经验检索的实现，测试排程，栈 A |
| 2026-12-02 | [试点 P2](docs/exps/2026-12-02_hrsi_pilot.md) · [冒烟测试](docs/exps/2026-12-02_hrsi_smoke.md) · [迭代池](docs/exps/2026-12-02_hrsi_pools.md) | 一轮 harness RSI、protocol_v1 冻结、池与隔离清单 |
| 2026-12-02 | [试点 P1](docs/exps/2026-12-02_pilot.md) · [hbench 管线](docs/exps/2026-12-02_hbench_setup.md) | 官方与本地评委的对照、管线与冒烟结果 |

更早的成对病例方向（DoctorRSI）的结果见 [docs/progress.md](docs/progress.md)。

## 运行

```bash
PY=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/envs/doctor-rsi/bin/python   # conda 环境 doctor-rsi（environment.yml）
# 成对证据使用任务的完整流程（单机默认设备）；医生为 Qwen3-1.7B 或 Qwen3-4B，关闭思考
$PY -m drsi --model 1.7b
$PY -m drsi --model 4b

# 早期自由问诊协议（迁移检查）
$PY -m drsi --protocol interview --model 4b

# 共享 GPU 上的分作业运行（推理服务 + 各控制器），见 drsi/README.md
bash drsi/grounded/jobs.sh <job>          # 2026-12-02 起 r5：4 轮 x 10 步，阅读器 Qwen3-14B（关 thinking），GPU 1/4/5/6
bash drsi/grounded/launch_qwen3.sh <job>  # 2026-11-30 的 8 轮 x 5 步研究（历史）

# 从逐例记录重算论文表格，并编译论文
python3 docs/paper/naacl/scripts/export_qwen3_results.py
bash docs/paper/naacl/compile.sh
```

两个 conda 环境（`doctor-rsi`：推理、GRPO、控制器；`doctor-rsi-sft`：LlamaFactory SFT）由 [environment.yml](environment.yml)、[environment-sft.yml](environment-sft.yml) 和 `bash drsi/setup_envs.sh` 建立。GPU 分配、环境变量与恢复规则见[实验运行说明](drsi/README.md)，环境与论文编译见 [environment.md](docs/environment.md)，文档索引见 [docs/README.md](docs/README.md)。
