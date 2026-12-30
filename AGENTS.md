# digital_doctor 工作环境与安全红线

医生项目（DoctorRSI）在多人共享的 GPU 服务器上运行。命令从医生项目根目录执行。代码在 `drsi/`（成对证据使用任务在 `drsi/grounded/`），训练框架为未改动的上游 checkout `third_party/LlamaFactory/`。早期 TACT 流程的 `stage1_label/`、`stage2_train/`、`stage3_eval/` 已于 2026-11-30 移出仓库，原样存放在医生 RAID 的 `archive/tact-legacy-20261130/`。[项目说明](../README.md) · [研究目标](GOAL.md)

## 实验规则

1. **不能轻易修改 [GOAL.md](.agent/GOAL.md)。** 只有用户明确要求时才改。实验中发现它需要调整，先向用户说明，同意后再改。
2. **按 GOAL.md 做实验。** 开始前先重读一遍，实验设置、对照、指标和执行顺序都照它来。
3. **每次实验都记录在 `docs/experiment/` 下。** 文件名用“日期_主题.md”，写明设置、命令、结果和产物位置，失败的实验也要记。2026-12-30 之前的记录留在 `docs/exps/`。
4. **记得 push 到 GitHub。** 代码、文档和实验记录有更新，就及时 commit 并 push。

## 可写范围

| 用途 | 位置 |
|---|---|
| 代码、配置、文档和实验报告 | `/home/local/PARTNERS/yz646/virtual_clinic/digital_doctor/`。实验记录按日期和主题放在 `docs/experiment/`。 |
| 新下载、数据、模型和运行产物 | `/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/`。首次运行时按需创建对应子目录。 |

核对环境变量展开、符号链接解析后的实际写入路径。修改同级项目或工作区共用文件须有对应任务授权。医生项目独立维护代码、数据和配置。复用其他项目的材料时，先复制所需内容并记录来源和版本，运行时只引用医生项目的副本。

## 运行环境

医生项目**只能使用自己的两个 conda 环境**，均由仓库根目录的规格文件建立（`bash drsi/setup_envs.sh`，[环境说明](../docs/environment.md)）：

| 环境 | 规格 | 用途 |
|---|---|---|
| `/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/envs/doctor-rsi`（`DRSI_ENV`，解释器 `DRSI_PY`） | [environment.yml](../environment.yml) + [requirements-runtime.lock.txt](../requirements-runtime.lock.txt)：Python 3.11、cuda-nvcc 13.0、ninja；vLLM 0.22.1、torch 2.11.0、Transformers 5.5.4、PEFT 0.20.0、TRL 1.17.1 | 实验控制器（采集、选样、计分、汇总，只用标准库）、vLLM 推理服务（医生、20B 阅读器）、TRL GRPO 学习器、论文表格与作图 |
| `/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/envs/doctor-rsi-sft`（`DRSI_SFT_ENV`，解释器 `DRSI_TRAIN`） | [environment-sft.yml](../environment-sft.yml) + [requirements-sft.lock.txt](../requirements-sft.lock.txt)：Python 3.11；torch 2.6.0+cu124、Transformers 4.57.6、PEFT 0.18.1、TRL 0.24.0、datasets 4.0.0 | LlamaFactory 预检和 LoRA SFT |

两个环境不能合并：LlamaFactory（含上游最新版）在加载时导入 `trl.AutoModelForCausalLMWithValueHead`，TRL 1.x 已删除该类，而 GRPO 必须用 TRL 1.17.1。两个前缀按路径建立、不登记到 `conda env list`。原先的 `.venv`（系统 Python 3.10 venv）已由 `doctor-rsi` 取代；旧的 `conda-envs/doctor`（只读）和 `envs/runtime` 不再被代码引用；`envs/inference` 已于 2026-12-01 删除。

- **禁止使用其他项目或他人的环境。** 包括 `conda-envs/sarl`、`conda-envs/trl`、`conda-envs/patient`、患者项目 RAID 下的 `envs/`、miniforge base 和系统 Python。禁止以它们为基础建 venv（包括 `--system-site-packages`），也禁止让 `PYTHONPATH`、`LD_PRELOAD`、`CUDA_HOME`、`PATH` 指向它们，或从中导入包、复制 site-packages。只读查看包版本可以，修改不可以。
- **新增或升级依赖**时，修改规格文件和版本锁，再在本项目 RAID 的 `envs/` 下用新前缀重建（`conda env create -p … -f …`），核对后替换旧前缀；不在 base 中安装或修改任何包。构建时设置 `CONDA_PKGS_DIRS`、`PIP_CACHE_DIR` 指向本项目 `cache/`，并设 `CONDA_REGISTER_ENVS=false`（`drsi/setup_envs.sh` 已设置）。本机连不上 conda.anaconda.org，`~/.condarc` 指向的清华镜像极慢，构建时用 `CONDA_CHANNEL_ALIAS=https://repo.prefix.dev`。实际安装清单写入 RAID `envs/<环境名>.freeze.txt`。
- **启动作业前**用 `readlink -f` 核对解释器、`LD_PRELOAD` 和 `CUDA_HOME` 的实际路径，确认它们都落在上表两个环境内。`drsi/worker.sh` 和 `drsi/grounded/grpo.py` 只使用 `doctor-rsi` 的 libstdc++ 和 nvcc。
- **训练框架。** SFT 使用未改动的 `third_party/LlamaFactory/`。GRPO 一律使用 TRL 官方的 `GRPOTrainer`（[drsi/grounded/grpo_trl.py](../drsi/grounded/grpo_trl.py)：用 `rollout_func` 和 `env_mask` 实现多轮问诊），禁止手写 GRPO/PPO 损失或训练循环，也不使用 verl。旧的自写学习器只为复核 `runs/grpo-qwen3-*` 的结果，原样存放在 RAID `archive/grpo-custom-20261201/`。2026-12-02 起的新运行名为 `grpo-r4-*`。
- 训练的 `--gpus` 和 vLLM 的 `CUDA_VISIBLE_DEVICES` 只填写本次作业获分配的设备。显存不足时调整本次作业的批量大小，或等待资源。使用 tmux 时优先复用已获准且确认空闲的 pane。

## 数据、checkpoint 和日志

下表中的路径相对于医生项目的 RAID 目录。

| 目录 | 用途 |
|---|---|
| `data/` | 访谈数据、技能标注、训练导出、评测划分和病例清单。 |
| `models/`、`checkpoints/<实验名>/` | 下载的模型权重，以及各次医生训练的权重和断点恢复状态。 |
| `runs/<实验名>/` | 作业日志、固定前缀与闭环问诊的生成记录、盲评和汇总结果。 |
| `downloads/`、`cache/`、`tmp/` | 外部资料、工具缓存和临时文件。 |

历史数据和产物按原有路径读取。新作业显式设置 `HF_HOME`、`XDG_CACHE_HOME` 和 `TMPDIR`，使其指向医生项目的 RAID 缓存或临时目录。启动前检查目标挂载点、可写性和剩余空间。RAID 不可用时停止写入。

训练（LoRA SFT 与 GRPO）和评测由 `drsi/` 的入口完成，数据、checkpoint 和运行产物一律写到上表的 RAID 目录，每次实验使用独立的运行名（`DRSI_RUN`）。冻结的协议、病例和权重哈希登记在运行目录中，改动登记过哈希的代码后须另设运行名。[实验运行说明](../drsi/README.md)

## 安全红线

1. **共享设置。** 禁止使用 `sudo`、安装系统包、修改共享 Conda 环境、系统 Python、驱动、CUDA 或调度器配置。禁止重置 GPU 或调整整卡功耗和计算模式。作业环境变量只对本次进程设置。
2. **进程与作业。** 停止或重启前，用本次启动记录的 PID 或调度器作业 ID 核对归属。同一用户名下也可能运行其他任务。禁止按进程名、端口或 GPU 编号批量终止进程。
3. **文件与清理。** 禁止访问他人的私有数据、凭据或改动他人文件。每次实验使用独立输出目录。覆盖 checkpoint、删除数据或递归清理前，列明目标并核对实际路径、归属和用户授权范围。禁止批量清理工作区根目录、RAID 根目录或共享目录。
4. **访谈与凭据。** 项目凭据只从医生项目的 `.env` 或本次进程环境读取。真实访谈、可识别信息、密钥和 `.env` 禁止提交 Git 或写入公开日志。将真实对话前缀或其他患者材料发送给外部标注、模拟患者或评审服务前，须确认用户已授权该材料和目的地。
