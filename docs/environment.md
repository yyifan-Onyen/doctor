# 机器与研究环境

2026-09-28 只读核实：主机 `mgbaimlph100-02`，8 张 NVIDIA H100 80GB HBM3
（每卡报告 81559 MiB），驱动 580.173.02。GPU 空闲状态每次启动前重新检查；
tmux pane 空闲不代表 GPU 可用。训练与推理资源按本次用户指定或已授权的排队规则分配。

所有命令从 `/home/local/PARTNERS/yz646/virtual_clinic/digital_doctor` 执行（2026-11-11 展平目录后的位置）。

| 用途 | 环境 / 位置 |
| --- | --- |
| 实验控制器（采集、选样、计分、汇总、ReAct，只用标准库）、vLLM 推理（医生与阅读器：r5 起 Qwen3-14B，r4 及以前 gpt-oss-20b）、TRL GRPO 学习器、论文表格与作图 | conda `doctor-rsi`：医生 RAID `envs/doctor-rsi`，由 [environment.yml](../environment.yml) + [requirements-runtime.lock.txt](../requirements-runtime.lock.txt) 建立 |
| LoRA SFT（LlamaFactory）、PEFT 一致性核对 | conda `doctor-rsi-sft`：医生 RAID `envs/doctor-rsi-sft`，由 [environment-sft.yml](../environment-sft.yml) + [requirements-sft.lock.txt](../requirements-sft.lock.txt) 建立 |
| 代码 | `drsi/`；训练框架为上游 checkout `third_party/LlamaFactory/`，不直接修改 |
| 数据、模型、checkpoint、运行产物 | 医生 RAID：`data/`、`models/`、`checkpoints/`、`runs/`（见 [AGENTS.md](../.agent/AGENTS.md)） |
| 早期 TACT 流程（已移出仓库） | 医生 RAID `archive/tact-legacy-20261130/`（原 `stage1_label/`、`stage2_train/`、`stage3_eval/` 及其数据与缓存） |

启动脚本显式选择解释器和仓库工作目录，不依赖 tmux pane 恰好激活的环境：`drsi/env.sh` 导出 `DRSI_ENV`、`DRSI_SFT_ENV` 及解释器 `DRSI_PY`（runtime）、`DRSI_TRAIN`（SFT）。
凭据仅从本项目 `.env` 或进程环境读取，禁止默认加载父目录或兄弟项目的配置。

## 两个 conda 环境（2026-12-01 起）

| 环境 | 核心版本 |
| --- | --- |
| `doctor-rsi` | Python 3.11、cuda-nvcc 13.0、ninja；vLLM 0.22.1、torch 2.11.0（CUDA 13）、Transformers 5.5.4、PEFT 0.20.0、TRL 1.17.1、accelerate 1.13.0、matplotlib 3.11 |
| `doctor-rsi-sft` | Python 3.11；torch 2.6.0+cu124、Transformers 4.57.6、PEFT 0.18.1、TRL 0.24.0、datasets 4.0.0、accelerate 1.11.0（LlamaFactory 0.9.6.dev0 @ `97b32d3` 支持的范围） |

**为什么是两个。** LlamaFactory 在加载模型模块时无条件 `from trl import AutoModelForCausalLMWithValueHead`，TRL 1.x 已删除这个类；上游最新版（2026-12-01 核对）仍然如此，并限制 `trl<=0.24`、`datasets<=4.0.0`。GRPO 必须用 TRL 1.17.1，所以 SFT 不能并入推理/GRPO 环境。原先的控制器 venv（`.venv`，系统 Python 3.10.12）只用标准库，已并入 `doctor-rsi`。

**建立。** `bash drsi/setup_envs.sh` 在医生 RAID 的 `envs/` 下用 `conda env create -p <前缀> -f <规格>` 建立两者（已存在则跳过），设 `CONDA_PKGS_DIRS`、`PIP_CACHE_DIR` 到项目 `cache/`、`CONDA_REGISTER_ENVS=false`，并把安装清单写到 `envs/<环境名>.freeze.txt`。本机连不上 conda.anaconda.org，`~/.condarc` 的清华镜像只有约 40 KB/s，脚本默认 `CONDA_CHANNEL_ALIAS=https://repo.prefix.dev`。别的机器上直接 `conda env create -f environment.yml`（名为 `doctor-rsi`）和 `conda env create -f environment-sft.yml`（`doctor-rsi-sft`）。本机前缀不登记到 `conda env list`，用 `conda activate <前缀>` 或直接调用 `<前缀>/bin/python`。

**冒烟测试（2026-12-01，新前缀）。** 两个环境的 `pip freeze` 与版本锁逐行一致。`doctor-rsi` 起 1.7B / 4B 推理服务（医生 + 20B 阅读器）并完成 ReAct 开发集与测试；TRL `GRPOTrainer` 在 1.7B 上跑 10 步（4 个配置，运行名 `grpo-r4-smoke-1p7b`，65 秒）并完成开发集与测试评估。患者项目的 SFT 冒烟任务表明新 SFT 栈与旧 `conda-envs/doctor` 同栈环境逐步 loss 相同。

**历史环境。** `conda-envs/doctor`（只读）和 `envs/runtime` 已不再被代码引用；`envs/inference`（以 sarl 为底的 venv）于 2026-12-01 确认无引用后删除。

## 论文 PDF 编译（Tectonic）

论文主文件为 `docs/paper/naacl/Doctor_RSI.tex`，用 **Tectonic 0.17.0** 编译。
仓库根目录的统一入口为 `bash docs/paper/naacl/compile.sh`，输出 `docs/paper/naacl/Doctor_RSI.pdf`。Tectonic 是基于 XeTeX 的独立 LaTeX 引擎，
用 `-X compile` 时会自动多次运行 XeTeX 和 BibTeX；它不是 conda 环境，机器上也没有装系统 TeX Live，
所以 `pdflatex`、`bibtex`、`latexmk` 都不存在，属正常情况。

| 项目 | 2026-10-12 核实状态 |
| --- | --- |
| 可执行文件 | `~/.local/bin/tectonic`（已在 PATH 中，直接用 `tectonic`）：官方 release `tectonic-0.17.0-x86_64-unknown-linux-musl` 的单个静态二进制，2026-10-12 从 `/tmp/patient-dev-tables-ulplu2gg/tools/tectonic` 复制过来，SHA-256 `a98aa59ad5c1df39a6c9e56cbfc5088f2b11d6c179c0130b97998e4bd46a46da` |
| 宏包缓存 | `~/.cache/tectonic`（约 44M，用户级）；首次编译时下载，之后离线复用 |
| 输出 | 当前主文件为 `Doctor_RSI.tex`，默认生成 `docs/paper/naacl/Doctor_RSI.pdf`；该文件和 aux 等中间文件已被 `.gitignore` 忽略 |

```bash
cd /home/local/PARTNERS/yz646/virtual_clinic/digital_doctor/docs/paper/naacl
tectonic -X compile --keep-logs Doctor_RSI.tex
```

2026-10-12 用上述命令编译：有缓存时约 2 秒，生成 19 页，无 overfull、无未定义引用；`lineno.sty` 第 296 行报 UTF-8 替换警告，
不影响输出。`--keep-logs` 会保留 `naacl.log` 和 `naacl.blg`。

- 旧位置 `/tmp/virtual_patient_latex_tools/tectonic`（2026-10-08 记录）已被 `/tmp` 清理，不再可用。
  如果 `~/.local/bin/tectonic` 也丢失，先 `find / -maxdepth 6 -name tectonic` 找有没有残留副本，按上面的 SHA-256 核对；
  没有的话重新下载同版本 release。
- `~/.conda/environments.txt` 仍登记着无名环境 `/tmp/claude-…/1b54860d…/scratchpad/texenv`（某个历史会话用
  `mamba create -p … tectonic` 建的临时环境）。2026-10-12 核实该目录已被清理，`conda env list` 里只剩一条失效记录；本项目不依赖它。

## 已遇到的环境问题

- 不复用 Conda 的 `HOST` 变量作为服务监听地址；评测启动器使用 `VLLM_HOST`。
- 既有评测作业显式使用 `/usr/bin/gcc`、`/usr/bin/g++`，避免 tmux 继承不存在的 Conda 编译器。
- FastAPI 曾与 instrumentator 不兼容，已固定到上表版本；变更依赖后需重新验证服务启动。
- 模型缓存、checkpoint 和 ZeRO 优化器分片占用较大；启动前检查实际挂载点、剩余空间和输出目录。

实验状态与结果见[当前进度](progress.md)。
