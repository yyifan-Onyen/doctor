# 环境

2026-12-28 重写，2026-12-31 补上训练环境。训练时期的旧环境说明（LlamaFactory、TRL、`drsi/`）见标签 `archive/revisit-2026-12-28`。

**机器**：`mgbaimlph100-02`，8 张 NVIDIA H100 80GB，多人共用。本项目只用物理卡 4–7，与 `virtual_patient` 商量后再用，每次启动前看 `nvidia-smi`。

**conda 环境，平时用**：RAID `envs/doctor-rsi`，由 [environment.yml](../environment.yml) 和 [requirements-runtime.lock.txt](../requirements-runtime.lock.txt) 建立：Python 3.11、vLLM 0.22.1、torch 2.11.0、Transformers 5.5.4、matplotlib 3.11。
**conda 环境，训练用**：RAID `envs/doctor-verl`，由 [environment-verl.yml](../environment-verl.yml) 和 [requirements-verl.lock.txt](../requirements-verl.lock.txt) 建立，命令是 `scripts/setup_verl.sh`；试跑经过见 [verl-two-steps](experiment/2026-12-30_verl-two-steps.md)。
本机连不上 conda.anaconda.org，构建时设 `CONDA_CHANNEL_ALIAS=https://repo.prefix.dev`。

**模型服务**：`scripts/serve.sh` 按 `configs/stack.tsv` 起 vLLM，只监听 127.0.0.1，只杀自己记下的 PID。换卡或换显存比例时在前面加 `GPU=6 UTIL=0.25`。所有调用都在本机，不用任何远程 API。

**代码检查**：`ruff check` 和 `ruff format`，规则在 [pyproject.toml](../pyproject.toml)。ruff 装在 RAID `tmp/lint`，不进 conda 环境。`mgate/` 随第一版论文冻结，不改格式。

**测试**：`python -m tests`（没有 pytest），`python -m tests.scripts` 打印写死的治疗师在各种规则下的得分。

**论文**：`docs/paper/compile.sh`，用 Tectonic 0.17.0（`~/.local/bin/tectonic`，静态二进制，SHA-256 `a98aa59ad5c1df39a6c9e56cbfc5088f2b11d6c179c0130b97998e4bd46a46da`）。机器上没有 TeX Live。

**位置**：代码在仓库；模型、缓存、运行产物在 `/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor/`。
