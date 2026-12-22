#!/usr/bin/env bash
# Build the doctor project's two conda environments under its RAID from the repository's specifications:
#   environment.yml     -> <RAID>/envs/doctor-rsi      vLLM servers, TRL GRPO learner, controllers, tables and figures
#   environment-sft.yml -> <RAID>/envs/doctor-rsi-sft  LlamaFactory LoRA SFT
# Usage: bash drsi/setup_envs.sh        (an existing prefix is kept; delete it first to rebuild)
# Only conda's own create command is used; no other environment is read or changed, and the prefixes are not
# registered in `conda env list` (activate them by path: conda activate <RAID>/envs/doctor-rsi).
set -euo pipefail
root=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
repo="$(cd "$(dirname "$0")/.." && pwd)"
conda=/raid/home/CAMCA/yz646/miniforge3/bin/conda
export CONDA_PKGS_DIRS="$root/cache/conda-pkgs" CONDA_REGISTER_ENVS=false TMPDIR="$root/tmp"
export PIP_CACHE_DIR="$root/cache/pip" PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null
# conda.anaconda.org is unreachable from this host and ~/.condarc points at a slow mirror; use prefix.dev's
# conda-forge mirror unless the caller sets CONDA_CHANNEL_ALIAS.
export CONDA_CHANNEL_ALIAS="${CONDA_CHANNEL_ALIAS:-https://repo.prefix.dev}"
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR" "$root/envs"
cd "$repo"
for spec in environment.yml:doctor-rsi environment-sft.yml:doctor-rsi-sft; do
  file=${spec%%:*} name=${spec##*:}
  [[ -x "$root/envs/$name/bin/python" ]] || "$conda" env create -y -p "$root/envs/$name" -f "$file"
  "$root/envs/$name/bin/python" -m pip freeze >"$root/envs/$name.freeze.txt"
  "$root/envs/$name/bin/python" -c 'import torch, transformers, peft; print(torch.__version__, transformers.__version__, peft.__version__)'
done
