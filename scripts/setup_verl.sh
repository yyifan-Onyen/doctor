#!/usr/bin/env bash
# Build the verl environment of the project under its own RAID folder:  bash scripts/setup_verl.sh
set -euo pipefail
umask 077
cd "$(dirname "$0")/.."
root=/raid/home/CAMCA/yz646/virtual_clinic/digital_doctor
prefix=$root/envs/doctor-verl
conda=${CONDA_EXE:?set CONDA_EXE to the conda program}
export CONDA_PKGS_DIRS=$root/cache/conda-pkgs CONDA_REGISTER_ENVS=false TMPDIR=$root/tmp PIP_CACHE_DIR=$root/cache/pip
export PYTHONNOUSERSITE=1 PIP_CONFIG_FILE=/dev/null CONDA_CHANNEL_ALIAS=${CONDA_CHANNEL_ALIAS:-https://repo.prefix.dev}  # anaconda.org cannot be reached from here
mkdir -p "$CONDA_PKGS_DIRS" "$PIP_CACHE_DIR" "$TMPDIR"
[[ -x $prefix/bin/python ]] || "$conda" env create -y -p "$prefix" -f environment-verl.yml
"$prefix/bin/python" -m pip freeze >"$prefix.freeze.txt"
"$prefix/bin/python" -m pip check
