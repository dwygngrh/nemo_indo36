#!/usr/bin/env bash
# Author: Dr Dwiyoga Nugroho, Research Center Oceanography BRIN
# Version: 26-Nov-2026
# Made in CERFACS-Toulouse, France
#SBATCH --nodes=1
#SBATCH --ntasks=1
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
# Arguments are supplied by submit_hpc.py.
script="$1"
conda_env="$2"
conda_sh="$3"
if [[ -n "$conda_sh" ]]; then
    source "$conda_sh"
else
    source "$(conda info --base)/etc/profile.d/conda.sh"
fi
conda activate "$conda_env"
export NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export PYTHONUNBUFFERED=1
python "$script"
