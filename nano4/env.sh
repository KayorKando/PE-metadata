# Source this on the Nano4 login node (or add the line to ~/.bashrc):   source ~/PE-metadata/nano4/env.sh
# The repo's job scripts are written for Nano5 (#SBATCH --account=acd115240 --partition=normal, module
# miniconda3/24.11.1). These variables point them at Nano4 without editing them: Slurm's SBATCH_ACCOUNT /
# SBATCH_PARTITION override the #SBATCH lines, PARTITION is what the submit scripts pass, CONDA_MODULE is what every
# script loads. Set NANO4_PARTITION / NANO4_CONDA_MODULE first if `bash nano4/setup.sh look` shows other names.
export SBATCH_ACCOUNT=${NANO4_ACCOUNT:-acd115240}
export SBATCH_PARTITION=${NANO4_PARTITION:-normal}
export PARTITION=$SBATCH_PARTITION
export CONDA_MODULE=${NANO4_CONDA_MODULE:-miniconda3/24.11.1}
# caches on /work (100 GB) rather than /home (100 GB, holds the 32B weights)
export HF_HOME=/work/$USER/hf_cache PIP_CACHE_DIR=/work/$USER/.cache/pip CONDA_PKGS_DIRS=/work/$USER/.conda/pkgs \
       XDG_CACHE_HOME=/work/$USER/.cache
mkdir -p /work/$USER/logs /work/$USER/hf_cache /work/$USER/envs /home/$USER/models 2>/dev/null || true
