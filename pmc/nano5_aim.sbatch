#!/bin/bash
#SBATCH --job-name=pmc-aim
#SBATCH --account=acd115240
#SBATCH --partition=normal
#SBATCH --time=06:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=12
#SBATCH --mem=64G
#SBATCH --output=/work/%u/logs/%x-%j.out
# PMC step 4: AIM metadata at eps 4, 2, 1 on the Claude labels of the private set (pmc/run_aim.py, MAPLE's aim/ code,
# rho_AIM = 0.1 rho). CPU work; the queue still needs one GPU. After the ground truth is on Nano5
# (Mac: bash pmc/mac_pmc_gt.sh push):
#   sbatch pmc/nano5_aim.sbatch                     # or EPS="4.0" for one level
# -> MAPLE/pmc/pmc_train_metadata_aim_eps<eps>_(1,9).csv (+ .json). Levels with a file are skipped.
set -eo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
source quota_sweep/nano5_lib.sh
export PE_DATASET=pmc
export PE_DATA=$(nano5_data) PYTHONUNBUFFERED=1
PM=$PE_DATA/MAPLE/pmc
[ -s "$PM/pmc_train_metadata.csv" ] || { echo "no $PM/pmc_train_metadata.csv: push the ground truth from the Mac first"; exit 1; }
todo=()
for e in ${EPS:-4.0 2.0 1.0}; do
  [ -s "$PM/pmc_train_metadata_aim_eps${e}_(1,9).csv" ] && echo "eps $e exists" || todo+=("$e")
done
[ ${#todo[@]} -gt 0 ] || { echo "nothing to do"; exit 0; }
echo "[$(date '+%F %T')] job ${SLURM_JOB_ID:-?} pmc AIM eps ${todo[*]} on $(hostname), data $PE_DATA"
module load "${CONDA_MODULE:-miniconda3/24.11.1}"   # Nano4: CONDA_MODULE if its name differs
eval "$(conda shell.bash hook)"
conda activate "${AIM_ENV:-/work/$USER/envs/aim}"
# every third-party module MAPLE's aim/ code imports, before AIM starts (job 530771 died on more_itertools)
python -c "import absl, attr, jax, mbi, more_itertools, numpy, pandas, scipy" || {
  echo "the AIM env lacks a module: ${AIM_ENV:-/work/$USER/envs/aim}/bin/pip install more-itertools (login node)"; exit 1; }
# mbi 1.0.0's synthetic_data needs pandas < 3 (pandas 3 drops the grouping columns in groupby().apply(); job 536903
# fitted AIM for 6 minutes, then failed with KeyError: 'word_count')
python -c "import sys, pandas; sys.exit(int(pandas.__version__.split('.')[0]) >= 3)" || {
  echo "the AIM env has pandas >= 3: ${AIM_ENV:-/work/$USER/envs/aim}/bin/pip install 'pandas<3' (login node)"; exit 1; }
python pmc/run_aim.py --maple_dir "$PE_DATA/MAPLE" --eps "${todo[@]}"
echo "[$(date '+%F %T')] done. Next: the prep jobs (pmc/README.md)"
