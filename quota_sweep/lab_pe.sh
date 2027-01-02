#!/usr/bin/env bash
# PE runs (quota_sweep/quota_pe.py) on the lab GPU box, one after another on the job's GPU, with the same settings as
# the paper's bioRxiv maple runs on Nano5 (their config.json: lam 0, loop annotator inherited, eval qwen, T from the
# eps, K 2000, L 6, gpu_mem 0.5, blind = word_count sample_size dominant_data_type). Start it with lab/run.sh:
#   bash lab/run.sh quota_sweep/lab_pe.sh 2 ARM=maple-bge VOTE_EMB=st VOTE_EMB_NAME=BAAI/bge-base-en-v1.5 SEEDS="0 1"
#   bash lab/run.sh quota_sweep/lab_pe.sh 0 ARM=maple-labcheck SEEDS=0       # t5, to compare with Nano5's maple/lam0
# Settings (environment):
#   ARM (required)        run tree: $PE_DATA/quota_sweep/eps<EPS>/<ARM>/lam0[_seed<s>] (Nano5's naming: seed 0 = lam0)
#   SEEDS ("0"; spaces or commas)   VOTE_EMB (t5 | ft | st)   VOTE_EMB_NAME, VOTE_EMB_MAXLEN (512) for st   EPS (4.0)
#   PE_SRC ($PE_WORK/PE-metadata)  the October lab root: MAPLE code + AIM files, round0/eps<EPS>/pool.csv
#   NANO5_DATA (set by lab/run.sh)  data root for outputs, the test reference and the embedding cache
#   EXTRA                 more flags for quota_pe.py
# A finished run (DONE) is skipped, an unfinished one resumes after its last round (quota_pe.py). One log per run:
# $PE_WORK/logs/pe-<ARM>-seed<s>-<job tag>.log.
set -eo pipefail
WORK=${PE_WORK:-/work/$USER}
ENV_NAME=${MAPLE_ENV_NAME:-maple}
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
[ -f quota_sweep/quota_pe.py ] || { echo "run from the repo root (got $REPO)"; exit 1; }
: "${ARM:?set ARM (run tree name, e.g. maple-bge)}"
EPS=${EPS:-4.0}
SEEDS=${SEEDS:-0}
VOTE_EMB=${VOTE_EMB:-t5}
PE_SRC=${PE_SRC:-$WORK/PE-metadata}
source quota_sweep/nano5_lib.sh
export PE_DATA=$(nano5_data) HF_HOME=$WORK/hf_cache PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOGDIR=${PE_LOGDIR:-$WORK/logs}; mkdir -p "$LOGDIR"
if [ "${PE_SITE:-nano5}" = lab ]; then
  [ -x "$WORK/envs/$ENV_NAME/bin/python" ] || { echo "no $WORK/envs/$ENV_NAME/bin/python"; exit 1; }
  export PATH="$WORK/envs/$ENV_NAME/bin:$PATH"
else
  module load "${CONDA_MODULE:-miniconda3/24.11.1}"
  eval "$(conda shell.bash hook)"
  conda activate "$WORK/envs/$ENV_NAME"
fi
for f in "$PE_SRC/MAPLE" "$PE_SRC/round0/eps$EPS/pool.csv" "$PE_DATA/quota_sweep/test_ref_qwen.csv"; do
  [ -e "$f" ] || { echo "missing $f"; exit 1; }
done
vflags=(--vote_emb "$VOTE_EMB")
case $VOTE_EMB in
  st) : "${VOTE_EMB_NAME:?VOTE_EMB=st needs VOTE_EMB_NAME}"
      vflags+=(--vote_emb_name "$VOTE_EMB_NAME" --vote_emb_maxlen "${VOTE_EMB_MAXLEN:-512}") ;;
  t5|ft) ;;
  *) echo "VOTE_EMB: t5, ft or st (got $VOTE_EMB)"; exit 1 ;;
esac
echo "===== Job ${SLURM_JOB_ID:-?}: PE $ARM ($VOTE_EMB ${VOTE_EMB_NAME:-}), eps $EPS, seeds $SEEDS, GPU ${CUDA_VISIBLE_DEVICES:-?}," \
     "start @ $(date) on $(hostname), repo $(git rev-parse --short HEAD 2>/dev/null) ====="
nvidia-smi -L
fail=0
for s in ${SEEDS//,/ }; do                 # "0 1 2" or "0,1,2" (queue lines split on spaces)
  if [ "$s" = 0 ]; then run=lam0; else run=lam0_seed$s; fi
  out=$PE_DATA/quota_sweep/eps$EPS/$ARM/$run
  if [ -f "$out/DONE" ]; then echo "[$(date '+%T')] $ARM/$run: done before, skipped"; continue; fi
  log=$LOGDIR/pe-$ARM-seed$s-${SLURM_JOB_ID:-x}.log
  echo "[$(date '+%T')] $ARM/$run (seed $s) -> $log"
  if python quota_sweep/quota_pe.py --maple_dir "$PE_SRC/MAPLE" --pool_csv "$PE_SRC/round0/eps$EPS/pool.csv" \
       --eps "$EPS" --lam 0 --loop_annotator inherited --seed "$s" --test_ref "$PE_DATA/quota_sweep/test_ref_qwen.csv" \
       --blind word_count sample_size dominant_data_type --gpu_mem 0.5 --out "$out" "${vflags[@]}" $EXTRA > "$log" 2>&1
  then echo "[$(date '+%T')] $ARM/$run done ($(wc -l < "$out/metrics.jsonl") rounds)"
  else echo "[$(date '+%T')] $ARM/$run FAILED (tail of $log):"; tail -n 15 "$log"; fail=1; fi
done
echo "===== Job ${SLURM_JOB_ID:-?} end @ $(date), failed: $fail ====="
exit $fail
