#!/bin/bash
#SBATCH --job-name=nano4-smoke
#SBATCH --account=acd115240
#SBATCH --partition=normal
#SBATCH --time=00:40:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=200G
#SBATCH --output=/work/%u/logs/%x-%j.out
# Nano4 smoke test on one H200, before the 32B prep job (nano4/README.md step 4). From the repo root, after
# `source nano4/env.sh` (account / partition / conda module) and `bash nano4/setup.sh check`:
#   sbatch nano4/smoke.sbatch            # ~10 min; a dev / debug partition is fine: SBATCH_PARTITION=<it> sbatch ...
# Checks, offline as every PE job runs: (1) the imports MAPLE and the repo need; (2) sentence-t5, BiomedBERT and
# Qwen2.5-7B's tokenizer load from /work/$USER/hf_cache; (3) Qwen2.5-32B-Instruct loads in vLLM on one GPU at
# gpu_memory_utilization 0.8 with max_model_len 32768 (the PE jobs' --gpu_mem 0.8) and writes one sentence;
# the log shows the KV-cache size and the tokens per second. "SMOKE OK" at the end = ready for the prep job.
set -eo pipefail
REPO=${SLURM_SUBMIT_DIR:-$PWD}
cd "$REPO"
WORK=/work/$USER
GEN=${GEN_DIR:-/home/$USER/models/Qwen2.5-32B-Instruct}
export HF_HOME=$WORK/hf_cache HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1
echo "===== smoke ${SLURM_JOB_ID:-?} on $(hostname) @ $(date), repo $(git rev-parse --short HEAD 2>/dev/null) ====="
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
module load "${CONDA_MODULE:-miniconda3/24.11.1}"
eval "$(conda shell.bash hook)"
conda activate "$WORK/envs/${MAPLE_ENV_NAME:-maple}"
python - "$WORK/PE-metadata/MAPLE/biorxiv/MAPLE" "$GEN" <<'PY'
import sys, time
maple_dir, gen = sys.argv[1], sys.argv[2]
sys.path.insert(0, maple_dir)
import torch, transformers, vllm, sentence_transformers, mauve, faiss, sklearn, pandas  # noqa: F401
import MAPLE, util  # noqa: F401
print("1. imports ok | torch", torch.__version__, "cuda", torch.version.cuda, "| vllm", vllm.__version__,
      "| transformers", transformers.__version__, "| GPU", torch.cuda.get_device_name(0))
from sentence_transformers import SentenceTransformer
from transformers import AutoModel, AutoTokenizer
e = SentenceTransformer("sentence-transformers/sentence-t5-base", device="cuda").encode(["a test sentence"])
AutoModel.from_pretrained("microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract")
AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
print("2. offline models ok | sentence-t5 dim", e.shape[1])
del e
from vllm import LLM, SamplingParams
t0 = time.time()
llm = LLM(model=gen, max_model_len=32768, gpu_memory_utilization=0.8, seed=0)
print(f"3. {gen} loaded in {time.time() - t0:.0f}s")
t0 = time.time()
out = llm.generate(["Write one sentence about cell biology."] * 64, SamplingParams(max_tokens=128, temperature=1.0))
n = sum(len(o.outputs[0].token_ids) for o in out)
print(f"   64 prompts: {n} tokens in {time.time() - t0:.1f}s ({n / (time.time() - t0):.0f} tok/s); sample:",
      repr(out[0].outputs[0].text[:120]))
print("SMOKE OK")
PY
echo "===== end @ $(date) ====="
