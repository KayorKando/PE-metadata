# Nano4 (晶創26, H200): setup from nothing, then the 32B-generator runs

Why Nano4: Nano5's /work (100 GB) is full; Nano4 has its own 100 GB /home + 100 GB /work, and one H200 (141 GB) holds
Qwen2.5-32B-Instruct in bf16 with room for the KV cache, so GEN_TP=1 (no tensor parallel). The experiment itself:
`generator/README.md`. Commands below are for Kando to run; nothing here logs in anywhere by itself.

Disk plan: /home: 32B weights 65.5 GB. /work: conda env ~12–15 GB, hf_cache ~17 GB (Qwen2.5-7B, sentence-t5,
BiomedBERT), bioRxiv data 0.15 GB, 32B runs < 2 GB, pip/conda caches (deletable). About 35–40 GB of 100.

## 0. Mac: put the code on GitHub
```bash
cd ~/Desktop/PE-metadata && python -m pytest -q tests/test_nano4.py tests/test_cls.py tests/test_generator.py
git add -A -- . ':!talks' && git status --short        # talks/ stays out, as before
git commit -m "Nano4 setup, OpenReview classification, 32B generator, CONDA_MODULE" && git push
```

## 1. Nano4 login node: code, settings, a look around
```bash
# GitHub from Nano4: a read-only deploy key (once). If `ssh -T git@github.com` times out, port 22 is closed:
# add to ~/.ssh/config:  Host github.com / Hostname ssh.github.com / Port 443 / User git
ssh-keygen -t ed25519 -N "" -f ~/.ssh/id_ed25519 && cat ~/.ssh/id_ed25519.pub
#   -> github.com/KayorKando/PE-metadata > Settings > Deploy keys > Add (read only)
git clone git@github.com:KayorKando/PE-metadata.git ~/PE-metadata && cd ~/PE-metadata
source nano4/env.sh                 # account acd115240, partition normal, conda module, caches on /work
bash nano4/setup.sh look            # paste the output to Claude
```
`look` on 2026-12-20 (25a-lgn02): no partition `normal`; GPU partitions by job size (`8gpus` = up to one node, 8 × H200,
112 CPUs, 2-day limit; `dev` = 1 h); conda module `miniconda3/26.1.1`; internet on the login node; acd115240 with QOS
normal. `nano4/env.sh` defaults to these (`8gpus`, `miniconda3/26.1.1`); the chain's smoke test goes to `dev`.
If `look` shows another partition or conda module name: `export NANO4_PARTITION=<name> NANO4_CONDA_MODULE=<name>`,
then `source nano4/env.sh` again (put both lines in ~/.bashrc). If the login node has no internet (HTTP 000 for
huggingface.co / pypi.org), stop here: the env and the models then have to come from Nano5 / the Mac.

## 2. Data from Nano5 (via the Mac; ~130 MB)
```bash
# Nano5 login node (tar and ls only):
cd /work/$USER && ls envs/maple/lib/python3.11/site-packages | grep '\.dist-info$' > nano5_maple_distinfo.txt
tar czhf ~/to_nano4.tgz PE-metadata/MAPLE/biorxiv PE-metadata/quota_sweep/test_ref_qwen.csv nano5_maple_distinfo.txt \
  $(ls PE-metadata/claude_full/claude_*.csv 2>/dev/null) && ls -lh ~/to_nano4.tgz
# Mac (one OTP each):
scp kando1014@nano5.nchc.org.tw:to_nano4.tgz ~/Downloads/ && scp ~/Downloads/to_nano4.tgz kando1014@nano4.nchc.org.tw:
# Nano4 login node:
tar xzf ~/to_nano4.tgz -C /work/$USER && ls /work/$USER/PE-metadata/MAPLE/biorxiv | head
```
`nano5_maple_distinfo.txt` lists the Nano5 env's packages and versions; step 3 pins Nano4's env to them.
`claude_full/claude_*.csv` are the Claude test-set labels that the 32B Claude evaluation reuses (later).

## 3. Nano4 login node: env and models (installs and downloads only)
```bash
bash nano4/setup.sh env             # conda env + pip, ~10-20 min
bash nano4/setup.sh models          # ~16 GB to /work/$USER/hf_cache, then 65.5 GB to /home/$USER/models (curl; rerun resumes)
bash nano4/setup.sh check           # every line should say ok
```

## 4–5 in one command: `bash chain/nano4.sh`
After step 3 this submits everything below at once, chained: smoke test → prep (only if the smoke test passed) →
PE t5 and ft × 5 seeds (only if the prep passed) → Claude export (when the runs ended). `DRY=1 bash chain/nano4.sh`
prints the plan first. The steps below are the same jobs one at a time.

## 4. Compute node: smoke test (~10 min, one GPU)
```bash
J=$(sbatch --parsable nano4/smoke.sbatch); echo $J
# after it ends:
tail -n 20 /work/$USER/logs/nano4-smoke-$J.out          # "SMOKE OK"; tokens per second of the 32B
```
A partition error means the name in `nano4/env.sh` is wrong (step 1). An import error: paste the log to Claude.

## 5. The 32B runs: prep, then t5 + ft vote, 5 seeds each
```bash
export NANO5_DATA=/work/$USER/PE-gen-Qwen2.5-32B-Instruct GEN_TP=1
# round-0 pool with the 32B (4 shards x 1 GPU), Qwen2.5-7B labels of the pool, ft embedder
PREP=$(EPS=4.0 SHARDS=4 sbatch --parsable --job-name=prep-gen32b --gres=gpu:4 --cpus-per-task=32 --mem=256G \
  --time=04:00:00 quota_sweep/nano5_prep_eps.sbatch); echo $PREP
# PE runs: 2 jobs (t5, ft) x 5 runs x 1 GPU, each after the prep job
GROUP_BY=lam VOTE_EMBS="t5 ft" LAMS=0 SEEDS="0 1 2 3 4" CPUS_PER_RUN=8 MEM_PER_RUN=128 TIME=12:00:00 \
  EXTRA="--gpu_mem 0.8" AFTER=$PREP bash quota_sweep/nano5_pe_submit.sh
unset NANO5_DATA GEN_TP
```
Check after ~15 min: `tail /work/$USER/logs/prep-gen32b-$PREP.out` and
`/work/$USER/PE-gen-Qwen2.5-32B-Instruct/round0/eps4.0/gen_shard0of4.log`. When the PE jobs run:
`/work/$USER/logs/pe-<jobid>-*.log` (one line per round; time per round tells the total). A TIMEOUT resumes: rerun
the same submit line. `CPUS_PER_RUN=8`: raise it if `look` shows more than 12 CPUs per GPU are allowed.

## 6. Later (as generator/README.md steps 4–5)
gte MAUVE and the Claude labels of round 0 + last round. Not set up on Nano4 yet: gte loads its model code from a
second repo (Alibaba-NLP/new-impl) and `quota_sweep/nano5_mauve_setup.sh` downloads with Python, so this step gets
its own curl setup once the PE runs are done. The Claude step: `annotator_check/mac_claude_full.sh` with
`NANO5=kando1014@nano4.nchc.org.tw`, and the main root's Claude test labels copied in step 2.
