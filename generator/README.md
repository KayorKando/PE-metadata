# Another generator LLM (bioRxiv, ε 4): does drift persist with a stronger model?

All other runs use MAPLE's generator, Qwen2.5-7B-Instruct. This experiment reruns MAPLE (t5 vote) and the ft vote with
**Qwen2.5-32B-Instruct** (bf16), same data, same AIM metadata, same ε 4 settings (T, σ), λ = 0. Question: is the drift
of the blind attributes an artefact of a weak 7B generator, or does it persist (a property of the PE vote)?

What stays the same: private set, AIM metadata, donated examples, test set (MAPLE/ is linked from the main root),
the Qwen2.5-7B labels of the round-0 pool that train the ft embedder (prep step 2), the vote, the selection.
What changes: the model that writes the round-0 pool and the variations, and so the in-loop eval labels
(quota_pe.py labels with its own engine). In-loop JSD of these runs is therefore NOT comparable with the 7B runs;
word_count JSD and MAUVE are. The comparison uses Claude labels (round 0 + last round), as the main results.

Memory: 32B in bf16 ≈ 65.5 GB, so one engine needs 2 H100 (GEN_TP=2, tensor parallel); the vote embedders share the
first GPU of each run (`--gpu_mem 0.75` leaves them ~20 GB). Disk: the weights go to /home (/work is full).

## Commands (Nano5 login node, repo root, after `git pull`)
```bash
# 1. model (curl, no Python) + data root /work/$USER/PE-gen-Qwen2.5-32B-Instruct
SIZE_ONLY=1 bash generator/nano5_setup.sh        # size and quota only
bash generator/nano5_setup.sh                    # ~65 GB to /home/$USER/models/Qwen2.5-32B-Instruct; rerun resumes
export NANO5_DATA=/work/$USER/PE-gen-Qwen2.5-32B-Instruct GEN_TP=2

# 2. round-0 pool with the 32B model (2 shards x 2 GPUs), Qwen-7B labels of the pool, ft embedder
PREP=$(EPS=4.0 SHARDS=2 sbatch --parsable --job-name=prep-gen32b --gres=gpu:4 --cpus-per-task=32 --mem=256G \
  --time=04:00:00 quota_sweep/nano5_prep_eps.sbatch)

# 3. PE runs: t5 and ft, 3 seeds -> 2 jobs x 3 runs x 2 GPUs (both can run at once)
GROUP_BY=lam VOTE_EMBS="t5 ft" LAMS=0 SEEDS="0 1 2" CPUS_PER_RUN=16 MEM_PER_RUN=128 TIME=06:00:00 \
  EXTRA="--gpu_mem 0.75" AFTER=$PREP bash quota_sweep/nano5_pe_submit.sh
#    more seeds later: the same command with SEEDS="3 4" (finished runs are skipped; a TIMEOUT resumes)

# 4. after the runs: gte MAUVE (cleaned), as for the main runs
CLEAN=1 MODEL=Alibaba-NLP/gte-base-en-v1.5 sbatch quota_sweep/nano5_mauve.sbatch

# 5. Claude labels of round 0 + last round; the test-set labels are reused from the main root
EXTRA_LABELS="/work/$USER/PE-metadata/claude_full/claude_*.csv" sbatch annotator_check/nano5_claude_full.sbatch export
#    Mac:  CLAUDE_ROOT=PE-gen-Qwen2.5-32B-Instruct bash annotator_check/mac_claude_full.sh biorxiv pull
#          ... count, submit --loop 30, fetch, push (≈ 24k texts, ≈ USD 2)
EXTRA_LABELS="/work/$USER/PE-metadata/claude_full/claude_*.csv" sbatch annotator_check/nano5_claude_full.sbatch analyze
```
Check after ~15 min: `tail /work/$USER/logs/prep-gen32b-<jobid>.out` and `$NANO5_DATA/round0/eps4.0/gen_shard0of2.log`
(the vLLM engine must start on 2 GPUs); after the PE jobs start, the per-run logs `/work/$USER/logs/pe-<jobid>-*.log`.
Time per run is not measured for 32B (7B: ~75–90 min on one H100); the first finished round tells.

## Guards
- `$NANO5_DATA/GENERATOR` names the generator of a root (no file = Qwen2.5-7B-Instruct). The prep and PE jobs read it;
  a `GEN_MODEL` that differs from it stops the job, so 7B and 32B runs never share a root.
- `export NANO5_DATA GEN_TP` stays set in that login shell: `unset NANO5_DATA GEN_TP` (or a new shell) before any
  command for the main root.
- `GEN_TP` GPUs per run: a job asks runs × GEN_TP GPUs, at most 8.
