# Second-annotator check (Gemini or Claude), small scale

**Nano5 rule (2026-12-12): no Python on the login node.** Nano5 kills login-node work over 15 CPU minutes without
warning (CPU minutes add up over threads and over a long-lived process), and repeated kills can suspend the account. Use
the login node only for `git pull`, `sbatch`, reading logs and short file copies; run Python with sbatch / srun, or
on the Mac when it needs internet. Ending a session also kills every process it started (tmux and nohup included).

Advisor (2026-11-24): validate with the API at small scale first; rerun at full scale for the paper.

Question: does ft − t5 on the content attributes keep its sign when Gemini (gemini-2.5-flash-lite, MAPLE's
annotator and prompt) labels survivors and test texts instead of Qwen? Qwen is circular for the ft arm (its labels
of the round-0 pool trained the embedder, and it scores the JSD).

Design, per dataset: ε 4, last round, t5 (`maple/`) vs ft (`maple-ft/`), seeds 0–4; 500 survivors per run and
1,000 test texts, ≈ 6,000 calls (both datasets ≈ 12,000 calls, ≈ NT$100 at the list price). Each row keeps its
stored Qwen label, so both annotators score the same rows. Details in `gemini_pilot.py`.

Historical: the pilot ran with Claude on the Mac instead (next section). These commands were written for the Nano5
login node, which the rule at the top no longer allows: run them on the Mac.

```bash
conda activate /work/$USER/envs/pe-metadata
pip install google-genai                       # once
export PE_DATA=/work/$USER/PE-metadata         # OpenReview: export PE_DATASET=openreview PE_DATA=/work/$USER/PE-openreview
P=$PE_DATA/gemini_pilot/eps4.0
python annotator_check/gemini_pilot.py sample --root $PE_DATA/quota_sweep/eps4.0 \
  --test_ref $PE_DATA/quota_sweep/test_ref_qwen.csv --out $P
read -s GEMINI_API_KEY && export GEMINI_API_KEY   # typed, not in the shell history
python annotate_gemini.py --csv $P/sample.csv --maple_dir $PE_DATA/MAPLE --out $P/sample_gemini.csv --limit 20
#   -> does the key reach gemini-2.5-flash-lite? last line: tokens per call and price
python annotate_gemini.py --csv $P/sample.csv --maple_dir $PE_DATA/MAPLE --out $P/sample_gemini.csv   # resumes
python annotator_check/gemini_pilot.py analyze --out $P      # -> PILOT.md, jsd.csv, paired.csv, floor.csv, agreement.csv
```

If the key cannot call 2.5-flash-lite: `--model gemini-3.1-flash-lite --thinking_budget 0` (or the smallest budget
the model accepts) and `--price_in 0.25 --price_out 1.50`; its labels are then not MAPLE's label space, which only
matters for the "Gemini vs test CSV labels" column.


## Claude Haiku 5.5 on the Mac (`annotate_claude.py`, 2026-12-06)

Same sample, same prompt, same output format as the Gemini path; only the annotator changes. Sampling runs on Nano5
(no internet needed), annotation on the Mac (needs internet), and the results go back to Nano5.

Request settings: thinking off, no temperature (Haiku 5.5 rejects it), JSON schema output (keys fixed, values
free; cleaned later like every other annotator), instruction part of the prompt cached (1 h). Batch API = half price.
Details at the top of `annotate_claude.py`.

**1. Nano5 (any node): draw the samples** (repo root, `conda activate /work/$USER/envs/pe-metadata`)
```bash
export PE_DATA=/work/$USER/PE-metadata
python annotator_check/gemini_pilot.py sample --root $PE_DATA/quota_sweep/eps4.0 \
  --test_ref $PE_DATA/quota_sweep/test_ref_qwen.csv --out $PE_DATA/annotator_pilot/eps4.0
export PE_DATASET=openreview PE_DATA=/work/$USER/PE-openreview
python annotator_check/gemini_pilot.py sample --root $PE_DATA/quota_sweep/eps4.0 \
  --test_ref $PE_DATA/quota_sweep/test_ref_qwen.csv --out $PE_DATA/annotator_pilot/eps4.0
```

**2. Mac: pull** the two samples and MAPLE's bioRxiv prompt file (one ssh login, one OTP). Local paths mirror Nano5's.
```bash
mkdir -p ~/pe-local
ssh kando1014@nano5.nchc.org.tw 'cd /work/kando1014 && tar czf - PE-metadata/annotator_pilot/eps4.0 \
  PE-metadata/MAPLE/biorxiv/utility_eval/extract_metadata.py PE-openreview/annotator_pilot/eps4.0' | tar xzf - -C ~/pe-local
```

**3. Mac: annotate** (repo root; `pip install -U anthropic` once, in the env you run the tests with)
```bash
read -s ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY        # typed, not in the shell history
unset PE_DATASET                                             # bioRxiv
P=~/pe-local/PE-metadata/annotator_pilot/eps4.0
A=(--csv $P/sample.csv --out $P/sample_claude.csv --maple_dir ~/pe-local/PE-metadata/MAPLE)
python annotate_claude.py count  $A                # free token count + cost estimate; says if the prompt is cached
python annotate_claude.py sync   $A --limit 20     # 20 paid calls (≈ USD 0.01): check "20 ok", tokens per row, labels
python annotate_claude.py submit $A                # the rest as a batch (half price); batch id in sample_claude.csv.batches.json
python annotate_claude.py status $A                # most batches end within 1 h (at most 24 h); the Mac may sleep meanwhile
python annotate_claude.py fetch  $A                # -> sample_claude.csv; failed rows: submit $A --retry_errors, then fetch
python annotator_check/gemini_pilot.py analyze --out $P --annotated sample_claude.csv --name claude   # -> PILOT.md
```
OpenReview: `export PE_DATASET=openreview`, `P=~/pe-local/PE-openreview/annotator_pilot/eps4.0`,
`A=(--csv $P/sample.csv --out $P/sample_claude.csv)` (no `--maple_dir`), then the same six commands.
(`$A` is a zsh array; in bash write `"${A[@]}"`.)

**4. Mac: push the results back** to Nano5 (all results live there)
```bash
cd ~/pe-local && tar czf - PE-metadata/annotator_pilot/eps4.0 PE-openreview/annotator_pilot/eps4.0 \
  | ssh kando1014@nano5.nchc.org.tw 'tar xzf - -C /work/kando1014'
```

Reading `PILOT.md`: section 1 is the decision (does ft − t5 keep its sign per attribute under Claude?), section 2 the
agreement with Qwen and with the test CSV labels, section 3 the billed tokens and price, which sets the budget of
the full relabel (`claude/api-cost-estimate-2026-11-20.md` §7 in the project).


## Full relabel (`claude_full.py`, 2026-12-10; workflow changed 2026-12-12)

After the pilot: every finished run (quota_sweep eps 4 / 2 / 1 / ∞, quota λ, ablations, Aug-PE), all survivors, the
full test set. Batches run on Anthropic's side: closing the terminal does not stop them, and their results stay
downloadable for 29 days after submission. Details at the top of `claude_full.py`.

Scope: round 0 + last round of every run first (`first_last`, the paper's tables; ≈ USD 30–40 for both datasets at the
pilot's price per text); the rounds in between (`middle`, drift curves) later if wanted. No text is paid twice: each
export leaves out texts already exported, or labelled by the pilot. Model, prompt and settings are the pilot's.

**Where each step runs.** Until 2026-12-12 this runbook put every step on the Nano5 login node, which breaks Nano5's
rules (login-node work over 15 CPU minutes is killed without warning; repeated kills can suspend the account). Now:
- export and analyze (no internet, CPU work): a Nano5 compute node, `annotator_check/nano5_claude_full.sbatch`.
  Nano5's queues refuse CPU-only jobs, so each job holds one GPU it does not use (time limit 1 h).
- count, submit, status, fetch (internet): the Mac, `annotator_check/mac_claude_full.sh`. Its `pull` and `push` move
  the files with one ssh login each (one OTP) and run only `tar` on Nano5.
- the login node: `git pull`, `sbatch`, reading the job logs. No Python, no tmux, no loops over `squeue` / `hfsquota`.

The Mac keeps a mirror of `/work/kando1014` in `~/pe-local` (as for the pilot). Arguments after the command go to
`claude_full.py` (sbatch) or `annotate_claude.py` (Mac script). `TAG=middle|last|all` selects another export tag
(default `first_last`) in both scripts.

**0. Once**
```bash
# Nano5 login node: the code (the env /work/$USER/envs/pe-metadata is the PE jobs' one; nothing to install)
cd ~/PE-metadata && git pull
# Mac, repo root, the env of the pilot
pip install -U anthropic "brotli>=1.2"                 # old Brotli breaks response decoding (shown as APIConnectionError)
read -s ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY   # typed, not in the shell history; once per terminal
python annotator_check/claude_ping.py                   # five [ok] lines, else stop here
```

**1. bioRxiv: export (Nano5), price check (Mac)**
```bash
sbatch annotator_check/nano5_claude_full.sbatch export        # Nano5; log /work/$USER/logs/claude-full-<jobid>.out
bash annotator_check/mac_claude_full.sh biorxiv pull          # Mac, after the log says "done"
bash annotator_check/mac_claude_full.sh biorxiv count         # free; last line "batch + cache (best case) ≈ USD ..." below ~25
```
Stop and ask if far fewer runs are found than expected (≈ 97, listed in the job log), or the estimate is above USD 50.

**2. bioRxiv: submit (Mac)**
```bash
bash annotator_check/mac_claude_full.sh biorxiv submit --loop 30   # up to 190,000 requests, then every 30 min what fits under the queue limit
bash annotator_check/mac_claude_full.sh biorxiv status             # another terminal, or later; "N batches, N ended" = all done
```
`submit` runs under `caffeinate -i` (no idle sleep), but `--loop` still needs the lid open and the network for its
waves. Without `--loop`: run `submit` again once `status` shows every batch ended. The queue limit (200,000 requests at
the lowest tier, 300,000 / 500,000 at higher ones) is per API account: if the Console shows a higher tier,
`submit --max_queue 290000` (or 490000) sends bioRxiv at once.

Batches go up in pieces of at most 50 MB (`--max_batch_mb`), about half a minute each at home. Every request carries
the whole prompt (≈ 2,500 tokens), so bioRxiv's first wave is ≈ 2 GB of uploads. If a create call loses its
connection, submit does not resend blindly: it waits, checks the account's recent batches, and adopts one of the
same size created since the call (2026-12-14: before this check, a failed create of a 200 MB batch stopped submit).
If submit stops anyway, before running it again:
```bash
bash annotator_check/mac_claude_full.sh biorxiv orphans                    # account batches of the last 2 days not in the state file
bash annotator_check/mac_claude_full.sh biorxiv adopt --batch <id>         # one created at the failure time, once it has ended
```
Then `submit` again sends only the rows that are in no batch. Pilot batches also show in `orphans` (other output):
never adopt those.

**3. OpenReview: export and price check** (any time, e.g. while bioRxiv runs; these do not use the queue)
```bash
PE_DATASET=openreview sbatch annotator_check/nano5_claude_full.sbatch export   # Nano5
bash annotator_check/mac_claude_full.sh openreview pull                        # Mac
bash annotator_check/mac_claude_full.sh openreview count
```
Submit OpenReview only after `status` of bioRxiv shows every batch ended (the queue is shared): `... openreview submit --loop 30`.

**4. Each dataset: fetch, retry once, fetch, push (Mac); analyze (Nano5)**
```bash
bash annotator_check/mac_claude_full.sh biorxiv fetch                  # "N ok, M failed"; ~0.3 % failed (refusals on biology content) is expected
bash annotator_check/mac_claude_full.sh biorxiv submit --retry_errors  # resend the failed rows once; wait for status, then
bash annotator_check/mac_claude_full.sh biorxiv fetch
bash annotator_check/mac_claude_full.sh biorxiv push                   # labels + batch state -> Nano5 (overwrites Nano5's copies)
sbatch annotator_check/nano5_claude_full.sbatch analyze                # Nano5 (OpenReview: PE_DATASET=openreview sbatch ...)
less /work/$USER/PE-metadata/claude_full/analysis/REPORT.md            # OpenReview: /work/$USER/PE-openreview/...
```
REPORT §1 must say "reproduces the loop's numbers" (Qwen JSD recomputed from the round CSVs = metrics.jsonl); if not,
read `metrics_check.csv` before anything else.

**Batches already submitted from the login node** (before 2026-12-12): the first `pull` also copies their state
(`claude_<tag>.csv.jsonl`, `claude_<tag>.csv.batches.json`) to the Mac, so `status` and `fetch` there pick them up and
`submit` does not resend their rows. From then on the Mac's copy is the live one: run the API steps only on the Mac.
A later `pull` never overwrites the Mac's state files (it says so when Nano5's copy differs).

**5. Later, middle rounds** (optional): `TAG=middle sbatch annotator_check/nano5_claude_full.sbatch export --eps 4.0
--families maple maple-ft 'augpe*'` (or no filter for all runs), then on the Mac `TAG=middle bash
annotator_check/mac_claude_full.sh biorxiv pull`, `count`, `submit --loop 30`, `fetch`, `push` (each with `TAG=middle`),
and `analyze` on Nano5 (it reads every `claude_*.csv`, so first_last and middle together).

Reading `REPORT.md`: §1 the check above; §2 coverage; §3 every arm − base at the last round under both annotators with
a verdict (both / Qwen only / Claude only / neither / opposite); §4 per attribute for ft − t5, Aug-PE + ft − Aug-PE and
ftwc − ft; §5 eps-4 means over rounds; §6 kappa (test set: Claude vs Qwen, each vs the test-CSV labels; survivors:
Claude vs Qwen); §7 floor on the full test set; §8 failed calls and the Qwen labels they concentrate on.
