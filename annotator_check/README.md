# Second-annotator check (Gemini or Claude), small scale

Advisor (2026-11-24): validate with the API at small scale first; rerun at full scale for the paper.

Question: does ft − t5 on the content attributes keep its sign when Gemini (gemini-2.5-flash-lite, MAPLE's
annotator and prompt) labels survivors and test texts instead of Qwen? Qwen is circular for the ft arm (its labels
of the round-0 pool trained the embedder, and it scores the JSD).

Design, per dataset: ε 4, last round, t5 (`maple/`) vs ft (`maple-ft/`), seeds 0–4; 500 survivors per run and
1,000 test texts, ≈ 6,000 calls (both datasets ≈ 12,000 calls, ≈ NT$100 at the list price). Each row keeps its
stored Qwen label, so both annotators score the same rows. Details in `gemini_pilot.py`.

On the Nano5 **login node** (needs internet; compute nodes are offline):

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


## Full relabel on Nano5 (`claude_full.py`, 2026-12-10; workflow updated 2026-12-12)

After the pilot: every finished run (quota_sweep eps 4 / 2 / 1 / ∞, quota λ, ablations, Aug-PE), all survivors, the
full test set. Everything runs on the Nano5 **login node** in bash: export and analyze need no internet, only
`annotate_claude.py` talks to the API. Batches run on Anthropic's side: logging out does not stop them, and their
results stay downloadable for 29 days after submission. Details at the top of `claude_full.py`.

Scope: round 0 + last round of every run first (`first_last`, the paper's tables; ≈ USD 30–40 for both datasets at the
pilot's price per text); the rounds in between (`middle`, drift curves) later if wanted. No text is paid twice: each
export leaves out texts already exported, or labelled by the pilot. Model, prompt and settings are the pilot's.

`annotator_check/nano5_claude_env.sh` sets everything up per shell: conda (`module load miniconda3/24.11.1`, Nano5
has no conda without it), the dataset variables, the API key (typed once per shell, never stored), and four commands:
`rl_export`, `rl <count|submit|status|fetch> [args]`, `rl_analyze`. Source it again after every new login.

**0. Once, on the login node** (tmux recommended: `tmux new -s claude`, later `tmux a -t claude`)
```bash
cd ~/PE-metadata && git pull
source annotator_check/nano5_claude_env.sh biorxiv        # asks for the API key
pip install -U anthropic "brotli>=1.2"                      # first time only
python annotator_check/claude_ping.py                       # five [ok] lines, else stop here
```

**1. bioRxiv: export and price check**
```bash
rl_export          # ≈ 97 finished runs; tens of thousands of texts per eps, ~200k+ in total
rl count           # free; last line "batch + cache (best case) ≈ USD ..." should be below ~25
```
Stop and ask if far fewer runs are found than expected, or the estimate is above USD 50.

**2. bioRxiv: submit**
```bash
rl submit --loop 30    # sends up to 190,000 requests, then every 30 min what fits under the queue limit, until all are sent
rl status              # in another shell (source the env first) or later; last line: "N batches, N ended" = all done
```
Without `--loop`: `rl submit` sends one wave; run it again once `rl status` shows every batch ended. The queue limit
(200,000 requests at the lowest tier, 300,000 / 500,000 at higher ones) is per API account: if the Console shows a
higher tier, `rl submit --max_queue 290000` (or 490000) sends bioRxiv at once.

**3. OpenReview: export and price check** (any time, e.g. while bioRxiv runs; these two do not use the queue)
```bash
source annotator_check/nano5_claude_env.sh openreview      # sets PE_DATASET=openreview; never mix the two in one call
rl_export          # ≈ 65 finished runs
rl count
```
Submit OpenReview only after `rl status` of bioRxiv shows every batch ended (the queue is shared): `rl submit --loop 30`.

**4. Each dataset: fetch, retry once, fetch, analyze** (after `source ... <dataset>`)
```bash
rl fetch                   # "N ok, M failed"; ~0.3 % failed (refusals on biology content) is expected
rl submit --retry_errors   # resend the failed rows once; wait for rl status, then
rl fetch
rl_analyze                 # -> $OUT/analysis/REPORT.md and the CSVs behind it
less $OUT/analysis/REPORT.md
```
REPORT §1 must say "reproduces the loop's numbers" (Qwen JSD recomputed from the round CSVs = metrics.jsonl); if not,
read `metrics_check.csv` before anything else.

**5. Later, middle rounds** (optional): `source annotator_check/nano5_claude_env.sh biorxiv middle`, then
`rl_export --eps 4.0 --families maple maple-ft 'augpe*'` (or no filter for all runs), `rl count`, `rl submit --loop 30`,
`rl fetch`, `rl_analyze` (it reads every `claude_*.csv`, so first_last and middle together).

Reading `REPORT.md`: §1 the check above; §2 coverage; §3 every arm − base at the last round under both annotators with
a verdict (both / Qwen only / Claude only / neither / opposite); §4 per attribute for ft − t5, Aug-PE + ft − Aug-PE and
ftwc − ft; §5 eps-4 means over rounds; §6 kappa (test set: Claude vs Qwen, each vs the test-CSV labels; survivors:
Claude vs Qwen); §7 floor on the full test set; §8 failed calls and the Qwen labels they concentrate on.
