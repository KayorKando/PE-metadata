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


## Full relabel on Nano5 (`claude_full.py`, 2026-12-10)

After the pilot: every finished run (quota_sweep eps 4 / 2 / 1 / ∞, quota λ, ablations, Aug-PE), all survivors, the
full test set. Everything runs on Nano5: export and analyze need no internet; only `annotate_claude.py` talks to the
API, from the **login node**. Batches run on Anthropic's side, so logging out does not stop them; results stay
downloadable for 29 days after submission. Details at the top of `claude_full.py`.

Scope: `--rounds first_last` = round 0 + last round of every run (the paper's tables; ≈ USD 30–40 for both datasets
at the pilot's price per text). `--rounds middle` later adds the rounds in between (drift curves; narrow it with
`--eps 4.0 --families maple maple-ft 'augpe*'`). Each export leaves out texts already exported or labelled, so no text
is paid twice. Prompt, model and settings are the pilot's (do not change them between waves).

**0. Mac: commit and push; Nano5 login node: pull and check the API once**
```bash
git pull && conda activate /work/$USER/envs/pe-metadata
pip install -U anthropic "brotli>=1.2"                     # once
read -s ANTHROPIC_API_KEY && export ANTHROPIC_API_KEY     # typed; only in this shell's environment
python annotator_check/claude_ping.py                      # five [ok] lines
```

**1. bioRxiv** (bash on Nano5: arrays expand as `"${A[@]}"`)
```bash
unset PE_DATASET; export PE_DATA=/work/$USER/PE-metadata; OUT=$PE_DATA/claude_full
PILOT=$PE_DATA/annotator_pilot/eps4.0/sample_claude.csv    # only if the pilot output was pushed back; else drop it below
python annotator_check/claude_full.py export --data $PE_DATA --out $OUT --rounds first_last --skip_labelled $PILOT
A=(--csv $OUT/texts_first_last.csv --out $OUT/claude_first_last.csv --maple_dir $PE_DATA/MAPLE)
python annotate_claude.py count  "${A[@]}"                 # free token count + cost estimate
python annotate_claude.py submit "${A[@]}"                 # first wave (<= 190,000 requests still processing)
python annotate_claude.py status "${A[@]}"                 # or the Console's Batches page; --csv not needed here
python annotate_claude.py submit "${A[@]}"                 # next wave once the running batches ended (resumes)
python annotate_claude.py fetch  "${A[@]}"                 # any time: fetches the ended batches
python annotate_claude.py submit "${A[@]}" --retry_errors  # once, for failed rows; then fetch again
python annotator_check/claude_full.py analyze --data $PE_DATA --out $OUT --labels $OUT/claude_*.csv $PILOT
less $OUT/analysis/REPORT.md
```
Instead of submitting wave by wave: `submit ... --loop 30` resubmits every 30 min until every row is sent (keep the
shell open, e.g. in tmux; Ctrl-C is safe, a rerun resumes). The queue limit (200,000 at the lowest tier) is per
API account: run one dataset's waves at a time, or give each `--max_queue 95000`.

**2. OpenReview**: the same with `export PE_DATASET=openreview PE_DATA=/work/$USER/PE-openreview`, `OUT` and
`PILOT` as above, and no `--maple_dir` in `A`.

**3. Middle rounds** (optional): `export ... --rounds middle` (plus `--eps` / `--families` to narrow it), then the
same commands with `texts_middle.csv` / `claude_middle.csv`; `analyze --labels $OUT/claude_*.csv` picks up both.

Reading `REPORT.md`: §1 checks that the Qwen JSD recomputed from the round CSVs equals metrics.jsonl (if not, the
labels, rounds or blind lists differ from the loop); §2 coverage; §3 every arm − base at the last round under both
annotators with a verdict (both / Qwen only / Claude only / neither / opposite); §4 per attribute for ft − t5,
Aug-PE + ft − Aug-PE and ftwc − ft; §5 eps-4 means over rounds; §6 kappa (test set: Claude vs Qwen, each vs the
test-CSV labels; survivors: Claude vs Qwen); §7 floor on the full test set; §8 failed calls and the Qwen labels they
concentrate on. The CSVs behind every table are in `$OUT/analysis/`.
