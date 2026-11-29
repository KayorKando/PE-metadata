# Second-annotator check (Gemini), small scale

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
