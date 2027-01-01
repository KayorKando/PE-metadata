# Lab GPU box (3x RTX Pro 6000): bonus tasks A and B

Why here: no GPU credit to run out (Nano5/Nano4 stop 01/05), no queue, Python allowed on the machine itself. Each booking
lasts 24 h; Claude works on the box over ssh while Kando has it open.

Hardware notes: 96 GB per card, 1.8 TB/s memory bandwidth (about half an H100), cards joined by PCIe only. So one job per
card (no tensor parallel across cards); small trainings (roberta, SciBERT) can share a card; LLM generation is slow here.

Layout on the box (same as Nano5's `/work/$USER`, under `PE_WORK=/data/$USER`):
- `envs/maple` the env the job scripts use (made in October: torch cu128, vllm 0.10.1.1)
- `hf_cache/`, `models/roberta-base/`, `tiktoken_cache/`, `logs/` (job logs, `lab-jobs.tsv`)
- `n5/` the copy of Nano5's data (`n5/PE-metadata` bioRxiv, `n5/PE-openreview`), kept apart from the October lab runs
  in `/data/$USER/PE-metadata` so no old run is read by mistake. Results land in `n5/PE-openreview/trts` and
  `n5/PE-metadata/tstr`.

## Before the booking (Kando)
1. Mac: commit and push (`lab/`, `tests/test_lab.py`, `downstream/`, `.gitignore`).
2. Nano5 login node, repo root: `git pull`, then `DRY=1 bash lab/nano5_bundle.sh` (sizes, missing parts), then
   `bash lab/nano5_bundle.sh` -> `/work/$USER/lab_bundle.tgz`.
3. Mac: `mkdir -p ~/Desktop/PE-metadata/transfer && scp kando1014@nano5.nchc.org.tw:/work/kando1014/lab_bundle.tgz ~/Desktop/PE-metadata/transfer/`
4. Claude (Mac VM, no GPU needed): unpack into `transfer/n5`, run B's export (texts to label) and B's CPU pre-check:
   ```bash
   mkdir -p transfer/n5 && tar xzf transfer/lab_bundle.tgz -C transfer/n5
   python downstream/tstr_attr.py export   --data transfer/n5/PE-metadata --eps 4.0
   python downstream/tstr_attr.py precheck --data transfer/n5/PE-metadata --eps 4.0 --out transfer/n5/PE-metadata/tstr
   ```
5. Mac terminal, Claude labels (API key): the Mac copy is the live batch state; no `pull` / `push` (those talk to Nano5).
   ```bash
   export LOCAL=~/Desktop/PE-metadata/transfer/n5
   bash downstream/mac_bonus_labels.sh domain count && bash downstream/mac_bonus_labels.sh domain submit
   bash downstream/mac_bonus_labels.sh schema count && bash downstream/mac_bonus_labels.sh schema submit
   bash downstream/mac_bonus_labels.sh domain status     # later: fetch (then submit --retry_errors, fetch); same for schema
   ```

## During the booking (Claude over ssh, from the repo root on the box)
Every job runs in tmux (`lab/run.sh` makes one session per job; `lab/queue.sh` runs a list of jobs back to back in a
session of its own), so nothing depends on the ssh connection or on the Mac being on.
```bash
git pull
bash lab/setup.sh unpack <lab_bundle.tgz copied to the box>
bash lab/setup.sh look          # GPUs, torch CUDA on Blackwell, packages, models, data
bash lab/setup.sh install       # only if look reports a missing package
bash lab/setup.sh models        # roberta-base, SciBERT, sentence-t5-base, tiktoken (curl)
WAIT=1 bash lab/run.sh downstream/nano5_trts.sbatch 0 MODE=precheck   # A: recommendation must be near chance
bash lab/queue.sh $PE_WORK/queues/g0.txt      # e.g. A, then B with train seed 43, on GPU 0
bash lab/queue.sh $PE_WORK/queues/g12.txt     # e.g. B with train seed 42, then 44, on GPUs 1 and 2
bash lab/status.sh                            # jobs (tmux sessions), GPUs, finished trainings, disk
bash lab/queue.sh $PE_WORK/queues/g0.txt --status
tmux attach -t <session>                      # watch a job live; leave with Ctrl-b d
```
- Queue lines are `lab/run.sh` arguments, plus `wait_for <file> <minutes>` and `sleep <minutes>`. The file is read again
  before every line: append lines to keep the GPUs busy without restarting the queue. Two queues must not run the same
  trainings (give them different GPUs and, for B, different `TRAIN_SEEDS`).
- B skips `research_domain` until `n5/PE-metadata/claude_bonus/claude_domain.csv` is there, and the real reference
  samples until `claude_schema.csv` is there. A later B line picks them up: finished trainings (with `result.json`)
  are skipped. Same for A once more runs are bundled.
- A job's tmux window stays open after it ends (exit code on its last line); `tmux kill-session -t <session>` closes it
  and stops a job that still runs.
- At the end: copy `trts/` and `tstr/` (summaries, CSVs, `result.json`, `per_text.csv`) back to the Mac.
