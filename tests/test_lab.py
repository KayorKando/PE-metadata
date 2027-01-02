"""Lab GPU box scripts (lab/): run.sh runs the Slurm job scripts of bonus tasks A and B without Slurm or modules, each
in its own tmux session, with the data root, GPUs and work folder of the lab box; nano5_bundle.sh packs only what the
tasks read; setup.sh unpacks it. Stub python / nvidia-smi: nothing is trained here. tmux runs on a private server per
test (TMUX_TMPDIR), and job windows close when the job ends (LAB_RUN_NO_SHELL)."""
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


needs_tmux = pytest.mark.skipif(shutil.which("tmux") is None, reason="tmux not installed")


@pytest.fixture
def tmux_dir():
    d = tempfile.mkdtemp(prefix="tm")                       # short path: tmux sockets have a length limit
    yield d
    subprocess.run(["tmux", "kill-server"], env={**os.environ, "TMUX_TMPDIR": d}, capture_output=True)
    shutil.rmtree(d, ignore_errors=True)


def lab_env(tmp_path, extra=None, tmux_dir=None):
    """A lab box in tmp: $PE_WORK/envs/maple/bin/python is a stub that logs its calls; no module / conda / sbatch."""
    work = tmp_path / "data"
    log = tmp_path / "calls.log"
    envbin = work / "envs" / "maple" / "bin"
    envbin.mkdir(parents=True)
    (envbin / "python").write_text(f'#!/usr/bin/env bash\necho "PY CUDA=$CUDA_VISIBLE_DEVICES $*" >> {log}\n')
    (envbin / "python").chmod(0o755)
    b = tmp_path / "bin"
    b.mkdir()
    for name, body in {"nvidia-smi": "", "git": "echo abc123\n",
                       "module": f'echo "MODULE $*" >> {log}\n', "conda": f'echo "CONDA $*" >> {log}\n'}.items():
        (b / name).write_text("#!/usr/bin/env bash\n" + body)
        (b / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "USER": "tester", "PE_WORK": str(work),
           "TMUX_TMPDIR": tmux_dir or str(tmp_path), "LAB_RUN_NO_SHELL": "1", **(extra or {})}
    env.pop("TMUX", None)
    for k in ("PE_DATASET", "NANO5_DATA", "MODE", "EPS", "LABELS", "EXTRA", "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID",
              "SLURM_CPUS_PER_TASK", "SLURM_SUBMIT_DIR", "PE_SITE", "LAB_DATA"):
        if not (extra and k in extra):
            env.pop(k, None)
    return env, work, log


def calls(log):
    return [line.split() for line in log.read_text().splitlines()] if log.exists() else []


def run(args, env):
    return subprocess.run(["bash", *args], cwd=REPO, env=env, capture_output=True, text=True)


@needs_tmux
def test_run_tstr_waits_uses_lab_paths_and_gpus(tmp_path, tmux_dir):
    env, work, log = lab_env(tmp_path, {"WAIT": "1"}, tmux_dir)
    r = run(["lab/run.sh", "downstream/nano5_tstr.sbatch", "1,1,2", "MODE=run", "LABELS=dominant_data_type"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    c = calls(log)
    assert not [x for x in c if x[0] in ("MODULE", "CONDA")]               # no modules / conda on the lab box
    py = [x for x in c if x[0] == "PY"]
    data = str(work / "n5" / "PE-metadata")
    runs = [x for x in py if "run" in x and "--shard" in x]
    assert [x[1] for x in runs] == ["CUDA=1", "CUDA=1", "CUDA=2"]           # one shard per entry, ids may repeat
    assert all(x[x.index("--data") + 1] == data for x in runs)
    assert all(x[x.index("--num_shards") + 1] == "3" for x in runs)
    assert any("summary" in x for x in py)
    assert "TSTR run" in r.stdout and "[lab/run.sh] exit 0" in r.stdout       # WAIT=1 prints the log at the end
    outs = list((work / "logs").glob("tstr-lab*.out"))
    assert len(outs) == 1 and "TSTR run" in outs[0].read_text()
    assert outs[0].with_suffix(".rc").read_text().strip() == "0"
    assert "tmux attach -t tstr-lab" in r.stdout
    assert list((work / "logs").glob("tstr-lab*-todo.txt"))                 # the job's own logs go to $PE_WORK/logs


@needs_tmux
def test_run_trts_in_tmux_dataset_from_script_and_status(tmp_path, tmux_dir):
    env, work, log = lab_env(tmp_path, None, tmux_dir)
    a = work / "n5" / "PE-openreview"
    (a / "quota_sweep" / "eps4.0").mkdir(parents=True)
    (a / "DATASET").write_text("openreview\n")
    r = run(["lab/run.sh", "downstream/nano5_trts.sbatch", "0,0", "MODE=run", "SOURCES=maple"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "tmux kill-session -t trts-lab" in r.stdout
    jobs = (work / "logs" / "lab-jobs.tsv").read_text().splitlines()
    assert len(jobs) == 1 and jobs[0].split("\t")[2:4] == ["downstream/nano5_trts.sbatch", "0,0"]
    sess = jobs[0].split("\t")[1]
    assert sess.startswith("trts-lab")
    for _ in range(100):                                                    # the detached job ends by itself
        if any("summary" in x for x in calls(log)):
            break
        time.sleep(0.1)
    runs = [x for x in calls(log) if x[0] == "PY" and "--shard" in x]
    assert [x[1] for x in runs] == ["CUDA=0", "CUDA=0"]
    pe_root = runs[0][runs[0].index("--pe_root") + 1]
    assert pe_root == str(a / "quota_sweep" / "eps4.0")                     # openreview: the script's own default
    assert runs[0][runs[0].index("--model") + 1] == str(work / "models" / "roberta-base")
    for _ in range(50):
        s = run(["lab/status.sh"], env)
        if "ended" in s.stdout:
            break
        time.sleep(0.1)
    assert s.returncode == 0 and "ended, exit 0" in s.stdout and f"[{sess}]" in s.stdout


@needs_tmux
def test_stopped_job_shows_as_stopped(tmp_path, tmux_dir):
    env, work, log = lab_env(tmp_path, None, tmux_dir)
    py = work / "envs" / "maple" / "bin" / "python"                       # the job hangs at its first python call
    py.write_text(f'#!/usr/bin/env bash\necho "PY $*" >> {log}\nsleep 30\n')
    (work / "claude_bonus").mkdir(parents=True)
    r = run(["lab/run.sh", "downstream/nano5_tstr.sbatch", "0", "MODE=run", "LABELS=dominant_data_type"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    sess = (work / "logs" / "lab-jobs.tsv").read_text().split("\t")[1]
    time.sleep(0.5)
    s = run(["lab/status.sh"], env)
    assert "RUNNING" in s.stdout, s.stdout
    subprocess.run(["tmux", "kill-session", "-t", sess], env=env, check=True)
    s = run(["lab/status.sh"], env)
    assert "stopped (tmux session gone" in s.stdout


@needs_tmux
def test_queue_runs_lines_in_order_and_resumes(tmp_path, tmux_dir):
    env, work, log = lab_env(tmp_path, None, tmux_dir)
    (work / "claude_bonus").mkdir(parents=True)
    q = tmp_path / "night.txt"
    q.write_text("# tonight\n"
                 "downstream/nano5_tstr.sbatch 1,2 MODE=run LABELS=dominant_data_type TRAIN_SEEDS=42\n\n"
                 "wait_for $LAB_DATA/PE-metadata/claude_bonus/claude_domain.csv 0\n"
                 "downstream/nano5_tstr.sbatch 0 MODE=run LABELS=dominant_data_type TRAIN_SEEDS=43\n")
    r = run(["lab/queue.sh", str(q)], env)
    assert r.returncode == 0 and "3 lines" in r.stdout, r.stdout + r.stderr
    qlog = work / "logs" / "queue-night.log"
    for _ in range(100):
        if qlog.exists() and "no lines left" in qlog.read_text():
            break
        time.sleep(0.1)
    text = qlog.read_text()
    assert "gave up waiting for " + str(work / "n5/PE-metadata/claude_bonus/claude_domain.csv") in text
    assert text.count("  done") == 2 and "FAILED" not in text
    runs = [x for x in calls(log) if x[0] == "PY" and "--shard" in x]
    seeds = [x[x.index("--train_seeds") + 1] for x in runs]
    assert seeds == ["42", "42", "43"] and [x[1] for x in runs] == ["CUDA=1", "CUDA=2", "CUDA=0"]
    assert (work / "logs" / "queue-night.pos").read_text().strip() == "3"
    s = run(["lab/queue.sh", str(q), "--status"], env)
    assert "3 of 3 lines done" in s.stdout
    with q.open("a") as f:                                                 # appended later: resumes after line 3
        f.write("downstream/nano5_tstr.sbatch 2 MODE=summary\n")
    r = run(["lab/queue.sh", str(q)], env)
    assert "resuming queue night after line 3" in r.stdout
    for _ in range(100):
        if qlog.read_text().count("no lines left") == 2:
            break
        time.sleep(0.1)
    assert qlog.read_text().count("  done") == 3


@needs_tmux
def test_queue_waits_for_a_busy_gpu(tmp_path, tmux_dir):
    env, work, log = lab_env(tmp_path, {"QUEUE_POLL": "1"}, tmux_dir)
    (work / "claude_bonus").mkdir(parents=True)
    apps = tmp_path / "apps.csv"                     # what nvidia-smi reports as running: another user's job on GPU 1
    apps.write_text("GPU-bbb, 999999\n")
    (tmp_path / "bin" / "nvidia-smi").write_text(
        "#!/usr/bin/env bash\n"
        'case "$*" in *query-gpu=index,uuid*) printf "0, GPU-aaa\\n1, GPU-bbb\\n2, GPU-ccc\\n" ;;\n'
        f'  *query-compute-apps*) cat {apps} ;; esac\n')
    q = tmp_path / "g1.txt"
    q.write_text("wait_gpu_free 1 5\ndownstream/nano5_tstr.sbatch 1 MODE=run LABELS=dominant_data_type TRAIN_SEEDS=44\n")
    r = run(["lab/queue.sh", str(q)], env)
    assert r.returncode == 0, r.stdout + r.stderr
    qlog = work / "logs" / "queue-g1.log"
    time.sleep(1.5)
    assert "wait until GPUs 1 are free" in qlog.read_text()
    assert not [x for x in calls(log) if x[0] == "PY"]                     # nothing ran while GPU 1 was busy
    apps.write_text("GPU-aaa, 999998\n")                                  # GPU 1 frees up (GPU 0 busy: not ours to wait for)
    for _ in range(150):
        if "no lines left" in qlog.read_text():
            break
        time.sleep(0.5)
    text = qlog.read_text()
    assert "GPUs 1 are free" in text and "  done" in text
    assert [x[1] for x in calls(log) if x[0] == "PY" and "--shard" in x] == ["CUDA=1"]


@needs_tmux
def test_lab_pe_runs_seeds_with_paper_settings(tmp_path, tmux_dir):
    env, work, log = lab_env(tmp_path, {"WAIT": "1"}, tmux_dir)
    src = work / "PE-metadata"                                             # the October lab root
    (src / "MAPLE").mkdir(parents=True)
    (src / "round0" / "eps4.0").mkdir(parents=True)
    (src / "round0" / "eps4.0" / "pool.csv").write_text("text\n")
    data = work / "n5" / "PE-metadata"
    (data / "quota_sweep").mkdir(parents=True)
    (data / "quota_sweep" / "test_ref_qwen.csv").write_text("text\n")
    done = data / "quota_sweep" / "eps4.0" / "maple-bge" / "lam0_seed2"
    done.mkdir(parents=True)
    (done / "DONE").write_text("x")                                        # finished before: skipped
    py = work / "envs" / "maple" / "bin" / "python"                        # fake PE run: writes metrics + DONE
    py.write_text(f'#!/usr/bin/env bash\necho "PY HF=$HF_HUB_OFFLINE $*" >> {log}\n'
                  'out=""; prev=""; for a in "$@"; do [ "$prev" = --out ] && out=$a; prev=$a; done\n'
                  'mkdir -p "$out"; printf "{}\\n{}\\n" > "$out/metrics.jsonl"; touch "$out/DONE"\n')
    r = run(["lab/run.sh", "quota_sweep/lab_pe.sh", "2", "ARM=maple-bge", "VOTE_EMB=st",
             "VOTE_EMB_NAME=BAAI/bge-base-en-v1.5", "SEEDS=0,1 2"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "maple-bge/lam0_seed2: done before, skipped" in r.stdout
    pe = [x for x in calls(log) if x[0] == "PY"]
    assert len(pe) == 2
    for x, run_dir, seed in zip(pe, ["lam0", "lam0_seed1"], ["0", "1"]):
        arg = lambda k: x[x.index(k) + 1]
        assert arg("--out") == str(data / "quota_sweep" / "eps4.0" / "maple-bge" / run_dir)
        assert arg("--seed") == seed and arg("--lam") == "0" and arg("--loop_annotator") == "inherited"
        assert arg("--vote_emb") == "st" and arg("--vote_emb_name") == "BAAI/bge-base-en-v1.5"
        assert arg("--maple_dir") == str(src / "MAPLE") and arg("--pool_csv") == str(src / "round0/eps4.0/pool.csv")
        assert x[x.index("--blind") + 1: x.index("--blind") + 4] == ["word_count", "sample_size", "dominant_data_type"]
        assert arg("--gpu_mem") == "0.5" and x[1] == "HF=1"
    r = run(["lab/run.sh", "quota_sweep/lab_pe.sh", "2", "ARM=x", "VOTE_EMB=st"], env)        # st without a name
    assert r.returncode != 0 and "VOTE_EMB_NAME" in r.stdout


def claude_stub(tmp_path, work, usd):
    """A fake $PE_WORK/envs/claude-api/bin/python: annotate_claude.py / claude_full.py subcommands log their call and
    act on the files (texts, batch state, labels); `-c` snippets run in the real python."""
    import sys as _sys
    log = tmp_path / "claude.log"
    b = work / "envs" / "claude-api" / "bin"
    b.mkdir(parents=True)
    (b / "python").write_text(f"""#!/usr/bin/env bash
if [ "$1" = -c ]; then exec {_sys.executable} "$@"; fi
echo "CALL KEY=${{ANTHROPIC_API_KEY:0:4}} $*" >> {log}
arg() {{ local prev=""; for a in "$@"; do [ "$prev" = "$K" ] && echo "$a"; prev=$a; done; }}
case "$1 $2" in
  "annotator_check/claude_full.py export") K=--out; out=$(arg "$@"); K=--tag; tag=$(arg "$@")
     printf 'tid,kind,text\\nt1,survivor,a\\nt2,survivor,b\\n' > "$out/texts_$tag.csv" ;;
  "annotate_claude.py count") echo "cost: ordinary ≈ USD 9.00; batch ≈ USD {usd}; batch + cache (best case) ≈ USD 1.00" ;;
  "annotate_claude.py submit") K=--out; out=$(arg "$@")
     [ -s "$out.batches.json" ] || echo '{{"batches": [{{"id": "b1", "fetched": false}}]}}' > "$out.batches.json" ;;
  "annotate_claude.py fetch") K=--out; out=$(arg "$@")
     n=$(cat "$out.n" 2>/dev/null || echo 0); echo $((n + 1)) > "$out.n"
     if [ "$n" -ge 1 ]; then echo '{{"batches": [{{"id": "b1", "fetched": true}}]}}' > "$out.batches.json"; echo tid > "$out"; fi
     echo "fetched" ;;
  "annotator_check/claude_full.py analyze") : ;;
esac
""")
    (b / "python").chmod(0o755)
    return log


@needs_tmux
def test_lab_claude_end_to_end_with_budget_guard(tmp_path, tmux_dir):
    env, work, _ = lab_env(tmp_path, {"WAIT": "1", "WAIT_MIN": "0"}, tmux_dir)
    data = work / "n5" / "PE-metadata"
    (data / "claude_full").mkdir(parents=True)
    (data / "claude_full" / "claude_first_last.csv").write_text("tid\n")
    keyfile = tmp_path / "key"
    log = claude_stub(tmp_path, work, usd="3.20")
    args = ["lab/run.sh", "annotator_check/lab_claude.sh", "-", "FAMILIES=maple-bge,maple-labcheck", "TAG=phi",
            f"KEYFILE={keyfile}"]
    r = run(args, env)                                                     # no key yet
    assert r.returncode == 3 and "no API key" in r.stdout
    keyfile.write_text("sk-ant-test-123\n")
    keyfile.chmod(0o600)
    r = run(args + ["MAX_USD=3"], env)                                     # over budget: nothing submitted
    assert r.returncode == 4 and "over MAX_USD 3" in r.stdout
    assert "submit" not in log.read_text()
    r = run(args + ["MAX_USD=5"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    calls_ = [l.split()[2:4] for l in log.read_text().splitlines()]
    assert ["annotate_claude.py", "submit"] in calls_ and ["annotator_check/claude_full.py", "analyze"] in calls_
    text = log.read_text()
    assert "KEY=sk-a" in text                                              # the key from the file, not from a flag
    exp = [l for l in text.splitlines() if " export " in l][-1].split()
    assert exp[exp.index("--families") + 1: exp.index("--families") + 3] == ["maple-bge", "maple-labcheck"]
    assert exp[exp.index("--skip_labelled") + 1] == str(data / "claude_full" / "claude_first_last.csv")
    ana = [l for l in text.splitlines() if " analyze " in l][-1]
    assert str(data / "claude_full" / "claude_phi.csv") in ana and "claude_first_last.csv" in ana
    assert "--retry_errors" in text and "analysis: " in r.stdout


@needs_tmux
def test_lab_bonus_labels_fetches_until_done(tmp_path, tmux_dir):
    import sys as _sys
    env, work, _ = lab_env(tmp_path, {"WAIT": "1", "WAIT_MIN": "0"}, tmux_dir)
    cb = work / "n5" / "PE-metadata" / "claude_bonus"
    cb.mkdir(parents=True)
    for k in ("domain", "schema"):
        (cb / f"texts_{k}.csv").write_text("tid,kind,text\nt1,real,a\n")
        (cb / f"claude_{k}.csv.batches.json").write_text('{"batches": [{"id": "b", "fetched": false}]}')
    log = tmp_path / "claude.log"
    b = work / "envs" / "claude-api" / "bin"
    b.mkdir(parents=True)
    (b / "python").write_text(f"""#!/usr/bin/env bash
if [ "$1" = -c ]; then exec {_sys.executable} "$@"; fi
echo "CALL $*" >> {log}
out=""; prev=""; for a in "$@"; do [ "$prev" = --out ] && out=$a; prev=$a; done
if [ "$2" = fetch ]; then n=$(cat "$out.n" 2>/dev/null || echo 0); echo $((n + 1)) > "$out.n"
  [ "$n" -ge 1 ] && echo '{{"batches": [{{"id": "b", "fetched": true}}]}}' > "$out.batches.json"; fi
if [ "$2" = submit ]; then echo "preflight row 3 failed: refusal"; exit 1; fi
""")
    (b / "python").chmod(0o755)
    key = tmp_path / "key"
    key.write_text("sk-ant-x\n")
    r = run(["lab/run.sh", "downstream/lab_bonus_labels.sh", "-", f"KEYFILE={key}"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    lines = log.read_text().splitlines()
    dom = [l for l in lines if "annotate_domain.py" in l]
    sch = [l for l in lines if "annotate_claude.py" in l]
    assert dom and sch and all("--max_tokens 64" in l for l in dom)
    assert all("--maple_dir " + str(work / "n5" / "PE-metadata" / "MAPLE") in l for l in sch)
    assert any("submit --csv" in l and "--retry_errors" in l and "--no_preflight" in l for l in dom)
    assert "domain: resend failed" in r.stdout and sch                     # a failed resend does not stop the next kind
    assert "schema: " + str(cb / "claude_schema.csv") in r.stdout and "failed: 0" in r.stdout


@needs_tmux
def test_lab_ntp_lm_shards_and_lists(tmp_path, tmux_dir):
    env, work, log = lab_env(tmp_path, {"WAIT": "1"}, tmux_dir)
    data = work / "n5" / "PE-metadata"
    r = run(["lab/run.sh", "downstream/lab_ntp_lm.sh", "0,0", "RUNS=maple/lam0,maple-ft/lam0", "ROUNDS=0,last",
             "REAL_SEEDS=0"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    py = [x for x in calls(log) if x[0] == "PY"]
    shards = [x for x in py if "--shard" in x]
    assert [x[1] for x in shards] == ["CUDA=0", "CUDA=0"]
    x = shards[0]
    i = x.index("--runs")
    assert x[i + 1: i + 3] == ["maple/lam0", "maple-ft/lam0"] and x[x.index("--rounds") + 1: x.index("--rounds") + 3] == ["0", "last"]
    assert x[x.index("--model") + 1] == "EleutherAI/pythia-1b" and x[x.index("--variants") + 1] == "len256"
    assert x[x.index("--csv") + 1] == f"real={data}/MAPLE/biorxiv/biorxiv_train_metadata.csv"
    assert x[x.index("--sample_seeds") + 1:x.index("--sample_seeds") + 2] == ["0"]
    assert any("summary" in y for y in py)


@needs_tmux
def test_stop_at_ends_our_queues_and_jobs_only(tmp_path, tmux_dir):
    env, work, _ = lab_env(tmp_path, None, tmux_dir)
    (work / "logs").mkdir(parents=True)
    tm = lambda *a: subprocess.run(["tmux", *a], env=env, capture_output=True, text=True)
    for s in ("q-g0", "tstr-lab0101-200000", "someone-else"):
        tm("new-session", "-d", "-s", s, "sleep 300")
    (work / "logs" / "lab-jobs.tsv").write_text("lab0101-200000\ttstr-lab0101-200000\tx.sbatch\t0\t\n")
    r = run(["lab/stop_at.sh", "2020-01-01 00:00"], env)                  # in the past: refused
    assert r.returncode == 2
    r = run(["lab/stop_at.sh", "2099-01-01 19:55"], env)
    assert r.returncode == 0 and "stop set for" in r.stdout and tm("has-session", "-t", "=stop-at").returncode == 0
    assert "cancelled" in run(["lab/stop_at.sh", "--cancel"], env).stdout
    r = run(["lab/stop_at.sh", "--now"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    left = tm("ls", "-F", "#S").stdout.split()
    assert left == ["someone-else"]
    assert "queue session q-g0 ended" in (work / "logs" / "stop_at.log").read_text()


@needs_tmux
def test_lab_train_passes_the_attribute_subset(tmp_path, tmux_dir):
    env, work, log = lab_env(tmp_path, {"WAIT": "1"}, tmux_dir)
    src = work / "PE-metadata" / "reannotate" / "eps4.0"
    src.mkdir(parents=True)
    (src / "pool_qwen.csv").write_text("text\n")
    r = run(["lab/run.sh", "vote_embedding/lab_train.sh", "1", "ATTRIBUTES=model_organism,research_goal",
             "OUT_NAME=normsoftmax-half"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    x = [c for c in calls(log) if c[0] == "PY"][0]
    assert x[x.index("--attributes") + 1: x.index("--attributes") + 3] == ["model_organism", "research_goal"]
    assert x[x.index("--out") + 1] == str(work / "n5" / "PE-metadata" / "vote_embedding" / "eps4.0" / "normsoftmax-half")
    assert x[x.index("--pool_qwen") + 1] == str(src / "pool_qwen.csv") and x[1] == "CUDA=1"


def test_run_rejects_bad_arguments(tmp_path):
    env, _, _ = lab_env(tmp_path)
    assert run(["lab/run.sh", "downstream/nano5_tstr.sbatch"], env).returncode == 2
    assert run(["lab/run.sh", "downstream/nano5_tstr.sbatch", "0;1"], env).returncode == 2
    assert run(["lab/run.sh", "downstream/nano5_tstr.sbatch", "0", "MODE"], env).returncode == 2
    assert run(["lab/run.sh", "no/such.sbatch", "0"], env).returncode == 1


def test_nano5_scripts_unchanged_without_lab_site(tmp_path):
    """On Nano5 (no PE_SITE) the job scripts still load the module and activate /work/$USER/envs/maple."""
    env, _, log = lab_env(tmp_path)
    work = tmp_path / "work"
    (work / "claude_bonus").mkdir(parents=True)
    env.pop("PE_WORK")
    env.update({"NANO5_DATA": str(work), "MODE": "summary", "TSTR_LOGDIR": str(tmp_path / "logs"),
                "CONDA_MODULE": "miniconda3/test"})
    (tmp_path / "bin" / "python").write_text(f'#!/usr/bin/env bash\necho "PY $*" >> {log}\n')
    (tmp_path / "bin" / "python").chmod(0o755)
    r = run(["downstream/nano5_tstr.sbatch"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    c = calls(log)
    assert ["MODULE", "load", "miniconda3/test"] in c
    assert ["CONDA", "activate", "/work/tester/envs/maple"] in c


def fake_nano5_work(w):
    b, a = w / "PE-metadata", w / "PE-openreview"
    for d in ("quota_sweep/eps4.0/maple/lam0_seed0", "quota_sweep/eps4.0/maple-ft/lam0_seed0"):
        (b / d).mkdir(parents=True)
        for f in ("round_0.csv", "round_4.csv", "metrics.jsonl", "DONE", "config.json", "emb_cache.npy"):
            (b / d / f).write_text("x\n")
    (b / "quota_sweep" / "test_ref_qwen.csv").write_text("text\n")
    (b / "quota_sweep" / "eps4.0" / "classifier" / "lam0.5").mkdir(parents=True)          # other arms: not packed
    (b / "quota_sweep" / "eps4.0" / "classifier" / "lam0.5" / "round_0.csv").write_text("x\n")
    m = b / "MAPLE" / "biorxiv"
    (m / "utility_eval").mkdir(parents=True)
    for f in ("biorxiv_train_metadata.csv", "biorxiv_valid_metadata.csv", "biorxiv_test_metadata.csv",
              "biorxiv_train_metadata_aim_eps4.0_(1,9).csv", "utility_eval/extract_metadata.py", "big_other.csv"):
        (m / f).write_text("x\n")
    (b / "claude_full").mkdir()
    (b / "claude_full" / "claude_first_last.csv").write_text("tid\n")
    (b / "annotator_pilot" / "eps4.0").mkdir(parents=True)
    (b / "annotator_pilot" / "eps4.0" / "sample_claude.csv").write_text("x\n")
    (a / "MAPLE" / "openreview").mkdir(parents=True)
    (a / "DATASET").write_text("openreview\n")
    for f in ("train", "val", "test"):
        (a / "MAPLE" / "openreview" / f"{f}_dataset_with_metadata_v4.csv").write_text("x\n")
    for d in ("quota_sweep/eps4.0/maple/lam0_seed1", "augpe/eps4.0/seed0"):
        (a / d).mkdir(parents=True)
        for f in ("round_0.csv", "metrics.jsonl", "DONE", "prior.csv", "pool.csv", "qwen_cache.csv"):
            (a / d / f).write_text("x\n")


def test_bundle_packs_only_what_the_tasks_read(tmp_path):
    w = tmp_path / "work"
    fake_nano5_work(w)
    env = {**os.environ, "WORK": str(w), "OUT": str(tmp_path / "b.tgz"), "USER": "tester"}
    env.pop("DRY", None)
    r = subprocess.run(["bash", "lab/nano5_bundle.sh"], cwd=REPO, env={**env, "DRY": "1"}, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert not (tmp_path / "b.tgz").exists()
    assert "not found: PE-openreview/augpe-ft/eps4.0/" in r.stdout and "orT not run yet" in r.stdout
    r = subprocess.run(["bash", "lab/nano5_bundle.sh"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    names = set(tarfile.open(tmp_path / "b.tgz").getnames())
    assert "PE-metadata/quota_sweep/eps4.0/maple/lam0_seed0/round_4.csv" in names
    assert "PE-metadata/quota_sweep/eps4.0/maple-ft/lam0_seed0/DONE" in names
    assert "PE-metadata/MAPLE/biorxiv/biorxiv_train_metadata_aim_eps4.0_(1,9).csv" in names
    assert "PE-metadata/MAPLE/biorxiv/utility_eval/extract_metadata.py" in names
    assert "PE-metadata/claude_full/claude_first_last.csv" in names
    assert "PE-openreview/augpe/eps4.0/seed0/prior.csv" in names and "PE-openreview/DATASET" in names
    assert not [n for n in names if n.endswith(("emb_cache.npy", "pool.csv", "qwen_cache.csv", "big_other.csv"))]
    assert not [n for n in names if "/classifier/" in n]

    # unpack on the lab box
    lab = tmp_path / "lab"
    r = subprocess.run(["bash", "lab/setup.sh", "unpack", str(tmp_path / "b.tgz")], cwd=REPO,
                       env={**os.environ, "PE_WORK": str(tmp_path / "data"), "LAB_DATA": str(lab)},
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert (lab / "PE-metadata/quota_sweep/eps4.0/maple/lam0_seed0/round_0.csv").exists()
    assert (lab / "PE-openreview/DATASET").read_text() == "openreview\n"
