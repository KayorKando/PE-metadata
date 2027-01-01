"""Lab GPU box scripts (lab/): run.sh runs the Slurm job scripts of bonus tasks A and B without Slurm or modules, with
the data root, GPUs and work folder of the lab box; nano5_bundle.sh packs only what the tasks read; setup.sh unpacks it.
Stub python / nvidia-smi: nothing is trained here."""
import os
import subprocess
import tarfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def lab_env(tmp_path, extra=None):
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
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "USER": "tester", "PE_WORK": str(work), **(extra or {})}
    for k in ("PE_DATASET", "NANO5_DATA", "MODE", "EPS", "LABELS", "EXTRA", "CUDA_VISIBLE_DEVICES", "SLURM_JOB_ID",
              "SLURM_CPUS_PER_TASK", "SLURM_SUBMIT_DIR", "PE_SITE", "LAB_DATA"):
        if not (extra and k in extra):
            env.pop(k, None)
    return env, work, log


def calls(log):
    return [line.split() for line in log.read_text().splitlines()] if log.exists() else []


def run(args, env):
    return subprocess.run(["bash", *args], cwd=REPO, env=env, capture_output=True, text=True)


def test_run_tstr_foreground_uses_lab_paths_and_gpus(tmp_path):
    env, work, log = lab_env(tmp_path, {"WAIT": "1"})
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
    outs = list((work / "logs").glob("tstr_attr-lab*.out")) or list((work / "logs").glob("tstr-lab*.out"))
    assert outs and "TSTR run" in outs[0].read_text()
    assert list((work / "logs").glob("tstr-lab*-todo.txt"))                 # the job's own logs go to $PE_WORK/logs


def test_run_trts_detached_dataset_from_script_and_status(tmp_path):
    env, work, log = lab_env(tmp_path)
    a = work / "n5" / "PE-openreview"
    (a / "quota_sweep" / "eps4.0").mkdir(parents=True)
    (a / "DATASET").write_text("openreview\n")
    r = run(["lab/run.sh", "downstream/nano5_trts.sbatch", "0,0", "MODE=run", "SOURCES=maple"], env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "pid " in r.stdout and "kill -- -" in r.stdout
    jobs = (work / "logs" / "lab-jobs.tsv").read_text().splitlines()
    assert len(jobs) == 1 and jobs[0].split("\t")[2:4] == ["downstream/nano5_trts.sbatch", "0,0"]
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
    assert s.returncode == 0 and "ended" in s.stdout and "nano5_trts.sbatch" in s.stdout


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
