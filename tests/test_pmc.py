"""PMC-Patients support. The dataset-specific cases (tests/pmc_cases.py) run in a subprocess with PE_DATASET=pmc;
here: the accounting behind every dataset's noise multipliers, and the Nano5 scripts with PE_DATASET=pmc."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import pe_data  # noqa: E402
import privacy  # noqa: E402

STUB = "#!/usr/bin/env bash\n"


def test_pmc_cases_in_subprocess():
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests/pmc_cases.py"],
                       cwd=REPO, env={**os.environ, "PE_DATASET": "pmc"}, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]


@pytest.mark.parametrize("ds,n,eps,votes", [("biorxiv", 28846, "4.0", 5), ("biorxiv", 28846, "2.0", 5),
                                            ("biorxiv", 28846, "1.0", 3), ("pmc", 240294, "4.0", 5),
                                            ("pmc", 240294, "2.0", 5), ("pmc", 240294, "1.0", 5)])
def test_maple_noise_is_zcdp_accounting(ds, n, eps, votes):
    """MAPLE's shipped noise multipliers = sqrt(votes / (2 * 0.9 * rho(eps, 1/n))), votes = T + 1."""
    T, sigma = pe_data._CFG[ds]["eps"][eps]
    assert T + 1 == votes and sigma == pytest.approx(privacy.pe_noise(float(eps), n, votes), rel=1e-6)


def test_openreview_noise_is_zcdp_accounting():
    """OpenReview: MAPLE's 3-vote noise (1.876 at eps 4) for n = 8,396; ours is rescaled to 5 votes."""
    assert privacy.pe_noise(4.0, 8396, 3) == pytest.approx(1.876414555237503, rel=1e-6)
    assert pe_data._CFG["openreview"]["eps"]["4.0"][1] == pytest.approx(privacy.pe_noise(4.0, 8396, 5), rel=1e-6)


def stubs(tmp):
    b = tmp / "bin"
    b.mkdir()
    log = tmp / "calls.log"
    files = {"python": STUB + f'echo "PY CUDA=$CUDA_VISIBLE_DEVICES DS=$PE_DATASET DATA=$PE_DATA $*" >> {log}\n',
             "module": STUB, "git": STUB + "echo abc123\n", "conda": STUB}
    for name, body in files.items():
        (b / name).write_text(body)
        (b / name).chmod(0o755)
    w = tmp / "work"
    for f in ["MAPLE/pmc/MAPLE/PE_M+E.py", "round0/eps4.0/pool.csv",
              "quota_sweep/test_ref_qwen.csv", "blind.json"]:
        (w / f).parent.mkdir(parents=True, exist_ok=True)
        (w / f).write_text("x")
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "NANO5_DATA": str(w), "USER": "tester",
           "PE_DATASET": "pmc", "SLURM_JOB_ID": "42", "SLURM_SUBMIT_DIR": str(REPO)}
    return env, log, w


def lines(log, key):
    return [l for l in log.read_text().splitlines() if key in l] if log.exists() else []


def test_aim_job_skips_done_levels(tmp_path):
    env, log, w = stubs(tmp_path)
    j = subprocess.run(["bash", "pmc/nano5_aim.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    assert j.returncode != 0 and "push the ground truth" in j.stdout          # no ground truth from the Mac yet
    (w / "MAPLE/pmc/pmc_train_metadata.csv").write_text("x")
    (w / "MAPLE/pmc/pmc_train_metadata_aim_eps4.0_(1,9).csv").write_text("x")
    j = subprocess.run(["bash", "pmc/nano5_aim.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    assert j.returncode == 0, j.stdout + j.stderr
    calls = lines(log, "pmc/run_aim.py")
    assert len(calls) == 1 and calls[0].endswith("--eps 2.0 1.0")


def test_aim_env_pandas_below_3(tmp_path):
    """mbi 1.0.0's synthetic_data breaks under pandas 3 (job 536903, 2026-12-20): the setup pins it, the job checks it."""
    assert '"pandas<3"' in (REPO / "pmc/nano5_setup.sh").read_text()
    env, log, w = stubs(tmp_path)
    (w / "MAPLE/pmc/pmc_train_metadata.csv").write_text("x")
    py = tmp_path / "bin" / "python"                     # a python whose pandas is 3.x: the version check fails
    py.write_text(STUB + 'case "$*" in *pandas.__version__*) exit 1 ;; esac\n' + f'echo "PY $*" >> {log}\n')
    j = subprocess.run(["bash", "pmc/nano5_aim.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    assert j.returncode != 0 and "pandas<3" in j.stdout and not lines(log, "pmc/run_aim.py")


def test_prep_job_pmc_sharded(tmp_path):
    env, log, w = stubs(tmp_path)
    for f in ["round0/eps4.0/pool.csv", "quota_sweep/test_ref_qwen.csv", "blind.json"]:
        (w / f).unlink()
    j = subprocess.run(["bash", "quota_sweep/nano5_prep_eps.sbatch"], cwd=REPO, env={**env, "EPS": "4.0", "SHARDS": "4"},
                       capture_output=True, text=True)
    assert j.returncode == 0, j.stdout + j.stderr
    gen = [l for l in lines(log, "PY ") if "gen_round0.py" in l]
    assert sorted(l.split()[1] for l in gen[:4]) == [f"CUDA={i}" for i in range(4)]
    assert "--merge --num_shards 4" in gen[4]
    names = [next(t for t in l.split() if t.endswith(".py")) for l in lines(log, "PY ")[5:]]
    assert names == ["reannotate/annotate_qwen.py", "quota_sweep/quota_pe.py", "blindness/pick_blind.py",
                     "vote_embedding/train_embedder.py"]


def test_private_csv_pmc():
    r = subprocess.run(["bash", "-c", "source quota_sweep/nano5_lib.sh; PE_DATASET=pmc private_csv; "
                        "PE_DATASET=pmc USER=u nano5_data; PE_DATASET=pmc job_prefix"],
                       cwd=REPO, capture_output=True, text=True, env={**os.environ, "NANO5_DATA": ""})
    assert r.stdout.split() == ["MAPLE/pmc/pmc_train_metadata.csv", "/work/u/PE-pmc", "pmc-"]


@pytest.mark.parametrize("ds", ["biorxiv", "pmc"])
def test_ntp_job(tmp_path, ds):
    """downstream/nano5_ntp.sbatch: bioRxiv unchanged; PMC uses its own root, private set and 5,000-text recipe."""
    env, log, w = stubs(tmp_path)
    (tmp_path / "bin" / "nvidia-smi").write_text(STUB)
    (tmp_path / "bin" / "nvidia-smi").chmod(0o755)
    if ds == "pmc":
        (w / "DATASET").write_text("pmc\n")
    env.update(PE_DATASET=ds, SOURCES="maple real", VARIANTS="full", CUDA_VISIBLE_DEVICES="0",
               NTP_LOGDIR=str(tmp_path / "logs"))
    r = subprocess.run(["bash", "downstream/nano5_ntp.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    (c,) = [l.split() for l in lines(log, "--shard")]
    real = "MAPLE/pmc/pmc_train_metadata.csv" if ds == "pmc" else "MAPLE/biorxiv/biorxiv_train_metadata.csv"
    assert c[c.index("--csv") + 1] == f"real={w}/{real}"
    assert (("--updates" in c and c[c.index("--n") + 1] == "5000" and c[c.index("--updates") + 1] == "500")
            if ds == "pmc" else ("--updates" not in c and "--n" not in c))


def test_ntp_job_refuses_other_roots(tmp_path):
    env, log, w = stubs(tmp_path)
    for ds, root in [("biorxiv", "pmc"), ("pmc", None), ("openreview", "openreview")]:
        if root:
            (w / "DATASET").write_text(root + "\n")
        elif (w / "DATASET").exists():
            (w / "DATASET").write_text("biorxiv\n")
        r = subprocess.run(["bash", "downstream/nano5_ntp.sbatch"], cwd=REPO, capture_output=True, text=True,
                           env={**env, "PE_DATASET": ds, "NTP_LOGDIR": str(tmp_path / "logs")})
        assert r.returncode != 0 and "bioRxiv only" in r.stdout, (ds, r.stdout + r.stderr)
    assert lines(log, "--shard") == []


def test_mac_ground_truth_script(tmp_path):
    """pmc/mac_pmc_gt.sh: split, Claude steps with PE_DATASET=pmc and MAPLE's PMC prompt, finalize, push (one ssh)."""
    b = tmp_path / "bin"
    b.mkdir()
    log = tmp_path / "calls.log"
    for name, body in {"python": f'echo "PY DS=$PE_DATASET $*" >> {log}\n',
                       "ssh": f'echo "SSH $*" >> {log}; cat > {tmp_path}/push.tgz\n',
                       "curl": f'echo "CURL $*" >> {log}\n'}.items():
        (b / name).write_text(STUB + body)
        (b / name).chmod(0o755)
    local, maple = tmp_path / "local", tmp_path / "maple"
    (maple / "pmc" / "utility_eval").mkdir(parents=True)
    (maple / "pmc" / "utility_eval" / "extract_metadata.py").write_text("x")
    d = local / "PE-pmc" / "MAPLE" / "pmc"
    (local / "PE-pmc" / "raw").mkdir(parents=True)
    (local / "PE-pmc" / "raw" / "PMC-Patients-V2.json").write_text("[]")
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "LOCAL": str(local), "MAPLE_DIR": str(maple),
           "ANTHROPIC_API_KEY": "k", "PE_DATASET": "biorxiv"}
    run = lambda *a: subprocess.run(["bash", "pmc/mac_pmc_gt.sh", *a], cwd=REPO, env=env, capture_output=True, text=True)
    assert run("count").returncode != 0                     # no pmc_texts.csv yet
    r = run("split")
    assert r.returncode == 0, r.stdout + r.stderr
    d.mkdir(parents=True, exist_ok=True)
    (d / "pmc_texts.csv").write_text("x")
    r = run("submit", "--loop", "30")
    assert r.returncode == 0, r.stdout + r.stderr
    assert run("push").returncode != 0                      # nothing finalized yet
    (d / "claude").mkdir(exist_ok=True)               # made by the submit step
    (d / "claude" / "pmc_texts_claude.csv").write_text("x")
    assert run("finalize").returncode == 0
    for f in ["pmc_train_metadata.csv", "pmc_valid_metadata.csv", "pmc_test_metadata.csv", "pmc_test_labels_claude.csv",
              "pmc_labels.json", "pmc_texts.json"]:
        (d / f).write_text("x")
    r = run("push")
    assert r.returncode == 0, r.stdout + r.stderr
    calls = log.read_text().splitlines()
    split, sub, fin = (next(l for l in calls if k in l) for k in ["prepare_data.py", "annotate_claude.py", "finalize_labels.py"])
    assert all("DS=pmc" in l for l in (split, sub, fin)) and f"--out {d}" in split
    assert sub.split()[2:4] == ["annotate_claude.py", "submit"] and f"--maple_dir {maple}" in sub and "--loop 30" in sub
    assert f"--labels {d}/claude/pmc_texts_claude.csv" in fin and "--annotator claude" in fin
    (ssh,) = [l for l in calls if l.startswith("SSH")]
    assert "/work/kando1014/PE-pmc/MAPLE/pmc" in ssh and "curl" not in " ".join(calls).lower()


def test_sbatch_headers_respect_nano5_cpu_limit():
    """Nano5 refuses a job with more than 12 CPUs per GPU (2026-12-15: pmc/nano5_aim.sbatch asked for 16 on 1 GPU)."""
    import re
    for f in sorted(REPO.glob("*/*.sbatch")):
        head = f.read_text()
        cpus = re.search(r"^#SBATCH --cpus-per-task=(\d+)", head, re.M)
        gpus = re.search(r"^#SBATCH --gres=gpu:(\d+)", head, re.M)
        if cpus and gpus:
            assert int(cpus.group(1)) <= 12 * int(gpus.group(1)), f"{f.relative_to(REPO)}: {cpus.group(0)} / {gpus.group(0)}"
