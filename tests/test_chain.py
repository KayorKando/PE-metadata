"""chain/nano5.sh and chain/nano4.sh with a stub sbatch / squeue: which jobs are submitted, what each waits for
(afterok / afterany), the environment each gets, the guard against double submission, and the dry run."""
import json
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

SBATCH = r'''#!/usr/bin/env python3
import json, os, sys
a = sys.argv[1:]
n_file = os.environ["SB_COUNTER"]
n = int(open(n_file).read() or 0) + 1 if os.path.exists(n_file) else 1
open(n_file, "w").write(str(n))
opt = lambda k: next((x.split("=", 1)[1] for x in a if x.startswith(k + "=")), None)
keys = ["EPS", "PE_DATASET", "NANO5_DATA", "VOTE_EMB", "MAUVE_ROOT", "RUNS_GLOB", "VARIANTS", "SOURCES", "TASKS",
        "GEN_TP", "SHARDS", "EXTRA_LABELS", "ENV_NAME", "CLEAN", "MODEL", "RUNS", "EXTRA", "SEEDS", "MAPLE_T", "ROUNDS"]
row = dict(id=1000 + n, name=opt("--job-name"), dep=opt("--dependency"), script=a[-1] if not a[-1].startswith("-") else a[-2],
           args=a, env={k: os.environ[k] for k in keys if k in os.environ})
with open(os.environ["SB_LOG"], "a") as f:
    f.write(json.dumps(row) + "\n")
print(1000 + n if "--parsable" in a else f"Submitted batch job {1000 + n}")
'''


def stubs(tmp, squeue=""):
    b = tmp / "bin"
    b.mkdir(exist_ok=True)
    (b / "sbatch").write_text(SBATCH)
    (b / "squeue").write_text("#!/usr/bin/env bash\nprintf '%s' \"$SQUEUE_OUT\"\n")
    for f in ("sbatch", "squeue"):
        (b / f).chmod(0o755)
    return b


BASE = ["MAPLE/pmc/pmc_train_metadata.csv", "MAPLE/pmc/pmc_valid_metadata.csv", "MAPLE/pmc/pmc_test_metadata.csv",
        "MAPLE/pmc/MAPLE/PE.py"]
AIM = [f"MAPLE/pmc/pmc_train_metadata_aim_eps{e}_(1,9).csv" for e in ("4.0", "2.0", "1.0")]
PREP4 = ["blind.json", "quota_sweep/test_ref_qwen.csv", "round0/eps4.0/pool.csv", "reannotate/eps4.0/pool_qwen.csv",
         "vote_embedding/eps4.0/normsoftmax/heads.pt"]


def pmc_root(work, files=BASE):
    r = work / "PE-pmc"
    for f in files:
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        (r / f).write_text("x\n")
    (r / "DATASET").write_text("pmc\n")
    return r


def run(script, tmp, squeue="", **env):
    log = tmp / "sbatch.jsonl"
    log.write_text("")
    e = {**os.environ, "PATH": f"{stubs(tmp)}:{os.environ['PATH']}", "SB_LOG": str(log), "SB_COUNTER": str(tmp / "n"),
         "SQUEUE_OUT": squeue, "USER": "t", "CHAIN_LOG": str(tmp / "logs"), **env}
    for k in ("PE_DATASET", "NANO5_DATA", "DRY", "FORCE"):
        if k not in env:
            e.pop(k, None)
    r = subprocess.run(["bash", script], cwd=REPO, env=e, capture_output=True, text=True)
    jobs = [json.loads(l) for l in log.read_text().splitlines()]
    return r, jobs


def by_name(jobs):
    return {j["name"]: j for j in jobs}


def dep(j):
    kind, _, ids = (j["dep"] or "").partition(":")
    return kind, set(ids.split(":")) - {""}


def test_nano5_chain_from_nothing(tmp_path):
    """Only the ground truth on disk (the 12/15 chain left nothing): AIM -> eps-4 prep -> eps-4 PE are added."""
    root = pmc_root(tmp_path / "work")
    r, jobs = run("chain/nano5.sh", tmp_path, PMC_ROOT=str(root))
    assert r.returncode == 0, r.stdout + r.stderr
    j = by_name(jobs)
    assert len(jobs) == 28 and len(j) == 28      # 2 classification, AIM, 4 preps, 8 PE, 2 Aug-PE, 11 scorers
    ids = {n: str(x["id"]) for n, x in j.items()}
    # classification: the check first, everything after it (only if it succeeded)
    assert dep(j["or-cls-check"]) == ("", set()) and dep(j["or-cls"]) == ("afterok", {ids["or-cls-check"]})
    assert j["or-cls-check"]["env"].get("SOURCES") == "maple" and "PE_DATASET" not in j["or-cls"]["env"]
    assert j["or-cls-check"]["env"]["RUNS_GLOB"] == "maple/lam0 maple/lam0_seed1"
    # eps 4: AIM -> prep -> PE
    aim, p4 = ids["pmc-aim"], ids["pmc-prep-eps4.0"]
    assert dep(j["pmc-aim"]) == ("", set()) and dep(j["pmc-prep-eps4.0"]) == ("afterok", {aim})
    pe4 = {ids[n] for n in ("pmc-pe4.0-t5-lam0", "pmc-pe4.0-ft-lam0")}
    assert all(dep(j[n]) == ("afterok", {p4}) for n in ("pmc-pe4.0-t5-lam0", "pmc-pe4.0-ft-lam0"))
    # other eps: prep after AIM; PE after its prep and the eps-4 prep (blind.json, test reference)
    for e in ["2.0", "1.0", "inf"]:
        p = j[f"pmc-prep-eps{e}"]
        assert dep(p) == ("afterok", {aim}) and p["env"]["EPS"] == e and p["env"]["SHARDS"] == "4"
        assert p["env"]["PE_DATASET"] == "pmc" and p["env"]["NANO5_DATA"] == str(root)
        pe = [x for x in jobs if x["name"].startswith(f"pmc-pe{e}-")]
        assert sorted(x["name"] for x in pe) == [f"pmc-pe{e}-ft-lam0", f"pmc-pe{e}-t5-lam0"]
        assert all(dep(x) == ("afterok", {ids[f"pmc-prep-eps{e}"], p4}) for x in pe)
        assert all(x["env"]["RUNS"].count(";") == 4 for x in pe)                       # 5 seeds per job
        assert dep(j[f"pmc-mauve-eps{e}"]) == ("afterany", {str(x["id"]) for x in pe})
        assert dep(j[f"pmc-ntp-eps{e}"]) == ("afterany", {str(x["id"]) for x in pe})
        assert j[f"pmc-ntp-eps{e}"]["env"]["VARIANTS"] == "full len256"
    assert any(a.startswith("--time=12:00:00") for a in j["pmc-peinf-t5-lam0"]["args"])
    aug, augft = j["pmc-augpe-eps4.0"], j["pmc-augpe-ft-eps4.0"]
    assert dep(aug) == ("afterok", {p4}) and dep(augft) == ("afterok", {ids["pmc-augpe-eps4.0"]})
    assert augft["env"]["VOTE_EMB"] == "ft"
    assert dep(j["pmc-mauve-eps4.0"]) == ("afterany", pe4)
    assert dep(j["pmc-ntp-eps4.0"]) == ("afterany", pe4 | {ids["pmc-augpe-eps4.0"]})
    assert j["pmc-mauve-augpe"]["env"]["MAUVE_ROOT"] == f"{root}/augpe/eps4.0" and j["pmc-mauve-augpe"]["env"]["RUNS_GLOB"] == "seed*"
    assert dep(j["pmc-mauve-augpe-ft"]) == ("afterany", {ids["pmc-augpe-ft-eps4.0"]})
    runs = {str(x["id"]) for x in jobs if x["name"].startswith(("pmc-pe", "pmc-augpe"))}
    assert dep(j["pmc-claude-export"]) == ("afterany", runs) and j["pmc-claude-export"]["args"][-1] == "export"
    manifest = list((tmp_path / "logs").glob("chain-nano5-*.tsv"))
    assert len(manifest) == 1 and len(manifest[0].read_text().splitlines()) == 28
    assert "scancel $(cut -f1" in r.stdout


def or_root(work):
    r = work / "PE-openreview"
    for f in ["MAPLE/openreview/train_dataset_with_metadata_v4.csv", "quota_sweep/test_ref_qwen.csv", "blind.json"] + \
             [f"{d}/eps{e}/{n}" for e in ("4.0", "2.0") for d, n in [("round0", "pool.csv"),
                                                                      ("vote_embedding", "normsoftmax/heads.pt")]]:
        (r / f).parent.mkdir(parents=True, exist_ok=True)
        (r / f).write_text("x\n")
    (r / "DATASET").write_text("openreview\n")
    return r


def test_nano5_chain_openreview_at_maples_T(tmp_path):
    """PARTS=orT (2026-12-29): PE t5 + ft x 5 seeds at eps 4 / 2 with MAPLE_T=1, then classification and gte MAUVE
    (afterany); the classification at every round of our eps 4 / 1 t5 runs waits for nothing."""
    root = or_root(tmp_path / "work")
    r, jobs = run("chain/nano5.sh", tmp_path, OR_ROOT=str(root), PARTS="orT")
    assert r.returncode == 0, r.stdout + r.stderr
    j = by_name(jobs)
    pe = {e: [x for x in jobs if x["name"].startswith(f"or-pe{e}-mapleT-")] for e in ("4.0", "2.0")}
    assert len(jobs) == 8 and all(sorted(x["name"] for x in v) == [f"or-pe{e}-mapleT-ft-lam0", f"or-pe{e}-mapleT-t5-lam0"]
                                  for e, v in pe.items())
    for e, v in pe.items():
        assert all(x["env"]["MAPLE_T"] == "1" and x["env"]["PE_DATASET"] == "openreview" and dep(x) == ("", set())
                   and x["env"]["RUNS"].count(";") == 4 and x["env"]["NANO5_DATA"] == str(root) for x in v)
        m = j[f"or-mauve-mapleT-eps{e}"]
        assert dep(m) == ("afterany", {str(x["id"]) for x in v})
        assert m["env"]["MAUVE_ROOT"] == f"{root}/quota_sweep-mapleT/eps{e}" and "MAPLE_T" not in m["env"]
    c = j["or-cls-mapleT"]
    assert dep(c) == ("afterany", {str(x["id"]) for v in pe.values() for x in v})
    assert c["env"]["SOURCES"] == "mapleT" and c["env"]["EPS"] == "4.0 2.0" and "MAPLE_T" not in c["env"]
    cr = j["or-cls-rounds"]
    assert dep(cr) == ("", set()) and cr["env"]["ROUNDS"] == "all" and cr["env"]["RUNS_GLOB"] == "maple/lam0*"
    assert cr["env"]["SOURCES"] == "maple" and cr["env"]["EPS"] == "4.0 1.0"
    # queued already: refused; not the OpenReview root: refused before any sbatch
    r, jobs = run("chain/nano5.sh", tmp_path, squeue="7 or-pe4.0-mapleT-t5-lam0 None\n", OR_ROOT=str(root), PARTS="orT")
    assert r.returncode == 1 and jobs == []
    (root / "DATASET").write_text("pmc\n")
    r, jobs = run("chain/nano5.sh", tmp_path, OR_ROOT=str(root), PARTS="orT")
    assert r.returncode == 1 and "not the OpenReview root" in r.stdout and jobs == []


def test_nano5_chain_skips_what_exists(tmp_path):
    """AIM files and the eps-4 prep outputs exist: no AIM / eps-4 prep job; eps-4 PE (no DONE files) right away."""
    root = pmc_root(tmp_path / "work", BASE + AIM + PREP4)
    r, jobs = run("chain/nano5.sh", tmp_path, PMC_ROOT=str(root), PARTS="pmc")
    assert r.returncode == 0, r.stdout + r.stderr
    j = by_name(jobs)
    assert "pmc-aim" not in j and "pmc-prep-eps4.0" not in j and len(jobs) == 24
    assert dep(j["pmc-pe4.0-t5-lam0"]) == ("", set()) and dep(j["pmc-prep-eps2.0"]) == ("", set())
    assert dep(j["pmc-pe2.0-t5-lam0"]) == ("afterok", {str(j["pmc-prep-eps2.0"]["id"])})
    assert dep(j["pmc-augpe-eps4.0"]) == ("", set())


def test_nano5_chain_waits_for_queued_jobs_and_refuses_doubles(tmp_path):
    root = pmc_root(tmp_path / "work", BASE + AIM)                # blind.json etc. still to come from the queued prep
    queue = "556 pmc-prep-eps4.0\n557 pmc-pe4.0-t5-lam0\n558 pmc-pe4.0-ft-lam0\n900 or-other\n"
    r, jobs = run("chain/nano5.sh", tmp_path, squeue=queue, PMC_ROOT=str(root), PARTS="pmc")
    assert r.returncode == 0, r.stdout + r.stderr
    j = by_name(jobs)
    assert "or-cls" not in j and len(jobs) == 22 and not any(n.startswith(("pmc-pe4.0", "pmc-prep-eps4.0", "pmc-aim")) for n in j)
    assert dep(j["pmc-prep-eps2.0"]) == ("", set()) and dep(j["pmc-augpe-eps4.0"]) == ("afterok", {"556"})
    assert dep(j["pmc-pe2.0-ft-lam0"]) == ("afterok", {str(j["pmc-prep-eps2.0"]["id"]), "556"})
    assert dep(j["pmc-mauve-eps4.0"]) == ("afterany", {"557", "558"})
    assert dep(j["pmc-ntp-eps4.0"]) == ("afterany", {"557", "558", str(j["pmc-augpe-eps4.0"]["id"])})
    assert {"557", "558"} <= dep(j["pmc-claude-export"])[1]
    # this chain's own jobs already queued: stop (FORCE=1 overrides); the dry run only warns
    queue2 = queue + "777 pmc-prep-eps2.0\n"
    r, jobs = run("chain/nano5.sh", tmp_path, squeue=queue2, PMC_ROOT=str(root))
    assert r.returncode == 1 and "already queued (777)" in r.stdout and jobs == []
    r, jobs = run("chain/nano5.sh", tmp_path, squeue=queue2, PMC_ROOT=str(root), PARTS="pmc", FORCE="1")
    assert r.returncode == 0 and len(jobs) == 22
    # one part at a time: the PMC part is not stopped by queued classification jobs, and the reverse
    r, jobs = run("chain/nano5.sh", tmp_path, squeue=queue + "800 or-cls\n801 or-cls-check\n", PMC_ROOT=str(root),
                  PARTS="pmc")
    assert r.returncode == 0 and len(jobs) == 22
    r, jobs = run("chain/nano5.sh", tmp_path, squeue="802 pmc-prep-eps2.0\n", PMC_ROOT=str(root), PARTS="cls")
    assert r.returncode == 0 and [x["name"] for x in jobs] == ["or-cls-check", "or-cls"]
    r, jobs = run("chain/nano5.sh", tmp_path, squeue="800 or-cls\n", PMC_ROOT=str(root), PARTS="cls")
    assert r.returncode == 1 and jobs == []
    # jobs left from a failed chain (DependencyNeverSatisfied): stop and say how to cancel them; not waited for
    stuck = "556 pmc-prep-eps4.0 DependencyNeverSatisfied\n557 pmc-pe4.0-t5-lam0 DependencyNeverSatisfied\n"
    r, jobs = run("chain/nano5.sh", tmp_path, squeue=stuck, PMC_ROOT=str(root), PARTS="pmc")
    assert r.returncode == 1 and "scancel 556 557" in r.stdout and jobs == []
    r, jobs = run("chain/nano5.sh", tmp_path, squeue=stuck, PMC_ROOT=str(root), PARTS="pmc", DRY="1")
    assert r.returncode == 0 and "scancel 556 557" in r.stdout and "pmc-prep-eps4.0" in r.stdout   # dry: planned anew
    # the ground truth missing: stop before submitting anything
    (root / "MAPLE/pmc/pmc_test_metadata.csv").unlink()
    r, jobs = run("chain/nano5.sh", tmp_path, PMC_ROOT=str(root), PARTS="pmc")
    assert r.returncode == 1 and "pmc_test_metadata.csv" in r.stdout and jobs == []
    r, _ = run("chain/nano5.sh", tmp_path, PARTS="foo")
    assert r.returncode == 1 and "PARTS" in r.stdout


def test_nano5_dry_run_submits_nothing(tmp_path):
    root = pmc_root(tmp_path / "work")
    r, jobs = run("chain/nano5.sh", tmp_path, PMC_ROOT=str(root), DRY="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert jobs == [] and "DRY RUN" in r.stdout and r.stderr.count("[dry] sbatch") == 28
    assert "pmc-augpe-ft-eps4.0" in r.stdout and "afterok:900" in r.stdout


def test_nano4_chain(tmp_path):
    work = tmp_path / "work"
    root = work / "PE-gen"
    (root / "quota_sweep").mkdir(parents=True)
    (root / "GENERATOR").write_text("/home/t/models/Qwen2.5-32B-Instruct\n")
    (root / "quota_sweep/test_ref_qwen.csv").write_text("x\n")
    (root / "MAPLE/biorxiv").mkdir(parents=True)
    (root / "MAPLE/biorxiv/biorxiv_train_metadata.csv").write_text("x\n")
    env = dict(GEN_ROOT=str(root), CONDA_MODULE="m", SBATCH_PARTITION="normal", PARTITION="normal")
    r, jobs = run("chain/nano4.sh", tmp_path, **env)
    assert r.returncode == 0, r.stdout + r.stderr
    j = by_name(jobs)
    assert list(j) == ["nano4-smoke", "prep-gen32b", "pe-t5-lam0", "pe-ft-lam0"]          # no Claude labels copied
    assert "Claude export left out" in r.stdout
    s, p = str(j["nano4-smoke"]["id"]), str(j["prep-gen32b"]["id"])
    assert "--partition=dev" in j["nano4-smoke"]["args"] and not any(a.startswith("--partition") for a in j["prep-gen32b"]["args"])
    assert dep(j["prep-gen32b"]) == ("afterok", {s}) and j["prep-gen32b"]["env"]["NANO5_DATA"] == str(root)
    assert j["prep-gen32b"]["env"]["GEN_TP"] == "1" and "--gres=gpu:4" in j["prep-gen32b"]["args"]
    for n in ["pe-t5-lam0", "pe-ft-lam0"]:
        assert dep(j[n]) == ("afterok", {p}) and j[n]["env"]["EXTRA"] == "--gpu_mem 0.8"
        assert "--gres=gpu:5" in j[n]["args"] and j[n]["env"]["RUNS"].count(";") == 4
    r, jobs = run("chain/nano4.sh", tmp_path, squeue="5 prep-gen32b\n", **env)
    assert r.returncode == 1 and jobs == []
    r, jobs = run("chain/nano4.sh", tmp_path, **{**env, "GEN_ROOT": str(tmp_path / "none")})
    assert r.returncode == 1 and "nano4/setup.sh models" in r.stdout
