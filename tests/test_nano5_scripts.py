"""Nano5 submit + packed job script with stub sbatch / module / conda / python: how runs are grouped into
jobs (GROUP_BY), the GPU / CPU / memory request, one GPU per run inside a job, the run dirs (lambda = 0 ->
maple[-ft]/ with inherited labels), the flags passed to quota_pe.py, dependency, and skipping finished runs."""
import os
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUB = "#!/usr/bin/env bash\n"


def stubs(tmp):
    b = tmp / "bin"
    b.mkdir()
    log = tmp / "calls.log"
    files = {
        "sbatch": STUB + f'echo "SBATCH $* | RUNS=$RUNS" >> {log}; echo "Submitted batch job 42"\n',
        "python": STUB + f'echo "PY CUDA=$CUDA_VISIBLE_DEVICES $*" >> {log}\n',
        "module": STUB, "nvidia-smi": STUB, "git": STUB + "echo abc123\n", "conda": STUB,
    }
    for name, body in files.items():
        (b / name).write_text(body)
        (b / name).chmod(0o755)
    return b, log


def data(root):
    for f in ["round0/eps4.0/pool.csv", "quota_sweep/test_ref_qwen.csv", "MAPLE/biorxiv/biorxiv_train_metadata.csv",
              "reannotate/eps4.0/best_annotator_nano5.json"]:
        (root / f).parent.mkdir(parents=True, exist_ok=True)
        (root / f).write_text("x")


def env_for(tmp, b, **extra):
    e = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "NANO5_DATA": str(tmp / "work"), "USER": "tester"}
    e.update(extra)
    return e


def submit(env):
    r = subprocess.run(["bash", "quota_sweep/nano5_pe_submit.sh"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def sbatch_calls(log):
    return [l for l in log.read_text().splitlines() if l.startswith("SBATCH")]


def run_job(env, runs, gpus, log, tmp):
    """Run nano5_pe.sbatch as Slurm would; -> {run dir: (gpu, argv)}."""
    log.write_text("")
    e = {**env, "RUNS": runs, "CUDA_VISIBLE_DEVICES": gpus, "SLURM_JOB_ID": "42", "SLURM_CPUS_PER_TASK": "16",
         "SLURM_SUBMIT_DIR": str(REPO), "PE_LOGDIR": str(tmp / "logs")}
    t = subprocess.run(["bash", "quota_sweep/nano5_pe.sbatch"], cwd=REPO, env=e, capture_output=True, text=True)
    assert t.returncode == 0, t.stdout + t.stderr
    out = {}
    for l in log.read_text().splitlines():
        if "quota_pe.py" in l:
            py = l.split()
            d = Path(py[py.index("--out") + 1]).relative_to(tmp / "work" / "quota_sweep" / "eps4.0").as_posix()
            out[d] = (py[1].split("=")[1], py)
    return out


def test_group_by_lambda_t5(tmp_path):
    b, log = stubs(tmp_path)
    data(tmp_path / "work")
    e = env_for(tmp_path, b, GROUP_BY="lam", VOTE_EMBS="t5", LAMS="0 0.5 1", SEEDS="0 1 2")
    submit(e)
    calls = sbatch_calls(log)
    assert len(calls) == 3                                           # one job per lambda
    for c, lam in zip(calls, ["0", "0.5", "1"]):
        assert f"--job-name=pe-t5-lam{lam}" in c and "--gres=gpu:3" in c and "--cpus-per-task=24" in c
        assert "--mem=192G" in c and "--dependency" not in c
        assert c.split("RUNS=")[1] == f"t5 0 {lam};t5 1 {lam};t5 2 {lam}"
    runs = run_job(e, "t5 0 0;t5 1 0;t5 2 0", "3,5,6", log, tmp_path)   # GPUs as Slurm hands them out
    assert sorted(runs) == ["maple/lam0", "maple/lam0_seed1", "maple/lam0_seed2"]
    assert sorted(g for g, _ in runs.values()) == ["3", "5", "6"]       # one GPU per run
    for d, (_, py) in runs.items():
        assert py[py.index("--loop_annotator") + 1] == "inherited" and "--classifier_spec" not in py
    runs = run_job(e, "t5 0 0.5;t5 1 0.5", "0,1", log, tmp_path)
    for d, (_, py) in runs.items():
        assert d.startswith("classifier/lam0.5") and "--classifier_spec" in py and "--vote_emb" not in py


def test_group_all_ft_with_dependency(tmp_path):
    b, log = stubs(tmp_path)
    data(tmp_path / "work")
    e = env_for(tmp_path, b, GROUP_BY="all", VOTE_EMBS="ft", LAMS="0 0.5 1", SEEDS="0 1", AFTER="777")
    submit(e)
    (c,) = sbatch_calls(log)                                          # one job for all ft runs
    assert "--gres=gpu:6" in c and "--dependency=afterok:777" in c and "--job-name=pe-ft" in c
    runs = run_job(e, c.split("RUNS=")[1], "0,1,2,3,4,5", log, tmp_path)
    assert sorted(runs) == sorted(["maple-ft/lam0", "maple-ft/lam0_seed1", "classifier-ft/lam0.5",
                                   "classifier-ft/lam0.5_seed1", "classifier-ft/lam1", "classifier-ft/lam1_seed1"])
    assert len({g for g, _ in runs.values()}) == 6
    for d, (_, py) in runs.items():
        assert "--vote_emb" in py and py[py.index("--seed") + 1] == ("1" if "seed1" in d else "0")


def test_finished_runs_are_left_out(tmp_path):
    b, log = stubs(tmp_path)
    data(tmp_path / "work")
    done = tmp_path / "work" / "quota_sweep" / "eps4.0" / "classifier" / "lam0.5_seed1"
    done.mkdir(parents=True)
    (done / "DONE").write_text("x")
    out = submit(env_for(tmp_path, b, GROUP_BY="lam", VOTE_EMBS="t5", LAMS="0.5", SEEDS="0 1 2"))
    (c,) = sbatch_calls(log)
    assert "--gres=gpu:2" in c and c.split("RUNS=")[1] == "t5 0 0.5;t5 2 0.5" and "done already" in out


def test_refuses_ft_without_embedder_and_too_many_gpus(tmp_path):
    b, log = stubs(tmp_path)
    data(tmp_path / "work")
    r = subprocess.run(["bash", "quota_sweep/nano5_pe_submit.sh"], cwd=REPO, capture_output=True, text=True,
                       env=env_for(tmp_path, b, VOTE_EMBS="ft"))
    assert r.returncode != 0 and "AFTER" in r.stdout
    r = subprocess.run(["bash", "quota_sweep/nano5_pe_submit.sh"], cwd=REPO, capture_output=True, text=True,
                       env=env_for(tmp_path, b, GROUP_BY="all", VOTE_EMBS="t5", LAMS="0 0.5 1", SEEDS="0 1 2"))
    assert r.returncode != 0 and "> 8 per node" in r.stdout and not log.exists()


def test_ftwc_runs_use_the_word_count_embedder(tmp_path):
    """Ablation 'all attributes + word count': VOTE_EMBS=ftwc -> maple-ftwc/ runs voting with normsoftmax-wc."""
    b, log = stubs(tmp_path)
    data(tmp_path / "work")
    e = env_for(tmp_path, b, GROUP_BY="all", VOTE_EMBS="ftwc", LAMS="0", SEEDS="0 1", AFTER="778")
    submit(e)
    (c,) = sbatch_calls(log)
    assert "--job-name=pe-ftwc" in c and c.split("RUNS=")[1] == "ftwc 0 0;ftwc 1 0"
    runs = run_job(e, c.split("RUNS=")[1], "0,1", log, tmp_path)
    assert sorted(runs) == ["maple-ftwc/lam0", "maple-ftwc/lam0_seed1"]
    for _, py in runs.values():
        assert py[py.index("--vote_emb_path") + 1].endswith("vote_embedding/eps4.0/normsoftmax-wc")
        assert py[py.index("--loop_annotator") + 1] == "inherited"


# ---------------- another generator (generator/README.md) ----------------
GEN32 = "/home/tester/models/Qwen2.5-32B-Instruct"


def test_generator_runs_get_tp_gpus_and_the_roots_model(tmp_path):
    """GEN_TP=2: a job asks 2 GPUs per run, each run gets its own pair, quota_pe.py gets --tp 2 and the root's model."""
    b, log = stubs(tmp_path)
    data(tmp_path / "work")
    (tmp_path / "work" / "GENERATOR").write_text(GEN32 + "\n")
    e = env_for(tmp_path, b, GROUP_BY="lam", VOTE_EMBS="t5", LAMS="0", SEEDS="0 1 2", GEN_TP="2")
    out = submit(e)
    (c,) = sbatch_calls(log)
    assert "--gres=gpu:6" in c and "--cpus-per-task=24" in c and GEN32 in out
    runs = run_job({**e, "GEN_MODEL": GEN32}, c.split("RUNS=")[1], "2,3,4,5,6,7", log, tmp_path)
    assert sorted(g for g, _ in runs.values()) == ["2,3", "4,5", "6,7"]
    for _, py in runs.values():
        assert py[py.index("--tp") + 1] == "2" and py[py.index("--model_id") + 1] == GEN32


def test_default_generator_is_qwen7b_on_one_gpu(tmp_path):
    b, log = stubs(tmp_path)
    data(tmp_path / "work")
    e = env_for(tmp_path, b, VOTE_EMBS="t5", LAMS="0", SEEDS="0")
    submit(e)
    (c,) = sbatch_calls(log)
    assert "--gres=gpu:1" in c
    ((g, py),) = run_job(e, c.split("RUNS=")[1], "5", log, tmp_path).values()
    assert g == "5" and py[py.index("--tp") + 1] == "1"
    assert py[py.index("--model_id") + 1] == "Qwen/Qwen2.5-7B-Instruct"


def test_generator_guards(tmp_path):
    """A GEN_MODEL other than the root's stops the submit; runs x GEN_TP > 8 GPUs is refused."""
    b, log = stubs(tmp_path)
    data(tmp_path / "work")
    sub = lambda **x: subprocess.run(["bash", "quota_sweep/nano5_pe_submit.sh"], cwd=REPO, capture_output=True,
                                     text=True, env=env_for(tmp_path, b, VOTE_EMBS="t5", LAMS="0", **x))
    r = sub(GEN_MODEL=GEN32)                                          # main root = 7B
    assert r.returncode != 0 and "holds runs of 'Qwen/Qwen2.5-7B-Instruct'" in r.stderr
    r = sub(GROUP_BY="lam", SEEDS="0 1 2 3 4", GEN_TP="2")
    assert r.returncode != 0 and "10 GPUs" in r.stdout and not log.exists()


def test_prep_shards_get_gpu_pairs(tmp_path):
    """nano5_prep_eps.sbatch, SHARDS=2 GEN_TP=2: shard i on GPUs 2i, 2i+1 with the root's model; the pool labels
    (annotate_qwen.py) keep their own default model (Qwen2.5-7B)."""
    b, log = stubs(tmp_path)
    w = tmp_path / "work"
    w.mkdir()
    (w / "GENERATOR").write_text(GEN32 + "\n")
    e = env_for(tmp_path, b, EPS="4.0", SHARDS="2", GEN_TP="2", SLURM_JOB_ID="42", SLURM_SUBMIT_DIR=str(REPO))
    e.pop("CUDA_VISIBLE_DEVICES", None)
    r = subprocess.run(["bash", "quota_sweep/nano5_prep_eps.sbatch"], cwd=REPO, env=e, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    py = [l for l in log.read_text().splitlines() if l.startswith("PY ")]
    gen = [l for l in py if "gen_round0.py" in l and "--merge" not in l]
    assert sorted(l.split()[1] for l in gen) == ["CUDA=0,1", "CUDA=2,3"]
    assert all(f"--model_id {GEN32} --tp 2" in l for l in gen)
    (ann,) = [l for l in py if "annotate_qwen.py" in l]
    assert "--model" not in ann.split() and GEN32 not in ann


def test_generator_setup_script(tmp_path):
    """generator/nano5_setup.sh with a stub curl (the ICL test's fake hub): weights into DEST, then a data root that
    links the main root's MAPLE/ and test reference and names the generator; SIZE_ONLY downloads only the index."""
    from tests.hub_stub import CURL
    log = tmp_path / "curl.log"
    b = tmp_path / "bin"
    b.mkdir()
    (b / "curl").write_text(CURL)
    (b / "curl").chmod(0o755)
    base = tmp_path / "work" / "PE-metadata"
    (base / "MAPLE" / "biorxiv").mkdir(parents=True)
    (base / "quota_sweep").mkdir()
    (base / "quota_sweep" / "test_ref_qwen.csv").write_text("x")
    dest = tmp_path / "home" / "models" / "Qwen2.5-32B-Instruct"
    root = tmp_path / "work" / "PE-gen-32b"
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "USER": "tester", "HF_TOKEN": "secret",
           "CURL_LOG": str(log), "MISSING": "vocab.json merges.txt", "DEST": str(dest), "BASE": str(base),
           "ROOT": str(root)}
    run = lambda **x: subprocess.run(["bash", "generator/nano5_setup.sh"], cwd=REPO, env={**env, **x},
                                     capture_output=True, text=True)
    r = run(SIZE_ONLY="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(p.name for p in dest.iterdir()) == ["model.safetensors.index.json"] and not root.exists()
    r = run()
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(p.name for p in dest.iterdir()) == ["config.json", "generation_config.json",
                                                       "model-00001-of-00002.safetensors",
                                                       "model-00002-of-00002.safetensors",
                                                       "model.safetensors.index.json", "tokenizer.json",
                                                       "tokenizer_config.json"]   # missing optional files skipped
    assert (root / "MAPLE").resolve() == (base / "MAPLE").resolve()
    assert (root / "quota_sweep" / "test_ref_qwen.csv").resolve() == (base / "quota_sweep" / "test_ref_qwen.csv")
    assert (root / "GENERATOR").read_text().strip() == str(dest)
    r = run(DEST=str(tmp_path / "home" / "models" / "big-model"))   # a Qwen repo needs "Qwen" in the folder name
    assert r.returncode != 0 and "keep 'Qwen'" in r.stdout
    r = run(DEST=str(tmp_path / "home" / "models" / "Qwen-other"))  # root already names another generator
    assert r.returncode != 0 and "already holds runs of" in r.stdout
