"""nano4/: the setup script (stub module / conda / pip / curl), env.sh, the smoke job's header, and the CONDA_MODULE
switch in every job script (Nano4's conda module may have another name)."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from tests.test_cls import CURL  # noqa: E402

STUB = "#!/usr/bin/env bash\n"


def pip_lines(text):
    """The three pip install commands of an env setup, whitespace and comments removed."""
    text = re.sub(r"#[^\n]*", "", text).replace("\\\n", " ")
    return [" ".join(l.split()) for l in text.splitlines() if l.strip().startswith("pip install") and " -r " not in l
            and "tiktoken" not in l and "$p" not in l]


def test_env_pins_match_nano5():
    nano5 = pip_lines((REPO / "quota_sweep/nano5_pe_setup.sh").read_text())
    nano4 = pip_lines((REPO / "nano4/setup.sh").read_text())
    assert len(nano5) == 3 and nano4 == nano5


def test_every_job_script_loads_conda_via_conda_module():
    scripts = [p for ext in ("*.sh", "*.sbatch") for p in REPO.rglob(ext) if "Claude outputs" not in str(p)]
    loads = {p: [l for l in p.read_text().splitlines() if l.strip().startswith("module load")] for p in scripts}
    loads = {p: ls for p, ls in loads.items() if ls}
    assert len(loads) >= 15
    assert all('"${CONDA_MODULE:-miniconda3/24.11.1}"' in l for ls in loads.values() for l in ls), loads


def stubs(tmp, log, pip_fail_r=False):
    b = tmp / "bin"
    b.mkdir()
    pip = STUB + f'echo "PIP $*" >> {log}\n' + ('case "$*" in *" -r "*) exit 1 ;; esac\n' if pip_fail_r else "")
    for name, body in {"module": STUB + f'echo "MODULE $*" >> {log}\n', "pip": pip,
                       "conda": STUB + f'echo "CONDA $*" >> {log}\n', "hfsquota": STUB}.items():
        (b / name).write_text(body)
        (b / name).chmod(0o755)
    return b


def run(step, env):
    return subprocess.run(["bash", "nano4/setup.sh", step], cwd=REPO, env=env, capture_output=True, text=True)


def test_env_step_pins_to_the_nano5_env(tmp_path):
    log = tmp_path / "calls.log"
    work = tmp_path / "work"
    (work / "envs/maple/bin").mkdir(parents=True)
    (work / "envs/maple/bin/python").write_text("")
    (work / "envs/maple/bin/python").chmod(0o755)
    (work / "nano5_maple_distinfo.txt").write_text("\n".join([
        "sentence_transformers-5.0.0.dist-info", "PyYAML-6.0.3.dist-info", "torch-2.7.1.dist-info",
        "nvidia_cublas_cu12-12.8.3.14.dist-info", "triton-3.3.1.dist-info", "vllm-0.10.1.1.dist-info",
        "private_evolution-0.0.1.dist-info", "fld-0.1.dist-info", "clip-1.0.dist-info", "mauve_text-0.4.dist-info", "pip-25.1.dist-info",
        "tiktoken-0.9.0.dist-info", "scikit_learn-1.7.1.dist-info"]) + "\n")
    env = {**os.environ, "PATH": f"{stubs(tmp_path, log)}:{os.environ['PATH']}", "WORK": str(work), "USER": "t",
           "CONDA_MODULE": "miniconda3/nano4"}
    r = run("env", env)
    assert r.returncode == 0, r.stdout + r.stderr
    calls = log.read_text().splitlines()
    assert calls[0] == "MODULE load miniconda3/nano4" and not any(c.startswith("CONDA create") for c in calls)
    assert (work / "nano5_pins.txt").read_text().split() == [
        "sentence-transformers==5.0.0", "pyyaml==6.0.3", "mauve-text==0.4", "tiktoken==0.9.0", "scikit-learn==1.7.1"]
    assert f"PIP install --no-deps -r {work}/nano5_pins.txt" in calls and calls[-1] == "PIP check"
    # one pin fails -> one by one; no listing -> pip's choices are kept
    log.write_text("")
    (tmp_path / "b2").mkdir()
    env["PATH"] = f"{stubs(tmp_path / 'b2', log, pip_fail_r=True)}:{os.environ['PATH']}"
    r = run("env", env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "pinning one by one" in r.stdout
    assert sum(l.startswith("PIP install -q --no-deps") for l in log.read_text().splitlines()) == 5
    (work / "nano5_maple_distinfo.txt").unlink()
    r = run("env", env)
    assert r.returncode == 0 and "kept pip's choices" in r.stdout


def test_models_step_and_check(tmp_path):
    files = {"config.json": 3, "model.safetensors": 9, "tokenizer.json": 4}
    b = tmp_path / "curlbin"
    b.mkdir()
    (b / "curl").write_text(CURL)
    (b / "curl").chmod(0o755)
    log = tmp_path / "curl.log"
    work = tmp_path / "work"
    env = {**os.environ, "PATH": f"{b}:{stubs(tmp_path, tmp_path / 'calls.log')}:{os.environ['PATH']}",
           "CURL_LOG": str(log), "HUB_FILES": json.dumps(files), "WORK": str(work), "USER": "t"}
    r = run("models", env)
    assert r.returncode == 1 and "copy it from Nano5 first" in r.stdout          # no bioRxiv data yet
    for m in ["Qwen--Qwen2.5-7B-Instruct", "sentence-transformers--sentence-t5-base",
              "microsoft--BiomedNLP-BiomedBERT-base-uncased-abstract"]:
        assert (work / f"hf_cache/hub/models--{m}/refs/main").read_text() == "c" * 40
    r = run("check", env)
    assert r.returncode == 0 and "MISSING" in r.stdout and "ok       " in r.stdout
    assert r.stdout.count("MISSING") == 7                       # env, data (3), 32B weights, 32B root, logs


def test_look_runs_without_slurm(tmp_path):
    env = {**os.environ, "PATH": f"{stubs(tmp_path, tmp_path / 'calls.log')}:/usr/bin:/bin", "WORK": str(tmp_path)}
    r = run("look", env)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "sinfo not found" in r.stdout and "== internet from the login node" in r.stdout
    assert run("nonsense", env).returncode != 0


def test_env_sh_and_smoke_header(tmp_path):
    out = subprocess.run(["bash", "-c", "source nano4/env.sh && echo $SBATCH_ACCOUNT $SBATCH_PARTITION $PARTITION "
                          "$CONDA_MODULE $HF_HOME"], cwd=REPO, capture_output=True, text=True,
                         env={**os.environ, "USER": "t", "NANO4_PARTITION": "dev", "NANO4_CONDA_MODULE": "conda/x"})
    assert out.stdout.split() == ["acd115240", "dev", "dev", "conda/x", "/work/t/hf_cache"]
    out = subprocess.run(["bash", "-c", "source nano4/env.sh && echo $SBATCH_PARTITION $CONDA_MODULE"], cwd=REPO,
                         capture_output=True, text=True, env={**os.environ, "USER": "t"})
    assert out.stdout.split() == ["8gpus", "miniconda3/26.1.1"]                  # what look showed on 2026-12-20
    head = (REPO / "nano4/smoke.sbatch").read_text()
    assert "#SBATCH --gres=gpu:1" in head and "gpu_memory_utilization=0.8" in head and "SMOKE OK" in head
    assert subprocess.run(["bash", "-n", "nano4/smoke.sbatch"], cwd=REPO).returncode == 0
