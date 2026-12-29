"""downstream/cls.py (OpenReview classification, MAPLE's protocol), its sbatch / setup scripts and tools/hf_get.sh.

Without torch: labels (columns vs PE.LABEL_ID), the cleaning step, the best-epoch rule, run discovery and jobs,
the summary with paired differences, the job script, the setup script and the curl downloader (stub curl).
With torch + transformers: the training loop ends with the weights of transformers.Trainer called with MAPLE's
arguments (texts in order, dropout off), and a tiny end-to-end run writes complete, resumable results.
"""
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from downstream import cls  # noqa: E402
from tests.tiny_bert import random_texts  # noqa: E402

AREAS = ["Generative models", "Optimization", "Theory"]
RECS = ["3: reject", "6: marginally above", "8: accept"]


# ---------------- fake OpenReview data ----------------
def fake_data(tmp, T=2):
    """private (with PE.LABEL_ID), val, test; quota_sweep/eps4.0 {maple, maple-ft}/lam0[_seed1], qwen/lam0.5[_seed1]
    (rows carry area / recommendation), augpe[-ft]/eps4.0/seed{0,1} (rows carry only PE.LABEL_ID)."""
    data = tmp / "data"
    m = data / "MAPLE" / "openreview"
    m.mkdir(parents=True)
    pairs = [(a, r) for a in AREAS for r in RECS]
    ids = {p: i for i, p in enumerate(pairs)}
    rng = np.random.default_rng(0)

    def frame(n, seed, with_id=True):
        pick = rng.integers(0, len(pairs), n)
        df = pd.DataFrame({"text": random_texts(n, seed=seed, lo=5, hi=30),
                           "recommendation": [pairs[i][1] for i in pick], "area": [pairs[i][0] for i in pick]})
        if with_id:
            df["PE.LABEL_ID"] = pick
        return df
    frame(80, 1).to_csv(m / "train_dataset_with_metadata_v4.csv", index=False)
    val = frame(30, 2, with_id=False)
    val.loc[:len(pairs) - 1, ["area", "recommendation"]] = [list(p) for p in pairs]      # every class in val
    val.to_csv(m / "val_dataset_with_metadata_v4.csv", index=False)
    frame(24, 3, with_id=False).to_csv(m / "test_dataset_with_metadata_v4.csv", index=False)
    k = 10
    sweep = data / "quota_sweep" / "eps4.0"
    for arm, runs in [("maple", ["lam0", "lam0_seed1"]), ("maple-ft", ["lam0", "lam0_seed1"]),
                      ("qwen", ["lam0.5", "lam0.5_seed1"])]:
        for name in runs:
            d = sweep / arm / name
            d.mkdir(parents=True)
            for t in range(T + 1):
                k += 1
                frame(20, k).assign(vote=1.0).to_csv(d / f"round_{t}.csv", index=False)
            (d / "metrics.jsonl").write_text("".join(json.dumps({"round": t}) + "\n" for t in range(T + 1)))
            (d / "DONE").write_text("x")
    for tree in ["augpe", "augpe-ft"]:
        for s in range(2):
            d = data / tree / "eps4.0" / f"seed{s}"
            d.mkdir(parents=True)
            for t in range(T + 2):
                k += 1
                frame(20, k)[["PE.LABEL_ID", "text"]].assign(vote=1.0).to_csv(d / f"round_{t}.csv", index=False)
            (d / "metrics.jsonl").write_text("".join(json.dumps({"round": t}) + "\n" for t in range(T + 2)))
            (d / "DONE").write_text("x")
    return data, ids


def base_args(data, out="cls"):
    m = data / "MAPLE" / "openreview"
    return ["--label_map_csv", str(m / "train_dataset_with_metadata_v4.csv"),
            "--val_csv", str(m / "val_dataset_with_metadata_v4.csv"),
            "--test_csv", str(m / "test_dataset_with_metadata_v4.csv"), "--out", str(data / out)]


# ---------------- labels, cleaning, selection ----------------
def test_labels_from_columns_or_label_id(tmp_path):
    data, ids = fake_data(tmp_path)
    lmap = cls.label_map(data / "MAPLE" / "openreview" / "train_dataset_with_metadata_v4.csv")
    assert {lmap[i]: i for i in lmap} == {p: i for p, i in ids.items() if i in lmap}
    maple = pd.read_csv(data / "quota_sweep/eps4.0/maple/lam0/round_2.csv")
    df, src = cls.with_labels(maple, lmap)
    assert src == "columns" and df[["area", "recommendation"]].values.tolist() == \
        maple[["area", "recommendation"]].values.tolist()
    aug = pd.read_csv(data / "augpe/eps4.0/seed0/round_3.csv")
    df, src = cls.with_labels(aug, lmap)
    assert src == "label_id" and [tuple(r) for r in df[["area", "recommendation"]].values] == \
        [lmap[i] for i in aug["PE.LABEL_ID"]]
    with pytest.raises(ValueError, match="label_map_csv"):
        cls.with_labels(aug, None)
    with pytest.raises(ValueError, match="not in the label map"):
        cls.with_labels(aug.assign(**{"PE.LABEL_ID": 99}), lmap)
    gaps = pd.DataFrame({"text": ["a b c", None, "  "], "area": ["x"] * 3, "recommendation": ["y"] * 3})
    assert len(cls.with_labels(gaps, None)[0]) == 1                          # empty / missing texts are dropped


def test_cleaning_and_token_counter(monkeypatch):
    df = pd.DataFrame({"text": ["w " * 100, "w " * 101, "w " * 5], "area": "a", "recommendation": "r"})
    kept, dropped = cls.clean(df, lambda t: len(t.split()))
    assert dropped == 2 and kept["text"].tolist() == ["w " * 101]          # MAPLE keeps > 100 tokens
    assert cls.clean(df, lambda t: 0, min_tokens=0) == (df, 0)              # threshold 0: no cleaning

    class Enc:
        def encode(self, t):
            if "<|endoftext|>" in t:
                raise ValueError("disallowed special token")
            return t.split()
    fake = types.SimpleNamespace(encoding_for_model=lambda name: Enc() if name == "gpt-3.5-turbo" else None)
    monkeypatch.setitem(sys.modules, "tiktoken", fake)
    count = cls.tiktoken_counter()
    assert count("a b c") == 3 and count("a <|endoftext|> b") == 0           # their except: 0 tokens


def test_best_epoch_and_class_accuracy():
    assert cls.best_epoch([0.3, 0.5, 0.5, 0.4]) == 2                      # ties keep the earlier epoch
    assert cls.best_epoch([0.6, 0.5]) == 1 and cls.best_epoch([0.1, 0.2, 0.9]) == 3
    acc = cls.class_acc([0, 0, 1, 1, 1], [0, 1, 1, 1, 0], 3)
    assert acc[0] == 0.5 and acc[1] == pytest.approx(2 / 3) and np.isnan(acc[2])
    assert cls.label_list(pd.DataFrame({"area": ["b", "a", "b", None]}), "area") == ["a", "b"]


# ---------------- run discovery, jobs ----------------
def test_train_sets_and_jobs(tmp_path, capsys):
    data, _ = fake_data(tmp_path)
    roots = [str(data / "quota_sweep/eps4.0"), str(data / "augpe/eps4.0"), str(data / "augpe-ft/eps4.0")]
    argv = base_args(data) + ["--pe_root", *roots, "--csv",
                              f"real={data / 'MAPLE/openreview/train_dataset_with_metadata_v4.csv'}",
                              "--n", "40", "--sample_seeds", "0", "1"]
    args = cls.parse(argv)
    sets = cls.train_sets(args)
    rels = sorted(s["rel"] for s in sets)
    assert len(sets) == 6 + 4 + 2                                          # 6 MAPLE-tree runs, 4 Aug-PE, 2 samples
    assert "quota_sweep/eps4.0/qwen/lam0.5_seed1/round2" in rels and "augpe-ft/eps4.0/seed1/round3" in rels
    arms = {s["rel"]: s["arm"] for s in sets}
    assert arms["augpe-ft/eps4.0/seed0/round3"] == "augpe-ft" and arms["quota_sweep/eps4.0/maple-ft/lam0/round2"] == "maple-ft"
    jobs, mine, todo = cls.jobs_of(args, sets)
    assert len(jobs) == 2 * len(sets) and [j["task"] for j in jobs[:len(sets)]] == ["area"] * len(sets)
    shard = cls.jobs_of(cls.parse(argv + ["--shard", "1", "--num_shards", "3"]), sets)[1]
    assert [j["tag"] + j["rel"] for j in shard] == [j["tag"] + j["rel"] for j in jobs[1::3]]
    done = jobs[0]["out"]
    done.mkdir(parents=True)
    (done / "result.json").write_text("{}")
    assert len(cls.jobs_of(args, sets)[2]) == len(jobs) - 1                 # resumable
    real = [s for s in sets if s["kind"] == "csv"]
    a, b = (cls.load_train(s, cls.label_map(data / "MAPLE/openreview/train_dataset_with_metadata_v4.csv"))[0] for s in real)
    assert len(a) == len(b) == 40 and a["text"].tolist() != b["text"].tolist()
    cls.main(argv + ["--list"])                                              # no torch needed
    assert f"{len(sets)} train sets, {len(jobs)} jobs" in capsys.readouterr().out
    os.remove(data / "quota_sweep/eps4.0/maple/lam0/DONE")                  # unfinished run: 'last' skipped
    assert len(cls.train_sets(args)) == len(sets) - 1
    with pytest.raises(SystemExit):
        cls.parse(["--out", "x"])                                           # val / test are needed to train


# ---------------- summary ----------------
def fake_result(out, rel, task, acc, **kw):
    d = out / rel / f"{task}-ts42"
    d.mkdir(parents=True)
    tree, _, rest = rel.partition("/")
    row = dict(train_set=rel, kind="pe", tree=rel.split("/round")[0].rsplit("/", 2)[0] if "quota" in rel else
               "/".join(rel.split("/")[:2]), task=task, train_seed=42, n_texts=20, n_cleaned=1, n_unknown_label=0,
               n_train=19, test_acc=acc, test_bal_acc=acc - 0.1, test_acc_last=acc - 0.05, best_epoch=3,
               val_acc_best=acc, lam=None, is_last=True, round=2)
    row.update(kw)
    (d / "result.json").write_text(json.dumps(row))


def test_summary_and_paired_differences(tmp_path):
    out = tmp_path / "cls"
    for s, name in enumerate(["lam0", "lam0_seed1", "lam0_seed2"]):
        fake_result(out, f"quota_sweep/eps4.0/maple/{name}/round2", "area", 0.40 + 0.01 * s, arm="maple", run=name, seed=s)
        fake_result(out, f"quota_sweep/eps4.0/maple-ft/{name}/round2", "area", 0.45 + 0.02 * s, arm="maple-ft", run=name, seed=s)
        q = name.replace("lam0", "lam0.5")
        fake_result(out, f"quota_sweep/eps4.0/qwen/{q}/round2", "area", 0.38 + 0.01 * s, arm="qwen", run=q, seed=s)
        fake_result(out, f"augpe/eps4.0/seed{s}/round3", "area", 0.30, arm="augpe", run=f"seed{s}", seed=s, round=3)
        fake_result(out, f"augpe-ft/eps4.0/seed{s}/round3", "area", 0.33 + 0.01 * s, arm="augpe-ft", run=f"seed{s}",
                    seed=s, round=3)
        fake_result(out, f"real/n2000_s{s}", "area", 0.55, arm="real", run=f"n2000_s{s}", seed=s, kind="csv",
                    tree="real", round=None, is_last=False)
    df = cls.summarize(out)
    assert len(df) == 18 and (out / "runs.csv").exists()
    md = (out / "CLS.md").read_text()
    assert "| real | real | csv | 3 | 0.5500 ± 0.0000" in md and "| quota_sweep/eps4.0 | maple-ft | last | 3 |" in md
    p = pd.read_csv(out / "paired.csv").query("metric == 'test_acc'").set_index("arm")
    assert set(p.index) == {"maple-ft", "qwen", "augpe-ft"}
    assert p.loc["maple-ft", "diff"] == pytest.approx(0.06) and p.loc["maple-ft", "vs"] == "maple"
    assert p.loc["qwen", "diff"] == pytest.approx(-0.02) and p.loc["qwen", "n"] == 3      # paired by PE seed
    assert p.loc["augpe-ft", "vs"] == "augpe" and p.loc["augpe-ft", "diff"] == pytest.approx(0.04)


def test_mapleT_runs_are_paired_only_among_themselves(tmp_path):
    """quota_sweep-mapleT (MAPLE's own T and noise, 2026-12-29) and quota_sweep (ours) both hold arm maple at eps 4:
    their paired differences stay apart (eps label eps4.0-mapleT)."""
    assert cls.eps_of("quota_sweep-mapleT/eps4.0") == "eps4.0-mapleT"
    assert cls.eps_of("quota_sweep/eps4.0") == "eps4.0" and cls.eps_of("augpe-ft/eps2.0") == "eps2.0"
    assert cls.eps_of("real") == ""
    out = tmp_path / "cls"
    for s, name in enumerate(["lam0", "lam0_seed1", "lam0_seed2"]):
        fake_result(out, f"quota_sweep/eps4.0/maple/{name}/round4", "area", 0.40 + 0.01 * s, arm="maple", run=name,
                    seed=s, round=4)
        fake_result(out, f"quota_sweep/eps4.0/maple-ft/{name}/round4", "area", 0.45 + 0.01 * s, arm="maple-ft",
                    run=name, seed=s, round=4)
        fake_result(out, f"quota_sweep-mapleT/eps4.0/maple/{name}/round2", "area", 0.50 + 0.01 * s, arm="maple",
                    run=name, seed=s)
        fake_result(out, f"quota_sweep-mapleT/eps4.0/maple-ft/{name}/round2", "area", 0.52 + 0.01 * s, arm="maple-ft",
                    run=name, seed=s)
    cls.summarize(out)
    p = pd.read_csv(out / "paired.csv").query("metric == 'test_acc'").set_index("eps")
    assert p.loc["eps4.0", "diff"] == pytest.approx(0.05) and p.loc["eps4.0-mapleT", "diff"] == pytest.approx(0.02)
    assert (p["n"] == 3).all()
    assert "| quota_sweep-mapleT/eps4.0 | maple | last | 3 |" in (out / "CLS.md").read_text()


# ---------------- job and setup scripts ----------------
def stub_bin(tmp_path, log):
    b = tmp_path / "bin"
    b.mkdir()
    stub = "#!/usr/bin/env bash\n"
    for name, body in {"python": stub + f'echo "PY CUDA=$CUDA_VISIBLE_DEVICES OFFLINE=$HF_HUB_OFFLINE TIK=$TIKTOKEN_CACHE_DIR $*" >> {log}\n',
                       "module": stub + f'echo "MODULE $*" >> {log}\n', "nvidia-smi": stub,
                       "git": stub + "echo abc123\n", "conda": stub}.items():
        (b / name).write_text(body)
        (b / name).chmod(0o755)
    return b


def test_nano5_cls_sbatch(tmp_path):
    log = tmp_path / "calls.log"
    b = stub_bin(tmp_path, log)
    work = tmp_path / "work"
    for d in ["quota_sweep/eps4.0", "quota_sweep/eps2.0", "augpe/eps4.0", "augpe-ft/eps4.0"]:
        (work / d).mkdir(parents=True)
    (work / "DATASET").write_text("openreview\n")
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "NANO5_DATA": str(work), "USER": "tester",
           "CUDA_VISIBLE_DEVICES": "1,3", "SLURM_JOB_ID": "9", "SLURM_CPUS_PER_TASK": "16", "SLURM_SUBMIT_DIR": str(REPO),
           "CLS_LOGDIR": str(tmp_path / "logs"), "CONDA_MODULE": "miniconda3/test"}
    env.pop("PE_DATASET", None)
    r = subprocess.run(["bash", "downstream/nano5_cls.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "no maple runs at eps 1.0: skipped" in r.stdout and "no augpe runs at eps 2.0: skipped" in r.stdout
    lines = log.read_text().splitlines()
    assert "MODULE load miniconda3/test" in lines
    calls = [l.split() for l in lines if l.startswith("PY")]
    shards = [c for c in calls if "--shard" in c]
    assert len(shards) == 2 and calls[-1][-2:] == ["--summary"] or calls[-1][-1] == "--summary"
    assert any("--list" in c for c in calls)
    for i, c in enumerate(sorted(shards, key=lambda c: c[c.index("--shard") + 1])):
        assert c[1] == f"CUDA={'1,3'.split(',')[i]}" and c[2] == "OFFLINE=1" and c[3] == f"TIK=/work/tester/tiktoken_cache"
        assert c[c.index("--num_shards") + 1] == "2"
        roots = c[c.index("--pe_root") + 1:c.index("--pe_root") + 5]
        assert roots == [f"{work}/quota_sweep/eps4.0", f"{work}/quota_sweep/eps2.0", f"{work}/augpe/eps4.0",
                         f"{work}/augpe-ft/eps4.0"]
        m = f"{work}/MAPLE/openreview"
        assert c[c.index("--csv") + 1] == f"real={m}/train_dataset_with_metadata_v4.csv"
        assert c[c.index("--label_map_csv") + 1] == f"{m}/train_dataset_with_metadata_v4.csv"
        assert c[c.index("--val_csv") + 1] == f"{m}/val_dataset_with_metadata_v4.csv"
        assert c[c.index("--test_csv") + 1] == f"{m}/test_dataset_with_metadata_v4.csv"
        assert c[c.index("--model") + 1] == "/work/tester/models/roberta-base" and c[c.index("--out") + 1] == f"{work}/cls"
        assert c[c.index("--tasks") + 1:c.index("--tasks") + 3] == ["area", "recommendation"]
    # narrow call: one eps, one source, one task, the round-0 pool as a source
    log.write_text("")
    (work / "round0/eps4.0").mkdir(parents=True)
    (work / "round0/eps4.0/pool.csv").write_text("text\nx\n")
    env.update(EPS="4.0", SOURCES="maple pool", TASKS="area", RUNS_GLOB="maple/lam0*", CUDA_VISIBLE_DEVICES="0")
    r = subprocess.run(["bash", "downstream/nano5_cls.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    (c,) = [l.split() for l in log.read_text().splitlines() if "--shard" in l]
    assert c[c.index("--pe_root") + 1] == f"{work}/quota_sweep/eps4.0" and c[c.index("--pe_root") + 2] == "--csv"
    assert c[c.index("--csv") + 1] == f"pool_eps4.0={work}/round0/eps4.0/pool.csv" and c[c.index("--runs") + 1] == "maple/lam0*"
    # MAPLE's-T runs (quota_sweep-mapleT/, 2026-12-29), every round
    log.write_text("")
    (work / "quota_sweep-mapleT/eps4.0").mkdir(parents=True)
    env.update(SOURCES="mapleT", RUNS_GLOB="*", ROUNDS="all")
    r = subprocess.run(["bash", "downstream/nano5_cls.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    (c,) = [l.split() for l in log.read_text().splitlines() if "--shard" in l]
    assert c[c.index("--pe_root") + 1] == f"{work}/quota_sweep-mapleT/eps4.0" and c[c.index("--rounds") + 1] == "all"
    # refused: another dataset's root, or PE_DATASET set to another dataset
    log.write_text("")
    (work / "DATASET").write_text("pmc\n")
    r = subprocess.run(["bash", "downstream/nano5_cls.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "does not hold OpenReview data" in r.stdout and log.read_text() == ""
    r = subprocess.run(["bash", "downstream/nano5_cls.sbatch"], cwd=REPO, env={**env, "PE_DATASET": "biorxiv"},
                       capture_output=True, text=True)
    assert r.returncode != 0 and "not biorxiv" in r.stdout


CURL = r'''#!/usr/bin/env python3
"""Stub curl: a fake Hugging Face hub (API + files) and the tiktoken file. Logs every call."""
import json, os, sys
a = sys.argv[1:]
url = a[-1]
with open(os.environ["CURL_LOG"], "a") as f:
    f.write(" ".join(a) + "\n")
FILES = json.loads(os.environ["HUB_FILES"])          # path -> size
SHA = "c" * 40
if "/api/models/" in url:
    body = json.dumps({"id": "x", "sha": SHA, "lastModified": "2024", "siblings": [{"rfilename": p} for p in FILES]})
    code = 200
elif url.endswith(".tiktoken"):
    body, code = "".join(f"dG9r{i} {i}\n" for i in range(100256)), 200
else:
    name = url.split(f"/resolve/{SHA}/", 1)[-1]
    code = 200 if name in FILES and f"/resolve/{SHA}/" in url else 404
    body = "x" * FILES.get(name, 0)
head = any(x.startswith("-") and not x.startswith("--") and "I" in x for x in a)
if "-w" in a:
    print(code, end="")
elif head:
    print(f"HTTP/1.1 {code}\r\ncontent-length: {len(body)}\r\n\r")
else:
    if code != 200:
        sys.exit(22)
    if "-o" in a:
        open(a[a.index("-o") + 1], "w").write(body)
    else:
        sys.stdout.write(body)
'''


def curl_env(tmp_path, files):
    b = tmp_path / "curlbin"
    b.mkdir(exist_ok=True)
    (b / "curl").write_text(CURL)
    (b / "curl").chmod(0o755)
    log = tmp_path / "curl.log"
    log.write_text("")
    return {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "CURL_LOG": str(log), "HUB_FILES": json.dumps(files)}, log


def test_hf_get_flat_and_cache_layout(tmp_path):
    files = {"config.json": 10, "tokenizer.json": 20, "model.safetensors": 50, "pytorch_model.bin": 50,
             "tf_model.h5": 50, "flax_model.msgpack": 5, "onnx/model.onnx": 9, "README.md": 3, ".gitattributes": 1,
             "1_Pooling/config.json": 4, "2_Dense/pytorch_model.bin": 7, "openvino/x.xml": 2, "rust_model.ot": 2}
    env, log = curl_env(tmp_path, files)
    run = lambda *a, **e: subprocess.run(["bash", "tools/hf_get.sh", *a], cwd=REPO, env={**env, **e},   # noqa: E731
                                         capture_output=True, text=True)
    r = run("org/model", "--dest", str(tmp_path / "flat"), SIZE_ONLY="1")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "5 files" in r.stdout and not (tmp_path / "flat").exists()
    r = run("org/model", "--dest", str(tmp_path / "flat"))
    assert r.returncode == 0, r.stdout + r.stderr
    got = sorted(p.relative_to(tmp_path / "flat").as_posix() for p in (tmp_path / "flat").rglob("*") if p.is_file())
    # pytorch_model.bin skipped next to model.safetensors; 2_Dense keeps its .bin (no safetensors in that folder)
    assert got == ["1_Pooling/config.json", "2_Dense/pytorch_model.bin", "config.json", "model.safetensors",
                   "tokenizer.json"]
    assert (tmp_path / "flat/model.safetensors").stat().st_size == 50
    n = len(log.read_text().splitlines())
    r = run("org/model", "--dest", str(tmp_path / "flat"))                          # complete files: skipped
    assert r.returncode == 0 and r.stdout.count("  have ") == 5
    assert not any("-C -" in l for l in log.read_text().splitlines()[n:])            # no download call
    r = run("org/model", "--cache", str(tmp_path / "hf"))
    assert r.returncode == 0, r.stdout + r.stderr
    base = tmp_path / "hf/hub/models--org--model"
    assert (base / "refs/main").read_text() == "c" * 40
    assert (base / "snapshots" / ("c" * 40) / "1_Pooling/config.json").stat().st_size == 4
    r = run("org/model")
    assert r.returncode != 0 and "usage" in r.stdout


def test_cls_setup_script(tmp_path):
    files = {"config.json": 10, "merges.txt": 5, "vocab.json": 5, "tokenizer.json": 20, "model.safetensors": 50,
             "pytorch_model.bin": 50, "dict.txt": 3}
    env, log = curl_env(tmp_path, files)
    work = tmp_path / "work"
    (work / "PE-openreview/MAPLE/openreview").mkdir(parents=True)
    for f in ["train", "val", "test"]:
        (work / f"PE-openreview/MAPLE/openreview/{f}_dataset_with_metadata_v4.csv").write_text("text\n")
    run = (work / "PE-openreview/quota_sweep/eps4.0/maple/lam0")
    run.mkdir(parents=True)
    (run / "DONE").write_text("x")
    env.update(WORK=str(work), NANO5_DATA=str(work / "PE-openreview"), USER="tester")
    r = subprocess.run(["bash", "downstream/nano5_cls_setup.sh"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert sorted(p.name for p in (work / "models/roberta-base").iterdir()) == \
        ["config.json", "dict.txt", "merges.txt", "model.safetensors", "tokenizer.json", "vocab.json"]
    import hashlib
    key = hashlib.sha1(b"https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken").hexdigest()
    assert (work / "tiktoken_cache" / key).exists()                    # the name tiktoken looks up
    assert "MISSING  tiktoken" in r.stdout and "eps 4.0: 1 finished MAPLE-tree runs" in r.stdout
    (work / "envs/maple/lib/python3.11/site-packages/tiktoken").mkdir(parents=True)
    r = subprocess.run(["bash", "downstream/nano5_cls_setup.sh"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0 and "ok       tiktoken" in r.stdout and f"have {key}" in r.stdout


# ---------------- with torch ----------------
def tiny_classifier(path, n_labels, dropout=0.0, seed=0):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from tests.tiny_bert import make_tiny_bert
    p = make_tiny_bert(path, hidden=32, max_pos=64)
    cfg = transformers.AutoConfig.from_pretrained(p)
    cfg.hidden_dropout_prob = cfg.attention_probs_dropout_prob = dropout
    cfg.save_pretrained(p)
    torch.manual_seed(seed)
    return p


def test_loop_matches_the_trainer_as_maple_calls_it(tmp_path):
    """Texts in order, dropout off: train_classifier and transformers.Trainer with MAPLE's arguments (linear decay,
    no warmup, weight decay 0, clipping 1.0, AdamW) end with the same weights. 26 texts in batches of 4 = 7 steps per
    epoch (a short last batch), 2 epochs."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    pytest.importorskip("accelerate")
    from torch.utils.data import SequentialSampler
    path = tiny_classifier(tmp_path / "m", 3)
    tok = transformers.AutoTokenizer.from_pretrained(path)
    texts = random_texts(26, seed=5, lo=2, hi=30)
    y = [i % 3 for i in range(26)]

    def fresh():
        torch.manual_seed(1)
        return transformers.AutoModelForSequenceClassification.from_pretrained(path, num_labels=3)
    ours, start = fresh(), fresh()
    ids = cls.encode(tok, texts, 16)
    acc, preds, tr = cls.train_classifier(ours, ids, y, tok.pad_token_id, {"val": (ids, y)}, epochs=2, batch=4,
                                          lr=1e-3, seed=0, shuffle=False)
    assert tr["steps"] == 14 and len(acc["val"]) == 2 and len(preds["val"][1]) == 26
    ref = fresh()
    data = [{"input_ids": i, "attention_mask": [1] * len(i), "labels": l} for i, l in zip(ids, y)]

    class InOrder(transformers.Trainer):
        def _get_train_sampler(self, *a, **k):
            return SequentialSampler(self.train_dataset)
    targs = transformers.TrainingArguments(
        output_dir=str(tmp_path / "hf"), per_device_train_batch_size=4, num_train_epochs=2, learning_rate=1e-3,
        seed=0, save_strategy="no", logging_strategy="no", eval_strategy="no", report_to=[], disable_tqdm=True,
        use_cpu=True)                                                           # MAPLE: defaults for the rest
    InOrder(model=ref, args=targs, train_dataset=data,
            data_collator=transformers.DataCollatorWithPadding(tok)).train()
    gap = lambda a, b: max(float((a.state_dict()[k] - b.state_dict()[k]).abs().max()) for k in a.state_dict())  # noqa: E731
    assert gap(ours, start) > 1e-3 and gap(ours, ref) < 1e-5


def test_tiny_end_to_end_run(tmp_path, capsys):
    pytest.importorskip("torch")
    data, _ = fake_data(tmp_path)
    path = tiny_classifier(tmp_path / "m", 3)
    argv = base_args(data) + ["--pe_root", str(data / "quota_sweep/eps4.0"), str(data / "augpe/eps4.0"),
                              "--runs", "maple/lam0", "seed0", "--model", path, "--epochs", "2", "--batch", "8",
                              "--min_tokens", "0", "--max_len", "32"]
    cls.main(argv)
    res = {f.parent.relative_to(data / "cls").as_posix(): json.loads(f.read_text())
           for f in (data / "cls").rglob("result.json")}
    assert sorted(res) == ["augpe/eps4.0/seed0/round3/area-ts42", "augpe/eps4.0/seed0/round3/recommendation-ts42",
                           "quota_sweep/eps4.0/maple/lam0/round2/area-ts42",
                           "quota_sweep/eps4.0/maple/lam0/round2/recommendation-ts42"]
    r = res["augpe/eps4.0/seed0/round3/area-ts42"]
    assert r["label_source"] == "label_id" and r["labels"] == sorted(AREAS) and r["n_train"] == 20
    assert r["test_acc"] == r["test_acc_by_epoch"][r["best_epoch"] - 1] and len(r["val_acc"]) == 2
    pt = pd.read_csv(data / "cls/augpe/eps4.0/seed0/round3/area-ts42/per_text.csv")
    assert len(pt) == 24 and pt["correct"].mean() == pytest.approx(r["test_acc"])
    assert res["quota_sweep/eps4.0/maple/lam0/round2/recommendation-ts42"]["label_source"] == "columns"
    cls.main(argv)                                                           # resumed: nothing left to train
    assert "0 to run" in capsys.readouterr().out.splitlines()[-1]
    assert not any(p.suffix in (".bin", ".safetensors", ".pt") for p in (data / "cls").rglob("*"))   # no checkpoints
