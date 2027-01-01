"""Bonus downstream tasks A (downstream/trts.py, OpenReview TRTS) and B (downstream/tstr_attr.py, bioRxiv TSTR per
attribute; downstream/annotate_domain.py): metrics by hand, the reweighting and the schedule, and tiny end-to-end runs
(random tiny BERT, CPU) that write complete, resumable results and summaries."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from downstream import trts, tstr_attr as tb  # noqa: E402
from tests.test_cls import AREAS, RECS, fake_data, tiny_classifier  # noqa: E402
from tests.tiny_bert import random_texts  # noqa: E402
from vote_correction import MISSING  # noqa: E402


# ======================= A: TRTS =======================
def test_set_metrics_by_hand():
    labels = ["a", "b", "c"]
    made = ["a", "a", "b", "b", "c", "x"]                 # "x": not a judge label -> left out of agreement
    pred = ["a", "b", "b", "b", "a", "a"]
    r = trts.set_metrics(made, pred, labels)
    assert r["n"] == 6 and r["n_unknown_label"] == 1
    assert r["agree"] == pytest.approx(3 / 5)                                  # a ok, b ok, b ok
    assert r["class_agree"] == {"a": 0.5, "b": 1.0, "c": 0.0}
    assert r["bal_agree"] == pytest.approx(0.5)
    assert r["pred_dist"] == pytest.approx({"a": 3 / 6, "b": 3 / 6, "c": 0.0})
    assert r["made_for_dist"] == pytest.approx({"a": 0.4, "b": 0.4, "c": 0.2})
    assert trts.set_metrics(None, pred, labels).keys() == {"n", "pred_dist"}  # prior: no made-for labels
    assert trts.jsd_p([1, 0], [1, 0]) == 0 and np.isnan(trts.jsd_p([0, 0], [1, 0]))


def test_precheck_sees_area_not_recommendation(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 240
    area = rng.choice(AREAS, n)
    rec = rng.choice(RECS, n)
    pd.DataFrame({"text": [f"review {i}" for i in range(n)], "area": area, "recommendation": rec}).to_csv(
        tmp_path / "priv.csv", index=False)
    centers = {a: rng.normal(size=8) * 5 for a in AREAS}               # the embedding holds the area, not the score
    X = np.stack([centers[a] + rng.normal(size=8) for a in area])
    import blindness.embed
    monkeypatch.setattr(blindness.embed, "embed", lambda texts, **kw: X)
    trts.main(["precheck", "--private_csv", str(tmp_path / "priv.csv"), "--out", str(tmp_path / "trts"),
               "--repeats", "3"])
    R = pd.read_csv(tmp_path / "trts/precheck/precheck.csv")
    k = {(r.setting, r.attribute): r.knn_kappa for r in R.itertuples()}
    assert k[("unconditional", "area")] > 0.8
    assert abs(k[("unconditional", "recommendation")]) < 0.15
    assert abs(k[("recommendation inside area", "recommendation")]) < 0.15
    assert "PRECHECK" in (tmp_path / "trts/precheck/PRECHECK.md").read_text().upper()


def a_args(data, model, out="trts"):
    m = data / "MAPLE" / "openreview"
    return ["run", "--private_csv", str(m / "train_dataset_with_metadata_v4.csv"),
            "--val_csv", str(m / "val_dataset_with_metadata_v4.csv"),
            "--test_csv", str(m / "test_dataset_with_metadata_v4.csv"), "--out", str(data / out),
            "--pe_root", str(data / "quota_sweep/eps4.0"), str(data / "augpe/eps4.0"),
            "--runs", "maple/lam0*", "maple-ft/lam0*", "seed*", "--prior_root", str(data / "augpe/eps4.0"),
            "--model", model, "--epochs", "2", "--batch", "8", "--min_tokens", "0", "--max_len", "32"]


def test_trts_tiny_end_to_end(tmp_path, capsys):
    pytest.importorskip("torch")
    data, _ = fake_data(tmp_path)
    for s in range(2):                                                   # the Aug-PE runs' LLM-prior samples
        pd.DataFrame({"text": random_texts(15, seed=100 + s, lo=5, hi=30)}).to_csv(
            data / f"augpe/eps4.0/seed{s}/prior.csv", index=False)
    model = tiny_classifier(tmp_path / "m", 3)
    argv = a_args(data, model)
    trts.main(argv)
    out = data / "trts"
    for task in ("area", "recommendation"):
        j = json.loads((out / f"judge/{task}-js42/judge.json").read_text())
        assert j["n_train"] == 80 and len(j["val_acc"]) == 2 and j["best_epoch"] in (1, 2)
        assert j["labels"] == sorted(AREAS if task == "area" else RECS)
    res = {f.parent.relative_to(out / "read").as_posix(): json.loads(f.read_text())
           for f in (out / "read").rglob("result.json")}
    # 2 tasks x (maple 2 runs x 3 rounds + maple-ft 2 x 3 + augpe 2 seeds x 4 rounds + 2 prior samples)
    assert len(res) == 2 * (6 + 6 + 8 + 2)
    r = res["recommendation-js42/quota_sweep/eps4.0/maple/lam0/round1"]
    pt = pd.read_csv(out / "read/recommendation-js42/quota_sweep/eps4.0/maple/lam0/round1/pred.csv")
    assert r["n"] == 20 and pt["agree"].mean() == pytest.approx(r["agree"])
    made = pd.read_csv(data / "quota_sweep/eps4.0/maple/lam0/round_1.csv")["recommendation"].astype(str).tolist()
    assert pt["label"].tolist() == made
    a = res["area-js42/augpe/eps4.0/seed0/round3"]                       # Aug-PE rows: labels from PE.LABEL_ID
    assert a["arm"] == "augpe" and a["n"] == 20 and not np.isnan(a["agree"])
    p = res["area-js42/prior/augpe/eps4.0/seed1"]
    assert p["kind"] == "prior" and p["n"] == 15 and "agree" not in p
    capsys.readouterr()
    trts.main(argv)                                                      # resumed: nothing to read
    o = capsys.readouterr().out
    assert "0 readings to do" in o and "loaded from" not in o           # nothing left: no judge is even loaded
    trts.main(["summary", "--out", str(out)])
    for f in ("TRTS.md", "runs.csv", "curves.csv", "paired.csv", "slopes.csv", "priors.csv"):
        assert (out / f).exists(), f
    P = pd.read_csv(out / "paired.csv")
    assert {"0", "1", "2", "slope"} <= set(P[(P["arm"] == "maple-ft") & (P["vs"] == "maple")]["round"].astype(str))
    runs = pd.read_csv(out / "runs.csv")
    assert runs["jsd_pred_prior"].notna().all() and len(runs) == 2 * 20
    C = pd.read_csv(out / "curves.csv")
    assert set(C["arm"]) == {"maple", "maple-ft", "augpe"} and (C["agree_count"] == 2).all()


def test_trts_new_runs_reuse_the_judge(tmp_path, capsys):
    pytest.importorskip("torch")
    data, _ = fake_data(tmp_path)
    model = tiny_classifier(tmp_path / "m", 3)
    argv = a_args(data, model)
    trts.main(argv[:argv.index("--runs")] + ["--runs", "maple/lam0"] + argv[argv.index("--prior_root"):]
              + ["--tasks", "area"])
    capsys.readouterr()
    trts.main(argv + ["--tasks", "area"])                                # more runs later: the judge is loaded
    o = capsys.readouterr().out
    assert "loaded from" in o and "training on" not in o


# ======================= B: TSTR per attribute =======================
def test_class_weights_hit_the_target():
    y = np.array(["a"] * 6 + ["b"] * 3 + ["c"])
    w, miss = tb.class_weights(y, ["a", "b", "c", "d"], {"a": 0.2, "b": 0.3, "c": 0.3, "d": 0.2})
    assert w.mean() == pytest.approx(1.0) and miss == pytest.approx(0.2)        # d has no text: unreachable
    share = {c: w[y == c].sum() / w.sum() for c in "abc"}
    assert share == pytest.approx({"a": 0.25, "b": 0.375, "c": 0.375})         # target renormalised over a, b, c
    w2, miss2 = tb.class_weights(y, ["a", "b", "c"], {"x": 1.0})
    assert (w2 == 1).all() and miss2 == 1.0                                    # no reachable mass: unweighted


def test_schedule_warmup_then_decay():
    total, warm = 100, 10
    assert tb.schedule(0, total, warm) == 0 and tb.schedule(5, total, warm) == 0.5
    assert tb.schedule(10, total, warm) == 1.0 and tb.schedule(55, total, warm) == pytest.approx(0.5)
    assert tb.schedule(100, total, warm) == 0


def test_clean_domain():
    assert tb.clean_domain("Microbiology") == "Microbiology"
    assert tb.clean_domain(" **neuroscience & cognition** ") == "Neuroscience & Cognition"
    assert tb.clean_domain("Computational Biology & Bioinformatics.\n") == "Computational Biology & Bioinformatics"
    assert tb.clean_domain("The domain is Microbiology.") == "Microbiology"
    assert tb.clean_domain("Biology") is None and tb.clean_domain(None) is None


def test_annotate_domain_patch():
    from downstream import annotate_domain as ad
    import annotate_claude as ac
    saved = {k: getattr(ac, k) for k in ("ATTRS", "json_schema", "get_prompt_fn", "parse_labels")}
    try:
        fn = ad.install()
        p = fn("An abstract about neurons.")
        assert "An abstract about neurons." in p and "{abstract_text}" not in p
        assert p.startswith("You are an expert biomedical researcher")
        assert ac.parse_labels('{"research_domain": "Microbiology"}') == {"research_domain": "Microbiology"}
        assert ac.parse_labels("Ecology & Evolution") == {"research_domain": "Ecology & Evolution"}
        with pytest.raises(ValueError):
            ac.parse_labels('{"research_domain": "Astronomy"}')
        args = argparse.Namespace(model="m", max_tokens=64, thinking="disabled", json_schema=True, effort=None,
                                  cache_ttl="1h")
        params = ac.build_params(p, args, ac.text_prefix(fn))
        sch = params["output_config"]["format"]["schema"]
        assert sch["required"] == ["research_domain"] and len(sch["properties"]["research_domain"]["enum"]) == 8
        assert "".join(b["text"] for b in params["messages"][0]["content"]) == p    # cached prefix + rest = prompt
        df = pd.DataFrame({"tid": ["t1"], "text": ["x"]})
        ac.write_output(df, {0: {"labels": {"research_domain": "Microbiology"}}}, Path("/dev/null"))
    finally:
        for k, v in saved.items():
            setattr(ac, k, v)


def fake_biorxiv(tmp, T=2):
    from blindness.schema import SCHEMA
    data = tmp / "bdata"
    rng = np.random.default_rng(1)
    content = list(SCHEMA)
    small = {a: SCHEMA[a][:3] for a in content}                    # 3 classes per attribute keep the test small

    def labels(n):
        return {a: rng.choice(small[a], n) for a in content}
    m = data / "MAPLE" / "biorxiv"
    m.mkdir(parents=True)
    k = [0]

    def texts(n):
        k[0] += 1
        return [f"{t} doc{k[0]}x{i}" for i, t in enumerate(random_texts(n, seed=k[0], lo=5, hi=25))]
    pd.DataFrame({"text": texts(60), **labels(60)}).to_csv(m / "biorxiv_train_metadata.csv", index=False)
    pd.DataFrame(labels(200)).to_csv(m / "biorxiv_train_metadata_aim_eps4.0_(1,9).csv", index=False)
    q = data / "quota_sweep"
    (q / "eps4.0").mkdir(parents=True)
    test = pd.DataFrame({"text": texts(30), **labels(30)})
    for a in content:
        test[f"ref_{a}"] = test[a]
    test.to_csv(q / "test_ref_qwen.csv", index=False)
    for arm in ("maple", "maple-ft"):
        for run in ("lam0", "lam0_seed1"):
            d = q / "eps4.0" / arm / run
            d.mkdir(parents=True)
            for t in range(T + 1):
                pd.DataFrame({"text": texts(25), "vote": 1.0}).to_csv(d / f"round_{t}.csv", index=False)
            (d / "metrics.jsonl").write_text("".join(json.dumps({"round": t}) + "\n" for t in range(T + 1)))
            (d / "DONE").write_text("x")
    return data, small


def claude_file(path, texts, small, rng, attrs):
    df = pd.DataFrame({"tid": tb.tid_of(texts), "kind": "x", "text": texts})
    for a in attrs:
        df[f"map_{a}"] = rng.choice(small[a], len(df)) if a != tb.DOMAIN else rng.choice(tb.DOMAINS[:3], len(df))
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def test_tstr_tiny_end_to_end(tmp_path, capsys):
    pytest.importorskip("torch")
    data, small = fake_biorxiv(tmp_path)
    rng = np.random.default_rng(2)
    common = ["--data", str(data), "--real_n", "20", "--real_seeds", "0", "1"]
    # the relabel already covers the test set and the survivors of rounds 0 and last
    surv = [t for f in sorted((data / "quota_sweep/eps4.0").rglob("round_[02].csv"))
            for t in pd.read_csv(f)["text"]]
    test = pd.read_csv(data / "quota_sweep/test_ref_qwen.csv")["text"].tolist()
    claude_file(data / "claude_full/claude_first_last.csv", test + surv, small, rng, tb.CONTENT)
    tb.main(["export"] + common)
    dom = pd.read_csv(data / "claude_bonus/texts_domain.csv")
    sch = pd.read_csv(data / "claude_bonus/texts_schema.csv")
    assert set(dom["kind"]) == {"test", "survivor", "real"} and dom["tid"].is_unique
    assert len(dom[dom["kind"] == "survivor"]) == 8 * 25 and len(dom[dom["kind"] == "test"]) == 30
    assert set(sch["kind"]) == {"real"} and set(sch["tid"]) == set(dom[dom["kind"] == "real"]["tid"])
    # the Mac's labels come back
    claude_file(data / "claude_bonus/claude_domain.csv", dom["text"].tolist(), small, rng, [tb.DOMAIN])
    claude_file(data / "claude_bonus/claude_schema.csv", sch["text"].tolist(), small, rng, tb.CONTENT)
    tb.main(["precheck", "--data", str(data), "--out", str(data / "tstr")])
    R = pd.read_csv(data / "tstr/precheck.csv")
    assert len(R) == 8 and R["jsd_aim_claude"].notna().all() and R["jsd_claude_gemini"].notna().all()
    model = tiny_classifier(tmp_path / "m", 3)
    argv = ["run", "--out", str(data / "tstr"), "--model", model, "--labels_to_train", "dominant_data_type",
            tb.DOMAIN, "--epochs", "1", "--batch", "8", "--max_len", "32"] + common
    tb.main(argv)
    res = {f.parent.relative_to(data / "tstr").as_posix(): json.loads(f.read_text())
           for f in (data / "tstr").rglob("result.json")}
    # dominant_data_type: 8 PE sets plain + 4 last-round rw + 2 real; research_domain: 8 + 2 (no rw)
    assert len(res) == 14 + 10
    r = res["quota_sweep/eps4.0/maple/lam0/round2/dominant_data_type-rw-ts42"]
    assert r["is_last"] and r["n_train"] == 25 and r["weight_min"] > 0 and r["aim_mass_missing"] == pytest.approx(0)
    assert set(r["classes"]) >= set(small["dominant_data_type"])
    pt = pd.read_csv(data / "tstr/quota_sweep/eps4.0/maple/lam0/round2/dominant_data_type-rw-ts42/per_text.csv")
    assert len(pt) == 30 and (pt["label"] == pt["pred"]).mean() == pytest.approx(r["accuracy"])
    d = res["real/n20_s1/research_domain-plain-ts42"]
    assert d["n_train"] == 20 and d["classes"] == tb.DOMAINS and not np.isnan(d["jsd_train_test"])
    assert not any(k.endswith("research_domain-rw-ts42") for k in res)
    tb.main(argv)
    assert "0 to run" in capsys.readouterr().out.splitlines()[-1]
    tb.main(["summary", "--out", str(data / "tstr")])
    for f in ("TSTR.md", "runs.csv", "settings.csv", "paired.csv", "drift.csv"):
        assert (data / "tstr" / f).exists(), f
    D = pd.read_csv(data / "tstr/drift.csv")
    assert set(D["arm"]) == {"maple", "maple-ft"} and set(D["label"]) == {"dominant_data_type", tb.DOMAIN}
    P = pd.read_csv(data / "tstr/paired.csv")
    pairs = set(zip(P["arm"], P["vs"]))
    assert {("maple-ft", "maple"), ("maple+rw", "maple"), ("maple-ft", "maple+rw"), ("maple-ft+rw", "maple+rw")} <= pairs


# ======================= job scripts (stub python / module / conda) =======================
REPO = Path(__file__).resolve().parents[1]


def stub_env(tmp_path, work, extra=None):
    import os
    log = tmp_path / "calls.log"
    b = tmp_path / "bin"
    b.mkdir(exist_ok=True)
    stub = "#!/usr/bin/env bash\n"
    for name, body in {"python": stub + f'echo "PY CUDA=$CUDA_VISIBLE_DEVICES OFFLINE=$HF_HUB_OFFLINE $*" >> {log}\n',
                       "module": stub + f'echo "MODULE $*" >> {log}\n', "nvidia-smi": stub,
                       "git": stub + "echo abc123\n", "conda": stub}.items():
        (b / name).write_text(body)
        (b / name).chmod(0o755)
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "NANO5_DATA": str(work), "USER": "tester",
           "CUDA_VISIBLE_DEVICES": "1,3", "SLURM_JOB_ID": "9", "SLURM_CPUS_PER_TASK": "16",
           "SLURM_SUBMIT_DIR": str(REPO), "TRTS_LOGDIR": str(tmp_path / "logs"), "TSTR_LOGDIR": str(tmp_path / "logs"),
           "CONDA_MODULE": "miniconda3/test", **(extra or {})}
    env.pop("PE_DATASET", None)
    for k in ("MODE", "EPS", "SOURCES", "LABELS", "EXTRA"):
        if not (extra and k in extra):
            env.pop(k, None)
    return env, log


def py_calls(log):
    return [l.split() for l in log.read_text().splitlines() if l.startswith("PY")]


def test_nano5_trts_sbatch(tmp_path):
    import subprocess
    work = tmp_path / "work"
    for d in ["quota_sweep/eps4.0", "augpe/eps4.0", "augpe-ft/eps4.0"]:
        (work / d).mkdir(parents=True)
    (work / "DATASET").write_text("openreview\n")
    env, log = stub_env(tmp_path, work)
    r = subprocess.run(["bash", "downstream/nano5_trts.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "no mapleT runs at eps 4.0: skipped" in r.stdout
    calls = py_calls(log)
    shards = [c for c in calls if "--shard" in c]
    assert len(shards) == 2 and any("--list" in c for c in calls) and calls[-1][3:5] == ["downstream/trts.py", "summary"]
    m = f"{work}/MAPLE/openreview"
    for i, c in enumerate(sorted(shards, key=lambda c: c[c.index("--shard") + 1])):
        assert c[1] == f"CUDA={'1,3'.split(',')[i]}" and c[2] == "OFFLINE=1" and c[4] == "run"
        assert c[c.index("--num_shards") + 1] == "2"
        assert c[c.index("--pe_root") + 1:c.index("--pe_root") + 4] == [f"{work}/quota_sweep/eps4.0",
                                                                         f"{work}/augpe/eps4.0", f"{work}/augpe-ft/eps4.0"]
        assert c[c.index("--prior_root") + 1] == f"{work}/augpe/eps4.0"
        assert c[c.index("--runs") + 1:c.index("--runs") + 4] == ["maple/lam0*", "maple-ft/lam0*", "seed*"]
        assert c[c.index("--private_csv") + 1] == f"{m}/train_dataset_with_metadata_v4.csv"
        assert c[c.index("--model") + 1] == "/work/tester/models/roberta-base" and c[c.index("--out") + 1] == f"{work}/trts"
        assert c[c.index("--rounds") + 1] == "all" and c[c.index("--judge_seeds") + 1] == "42"
    log.write_text("")
    env2, _ = stub_env(tmp_path, work, {"MODE": "precheck", "CUDA_VISIBLE_DEVICES": "0"})
    r = subprocess.run(["bash", "downstream/nano5_trts.sbatch"], cwd=REPO, env=env2, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    (c,) = py_calls(log)
    assert c[3:5] == ["downstream/trts.py", "precheck"] and c[c.index("--cache_dir") + 1] == f"{work}/trts/cache"
    (work / "DATASET").write_text("biorxiv\n")
    r = subprocess.run(["bash", "downstream/nano5_trts.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode != 0 and "does not hold OpenReview data" in r.stdout


def test_nano5_tstr_sbatch(tmp_path):
    import subprocess
    work = tmp_path / "work"
    (work / "quota_sweep/eps4.0").mkdir(parents=True)
    env, log = stub_env(tmp_path, work)
    r = subprocess.run(["bash", "downstream/nano5_tstr.sbatch"], cwd=REPO, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "no claude_bonus/claude_domain.csv yet" in r.stdout
    calls = py_calls(log)
    shards = [c for c in calls if "--shard" in c]
    assert len(shards) == 2 and calls[-1][3:5] == ["downstream/tstr_attr.py", "summary"]
    for c in shards:
        assert c[4] == "run" and c[c.index("--data") + 1] == str(work) and c[c.index("--out") + 1] == f"{work}/tstr"
        assert c[c.index("--model") + 1] == "allenai/scibert_scivocab_uncased"
        assert c[c.index("--rounds") + 1:c.index("--rounds") + 3] == ["0", "last"]
        assert c[c.index("--variants") + 1:c.index("--variants") + 3] == ["plain", "rw"]
        assert c[c.index("--real_seeds") + 1:c.index("--real_seeds") + 6] == ["0", "1", "2", "3", "4"]
        assert "--labels_to_train" not in c
    for mode in ("export", "precheck"):
        log.write_text("")
        env2, _ = stub_env(tmp_path, work, {"MODE": mode, "LABELS": "dominant_data_type"})
        r = subprocess.run(["bash", "downstream/nano5_tstr.sbatch"], cwd=REPO, env=env2, capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
        (c,) = py_calls(log)
        assert c[4] == mode and c[c.index("--eps") + 1] == "4.0"
        assert ("--real_seeds" in c) == (mode == "export") and ("--out" in c) == (mode == "precheck")
    r = subprocess.run(["bash", "downstream/nano5_tstr.sbatch"], cwd=REPO, env={**env, "PE_DATASET": "pmc"},
                       capture_output=True, text=True)
    assert r.returncode != 0 and "not pmc" in r.stdout


def test_mac_bonus_labels_script(tmp_path):
    import os
    import subprocess
    log = tmp_path / "calls.log"
    b = tmp_path / "bin"
    b.mkdir()
    (b / "python").write_text(f'#!/usr/bin/env bash\necho "PY $*" >> {log}\n')
    (b / "python").chmod(0o755)
    local = tmp_path / "local"
    (local / "PE-metadata/claude_bonus").mkdir(parents=True)
    for k in ("domain", "schema"):
        (local / f"PE-metadata/claude_bonus/texts_{k}.csv").write_text("tid,kind,text\n")
    env = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "LOCAL": str(local), "ANTHROPIC_API_KEY": "x"}
    for kind, cmd in [("domain", "count"), ("schema", "submit"), ("domain", "status")]:
        r = subprocess.run(["bash", "downstream/mac_bonus_labels.sh", kind, cmd, "--limit", "5"], cwd=REPO, env=env,
                           capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr
    c = [l.split() for l in log.read_text().splitlines()]
    assert c[0][1:3] == ["downstream/annotate_domain.py", "count"] and "--est_output_tokens" in c[0]
    assert c[0][c[0].index("--out") + 1] == f"{local}/PE-metadata/claude_bonus/claude_domain.csv" and c[0][-2:] == ["--limit", "5"]
    assert c[1][1:3] == ["annotate_claude.py", "submit"] and c[1][c[1].index("--maple_dir") + 1] == f"{local}/PE-metadata/MAPLE"
    assert c[2][1:3] == ["downstream/annotate_domain.py", "status"] and "--est_output_tokens" not in c[2]
    r = subprocess.run(["bash", "downstream/mac_bonus_labels.sh", "other", "pull"], cwd=REPO, env=env,
                       capture_output=True, text=True)
    assert r.returncode == 2
