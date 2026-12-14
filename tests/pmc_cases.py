"""PMC cases. Run by tests/test_pmc.py in a subprocess with PE_DATASET=pmc (schema and dataset settings are fixed at
import). No GPU, no vLLM, no mbi: a tiny fake MAPLE/pmc tree, a fake PMC-Patients file and fake Qwen label shards.
Checks: schema and settings; MAPLE's PMC annotation prompt is the one loaded; PE_M+E.py is imported as MAPLE;
the split (sizes, order, seed); the ground-truth CSVs from Claude's labels (cleaning, fallback, failed calls, word
count, age check) or from label shards; AIM's input and domains."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "pmc"))
import pe_data  # noqa: E402
import privacy  # noqa: E402
from blindness.schema import DATASET, FALLBACK, SCHEMA, clean_labels  # noqa: E402

assert DATASET == "pmc", "run through tests/test_pmc.py (PE_DATASET=pmc)"
ATTRS = list(SCHEMA)

PROMPT_PY = '''import textwrap
import google.generativeai as genai          # never imported by load_maple_prompt (ast only)
def annotate_features_prompt(text: str) -> str:
    return textwrap.dedent("""PMC PROMPT {{"medical_specialty": "<Cardiology|Other>"}} {text}""").format(text=text)
'''
PE_ME_PY = '''from util import helper
def create_review_variation_prompt(new_metadata, text_to_variate, examples):
    return [{"role": "user", "content": "VAR %d %s" % (int(new_metadata["word_count"]), text_to_variate)}]
class API:
    def __init__(self, *a, **k):
        self.tag = helper()
'''


def fake_maple(tmp):
    m = tmp / "MAPLE"
    (m / "pmc" / "utility_eval").mkdir(parents=True)
    (m / "pmc" / "MAPLE").mkdir(parents=True)
    (m / "pmc" / "utility_eval" / "extract_metadata.py").write_text(PROMPT_PY)
    (m / "pmc" / "MAPLE" / "PE_M+E.py").write_text(PE_ME_PY)
    (m / "pmc" / "MAPLE" / "util.py").write_text("def helper():\n    return 'pmc util'\n")
    return m


def test_schema_and_settings():
    assert [len(SCHEMA[a]) for a in ATTRS] == [21, 4, 5, 5, 4, 4, 4, 7]
    assert pe_data.METADATA == ATTRS + ["word_count"] and not pe_data.CLASS_CONDITIONAL
    assert pe_data.NUM_SYN == 5000 and pe_data.FT_BACKBONE == "biomedbert" and pe_data.DEFAULT_BLIND is None
    assert pe_data.EPS_SETTINGS["inf"] == (9, 0.0)
    for eps in ["4.0", "2.0", "1.0"]:       # MAPLE's PMC noise = n 240,294, 5 votes, 0.9 of rho
        T, sigma = pe_data.EPS_SETTINGS[eps]
        assert T == 4 and sigma == pytest.approx(privacy.pe_noise(float(eps), 240294, T + 1), rel=1e-6)
    assert FALLBACK["patient_outcome"] in SCHEMA["patient_outcome"]
    assert FALLBACK["clinical_focus"] == "Other"          # not an option: only unparsed labels land there


def test_prompt_is_maples_pmc_prompt(tmp_path):
    from annotate_gemini import load_maple_prompt
    prompt = load_maple_prompt(fake_maple(tmp_path))("A 45-year-old man.")
    assert prompt.startswith("PMC PROMPT") and prompt.endswith("A 45-year-old man.")


def test_import_maple_loads_pe_m_e(tmp_path, monkeypatch):
    for name in ["MAPLE", "util"]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    m = fake_maple(tmp_path)
    mod = pe_data.import_maple(m)
    assert sys.modules["MAPLE"] is mod and mod.API().tag == "pmc util"
    assert pe_data.import_maple(m) is mod                  # cached
    msg = mod.create_review_variation_prompt({"word_count": 300.0}, "x", [])
    assert msg[0]["content"] == "VAR 300 x"


def fake_patients(n):
    rng = np.random.default_rng(1)
    ages = [[[float(a), "year"]] for a in rng.integers(0, 90, n)]
    ages[0] = [[10.0, "day"]]
    ages[1] = [[5.0, "month"]]
    return [{"patient_id": str(i), "patient_uid": f"{1000 + i}-1", "PMID": str(1000 + i), "title": "t",
             "patient": " ".join(["word"] * (20 + i % 7)) + f" case {i}", "age": ages[i], "gender": "MF"[i % 2]}
            for i in range(n)]


@pytest.mark.parametrize("lines", [False, True])
def test_prepare_data(tmp_path, lines):
    import prepare_data as pd_
    recs = fake_patients(40)
    path = tmp_path / "p.json"
    path.write_text("\n".join(json.dumps(r) for r in recs) if lines else json.dumps(recs))
    df = pd_.read_patients(path)
    assert len(df) == 40 and "patient" in df
    sp = pd_.split(pd.DataFrame({"text": df["patient"]}), seed=0, n_val=5, n_test=7)
    assert list(sp["split"]) == ["test"] * 7 + ["valid"] * 5 + ["train"] * 28
    assert sp.equals(pd_.split(pd.DataFrame({"text": df["patient"]}), seed=0, n_val=5, n_test=7))
    assert not sp.equals(pd_.split(pd.DataFrame({"text": df["patient"]}), seed=1, n_val=5, n_test=7))
    # main refuses a private set that is not 240,294 texts unless told otherwise
    out = tmp_path / "out"
    sys_argv = ["prepare_data.py", "--json", str(path), "--out", str(out), "--n_val", "5", "--n_test", "5"]
    with pytest.raises(SystemExit):
        _run(pd_.main, sys_argv)
    _run(pd_.main, sys_argv + ["--allow_other_n"])
    t = pd.read_csv(out / "pmc_texts.csv")
    assert t["split"].value_counts().to_dict() == {"train": 30, "valid": 5, "test": 5}
    assert (t["word_count"] == t["text"].str.split().str.len()).all()
    assert json.loads((out / "pmc_texts.json").read_text())["texts_in_more_than_one_split"] == 0


def _run(fn, argv):
    old = sys.argv
    sys.argv = argv
    try:
        fn()
    finally:
        sys.argv = old


def test_age_group():
    from finalize_labels import age_group
    assert age_group(json.dumps([[10.0, "day"]])) == "Neonate (0-28 days)"
    assert age_group(json.dumps([[5.0, "month"]])) == "Pediatric (29 days-12 years)"
    assert age_group(json.dumps([[15.0, "year"]])) == "Adolescent (13-17 years)"
    assert age_group(json.dumps([[40.0, "years"]])) == "Adult (18-64 years)"
    assert age_group(json.dumps([[70.0, "year"]])) == "Geriatric (65+ years)"
    assert age_group("[]") is None and age_group(None) is None


def _texts(tmp_path, n=12):
    texts = pd.DataFrame({"split": ["test"] * 3 + ["valid"] * 3 + ["train"] * (n - 6),
                          "patient_uid": [str(i) for i in range(n)], "text": [f"a b c {i}" for i in range(n)],
                          "age": [json.dumps([[40.0, "year"]])] * n, "gender": ["M"] * n, "word_count": [4] * n})
    texts.to_csv(tmp_path / "pmc_texts.csv", index=False)
    lab = {f"map_{a}": [SCHEMA[a][0]] * n for a in ATTRS}
    lab["map_patient_age_group"] = ["Adult (18-64 years)"] * n
    lab["map_medical_specialty"][4] = "Neurosurgery"            # off-schema -> fallback Other
    full = pd.concat([texts, pd.DataFrame(lab)], axis=1)        # annotate_claude.py output: input + map_ columns
    for i in (3, 1, 8):                                         # failed calls (valid, test, train): no labels
        full.loc[i, [f"map_{a}" for a in ATTRS]] = np.nan
    return texts, full


def test_finalize_claude_labels(tmp_path):
    import finalize_labels as fl
    texts, full = _texts(tmp_path)
    full.to_csv(tmp_path / "claude.csv", index=False)
    _run(fl.main, ["finalize_labels.py", "--texts", str(tmp_path / "pmc_texts.csv"), "--labels",
                   str(tmp_path / "claude.csv"), "--annotator", "claude", "--out", str(tmp_path)])
    tr, va, te = (pd.read_csv(tmp_path / f"pmc_{s}_metadata.csv") for s in ["train", "valid", "test"])
    assert (len(tr), len(va), len(te)) == (6, 2, 3)               # the failed valid row is dropped
    assert list(te.columns[:1 + len(ATTRS) + 2]) == ["text"] + ATTRS + ["word_count", "label_ok"]
    assert te["label_ok"].tolist() == [True, False, True] and tr["label_ok"].sum() == 5
    assert va["text"].tolist() == ["a b c 4", "a b c 5"] and va.loc[0, "medical_specialty"] == "Other"
    assert tr["word_count"].tolist() == [4] * 6
    tl = pd.read_csv(tmp_path / "pmc_test_labels_claude.csv")
    assert tl["text"].tolist() == te["text"].tolist() and tl["map_medical_specialty"].isna().tolist() == [False, True, False]
    st = json.loads((tmp_path / "pmc_labels.json").read_text())
    assert st["annotator"] == "claude" and st["failed"] == 3 and st["splits"]["test"]["age_group_matches_real_age"] == 1.0
    # an annotate_claude cache with rows still waiting (not sent / not fetched): refused
    recs = [{"idx": i, "labels": {}} for i in range(len(full)) if i not in (1, 3, 8)] + [{"idx": 1, "error": "refusal"}]
    (tmp_path / "claude.csv.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    with pytest.raises(SystemExit):
        _run(fl.main, ["finalize_labels.py", "--texts", str(tmp_path / "pmc_texts.csv"), "--labels",
                       str(tmp_path / "claude.csv"), "--out", str(tmp_path)])
    with open(tmp_path / "claude.csv.jsonl", "a") as f:
        f.write("\n" + json.dumps({"idx": 3, "error": "refusal"}) + "\n" + json.dumps({"idx": 8, "error": "x"}))
    _run(fl.main, ["finalize_labels.py", "--texts", str(tmp_path / "pmc_texts.csv"), "--labels",
                   str(tmp_path / "claude.csv"), "--out", str(tmp_path)])            # every row has a result: ok
    # a label file of other rows (or another order) is refused
    full.iloc[::-1].to_csv(tmp_path / "bad.csv", index=False)
    with pytest.raises(SystemExit):
        _run(fl.main, ["finalize_labels.py", "--texts", str(tmp_path / "pmc_texts.csv"), "--labels",
                       str(tmp_path / "bad.csv"), "--out", str(tmp_path)])


def test_finalize_sharded_labels(tmp_path):
    """Shards with src_index (annotate_qwen.py --shard) are joined on it; a missing row is an error."""
    import finalize_labels as fl
    texts, full = _texts(tmp_path)
    full = full.assign(src_index=range(len(full)))
    full.iloc[0::2].to_csv(tmp_path / "s0.csv", index=False)
    full.iloc[1::2].to_csv(tmp_path / "s1.csv", index=False)
    _run(fl.main, ["finalize_labels.py", "--texts", str(tmp_path / "pmc_texts.csv"), "--labels", str(tmp_path / "s1.csv"),
                   str(tmp_path / "s0.csv"), "--annotator", "qwen", "--out", str(tmp_path)])
    assert pd.read_csv(tmp_path / "pmc_train_metadata.csv")["label_ok"].sum() == 5
    with pytest.raises(SystemExit):
        _run(fl.main, ["finalize_labels.py", "--texts", str(tmp_path / "pmc_texts.csv"), "--labels",
                       str(tmp_path / "s0.csv"), "--out", str(tmp_path)])


def test_unlabelled_rows_left_out_of_aim_and_eps_inf(tmp_path):
    import run_aim
    priv = pd.DataFrame({a: [SCHEMA[a][0]] * 4 for a in ATTRS})
    priv["word_count"] = [10, 120, 300, 900]
    priv["label_ok"] = [True, False, True, True]
    df, dropped = run_aim.aim_input(priv)
    assert dropped == 1 and len(df) == 3 and df["word_count"].tolist() == [50, 300, 650]
    m = tmp_path / "MAPLE" / "pmc"
    m.mkdir(parents=True)
    priv.assign(text="t").to_csv(m / "pmc_train_metadata.csv", index=False)
    assert len(pe_data.load_aim(tmp_path / "MAPLE", "inf")) == 3      # eps inf samples labelled rows only
    assert len(pe_data.load_private(tmp_path / "MAPLE")) == 4         # every private text still votes


def test_aim_domains():
    import run_aim
    vals = run_aim.domain_values()
    assert vals["clinical_focus"][-1] == "Other" and "Other" not in SCHEMA["clinical_focus"]
    assert vals["medical_specialty"] == SCHEMA["medical_specialty"]           # fallback already an option
    assert vals["word_count"][0] == 50 and vals["word_count"][-1] == 650 and len(vals["word_count"]) == 13
    assert run_aim.wc_bins([3, 74, 76, 640, 5000]).tolist() == [50, 50, 100, 650, 650]
    # every cleaned label is in its domain
    raw = pd.DataFrame({a: ["nonsense", SCHEMA[a][-1]] for a in ATTRS})
    clean = clean_labels(raw, ATTRS)
    assert all(set(clean[a]) <= set(vals[a]) for a in ATTRS)
    assert privacy.aim_rho(4.0, 240294) == pytest.approx(0.1 * privacy.total_rho(4.0, 240294))


def test_round0_metadata_not_class_conditional(tmp_path, monkeypatch):
    """gen_round0 samples PMC round-0 metadata as bioRxiv: one label id, num_syn * (L + 1) rows."""
    import gen_round0
    m = fake_maple(tmp_path)
    aim = pd.DataFrame({a: [SCHEMA[a][i % len(SCHEMA[a])] for i in range(9)] for a in ATTRS})
    aim["word_count"] = 300.0
    aim.to_csv(m / "pmc" / "pmc_train_metadata_aim_eps4.0_(1,9).csv", index=False)
    (m / "pmc" / "MAPLE" / "util.py").write_text(
        "import pandas as pd\n"
        "def sample_metadata_for_randomapi(df_trn, target_ids, num_sample_per_id, PE_L_random):\n"
        "    n = PE_L_random * num_sample_per_id[target_ids[0]]\n"
        "    return df_trn.sample(n=n, replace=True, random_state=0).reset_index(drop=True)\n")
    monkeypatch.delitem(sys.modules, "util", raising=False)
    monkeypatch.syspath_prepend(str(m / "pmc" / "MAPLE"))
    meta = gen_round0.round0_metadata(m, "4.0", num_syn=4, L_random=6)
    assert len(meta) == 28 and set(meta[pe_data.LABEL_ID]) == {0}
    assert list(meta.columns) == [pe_data.LABEL_ID] + pe_data.METADATA
