"""Full Claude relabel scripts with stub module / conda / python / ssh / caffeinate: the compute-node job
(annotator_check/nano5_claude_full.sbatch: export / analyze argv, pilot labels, label files, refusals) and the Mac
script (annotator_check/mac_claude_full.sh: pull / push through one ssh each, batch state never overwritten on the
Mac, annotate_claude.py argv per dataset and tag, caffeinate for submit)."""
import os
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
STUB = "#!/usr/bin/env bash\n"


def stubs(tmp):
    b = tmp / "bin"
    b.mkdir(exist_ok=True)
    log = tmp / "calls.log"
    log.write_text("")
    files = {
        "python": STUB + f'echo "PY DS=${{PE_DATASET:-}} KEY=${{ANTHROPIC_API_KEY:+set}} $*" >> {log}\n',
        "module": STUB, "conda": STUB,
        "ssh": STUB + f'echo "SSH $1" >> {log}; shift; exec bash -c "$*"\n',     # runs the "remote" command here
        "caffeinate": STUB + f'echo "CAFFEINATE $1" >> {log}; shift; exec "$@"\n',
    }
    for name, body in files.items():
        (b / name).write_text(body)
        (b / name).chmod(0o755)
    return b, log


def put(path, text="x"):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)


def lines(log, prefix):
    return [l for l in log.read_text().splitlines() if l.startswith(prefix)]


# ---------------------------------------------------------------- compute-node job

def job(tmp, *args, **env):
    b, log = stubs(tmp)
    e = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "NANO5_DATA": str(tmp / "work"), "USER": "tester",
         "SLURM_SUBMIT_DIR": str(REPO), "SLURM_JOB_ID": "42", "SLURM_CPUS_PER_TASK": "8"}
    e.pop("PE_DATASET", None); e.pop("TAG", None)
    e.update(env)
    r = subprocess.run(["bash", "annotator_check/nano5_claude_full.sbatch", *args], cwd=REPO, env=e,
                       capture_output=True, text=True)
    return r, lines(log, "PY")


def test_export_default_and_with_pilot(tmp_path):
    w = tmp_path / "work"
    r, py = job(tmp_path, "export")
    assert r.returncode == 0, r.stdout + r.stderr
    (c,) = py
    assert f"annotator_check/claude_full.py export --data {w} --out {w}/claude_full --rounds first_last" in c
    assert "--skip_labelled" not in c and "DS=biorxiv" in c

    put(w / "annotator_pilot/eps4.0/sample_claude.csv")
    r, py = job(tmp_path, "export", "--eps", "4.0", "--families", "maple", "augpe*", TAG="middle",
                PE_DATASET="openreview")
    assert r.returncode == 0, r.stdout + r.stderr
    (c,) = py
    assert f"--rounds middle --skip_labelled {w}/annotator_pilot/eps4.0/sample_claude.csv --eps 4.0 --families maple augpe*" in c
    assert "DS=openreview" in c


def test_analyze_reads_every_label_csv_and_the_pilot(tmp_path):
    w = tmp_path / "work"
    for f in ["claude_first_last.csv", "claude_first_last.csv.jsonl", "claude_first_last.csv.batches.json",
              "claude_middle.csv", "texts_first_last.csv"]:
        put(w / "claude_full" / f)
    put(w / "annotator_pilot/eps4.0/sample_claude.csv")
    r, py = job(tmp_path, "analyze")
    assert r.returncode == 0, r.stdout + r.stderr
    (c,) = py
    labels = c.split("--labels ")[1].split()
    assert labels == [f"{w}/claude_full/claude_first_last.csv", f"{w}/claude_full/claude_middle.csv",
                      f"{w}/annotator_pilot/eps4.0/sample_claude.csv"]


def test_job_refusals(tmp_path):
    r, py = job(tmp_path, "analyze")                       # no labels pushed yet
    assert r.returncode == 1 and "push the labels" in r.stderr and not py
    for args, env in [((), {}), (("count",), {}), (("export",), {"TAG": "first"})]:
        r, py = job(tmp_path, *args, **env)
        assert r.returncode == 2 and not py, (args, r.stderr)


# ---------------------------------------------------------------- Mac script

def mac(tmp, *args, key=True, stdin=None, **env):
    b, log = stubs(tmp)
    e = {**os.environ, "PATH": f"{b}:{os.environ['PATH']}", "NANO5": "me@nano5", "NANO5_WORK": str(tmp / "remote"),
         "LOCAL": str(tmp / "local"), "PYTHON": "python"}
    for k in ("PE_DATASET", "TAG", "ANTHROPIC_API_KEY"):
        e.pop(k, None)
    if key:
        e["ANTHROPIC_API_KEY"] = "sk-test"
    e.update(env)
    r = subprocess.run(["bash", str(REPO / "annotator_check/mac_claude_full.sh"), *args], cwd=tmp, env=e,
                       capture_output=True, text=True, input=stdin)
    return r, log


def test_pull_copies_texts_prompt_and_missing_state_only(tmp_path):
    rem, loc = tmp_path / "remote", tmp_path / "local"
    put(rem / "PE-metadata/claude_full/texts_first_last.csv", "texts")
    put(rem / "PE-metadata/MAPLE/biorxiv/utility_eval/extract_metadata.py", "prompt")
    put(rem / "PE-metadata/claude_full/claude_first_last.csv.batches.json", "nano5 batches")
    put(rem / "PE-metadata/claude_full/claude_first_last.csv.jsonl", "nano5 cache")
    put(loc / "PE-metadata/claude_full/claude_first_last.csv.jsonl", "mac cache")      # the Mac's live copy
    r, log = mac(tmp_path, "biorxiv", "pull")
    assert r.returncode == 0, r.stdout + r.stderr
    assert lines(log, "SSH") == ["SSH me@nano5"]                                        # one login
    d = loc / "PE-metadata/claude_full"
    assert (d / "texts_first_last.csv").read_text() == "texts"
    assert (loc / "PE-metadata/MAPLE/biorxiv/utility_eval/extract_metadata.py").read_text() == "prompt"
    assert (d / "claude_first_last.csv.batches.json").read_text() == "nano5 batches"    # missing on the Mac: copied
    assert (d / "claude_first_last.csv.jsonl").read_text() == "mac cache"               # never overwritten
    assert "kept the Mac's" in r.stdout


def test_pull_without_export_and_api_without_pull(tmp_path):
    (tmp_path / "remote").mkdir()
    r, _ = mac(tmp_path, "openreview", "pull")
    assert r.returncode == 1 and "run the export job first" in r.stderr
    r, log = mac(tmp_path, "biorxiv", "count")
    assert r.returncode == 1 and "run pull first" in r.stderr and not lines(log, "PY")


def test_api_commands_argv_per_dataset_and_tag(tmp_path):
    loc = tmp_path / "local"
    put(loc / "PE-metadata/claude_full/texts_first_last.csv")
    put(loc / "PE-openreview/claude_full/texts_middle.csv")
    r, log = mac(tmp_path, "biorxiv", "count", "--limit", "50")
    assert r.returncode == 0, r.stdout + r.stderr
    (c,) = lines(log, "PY")
    d = loc / "PE-metadata/claude_full"
    assert c == (f"PY DS= KEY=set annotate_claude.py count --csv {d}/texts_first_last.csv --out {d}/claude_first_last.csv "
                 f"--maple_dir {loc}/PE-metadata/MAPLE --limit 50")
    assert not lines(log, "CAFFEINATE")

    r, log = mac(tmp_path, "openreview", "submit", "--loop", "30", TAG="middle")
    assert r.returncode == 0, r.stdout + r.stderr
    (c,) = lines(log, "PY")
    d = loc / "PE-openreview/claude_full"
    assert c == (f"PY DS=openreview KEY=set annotate_claude.py submit --csv {d}/texts_middle.csv "
                 f"--out {d}/claude_middle.csv --loop 30")
    assert lines(log, "CAFFEINATE") == ["CAFFEINATE -i"]

    r, log = mac(tmp_path, "openreview", "status", key=False, stdin="sk-typed\n", TAG="all")   # no texts needed
    assert r.returncode == 0, r.stdout + r.stderr
    (c,) = lines(log, "PY")
    assert "KEY=set annotate_claude.py status" in c and "claude_all.csv" in c

    r, log = mac(tmp_path, "biorxiv", "adopt", "--batch", "msgbatch_x", TAG="middle")   # no texts needed either
    assert r.returncode == 0, r.stdout + r.stderr
    (c,) = lines(log, "PY")
    assert "annotate_claude.py adopt --csv" in c and c.endswith("--batch msgbatch_x")
    assert not lines(log, "CAFFEINATE")


def test_push_sends_labels_and_state_in_one_login(tmp_path):
    rem, loc = tmp_path / "remote", tmp_path / "local"
    rem.mkdir()
    r, log = mac(tmp_path, "biorxiv", "push")
    assert r.returncode == 1 and "run fetch first" in r.stderr and not lines(log, "SSH")
    d = loc / "PE-metadata/claude_full"
    put(d / "claude_first_last.csv", "labels")
    put(d / "claude_first_last.csv.batches.json", "batches")
    put(rem / "PE-metadata/claude_full/claude_first_last.csv", "old")
    r, log = mac(tmp_path, "biorxiv", "push")
    assert r.returncode == 0, r.stdout + r.stderr
    assert lines(log, "SSH") == ["SSH me@nano5"]
    e = rem / "PE-metadata/claude_full"
    assert (e / "claude_first_last.csv").read_text() == "labels"
    assert (e / "claude_first_last.csv.batches.json").read_text() == "batches"
    assert not (e / "claude_first_last.csv.jsonl").exists()
    assert "PE_DATASET=biorxiv sbatch annotator_check/nano5_claude_full.sbatch analyze" in r.stdout


def test_mac_usage_errors(tmp_path):
    for args, env in [(("biorxiv",), {}), (("gemini", "pull"), {}), (("biorxiv", "sync"), {}),
                      (("biorxiv", "pull"), {"TAG": "mid"})]:
        r, log = mac(tmp_path, *args, **env)
        assert r.returncode == 2 and not lines(log, "SSH") and not lines(log, "PY"), (args, r.stderr)
