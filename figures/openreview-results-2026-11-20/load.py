import json, re
from pathlib import Path
import numpy as np, pandas as pd
import os
ROOT = Path(os.environ.get("OR_RESULTS", "results/nano5-2026-11-20-openreview"))   # run from the repo root
ARM = {"maple": "t5", "maple-ft": "ft", "maple-ftt5": "ftt5", "qwen": "quota"}

def runs():
    rows = []
    for f in sorted(ROOT.glob("quota_sweep/eps*/*/lam*/metrics.jsonl")):
        d = f.parent
        eps = d.parent.parent.name[3:]; arm = ARM[d.parent.name]
        m = re.match(r"lam([0-9.]+)(?:_seed(\d+))?$", d.name)
        seed = int(m.group(2) or 0)
        yield eps, arm, seed, d
    for d in sorted(ROOT.glob("augpe/eps4.0/seed*")):
        yield "4.0", "augpe", int(d.name[4:]), d

def load():
    rows = []
    for eps, arm, seed, d in runs():
        extra = {}
        for g in d.glob("mauve_*.jsonl"):
            for l in g.read_text().splitlines():
                e = json.loads(l); extra.setdefault(e["round"], {}).update({k: v for k, v in e.items() if k.startswith("mauve_")})
        for l in (d / "metrics.jsonl").read_text().splitlines():
            r = json.loads(l); r.update(extra.get(r["round"], {}))
            rows.append({"eps": eps, "arm": arm, "seed": seed, **r})
    R = pd.DataFrame(rows).rename(columns={"mauve_gte-base-en-v1.5": "mauve_gte", "mauve": "mauve_t5"})
    return R
