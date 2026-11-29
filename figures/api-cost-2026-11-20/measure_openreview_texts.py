import os, sys, glob, json, hashlib
import pandas as pd
root = os.path.expanduser('~/mnt/PE-metadata/results/nano5-2026-11-20-openreview')
sel = sys.argv[1]  # eps tag or 'augpe'
out = os.path.expanduser(f'~/scratch/or_{sel}.json')
rows = []
if sel == 'augpe':
    runs = [(('4.0','augpe',os.path.basename(p)), p) for p in sorted(glob.glob(root+'/augpe/eps4.0/seed*'))]
else:
    runs = []
    for arm in sorted(os.listdir(f'{root}/quota_sweep/eps{sel}')):
        p = f'{root}/quota_sweep/eps{sel}/{arm}'
        if not os.path.isdir(p): continue
        for r in sorted(os.listdir(p)):
            if os.path.isfile(f'{p}/{r}/metrics.jsonl'):
                runs.append(((sel, arm, r), f'{p}/{r}'))
ev = None
for (eps, arm, run), p in runs:
    files = sorted(glob.glob(p+'/round_*.csv'), key=lambda f: int(f.split('_')[-1][:-4]))
    for f in files:
        rd = int(f.split('_')[-1][:-4])
        d = pd.read_csv(f)
        t = d['text'].astype(str)
        evc = [c for c in d.columns if c.startswith('eval_') and c != 'eval_word_count']
        outlen = None
        if evc:
            js = d[evc].astype(str).apply(lambda r: json.dumps({c[5:]: v for c, v in r.items()}, indent=2), axis=1)
            outlen = float(js.str.len().mean())
        hs = [hashlib.md5(x.encode()).hexdigest()[:12] for x in t]
        rows.append(dict(eps=eps, arm=arm, run=run, round=rd, last=(f == files[-1]), n=len(d),
                         chars=int(t.str.len().sum()), words=int(t.str.split().str.len().sum()),
                         out_chars_mean=outlen, hashes=hs if (rd == 0 or f == files[-1]) else None))
json.dump(rows, open(out, 'w'))
print(sel, len(runs), 'runs', len(rows), 'files')
