import pandas as pd, numpy as np, sys
# usage (repo root): python figures/icl-design-checks-2026-11-19/knn_count_matched.py results/nano5-2026-11-05 figures/icl-design-checks-2026-11-19
# Count-matched version of knn_label_transfer.py (re-annotated labels, round 3, 5 PE seeds):
# for each attribute, both arms are subsampled to the same per-class counts n_c = min(n_c^t5, n_c^ft) (Qwen labels), 3 draws.
# Raw gap (full 2,000 survivors) minus matched gap = the part explained by class counts.
R = sys.argv[1]; OUT = sys.argv[2]
import re, collections
K = 8
test = pd.read_csv(f"{R}/../nano5-2026-11-16/test_ref_qwen.csv")
ATTRS = ['primary_research_area','model_organism','experimental_approach','dominant_data_type',
         'research_focus_scale','disease_mention','sample_size','research_goal']
tok = lambda s: re.findall(r"[a-z][a-z0-9\-]+", str(s).lower())
docs = [tok(t) for t in test["text"]]
df = collections.Counter(w for d in docs for w in set(d))
vocab = {w:i for i,w in enumerate(sorted(w for w,c in df.items() if 2 <= c <= 0.5*len(docs)))}
idf = np.array([np.log((1+len(docs))/(1+df[w]))+1 for w in vocab], dtype=np.float32)
def vec(texts):
    X = np.zeros((len(texts), len(vocab)), dtype=np.float32)
    for i,t in enumerate(texts):
        c = collections.Counter(w for w in tok(t) if w in vocab)
        for w,n in c.items(): X[i, vocab[w]] = 1+np.log(n)
    X *= idf; X /= np.maximum(np.linalg.norm(X, axis=1, keepdims=True), 1e-9); return X
Q = vec(test["text"])
def tail_of(labels):
    sh = labels.value_counts(normalize=True).sort_values(); cnt = labels.value_counts()
    tail=[]; cum=0
    for c,p in sh.items():
        if cum + p > 0.20: break
        cum += p
        if cnt[c] >= 10: tail.append(c)
    return tail
def predict(S, lab):
    idx = np.argpartition(-S, K-1, axis=1)[:, :K]; out=[]
    for i in range(S.shape[0]):
        w = collections.defaultdict(float)
        for j in idx[i]: w[lab[j]] += 1 + 1e-3*S[i,j]
        out.append(max(w, key=w.get))
    return np.array(out)
rows=[]
for s in range(5):
    arms = {}
    for name, arm in (('t5','maple'),('ft','maple-ft')):
        d = pd.read_csv(f"{R}/eps4.0/{arm}/lam0" + ("" if s==0 else f"_seed{s}") + "/round_3.csv")
        arms[name] = (d, Q @ vec(d["text"]).T)
    for a in ATTRS:
        y = test[f"ref_{a}"].astype(str).to_numpy(); tail = tail_of(test[f"ref_{a}"].astype(str)); it = np.isin(y, tail)
        lab = {n: arms[n][0][f"eval_{a}"].astype(str).to_numpy() for n in arms}
        cnt = {n: pd.Series(lab[n]).value_counts() for n in arms}
        nc = {c: int(min(cnt['t5'].get(c,0), cnt['ft'].get(c,0))) for c in set(cnt['t5'].index)|set(cnt['ft'].index)}
        for n in arms:
            p = predict(arms[n][1], lab[n]); ok = p==y
            rows.append(dict(seed=s, attribute=a, arm=n, mode='raw', draw=0, corpus=len(lab[n]), acc=ok.mean(), tail_recall=ok[it].mean(), head_recall=ok[~it].mean(),
                             n_tail_corpus=int(np.isin(lab[n], tail).sum())))
            for dr in range(3):
                rng = np.random.default_rng(1000*s+dr)
                keep = np.concatenate([rng.permutation(np.where(lab[n]==c)[0])[:k] for c,k in nc.items() if k>0])
                p = predict(arms[n][1][:, keep], lab[n][keep]); ok = p==y
                rows.append(dict(seed=s, attribute=a, arm=n, mode='matched', draw=dr, corpus=len(keep), acc=ok.mean(), tail_recall=ok[it].mean(), head_recall=ok[~it].mean(),
                                 n_tail_corpus=int(np.isin(lab[n][keep], tail).sum())))
    print("seed", s, flush=True)
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/knn_count_matched_runs.csv", index=False)
M = D.groupby(['attribute','mode','arm','seed'], sort=False)[['acc','tail_recall','head_recall','corpus','n_tail_corpus']].mean().reset_index()
W = M.pivot_table(index=['attribute','mode','seed'], columns='arm', values=['acc','tail_recall','corpus','n_tail_corpus']).reset_index()
W.columns = ['_'.join([x for x in c if x]) for c in W.columns]
W['d_acc'] = W.acc_ft - W.acc_t5; W['d_tail'] = W.tail_recall_ft - W.tail_recall_t5
S = W.groupby(['attribute','mode'], sort=False).agg(acc_t5=('acc_t5','mean'), acc_ft=('acc_ft','mean'), d_acc=('d_acc','mean'), d_acc_sd=('d_acc','std'),
      tail_t5=('tail_recall_t5','mean'), tail_ft=('tail_recall_ft','mean'), d_tail=('d_tail','mean'), d_tail_sd=('d_tail','std'),
      corpus=('corpus_t5','mean'), n_tail_t5=('n_tail_corpus_t5','mean'), n_tail_ft=('n_tail_corpus_ft','mean')).reset_index()
S.to_csv(f"{OUT}/knn_count_matched_summary.csv", index=False)
pd.set_option('display.width',250); print(S.round(3).to_string(index=False))
A = W.groupby(['mode','seed'])[['acc_t5','acc_ft','d_acc','tail_recall_t5','tail_recall_ft','d_tail']].mean().groupby('mode').agg(['mean','std']).round(3)
print("\nMean over 8 attributes (paired by PE seed):"); print(A.to_string())
