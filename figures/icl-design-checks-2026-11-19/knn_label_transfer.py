import pandas as pd, numpy as np, re, sys, collections
# usage (repo root): python figures/icl-design-checks-2026-11-19/knn_label_transfer.py results/nano5-2026-11-05 figures/icl-design-checks-2026-11-19
# Zero-LLM proxy for the retrieval-ICL regime: label each real test text by the majority label of its k = 8 nearest
# synthetic texts (TF-IDF cosine; vocabulary and IDF fitted on the real test texts only, so they are the same for every arm).
# Label source "reannotated": synthetic label = Qwen label of the text (eval_), truth = Qwen label of the test text (ref_).
# Label source "inherited":   synthetic label = AIM metadata of the prompt (unprefixed), truth = MAPLE's Gemini label of the test text.
# Reference "real": the other half of the real test set as the corpus (1,000 texts; 2 folds). Synthetic corpora are
# subsampled to 1,000 for the same queries (size-matched) and also used in full (2,000) for all queries.
R = sys.argv[1]; OUT = sys.argv[2]; K = 8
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
Q = vec(test["text"]); print("vocab", len(vocab), flush=True)
def tail_of(labels):
    sh = labels.value_counts(normalize=True).sort_values(); cnt = labels.value_counts()
    tail=[]; cum=0
    for c,p in sh.items():
        if cum + p > 0.20: break
        cum += p
        if cnt[c] >= 10: tail.append(c)
    return tail
TRUTH = {'reannotated': {a: test[f"ref_{a}"].astype(str) for a in ATTRS}, 'inherited': {a: test[a].astype(str) for a in ATTRS}}
TAIL = {s: {a: tail_of(TRUTH[s][a]) for a in ATTRS} for s in TRUTH}
def predict(S, lab):  # S: sims (nq, nc); lab: array of corpus labels
    idx = np.argpartition(-S, K-1, axis=1)[:, :K]
    out=[]
    for i in range(S.shape[0]):
        w = collections.defaultdict(float)
        for j in idx[i]: w[lab[j]] += 1 + 1e-3*S[i,j]   # majority vote, similarity breaks ties
        out.append(max(w, key=w.get))
    return np.array(out)
def score(pred, qi, src, a):
    y = TRUTH[src][a].to_numpy()[qi]; tail = TAIL[src][a]; it = np.isin(y, tail); ok = pred == y
    return dict(acc=ok.mean(), tail_recall=ok[it].mean(), head_recall=ok[~it].mean(), n_tail_queries=int(it.sum()),
                pred_tail_share=np.isin(pred, tail).mean(), true_tail_share=it.mean())
rng = np.random.default_rng(0); perm = rng.permutation(len(test)); folds = [perm[:1000], perm[1000:]]
rows=[]
# real reference: other fold as corpus
for f in (0,1):
    qi, ci = folds[f], folds[1-f]; S = Q[qi] @ Q[ci].T
    for src in TRUTH:
        for a in ATTRS:
            lab = TRUTH[src][a].to_numpy()[ci]
            rows.append(dict(set='real', round=-1, seed=f, size=1000, source=src, attribute=a, **score(predict(S, lab), qi, src, a)))
SETS = [('t5','maple',r) for r in (0,3)] + [('ft','maple-ft',r) for r in (0,3)]
for name, arm, rnd in SETS:
    for s in range(5):
        d = pd.read_csv(f"{R}/eps4.0/{arm}/lam0" + ("" if s==0 else f"_seed{s}") + f"/round_{rnd}.csv")
        C = vec(d["text"]); Sfull = Q @ C.T
        labs = {'reannotated': {a: d[f"eval_{a}"].astype(str).to_numpy() for a in ATTRS}, 'inherited': {a: d[a].astype(str).to_numpy() for a in ATTRS}}
        sub = np.random.default_rng(100+s).permutation(len(d))[:1000]
        for src in TRUTH:
            for a in ATTRS:
                allq = np.arange(len(test))
                rows.append(dict(set=name, round=rnd, seed=s, size=2000, source=src, attribute=a, **score(predict(Sfull, labs[src][a]), allq, src, a)))
                r1 = [score(predict(Sfull[np.ix_(folds[f], sub)], labs[src][a][sub]), folds[f], src, a) for f in (0,1)]
                rows.append(dict(set=name, round=rnd, seed=s, size=1000, source=src, attribute=a, **pd.DataFrame(r1).mean().to_dict()))
        print(name, rnd, s, flush=True)
D = pd.DataFrame(rows); D.to_csv(f"{OUT}/knn_label_transfer_runs.csv", index=False)
G = D.groupby(['source','size','set','round','attribute'], sort=False)[['acc','tail_recall','head_recall','pred_tail_share','true_tail_share']].agg(['mean','std'])
G.columns = ['_'.join(c) for c in G.columns]; G = G.reset_index(); G.to_csv(f"{OUT}/knn_label_transfer_summary.csv", index=False)
print("\nMean over 8 attributes; per-run values averaged over attributes first, then mean and sd over seeds/folds")
P = D.groupby(['source','size','set','round','seed'], sort=False)[['acc','tail_recall','head_recall','pred_tail_share','true_tail_share']].mean().reset_index()
print(P.groupby(['source','size','set','round'], sort=False)[['acc','tail_recall','head_recall','pred_tail_share','true_tail_share']].agg(['mean','std']).round(3).to_string())
