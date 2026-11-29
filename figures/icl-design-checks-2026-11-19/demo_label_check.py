import pandas as pd, numpy as np, sys
# usage (repo root): python figures/icl-design-checks-2026-11-19/demo_label_check.py results/nano5-2026-11-05 figures/icl-design-checks-2026-11-19
# Question: if ICL demonstrations are taken from a synthetic set with their inherited labels
# (AIM metadata of the generation prompt = unprefixed columns), how often does the label fit the text?
# "Fits" = equals the Qwen label of the text (eval_ columns).
# Reference row "real test": Gemini label (MAPLE's test metadata, unprefixed) vs Qwen label (ref_) on the 2,000 real
# test texts = how much two annotators disagree on real text with no generation step at all.
# Tail classes per attribute: as in figures/tail-counts-2026-11-18/tail_counts.py
# (smallest classes of the real test set by Qwen label, summing to <= 20% of the mass, each >= 10 test records).
R = sys.argv[1]; OUT = sys.argv[2]
test = pd.read_csv(f"{R}/../nano5-2026-11-16/test_ref_qwen.csv")
ATTRS = ['primary_research_area','model_organism','experimental_approach','dominant_data_type',
         'research_focus_scale','disease_mention','sample_size','research_goal','word_count']
def norm(s, a):
    if a == 'word_count':
        return pd.to_numeric(s, errors='coerce').round().astype('Int64').astype(str)
    return s.astype(str)
def load(arm, seeds, rnd):
    return [pd.read_csv(f"{R}/eps4.0/{arm}/lam0" + ("" if s==0 else f"_seed{s}") + f"/round_{rnd}.csv") for s in seeds]
def tail_of(a):
    ref = norm(test[f"ref_{a}"], a)
    sh = ref.value_counts(normalize=True).sort_values(); cnt = ref.value_counts()
    tail=[]; cum=0
    for c,p in sh.items():
        if cum + p > 0.20: break
        cum += p
        if cnt[c] >= 10: tail.append(c)
    return tail, list(sh.index)
def stats(inh, ev, tail):
    ok = (inh == ev); it = inh.isin(tail); et = ev.isin(tail)
    d = dict(agree_all=ok.mean(), n_label_tail=int(it.sum()), n_qwen_tail=int(et.sum()),
             prec_tail=ok[it].mean() if it.sum() else np.nan, prec_head=ok[~it].mean() if (~it).sum() else np.nan)
    for n in (4,8,16):
        d[f"tailcls_label_ge{n}"] = sum((inh==c).sum()>=n for c in tail)
        d[f"tailcls_qwen_ge{n}"]  = sum((ev==c).sum()>=n for c in tail)
        # tail classes with >= n rows whose label AND Qwen label are both c (clean demos available)
        d[f"tailcls_clean_ge{n}"] = sum(((inh==c)&(ev==c)).sum()>=n for c in tail)
    return d
rows=[]; cls_rows=[]
SETS = [('t5','maple',[0,1,2,3,4],r) for r in (0,1,2,3,4)] + [('ft','maple-ft',[0,1,2,3,4],r) for r in (0,1,2,3)] + [('ft','maple-ft',[0,1],4)]
for a in ATTRS:
    tail, classes = tail_of(a)
    s = stats(norm(test[a], a), norm(test[f"ref_{a}"], a), tail)
    rows.append(dict(set='real test (Gemini vs Qwen)', round=-1, n_seeds=1, attribute=a, n_tail_classes=len(tail), **s))
for name, arm, seeds, rnd in SETS:
    dfs = load(arm, seeds, rnd)
    for a in ATTRS:
        tail, classes = tail_of(a)
        per_seed=[]
        for si, d in zip(seeds, dfs):
            inh = norm(d[a], a); ev = norm(d[f"eval_{a}"], a)
            per_seed.append(stats(inh, ev, tail))
            for c in classes:
                m = inh==c
                cls_rows.append(dict(set=name, round=rnd, seed=si, attribute=a, cls=c, is_tail=c in tail,
                                     n_label=int(m.sum()), n_qwen=int((ev==c).sum()),
                                     precision=(inh[m]==ev[m]).mean() if m.sum() else np.nan))
        ps = pd.DataFrame(per_seed)
        r = dict(set=name, round=rnd, n_seeds=len(seeds), attribute=a, n_tail_classes=len(tail))
        r.update(ps.mean(numeric_only=True).to_dict()); r['prec_tail_sd'] = ps['prec_tail'].std(); r['agree_all_sd']=ps['agree_all'].std()
        rows.append(r)
S = pd.DataFrame(rows); C = pd.DataFrame(cls_rows)
S.to_csv(f"{OUT}/demo_label_check_summary.csv", index=False); C.to_csv(f"{OUT}/demo_label_check_per_class.csv", index=False)
CONTENT = [a for a in ATTRS if a != 'word_count']
print("Mean over the 8 content attributes (word_count excluded):")
print(f"{'set':28s} {'round':>5s} {'seeds':>5s} {'agree_all':>9s} {'prec_tail':>9s} {'prec_head':>9s}")
for (nm, rd), g in S[S.attribute.isin(CONTENT)].groupby(['set','round'], sort=False):
    print(f"{nm:28s} {rd:5d} {int(g.n_seeds.iloc[0]):5d} {g.agree_all.mean():9.3f} {g.prec_tail.mean():9.3f} {g.prec_head.mean():9.3f}")
print("\nPer attribute: tail precision (label = tail class -> Qwen label equal), real / t5 r0 / t5 r3 / ft r0 / ft r3 ; head precision same order")
def g(nm, rd, a, col): return S[(S.set==nm)&(S['round']==rd)&(S.attribute==a)][col].iloc[0]
for a in CONTENT:
    t = [g('real test (Gemini vs Qwen)',-1,a,'prec_tail'), g('t5',0,a,'prec_tail'), g('t5',3,a,'prec_tail'), g('ft',0,a,'prec_tail'), g('ft',3,a,'prec_tail')]
    h = [g('real test (Gemini vs Qwen)',-1,a,'prec_head'), g('t5',0,a,'prec_head'), g('t5',3,a,'prec_head'), g('ft',0,a,'prec_head'), g('ft',3,a,'prec_head')]
    sd = [g('t5',3,a,'prec_tail_sd'), g('ft',3,a,'prec_tail_sd')]
    print(f"{a:24s} tail " + " ".join(f"{x:.2f}" for x in t) + "   head " + " ".join(f"{x:.2f}" for x in h) + f"   sd(t5 r3, ft r3) {sd[0]:.2f} {sd[1]:.2f}")
print("\nTail classes that can supply 8 demos: by label / by Qwen label / clean (both), of n tail classes; t5 r3 then ft r3")
for a in CONTENT:
    print(f"{a:24s} n={int(g('t5',3,a,'n_tail_classes'))}  t5 {g('t5',3,a,'tailcls_label_ge8'):.1f}/{g('t5',3,a,'tailcls_qwen_ge8'):.1f}/{g('t5',3,a,'tailcls_clean_ge8'):.1f}   ft {g('ft',3,a,'tailcls_label_ge8'):.1f}/{g('ft',3,a,'tailcls_qwen_ge8'):.1f}/{g('ft',3,a,'tailcls_clean_ge8'):.1f}")
