import pandas as pd, numpy as np, sys
# usage: python tail_counts.py <results/nano5-2026-11-05> <out.csv>
# Tail classes per attribute = smallest classes (Qwen test labels) summing to <= 20% of real mass, each >= 10 test records.
# Counts = survivors (eval_ Qwen labels) in those classes, out of 2,000, mean over seeds. lambda = 0.
R = sys.argv[1]
test = pd.read_csv(f"{R}/../nano5-2026-11-16/test_ref_qwen.csv")
ATTRS = ['primary_research_area','model_organism','experimental_approach','dominant_data_type',
         'research_focus_scale','disease_mention','sample_size','research_goal','word_count']
def load(arm, seeds, rnd):
    out=[]
    for s in seeds:
        d = f"{R}/eps4.0/{arm}/lam0" + ("" if s==0 else f"_seed{s}")
        out.append(pd.read_csv(f"{d}/round_{rnd}.csv"))
    return out
rows=[]
for rnd, seeds_t5, seeds_ft in [(4,[0,1,2,3,4],[0,1]), (3,[0,1,2,3,4],[0,1,2,3,4])]:
    t5 = load('maple', seeds_t5, rnd); ft = load('maple-ft', seeds_ft, rnd)
    r0 = load('maple', seeds_t5, 0)
    print(f"\n=== round {rnd}: t5 seeds {seeds_t5}, ft seeds {seeds_ft}; counts out of 2000 survivors, mean over seeds ===")
    print(f"{'attribute':24s} {'#tail cls':>9s} {'real-share x2000':>16s} {'round0':>7s} {'t5':>7s} {'ft':>7s}   {'#cls<5 t5/ft':>12s}")
    for a in ATTRS:
        ref = test[f"ref_{a}"].astype(str)
        sh = ref.value_counts(normalize=True).sort_values()
        cnt = ref.value_counts()
        tail=[]; cum=0
        for c,p in sh.items():
            if cum + p > 0.20: break
            cum += p
            if cnt[c] >= 10: tail.append(c)
        if not tail: print(f"{a:24s}  (no tail class with >=10 test records)"); continue
        exp = 2000*sh[tail].sum()
        def tc(dfs):
            v=[dfs_i[f"eval_{a}"].astype(str).isin(tail).sum() for dfs_i in dfs]; return np.mean(v)
        def lowc(dfs):
            v=[sum((d[f"eval_{a}"].astype(str)==c).sum()<5 for c in tail) for d in dfs]; return np.mean(v)
        rows.append(dict(round=rnd, attribute=a, n_tail_classes=len(tail), tail_classes="|".join(tail), real_share=sh[tail].sum(), expected_count=exp, round0=tc(r0), t5=tc(t5), ft=tc(ft), n_tail_lt5_t5=lowc(t5), n_tail_lt5_ft=lowc(ft), t5_seeds=len(seeds_t5), ft_seeds=len(seeds_ft)))
        print(f"{a:24s} {len(tail):9d} {exp:16.0f} {tc(r0):7.0f} {tc(t5):7.0f} {tc(ft):7.0f}   {lowc(t5):5.1f}/{lowc(ft):.1f}")

pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
