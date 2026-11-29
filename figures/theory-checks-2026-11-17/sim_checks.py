"""Numerical checks for the simple drift theory (2026-11-17). Writes sim_checks.csv next to this file.

A. Drift bound (Prop. 2) and its tight case, random instances.
B. Blind attribute (Prop. 1): finite population, top-K on noisy scores that ignore the attribute.
C. MAPLE remark: lineages keep a requested label; blind selection; limit = sum_l Phat(l) mu_l.
D. Remark on g: vote-proportional selection is one EM step; Jacobian at p is I - C; binary g = TPR + TNR - 1.
E. 1-NN votes in a finite pool (Gaussian classes): vote share vs the EM formula; top-K vs proportional.
"""
from pathlib import Path
import numpy as np

rng = np.random.default_rng(0)
tv = lambda a, b: 0.5 * np.abs(a - b).sum()
dob = lambda M: max(tv(M[i], M[j]) for i in range(len(M)) for j in range(len(M)))
rows = []
def rec(check, quantity, value, note=""):
    rows.append((check, quantity, float(value), note)); print(f"{check:3s} {quantity:58s} {value: .5f}  {note}")

def stationary(M):
    w, v = np.linalg.eig(M.T); x = np.real(v[:, np.argmax(np.real(w))]); return x / x.sum()

# ---------------- A. drift bound ----------------
worst_gap, worst_tight = -1.0, 0.0
for _ in range(3000):
    m = rng.integers(2, 9); p, q0 = rng.dirichlet(np.ones(m)), rng.dirichlet(np.ones(m))
    g = rng.uniform(0, 1); M = rng.dirichlet(np.ones(m) * rng.uniform(0.2, 3), size=m)
    d, Delta = dob(M), tv(p @ M, p); kap = (1 - g) * d
    if kap > 0.999: continue
    s = g * p + (1 - g) * q0; e0 = tv(s, p); einf = (1 - g) * Delta / (1 - kap)
    for t in range(1, 60):
        s = g * p + (1 - g) * (s @ M)
        worst_gap = max(worst_gap, tv(s, p) - (kap ** t * e0 + (1 - kap ** t) * einf))
    rho, pi = rng.uniform(0, 0.99), rng.dirichlet(np.ones(m))
    M = rho * np.eye(m) + (1 - rho) * np.outer(np.ones(m), pi); s = g * p + (1 - g) * q0
    for t in range(4000): s = g * p + (1 - g) * (s @ M)
    form = (1 - g) * (1 - rho) / (1 - rho + rho * g) * tv(pi, p) if (1 - rho + rho * g) > 0 else 0
    bound = (1 - g) * tv(p @ M, p) / (1 - (1 - g) * dob(M))
    worst_tight = max(worst_tight, abs(tv(s, p) - form), abs(bound - form))
rec("A", "max over runs of (error - bound), should be <= 0", worst_gap, "3000 random (p, q0, g, M), 59 rounds")
rec("A", "tight case: max |limit error - formula|, |bound - formula|", worst_tight, "M = rho I + (1-rho) 1 pi")

# ---------------- B. blind attribute, finite population, top-K + noise ----------------
m, K, L, T = 6, 2000, 6, 12; N = K * (L + 1)
Mllm = rng.dirichlet(np.ones(m) * 0.6, size=m) * 0.35 + 0.65 * np.eye(m)      # LLM keeps the value 65% + noise
M = np.eye(m) / (L + 1) + L / (L + 1) * Mllm                                   # survivors stay in the pool
mu = stationary(M); q0 = rng.dirichlet(np.ones(m))
for sigma in [0.0, 2.58]:
    errs = []
    for rep in range(5):
        a = rng.choice(m, size=N, p=q0)
        for t in range(T + 1):
            score = rng.poisson(2.0, size=len(a)) * rng.lognormal(0, 1, size=len(a)) + rng.normal(0, sigma, size=len(a))
            sel = a[np.argsort(-score)[:K]]                                    # top-K, scores ignore the attribute
            s = np.bincount(sel, minlength=m) / K
            errs.append((t, tv(s, q0 @ np.linalg.matrix_power(M, t)), tv(s, mu)))
            kids = np.array([rng.choice(m, p=Mllm[u]) for u in np.repeat(sel, L)])
            a = np.concatenate([sel, kids])
    e = np.array(errs)
    rec("B", f"sigma={sigma}: mean TV(s_t, q0 M^t) over rounds", e[:, 1].mean(), f"sqrt(m/K)/2 = {0.5*np.sqrt(m/K):.4f}")
    rec("B", f"sigma={sigma}: TV(s_T, mu) at T={T}", e[e[:, 0] == T, 2].mean(), f"TV(q0, mu) = {tv(q0, mu):.4f}")
rec("B", "Dobrushin delta(M)", dob(M), "rate of approach to mu")

# ---------------- C. MAPLE: lineages keep the requested label ----------------
m = 5; Phat = rng.dirichlet(np.ones(m))
Ml = [0.5 * np.eye(m) + 0.5 * (0.6 * np.eye(m)[l] + 0.4 * rng.dirichlet(np.ones(m))) for l in range(m)]  # per requested label l
Ml = [np.eye(m) / (L + 1) + L / (L + 1) * (x if x.ndim == 2 else np.tile(x, (m, 1))) for x in Ml]
pred = sum(Phat[l] * stationary(Ml[l]) for l in range(m))
out = {4: [], 9: [], 40: []}
for rep in range(4):
    lab = rng.choice(m, size=N, p=Phat); val = lab.copy()                      # round 0: perfect compliance
    for t in range(1, 41):
        idx = rng.choice(len(lab), size=K, replace=False)                      # blind selection
        lab_s, val_s = lab[idx], val[idx]
        kl = np.repeat(lab_s, L); kv = np.repeat(val_s, L)
        kids = np.array([rng.choice(m, p=(Ml[l][u] - np.eye(m)[u] / (L + 1)) * (L + 1) / L) for l, u in zip(kl, kv)])
        lab, val = np.concatenate([lab_s, kl]), np.concatenate([val_s, kids])
        if t in out:
            lm = np.bincount(lab, minlength=m) / len(lab); vm = np.bincount(val, minlength=m) / len(val)
            exact = sum(Phat[l] * (np.eye(m)[l] @ np.linalg.matrix_power(Ml[l], t)) for l in range(m))
            out[t].append((tv(vm, exact), tv(vm, pred), tv(lm, Phat)))
for t, v in out.items():
    v = np.mean(v, 0)
    rec("C", f"round {t}: TV(value marginal, sum_l Phat(l) e_l M_l^t)", v[0], "finite-time prediction")
    rec("C", f"round {t}: TV(value marginal, sum_l Phat(l) mu_l)", v[1], f"limit; TV(Phat, limit) = {tv(Phat, pred):.4f}")
    rec("C", f"round {t}: TV(label marginal, Phat)", v[2], f"sampling noise, sqrt(m/K)/2 = {0.5*np.sqrt(m/K):.4f} per round")

# ---------------- D. EM step and its Jacobian (exact, discrete embedding space) ----------------
def em(q, P, F): post = q[:, None] * F; post = post / post.sum(0); return post @ P
worst_fp, worst_jac, worst_rate, worst_bin, worst_spec = 0, 0, 0, 0, 0
for _ in range(300):
    m, Z = rng.integers(2, 7), 60
    F = rng.dirichlet(np.ones(Z) * rng.uniform(0.05, 1.0), size=m)             # F[v, z] = f_v(z)
    p = rng.dirichlet(np.ones(m) * 3); P = p @ F
    worst_fp = max(worst_fp, tv(em(p, P, F), p))
    C = np.array([[(F[u] * p[v] * F[v] / P).sum() for v in range(m)] for u in range(m)])
    d = rng.normal(size=m); d -= d.mean(); d *= 1e-5 / np.abs(d).sum()
    worst_jac = max(worst_jac, np.abs((em(p + d, P, F) - p) - d @ (np.eye(m) - C)).sum() / np.abs(d).sum())
    w, V = np.linalg.eig(C.T); w = np.real(w); order = np.argsort(w); lam = w[order]   # left eigenvectors of C
    worst_spec = max(worst_spec, -lam[0], abs(lam[-1] - 1))                    # eigenvalues in [0, 1], top one = 1
    d = np.real(V[:, order[0]]); d *= 1e-6 / np.abs(d).sum()                   # slowest direction (sums to zero)
    worst_rate = max(worst_rate, abs(tv(em(p + d, P, F), p) / tv(p + d, p) - (1 - lam[0])))
    if m == 2: worst_bin = max(worst_bin, abs(lam[0] - (C[0, 0] + C[1, 1] - 1)))
rec("D", "p is a fixed point of the EM step: max TV(EM(p), p)", worst_fp, "300 random instances")
rec("D", "Jacobian at p vs (I - C): max relative error", worst_jac, "finite difference")
rec("D", "eigenvalues of C outside [0, 1] or top one != 1: max violation", worst_spec, "")
rec("D", "one-step shrink along the slowest direction vs 1 - lambda_min(C)", worst_rate, "max abs diff")
rec("D", "binary: |lambda_min(C) - (TPR + TNR - 1)|", worst_bin, "")

# ---------------- E. 1-NN votes in a finite pool ----------------
def nn_votes(Xp, Xc, batch=2000):
    out = []; cn = (Xc * Xc).sum(1)
    for i in range(0, len(Xp), batch): out.append((cn[None] - 2 * Xp[i:i + batch] @ Xc.T).argmin(1))
    return np.bincount(np.concatenate(out), minlength=len(Xc)).astype(float)
for d_emb, sep in [(2, 1.5), (2, 0.0), (16, 1.5)]:
    m, n, N, K = 4, 8000, 4000, 4000 // 7
    centers = rng.normal(size=(m, d_emb)) * sep
    p = np.array([0.4, 0.3, 0.2, 0.1]); q = np.array([0.1, 0.2, 0.3, 0.4])
    res = {k: [] for k in ["vote", "top0", "topn", "prop_pred"]}
    for rep in range(4):
        ap, ac = rng.choice(m, n, p=p), rng.choice(m, N, p=q)
        Xp, Xc = centers[ap] + rng.normal(size=(n, d_emb)), centers[ac] + rng.normal(size=(N, d_emb))
        V = nn_votes(Xp, Xc)
        lik = np.exp(-0.5 * ((Xp[:, None, :] - centers[None]) ** 2).sum(-1)); post = q * lik; post /= post.sum(1, keepdims=True)
        res["prop_pred"].append(post.mean(0)); res["vote"].append(np.bincount(ac, weights=V, minlength=m) / n)
        for key, sg in [("top0", 0.0), ("topn", 2.58)]:
            sel = np.argsort(-(V + rng.normal(0, sg, N) + rng.uniform(0, 1e-6, N)))[:K]
            res[key].append(np.bincount(ac[sel], minlength=m) / K)
    r = {k: np.mean(v, 0) for k, v in res.items()}
    tag = f"d={d_emb}, sep={sep}"
    rec("E", f"{tag}: TV(vote share, EM formula)", tv(r["vote"], r["prop_pred"]), f"TV(q, p) = {tv(q, p):.2f}")
    for k, name in [("vote", "proportional"), ("top0", "top-K, sigma=0"), ("topn", "top-K, sigma=2.58")]:
        rec("E", f"{tag}: g = 1 - TV(s,p)/TV(q,p), {name}", 1 - tv(r[k], p) / tv(q, p), "")

import csv
with open(Path(__file__).resolve().parent / "sim_checks.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["check", "quantity", "value", "note"]); w.writerows(rows)
