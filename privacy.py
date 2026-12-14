"""zCDP accounting as MAPLE does it (MAPLE repo, aim/accounting.py, adapted from
https://github.com/IBM/discrete-gaussian-differential-privacy/; Canonne, Kamath, Steinke 2020, Sec. 2.3).

MAPLE splits the total budget in zCDP: the (eps, delta = 1/n) target is turned into rho, AIM gets 0.1 rho
(the "(1,9)" in its AIM file names) and the PE votes 0.9 rho. A Gaussian vote with noise multiplier sigma costs
1 / (2 sigma^2), and MAPLE's PE votes T + 1 times (rounds 0..T), so sigma = sqrt((T + 1) / (2 rho_PE)).
pe_noise() reproduces MAPLE's shipped noise multipliers: bioRxiv (n = 28,846), OpenReview (n = 8,396) and PMC
(n = 240,294); tests/pmc_cases.py checks the PMC ones.
"""
import math

AIM_SHARE = 0.1
PE_SHARE = 0.9


def zcdp_delta(rho, eps):
    """Smallest delta such that rho-zCDP implies (eps, delta)-DP."""
    assert rho >= 0 and eps >= 0
    if rho == 0:
        return 0.0
    amin, amax = 1.01, (eps + 1) / (2 * rho) + 2
    alpha = math.nan
    while amax - amin > 1e-10:
        alpha = (amin + amax) / 2
        derivative = (2 * alpha - 1) * rho - eps + math.log1p(-1.0 / alpha)
        if derivative < 0:
            amin = alpha
        else:
            amax = alpha
    delta = math.exp((alpha - 1) * (alpha * rho - eps) + alpha * math.log1p(-1 / alpha)) / (alpha - 1.0)
    return min(delta, 1.0)


def zcdp_rho(eps, delta):
    """Largest rho such that rho-zCDP implies (eps, delta)-DP."""
    assert eps >= 0 and delta > 0
    if delta >= 1:
        return 0.0
    lo, hi = 0.0, eps + 1
    while hi - lo > 1e-10:
        rho = (lo + hi) / 2
        if zcdp_delta(rho, eps) <= delta:
            lo = rho
        else:
            hi = rho
    return lo


def total_rho(eps, n):
    """The zCDP budget of an (eps, delta = 1/n) target, n = private set size (MAPLE's delta)."""
    return zcdp_rho(float(eps), 1.0 / n)


def aim_rho(eps, n, share=AIM_SHARE):
    """rho given to AIM (MAPLE: 0.1 of the total)."""
    return share * total_rho(eps, n)


def pe_noise(eps, n, votes, share=PE_SHARE):
    """Noise multiplier of each of `votes` Gaussian votes that together spend share * rho (MAPLE: 0.9, votes = T + 1)."""
    return math.sqrt(votes / (2 * share * total_rho(eps, n)))
