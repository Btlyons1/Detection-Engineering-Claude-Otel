"""Statistics used by the Part 2 notebook.

Pure functions on numpy arrays and pandas Series. Nothing here reads data or has side
effects on import. The choices below respond to specific failure modes seen when the
earlier toolkit was applied to Claude Code telemetry:

* Most per-session features are zero-inflated, so the median absolute deviation is often 0.
  robust_scale() falls back to the mean absolute deviation (Iglewicz and Hoaglin) and says
  which one it used, and it doesn't silently switch to a different statistic.
* Per-account shares computed from a handful of events are noisy. wilson_interval() and
  shrunk_rate() carry that uncertainty instead of ranking raw proportions.
* Scanning many accounts and features for outliers produces false positives by volume alone.
  benjamini_hochberg() controls the false discovery rate across a scan.
* Extreme value fits are only meaningful for continuous, unbounded, heavy-tailed features.
  fit_gpd_tail() reports whether those conditions hold and refuses to fit otherwise.
"""

from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import stats

MAD_TO_SIGMA = 1.4826          # consistent estimator of sigma for normal data
MEANAD_TO_SIGMA = 1.2533141    # same, for the mean absolute deviation about the median


# --------------------------------------------------------------------------
# robust location and scale
# --------------------------------------------------------------------------

def mad(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.median(np.abs(x - np.median(x))))


def meanad(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.mean(np.abs(x - np.median(x))))


def robust_scale(x, side: Optional[str] = None) -> Tuple[float, Optional[float], str]:
    """(center, scale, method) for a reference sample.

    `side` restricts the deviations used for the scale to one side of the median ("upper" or
    "lower"). The two-sided MAD has a 50% breakdown point, but a cluster of outliers holding 20%
    of the sample on one side still inflates it and masks itself. When the anomaly is known to sit
    in one tail, taking the scale from the other side avoids that.

    scale is 1.4826 * MAD when the MAD is positive. When more than half the values equal the
    median the MAD is 0 and the scale falls back to 1.2533 * mean absolute deviation about the
    median. If that is also 0 (a constant sample) the scale is None and callers must treat the
    feature as having no usable baseline.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return float("nan"), None, "empty"
    center = float(np.median(x))
    dev = np.abs(x - center)
    if side == "upper":
        dev = dev[x > center]
    elif side == "lower":
        dev = dev[x < center]
    if len(dev) == 0:
        return center, None, "constant"
    m = float(np.median(dev))
    if m > 0:
        return center, MAD_TO_SIGMA * m, "mad"
    md = float(np.mean(dev))
    if md > 0:
        return center, MEANAD_TO_SIGMA * md, "meanad"
    return center, None, "constant"


def robust_z(x, ref=None, one_sided: bool = True, side: Optional[str] = None) -> np.ndarray:
    """Robust z-scores of x against a reference sample (default: x itself).

    one_sided=True returns signed scores so that only high values score high, and a low value of a
    non-negative feature is rarely the thing to alert on. Returns NaN where the reference has no
    usable scale.
    """
    x = np.asarray(x, dtype=float)
    center, scale, _ = robust_scale(x if ref is None else ref, side=side)
    if scale is None:
        return np.full_like(x, np.nan)
    z = (x - center) / scale
    return z if one_sided else np.abs(z)


def iqr_upper_fence(x, k: float = 1.5) -> float:
    q1, q3 = np.percentile(np.asarray(x, dtype=float), [25, 75])
    return float(q3 + k * (q3 - q1))


# --------------------------------------------------------------------------
# proportions and counts with small samples
# --------------------------------------------------------------------------

def wilson_interval(k, n, z: float = 1.96):
    """Wilson score interval for a binomial proportion. Vectorized, and n=0 gives (nan, nan)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        p = k / n
        denom = 1 + z * z / n
        centre = p + z * z / (2 * n)
        half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
        lo = np.clip((centre - half) / denom, 0.0, 1.0)
        hi = np.clip((centre + half) / denom, 0.0, 1.0)
    return np.where(n > 0, lo, np.nan), np.where(n > 0, hi, np.nan)


def beta_binomial_prior(k, n) -> Tuple[float, float]:
    """Method-of-moments Beta(a, b) prior for per-entity proportions k_i / n_i.

    Uses the between-entity variance in excess of binomial sampling noise. When that excess is
    not positive the entities look homogeneous and a very strong prior is returned.
    """
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    keep = n > 0
    k, n = k[keep], n[keep]
    p = k / n
    w = n / n.sum()
    mean = float(np.sum(w * p))
    var = float(np.sum(w * (p - mean) ** 2))
    noise = float(np.sum(w * mean * (1 - mean) / n))
    excess = var - noise
    if mean <= 0 or mean >= 1:
        return 0.5, 0.5
    if excess <= 1e-12:
        strength = 1e6
    else:
        strength = max(mean * (1 - mean) / excess - 1, 1e-3)
    return mean * strength, (1 - mean) * strength


def shrunk_rate(k, n, prior: Optional[Tuple[float, float]] = None) -> np.ndarray:
    """Empirical-Bayes posterior mean of per-entity proportions: noisy small-n entities are pulled
    toward the population rate, entities with many observations keep their own."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    a, b = prior if prior is not None else beta_binomial_prior(k, n)
    return (k + a) / (n + a + b)


def poisson_upper_tail(k, expected) -> np.ndarray:
    """P(X >= k) for X ~ Poisson(expected): how surprising is a count at least this large."""
    k = np.asarray(k, dtype=float)
    expected = np.maximum(np.asarray(expected, dtype=float), 1e-12)
    return stats.poisson.sf(k - 1, expected)


def benjamini_hochberg(p, q: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """(reject mask, adjusted p-values) controlling the false discovery rate at q."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / (np.arange(m) + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    adj = np.clip(adj, 0, 1)
    out = np.empty(m)
    out[order] = adj
    return out <= q, out


def odds_ratio(a: int, b: int, c: int, d: int) -> Dict[str, float]:
    """2x2 table [[a, b], [c, d]] with a = exposed events, b = exposed non-events, c = unexposed
    events, d = unexposed non-events. Woolf interval on the log scale, Fisher exact p-value
    (the Woolf interval is unreliable with small cells, so the exact p is reported alongside).
    The Haldane-Anscombe correction (+0.5 per cell) is applied only when a cell is zero."""
    exact_p = stats.fisher_exact([[a, b], [c, d]])[1]
    if min(a, b, c, d) == 0:
        a, b, c, d = (x + 0.5 for x in (a, b, c, d))
    log_or = np.log(a * d / (b * c))
    se = np.sqrt(1 / a + 1 / b + 1 / c + 1 / d)
    return {"or": float(np.exp(log_or)), "lo": float(np.exp(log_or - 1.96 * se)),
            "hi": float(np.exp(log_or + 1.96 * se)), "fisher_p": float(exact_p)}


def bootstrap_ci(values, stat: Callable = np.median, n_boot: int = 2000, alpha: float = 0.05,
                 seed: int = 0) -> Tuple[float, float]:
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    boots = [stat(rng.choice(values, size=len(values), replace=True)) for _ in range(n_boot)]
    return float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2))


# --------------------------------------------------------------------------
# concentration, distance between distributions, sequence surprise
# --------------------------------------------------------------------------

def gini(x) -> float:
    x = np.sort(np.asarray(x, dtype=float))
    if len(x) == 0 or x.sum() == 0:
        return 0.0
    n = len(x)
    return float((2 * np.sum((np.arange(1, n + 1)) * x) / (n * x.sum())) - (n + 1) / n)


def top_share(x, k: int) -> float:
    x = np.sort(np.asarray(x, dtype=float))[::-1]
    return float(x[:k].sum() / x.sum()) if x.sum() > 0 else 0.0


def head_size(x, share: float = 0.8) -> int:
    """Fewest entities that together hold `share` of the total."""
    x = np.sort(np.asarray(x, dtype=float))[::-1]
    return int(np.searchsorted(np.cumsum(x) / x.sum(), share) + 1)


def smoothed_distribution(counts: Sequence[float], alpha: float = 1.0) -> np.ndarray:
    c = np.asarray(counts, dtype=float) + alpha
    return c / c.sum()


def jensen_shannon(p, q, base: float = 2.0) -> float:
    """Jensen-Shannon divergence between two distributions over the same categories
    (0 for identical, 1 for disjoint when base=2). Symmetric and bounded, which makes
    scores comparable across accounts."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    p, q = p / p.sum(), q / q.sum()
    m = 0.5 * (p + q)
    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * np.log(a[mask] / b[mask])) / np.log(base))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def surprisal(ref_counts: Sequence[float], observed_index: int, alpha: float = 1.0) -> float:
    """-log2 P(observed | reference), with additive smoothing so unseen outcomes stay finite."""
    dist = smoothed_distribution(ref_counts, alpha)
    return float(-np.log2(dist[observed_index]))


# --------------------------------------------------------------------------
# change detection
# --------------------------------------------------------------------------

def cusum_upper(x, mu0: float, sigma: float, k: float = 0.5, h: float = 5.0) -> Dict:
    """One-sided CUSUM against a reference mean and scale taken from a baseline window.

    S_t = max(0, S_{t-1} + (x_t - mu0) / sigma - k); signal when S_t >= h. k is the slack in
    sigma units (half the shift worth detecting) and h the decision interval.
    """
    x = np.asarray(x, dtype=float)
    s = np.zeros(len(x))
    first = None
    for i, v in enumerate(x):
        prev = s[i - 1] if i else 0.0
        s[i] = max(0.0, prev + (v - mu0) / sigma - k)
        if first is None and s[i] >= h:
            first = i
    return {"series": s, "first_signal": first}


# --------------------------------------------------------------------------
# tails
# --------------------------------------------------------------------------

def fit_gpd_tail(x, quantile: float = 0.90, min_exceedances: int = 50) -> Dict:
    """Peaks-over-threshold fit of a generalized Pareto distribution, with the checks that
    decide whether the fit should be trusted.

    ok is False (and no quantile function is offered) when there are too few exceedances, when
    the exceedances are mostly ties (discrete or zero-inflated data break the continuity the
    model assumes), when the fitted shape is below -0.5 (a bounded tail where maximum
    likelihood is unreliable), or when a Kolmogorov-Smirnov check against the fit fails.
    """
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    u = float(np.quantile(x, quantile))
    exc = x[x > u] - u
    out = {"u": u, "n_total": len(x), "n_exceedances": len(exc), "ok": False, "reason": None}
    if len(exc) < min_exceedances:
        out["reason"] = f"only {len(exc)} exceedances (need {min_exceedances})"
        return out
    if len(np.unique(exc)) < 0.5 * len(exc):
        out["reason"] = "exceedances are mostly ties (discrete or zero-inflated feature)"
        return out
    xi, _, scale = stats.genpareto.fit(exc, floc=0)
    out.update(xi=float(xi), scale=float(scale))
    if xi < -0.5:
        out["reason"] = f"shape {xi:.2f} implies a bounded tail; extrapolation unreliable"
        return out
    ks_p = float(stats.kstest(exc, "genpareto", args=(xi, 0, scale)).pvalue)
    out["ks_p"] = ks_p
    if ks_p < 0.01:
        out["reason"] = f"Kolmogorov-Smirnov rejects the fit (p={ks_p:.3g})"
        return out
    out["ok"] = True
    return out


def gpd_quantile(fit: Dict, exceedance_rate: float) -> Optional[float]:
    """Value exceeded by `exceedance_rate` of the whole population, from a trusted fit."""
    if not fit.get("ok"):
        return None
    p_e = exceedance_rate * fit["n_total"] / fit["n_exceedances"]
    if not 0 < p_e < 1:
        return None
    return float(fit["u"] + stats.genpareto.isf(p_e, fit["xi"], loc=0, scale=fit["scale"]))


def exceedance_rate(x, threshold: float) -> float:
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    return float(np.mean(x > threshold)) if len(x) else float("nan")


# --------------------------------------------------------------------------
# outliers among entities (accounts, installs)
# --------------------------------------------------------------------------

def peer_null_rate(k, n, trim: float = 0.75) -> float:
    """Pooled rate among the entities at or below the `trim` quantile of the rates, with a
    Jeffreys pseudo-count. A null rate estimated this way is not pulled up by the very
    outliers being looked for."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    keep = n > 0
    k, n = k[keep], n[keep]
    rates = k / n
    low = rates <= np.quantile(rates, trim)
    return float((k[low].sum() + 0.5) / (n[low].sum() + 1.0))


def rate_outliers(k, n, q: float = 0.05, min_events: int = 2, min_odds_ratio: float = 3.0, min_n: int = 10,
                  groups=None):
    """Entities whose event rate k/n is high against their peers.

    Only entities with at least `min_n` observations take part: they set the null rate and they
    are the ones tested, so a crowd of tiny entities with no events cannot drag the null toward
    zero. The null rate is the trimmed pooled rate of the entity's peer group (see peer_null_rate).
    Pass `groups` (one label per entity, for example a behavioral cohort) so that accounts are
    compared with similar accounts. Groups with fewer than five eligible members fall back to
    the whole fleet. Each entity gets a one-sided binomial p-value, and Benjamini-Hochberg controls
    the false discovery rate across the scan. An effect-size floor requires the odds of the
    empirical-Bayes rate to be at least `min_odds_ratio` times the odds of the null, since a plain
    ratio of rates stops making sense when the null itself is near 1. At least `min_events` events
    are also required, because two events in two sessions can be statistically unusual and still
    too little history for a finding.
    Returns a DataFrame aligned with the inputs.
    """
    import pandas as pd
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    elig = n >= min_n
    gid = np.zeros(len(k), dtype=int) if groups is None else pd.factorize(np.asarray(groups))[0]
    fleet_null = peer_null_rate(k[elig], n[elig]) if elig.any() else float("nan")
    null = np.full(len(k), fleet_null)
    for g in np.unique(gid):
        members = (gid == g) & elig
        if members.sum() >= 5:
            null[gid == g] = peer_null_rate(k[members], n[members])
    p = np.ones(len(k))
    flag = np.zeros(len(k), dtype=bool)
    p_adj = np.ones(len(k))
    if elig.any():
        p[elig] = stats.binom.sf(k[elig] - 1, n[elig], null[elig])
        reject, adj = benjamini_hochberg(p[elig], q)
        p_adj[elig] = adj
        shrunk_e = shrunk_rate(k[elig], n[elig])
        def odds(x):
            x = np.clip(x, 1e-9, 1 - 1e-9)
            return x / (1 - x)
        flag[elig] = (reject & (odds(shrunk_e) >= min_odds_ratio * odds(null[elig]))
                      & (k[elig] >= min_events))
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(n > 0, k / np.maximum(n, 1), np.nan)
    shrunk = np.where(elig, shrunk_rate(k, n), np.nan)
    return pd.DataFrame({"k": k, "n": n, "rate": rate, "shrunk": shrunk, "null_rate": null,
                         "p": p, "p_adj": p_adj, "flag": flag})


def icc1(values, groups) -> float:
    """One-way random-effects intraclass correlation, ICC(1), for unbalanced groups: the share of a
    feature's variance that sits between groups (accounts) instead of within them. Clipped at 0."""
    import pandas as pd
    df = pd.DataFrame({"x": np.asarray(values, dtype=float), "g": np.asarray(groups)}).dropna()
    N = len(df)
    by = df.groupby("g")["x"]
    n_i = by.size().to_numpy(dtype=float)
    a = len(n_i)
    if a < 2 or N <= a:
        return float("nan")
    means = by.mean()
    grand = df["x"].mean()
    msb = float(np.sum(n_i * (means.to_numpy() - grand) ** 2) / (a - 1))
    msw = float(np.sum((df["x"] - df["g"].map(means)) ** 2) / (N - a))
    n0 = (N - np.sum(n_i ** 2) / N) / (a - 1)
    denom = msb + (n0 - 1) * msw
    return float(np.clip((msb - msw) / denom, 0.0, 1.0)) if denom > 0 else float("nan")


# --------------------------------------------------------------------------
# empirical-Bayes rates for rare events counted per entity
# --------------------------------------------------------------------------

PRIOR_CAP = 1e6   # a pseudo-exposure this large means "treat the entities as identical"


def poisson_gamma_prior(k, n):
    """Method-of-moments Gamma prior for per-entity Poisson rates k_i / n_i (n_i is exposure,
    for example sessions or days). Returns (fleet rate m, pseudo-exposure s). The prior behaves
    like s units of exposure at rate m: a small s lets each entity speak for itself, a large s
    pulls every entity to the fleet rate. s comes from how much entities differ beyond what
    Poisson noise alone would produce, so homogeneous data gives a very large s."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    keep = n > 0
    k, n = k[keep], n[keep]
    m = k.sum() / n.sum()
    if m <= 0:
        return 0.0, PRIOR_CAP
    v = float(np.sum(n * (k / n - m) ** 2) / n.sum())
    excess = v - m * len(n) / n.sum()
    if excess <= 1e-12:
        return float(m), PRIOR_CAP
    return float(m), float(min(m / excess, PRIOR_CAP))


def shrunk_poisson_rate(k, n, prior=None, floor_events: float = 0.5):
    """Posterior mean rate per entity under the gamma prior, floored at `floor_events` events over
    the total exposure so a rate can't be exactly zero."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    m, s = prior if prior is not None else poisson_gamma_prior(k, n)
    rate = (k + s * m) / (n + s)
    return np.maximum(rate, floor_events / n[n > 0].sum())


def cusum_poisson(counts, expected, shift: float = 5.0, h: float = 5.0) -> Dict:
    """One-sided CUSUM for a rise in a Poisson rate, from the log-likelihood ratio of a rate
    `shift` times the reference against the reference itself: each period adds
    k*ln(shift) - (shift - 1)*expected, never dropping below zero, and signals at h. `expected` is
    the reference count for each period (exposure times the baseline rate), so periods with little
    exposure move the statistic little, which a Gaussian CUSUM on rates gets wrong."""
    k = np.asarray(counts, dtype=float)
    e = np.asarray(expected, dtype=float)
    inc = k * np.log(shift) - (shift - 1.0) * e
    s = np.zeros(len(k))
    first = None
    for i, v in enumerate(inc):
        s[i] = max(0.0, (s[i - 1] if i else 0.0) + v)
        if first is None and s[i] >= h:
            first = i
    return {"series": s, "first_signal": first}
