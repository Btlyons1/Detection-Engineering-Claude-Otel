"""Known-answer and behavior tests for otelstats."""

import numpy as np
import pytest
from scipy import stats

from otelbaseline import stats as S


def test_robust_scale_prefers_mad_then_meanad_then_none():
    rng = np.random.default_rng(1)
    x = rng.normal(10, 2, 5000)
    c, s, m = S.robust_scale(x)
    assert m == "mad" and abs(c - 10) < 0.15 and abs(s - 2) < 0.15      # consistent for normal data
    zero_inflated = np.array([0] * 80 + [1] * 10 + [5] * 10, dtype=float)
    c, s, m = S.robust_scale(zero_inflated)
    assert m == "meanad" and c == 0 and s > 0                           # MAD is 0, scale survives
    assert S.robust_scale(np.ones(50)) == (1.0, None, "constant")


def test_robust_z_is_one_sided_and_nan_without_scale():
    ref = np.array([0] * 90 + [1] * 10, dtype=float)
    z = S.robust_z(np.array([-3.0, 0.0, 6.0]), ref=ref)
    assert z[0] < 0 < z[2]
    assert np.isnan(S.robust_z(np.array([1.0, 2.0]), ref=np.ones(10))).all()


def test_wilson_matches_known_values():
    lo, hi = S.wilson_interval(8, 20)
    assert lo == pytest.approx(0.2188, abs=1e-3) and hi == pytest.approx(0.6134, abs=1e-3)
    lo, hi = S.wilson_interval(0, 0)
    assert np.isnan(lo) and np.isnan(hi)
    lo, hi = S.wilson_interval(0, 10)
    assert lo == 0 and 0.25 < hi < 0.31


def test_shrinkage_pulls_small_samples_and_keeps_large_ones():
    rng = np.random.default_rng(2)
    n = np.r_[np.full(40, 400), [2]]
    true = rng.beta(2, 18, 40)
    k = np.r_[rng.binomial(400, true), [2]]          # the last entity: 2 of 2
    post = S.shrunk_rate(k, n)
    assert k[-1] / n[-1] == 1.0 and post[-1] < 0.4    # a 2-of-2 entity is not a 100% rate
    assert np.allclose(post[:40], k[:40] / n[:40], atol=0.02)   # well-measured entities barely move


def test_homogeneous_entities_get_a_strong_prior():
    rng = np.random.default_rng(3)
    n = np.full(60, 50)
    k = rng.binomial(50, 0.1, 60)
    a, b = S.beta_binomial_prior(k, n)
    assert a + b > 100


def test_poisson_tail():
    assert S.poisson_upper_tail(0, 3.0) == pytest.approx(1.0)
    assert S.poisson_upper_tail(10, 3.0) == pytest.approx(stats.poisson.sf(9, 3.0))
    assert S.poisson_upper_tail(10, 3.0) < 0.005


def test_benjamini_hochberg_textbook_example():
    p = np.array([0.001, 0.008, 0.039, 0.041, 0.042, 0.06, 0.074, 0.205, 0.212, 0.216])
    reject, adj = S.benjamini_hochberg(p, q=0.05)
    assert reject.tolist() == [True, True] + [False] * 8
    assert (adj >= p).all() and adj.max() <= 1
    assert adj[0] == pytest.approx(0.01)


def test_odds_ratio():
    r = S.odds_ratio(20, 80, 5, 95)
    assert r["or"] == pytest.approx(4.75, rel=0.05) and r["lo"] < r["or"] < r["hi"]
    assert r["fisher_p"] < 0.01
    assert S.odds_ratio(0, 10, 0, 10)["or"] == pytest.approx(1.0)


def test_gini_head_size_top_share():
    assert S.gini([1, 1, 1, 1]) == pytest.approx(0)
    assert S.gini([0, 0, 0, 10]) == pytest.approx(0.75)
    assert S.head_size([50, 30, 10, 5, 5], 0.8) == 2
    assert S.top_share([50, 30, 10, 5, 5], 1) == pytest.approx(0.5)


def test_jensen_shannon_properties():
    p = np.array([5, 3, 2.0]); q = np.array([5, 3, 2.0])
    assert S.jensen_shannon(p, q) == pytest.approx(0)
    assert S.jensen_shannon([1, 0], [0, 1]) == pytest.approx(1.0)
    a, b = np.array([8, 1, 1.0]), np.array([1, 8, 1.0])
    assert S.jensen_shannon(a, b) == pytest.approx(S.jensen_shannon(b, a))


def test_surprisal_ranks_rare_outcomes_higher_and_stays_finite():
    ref = [90, 9, 0]
    assert S.surprisal(ref, 0) < S.surprisal(ref, 1) < S.surprisal(ref, 2) < np.inf


def test_cusum_detects_a_shift_and_not_noise():
    rng = np.random.default_rng(4)
    quiet = rng.normal(0, 1, 400)
    assert S.cusum_upper(quiet, 0, 1, k=0.5, h=8)["first_signal"] is None
    shifted = np.r_[rng.normal(0, 1, 100), rng.normal(2, 1, 60)]
    sig = S.cusum_upper(shifted, 0, 1, k=0.5, h=5)["first_signal"]
    assert sig is not None and 100 <= sig <= 115


def test_gpd_recovers_parameters_and_refuses_bad_inputs():
    rng = np.random.default_rng(5)
    x = stats.genpareto.rvs(0.3, scale=2.0, size=20000, random_state=rng)
    fit = S.fit_gpd_tail(x, 0.9)
    assert fit["ok"] and abs(fit["xi"] - 0.3) < 0.1
    true_q = stats.genpareto.isf(0.01, 0.3, scale=2.0)
    assert abs(S.gpd_quantile(fit, 0.01) - true_q) / true_q < 0.12
    # discrete / zero-inflated: ties
    tied = rng.choice([0, 0, 0, 0.25, 0.5, 0.75, 1.0], 5000).astype(float)
    assert not S.fit_gpd_tail(tied)["ok"]
    # too few exceedances
    assert "exceedances" in S.fit_gpd_tail(rng.normal(size=100))["reason"]
    # bounded tail: beta data has a finite endpoint
    bounded = rng.beta(2, 1, 20000)
    f = S.fit_gpd_tail(bounded, 0.9)
    assert not f["ok"] and S.gpd_quantile(f, 0.01) is None


def test_exceedance_rate_calibrates_out_of_sample():
    rng = np.random.default_rng(6)
    train, test = rng.lognormal(0, 1, 20000), rng.lognormal(0, 1, 20000)
    thr = np.quantile(train, 0.99)
    assert S.exceedance_rate(test, thr) == pytest.approx(0.01, abs=0.004)


def test_peer_null_rate_ignores_the_outliers_it_is_looking_for():
    n = np.full(60, 200)
    k = np.r_[np.full(50, 4), np.full(10, 100)]          # 2% for most, 50% for ten accounts
    assert S.peer_null_rate(k, n) == pytest.approx(0.02, abs=0.005)
    assert k.sum() / n.sum() >= 4 * S.peer_null_rate(k, n)   # the plain pooled rate is badly inflated


def test_rate_outliers_finds_planted_outliers_with_few_false_alarms():
    rng = np.random.default_rng(7)
    n = rng.integers(60, 300, 80)
    true = np.r_[np.full(74, 0.02), np.full(6, 0.2)]
    k = rng.binomial(n, true)
    out = S.rate_outliers(k, n)
    assert out["flag"].to_numpy()[74:].sum() >= 5          # nearly all six found
    assert out["flag"].to_numpy()[:74].sum() <= 1          # false discoveries held down


def test_rate_outliers_effect_size_floor_and_small_samples():
    # a huge account with a tiny but statistically detectable excess is not flagged
    n = np.r_[np.full(40, 100), [200000]]
    k = np.r_[np.full(40, 2), [int(200000 * 0.0275)]]
    assert not S.rate_outliers(k, n)["flag"].iloc[-1]
    # two events in two sessions is too little history for a finding: it is not even tested
    out = S.rate_outliers(np.r_[np.full(40, 2), [2]], np.r_[np.full(40, 100), [2]])
    assert out["p_adj"].iloc[-1] == 1.0 and not out["flag"].iloc[-1]
    out = S.rate_outliers(np.r_[np.full(40, 2), [12]], np.r_[np.full(40, 100), [12]])
    assert out["flag"].iloc[-1]                        # the same rate over twelve sessions is a finding


def test_rate_outliers_null_comes_from_eligible_entities_only():
    rng = np.random.default_rng(8)
    n = np.r_[np.full(60, 3000), np.full(1000, 20)]           # a crowd of tiny entities
    k = np.r_[rng.binomial(3000, 0.005, 60), np.zeros(1000)]  # tiny ones never see an event
    out = S.rate_outliers(k, n, min_n=500)
    assert out["flag"].sum() <= 2, "a crowd of tiny zero-event entities must not drag the null to zero"
    assert out["null_rate"].iloc[0] == pytest.approx(0.005, abs=0.002)
    assert not out["flag"].iloc[60:].any()                    # ineligible entities are never flagged


def test_rate_outliers_compares_entities_with_their_own_group():
    rng = np.random.default_rng(9)
    n = np.full(60, 200)
    k = np.r_[rng.binomial(200, 0.02, 30), rng.binomial(200, 0.20, 29), [120]]   # group B base rate is 10x
    groups = np.r_[np.full(30, "a"), np.full(30, "b")]
    fleet = S.rate_outliers(k, n)
    grouped = S.rate_outliers(k, n, groups=groups)
    assert fleet["flag"].iloc[30:].sum() > 15                  # fleet null flags most of group b for being group b
    assert grouped["flag"].iloc[30:].sum() <= 3 and grouped["flag"].iloc[-1]   # but not once peers are compared


def test_effect_size_floor_works_when_the_null_rate_is_high():
    rng = np.random.default_rng(10)
    n = np.full(50, 300)
    k = np.r_[rng.binomial(300, 0.65, 49), [299]]          # null near 0.65, one account at 99.7%
    out = S.rate_outliers(k, n)
    assert out["null_rate"].iloc[0] > 0.55 and out["flag"].iloc[-1]
    assert out["flag"].iloc[:-1].sum() <= 1


def test_icc1_recovers_between_group_share_and_handles_unbalanced_groups():
    rng = np.random.default_rng(11)
    sizes = rng.integers(20, 80, 60)
    effects = rng.normal(0, 2.0, 60)                       # between sd 2, within sd 1 -> ICC = 4 / 5
    groups = np.repeat(np.arange(60), sizes)
    x = effects[groups] + rng.normal(0, 1.0, sizes.sum())
    assert S.icc1(x, groups) == pytest.approx(0.8, abs=0.06)
    noise = rng.normal(0, 1, sizes.sum())
    assert S.icc1(noise, groups) < 0.05
    assert np.isnan(S.icc1([1.0, 2.0], [0, 0]))


def test_poisson_gamma_prior_recovers_heterogeneity_and_detects_homogeneity():
    rng = np.random.default_rng(12)
    n = rng.integers(50, 150, 400).astype(float)
    # heterogeneous: true rates ~ Gamma(shape 2, rate 20) -> mean 0.1, pseudo-exposure 20
    lam = rng.gamma(2.0, 1 / 20.0, 400)
    k = rng.poisson(lam * n)
    m, s = S.poisson_gamma_prior(k, n)
    assert m == pytest.approx(0.1, abs=0.015) and 10 < s < 45
    # homogeneous: every entity has the same true rate
    k2 = rng.poisson(0.1 * n)
    assert S.poisson_gamma_prior(k2, n)[1] > 1000


def test_shrunk_poisson_rate_leans_on_history_when_entities_differ_and_on_the_fleet_when_they_do_not():
    rng = np.random.default_rng(13)
    n = np.full(200, 100.0)
    # entities differ: half at 0.01, half at 0.5
    k = rng.poisson(np.r_[np.full(100, 0.01), np.full(100, 0.5)] * n)
    r = S.shrunk_poisson_rate(k, n)
    assert r[:100].mean() < 0.05 < 0.4 < r[100:].mean()          # each entity keeps its own level
    # entities are identical, so a lucky entity is not believed
    k2 = rng.poisson(0.05 * n)
    r2 = S.shrunk_poisson_rate(k2, n)
    assert r2.std() < 0.25 * (k2 / n).std() and r2.mean() == pytest.approx(0.05, abs=0.005)
    assert (S.shrunk_poisson_rate(np.zeros(5), np.full(5, 10.0)) > 0).all()    # never exactly zero


def test_poisson_cusum_ignores_quiet_periods_with_little_exposure_and_catches_a_rise():
    rng = np.random.default_rng(14)
    exposure = rng.integers(0, 6, 400).astype(float)             # a few runs a day, some days none
    mu0 = 0.01
    quiet = rng.poisson(mu0 * exposure)
    assert S.cusum_poisson(quiet, mu0 * exposure)["first_signal"] is None
    exposure2 = rng.integers(20, 40, 80).astype(float)
    rise = np.r_[rng.poisson(mu0 * exposure2[:40]), rng.poisson(0.2 * exposure2[40:])]
    sig = S.cusum_poisson(rise, mu0 * exposure2)["first_signal"]
    assert sig is not None and 40 <= sig <= 45


def test_one_sided_scale_stops_a_low_tail_cluster_from_masking_itself():
    rng = np.random.default_rng(15)
    normal = rng.normal(1.2, 0.3, 160)                      # log-scale waits of ordinary accounts
    fast = rng.normal(0.0, 0.1, 40)                         # a 20% cluster of fast approvers
    x = np.r_[normal, fast]
    both = S.robust_z(x)
    upper = S.robust_z(x, side="upper")
    assert S.robust_scale(x)[1] > S.robust_scale(x, side="upper")[1]    # the cluster inflates the two-sided scale
    assert (upper[160:] <= -2.5).mean() > (both[160:] <= -2.5).mean()   # so the one-sided scale finds more of it
    assert (upper[160:] <= -2.5).mean() >= 0.9
    assert (upper[:160] <= -2.5).mean() < 0.02                          # without flagging ordinary accounts
    assert S.robust_scale(np.ones(20), side="upper")[1] is None
