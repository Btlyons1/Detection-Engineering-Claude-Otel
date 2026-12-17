import numpy as np
import pandas as pd

from otelbaseline import cohorts as C


def _blobs(seed=0, per=15):
    rng = np.random.default_rng(seed)
    n = len(C.FEATURES)
    centers = [np.zeros(n), np.full(n, 4.0), np.r_[np.full(n // 2, -4.0), np.full(n - n // 2, 4.0)]]
    X = np.vstack([rng.normal(c, 0.5, (per, len(C.FEATURES))) for c in centers])
    return pd.DataFrame(X, columns=C.FEATURES, index=[f"u{i}" for i in range(len(X))]), np.repeat([0, 1, 2], per)


def test_sweep_and_choice_recover_three_separated_groups():
    profiles, truth = _blobs()
    table = C.sweep(C.standardize(profiles), k_range=range(2, 7), n_boot=10)
    assert C.choose_k(table) == 3
    labels = C.assign(profiles, k=3)
    from sklearn.metrics import adjusted_rand_score
    assert adjusted_rand_score(truth, [labels[u] for u in profiles.index]) > 0.95


def test_choose_k_prefers_finer_partition_near_the_best_silhouette_and_respects_min_size():
    table = pd.DataFrame({"k": [2, 3, 4, 5], "silhouette": [0.50, 0.46, 0.45, 0.60],
                          "min_size": [10, 8, 6, 1], "stability": [0.9, 0.9, 0.8, 0.9]})
    assert C.choose_k(table, min_size=3) == 4          # k=5 has a cohort of one, and 4 is within 10% of the best valid


def test_cohort_features_exclude_the_practices_the_findings_test():
    for practice in ("bypass_share", "log_wait", "prompted_share", "config_share"):
        assert practice not in C.FEATURES
