"""Behavioral cohorts built only from telemetry.

Accounts are described by the work they do (their mix of tool calls, how often they run headless,
how many sessions a day they run, how long and how costly sessions are), standardized, and clustered
with k-means. k is chosen from a silhouette sweep, restricted to partitions in which every cohort
has at least `min_size` accounts and that stay stable under bootstrap resampling (adjusted Rand
index against the full-data partition). Nothing here reads a persona or role label. The practices
the posture findings look for (bypass mode, approval speed, standing rules) are deliberately not part
of the clustering features: peers defined by the behavior under test would absorb the signal. They are
still computed and kept in the profile table for display.
"""

from typing import Dict, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

PROFILE_SQL = """
with s as (select * from sess where day < window_days() and username is not null),
a as (
  select username, any_value(team) as team, count(*) as n_sessions,
         median(n_results) as med_results, median(ln(1 + cost_usd)) as med_log_cost,
         avg(case when headless then 1.0 else 0.0 end) as headless_share,
         avg(case when n_bypass_change > 0 then 1.0 else 0.0 end) as bypass_share,
         sum(n_prompted) * 1.0 / nullif(sum(n_results), 0) as prompted_share,
         sum(n_config) * 1.0 / nullif(sum(n_results), 0) as config_share,
         count(*) * 1.0 / count(distinct day) as sessions_per_active_day
  from s group by 1
),
g as (
  select username, median(gap_s) filter (where source = 'user_temporary') as med_wait
  from dgap where day < window_days() and username is not null group by 1
),
t as (
  select username,
         count(*) filter (where tool_name = 'Bash') * 1.0 / count(*) as bash_share,
         count(*) filter (where tool_name in ('Read', 'Grep', 'Glob')) * 1.0 / count(*) as read_share,
         count(*) filter (where tool_name in ('Edit', 'Write')) * 1.0 / count(*) as edit_share,
         count(*) filter (where tool_name like 'mcp%') * 1.0 / count(*) as mcp_share,
         count(*) filter (where tool_name = 'WebFetch') * 1.0 / count(*) as web_share
  from e0 where body = 'claude_code.tool_result' and day < window_days() and username is not null group by 1
)
select a.*, g.med_wait, t.bash_share, t.read_share, t.edit_share, t.mcp_share, t.web_share
from a left join g using (username) left join t using (username)
"""

FEATURES = ["bash_share", "read_share", "edit_share", "mcp_share", "web_share", "headless_share",
            "log_sessions_per_day", "log_results", "med_log_cost"]


def account_profiles(con) -> pd.DataFrame:
    df = con.execute(PROFILE_SQL).df().set_index("username").sort_index()
    # accounts that never answer a prompt have no wait, so use the fleet median so they are not dropped
    df["log_wait"] = np.log(df["med_wait"].fillna(df["med_wait"].median()).clip(lower=0.05))
    df["log_sessions_per_day"] = np.log(df["sessions_per_active_day"])
    df["log_results"] = np.log1p(df["med_results"])
    return df


def standardize(profiles: pd.DataFrame) -> np.ndarray:
    X = profiles[FEATURES].to_numpy(dtype=float)
    X = np.nan_to_num(X, nan=0.0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    return (X - X.mean(axis=0)) / sd


def sweep(X: np.ndarray, k_range=range(2, 9), min_size: int = 3, n_boot: int = 30, seed: int = 0):
    """One row per k: silhouette, smallest cohort, and bootstrap stability (mean ARI)."""
    rng = np.random.default_rng(seed)
    rows = []
    for k in k_range:
        base = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(X)
        sizes = np.bincount(base.labels_, minlength=k)
        aris = []
        for _ in range(n_boot):
            idx = rng.choice(len(X), len(X), replace=True)
            boot = KMeans(n_clusters=k, n_init=5, random_state=int(rng.integers(1e9))).fit(X[idx])
            aris.append(adjusted_rand_score(base.labels_, boot.predict(X)))
        rows.append({"k": k, "silhouette": float(silhouette_score(X, base.labels_)),
                     "min_size": int(sizes.min()), "stability": float(np.mean(aris))})
    return pd.DataFrame(rows)


def choose_k(table: pd.DataFrame, min_size: int = 3, stability_floor: float = 0.6,
             tolerance: float = 0.10) -> int:
    """Largest k whose silhouette is within `tolerance` of the best among partitions that meet the
    size and stability requirements (the best silhouette alone favors the coarsest split)."""
    ok = table[(table["min_size"] >= min_size) & (table["stability"] >= stability_floor)]
    if ok.empty:
        ok = table[table["min_size"] >= min_size]
    if ok.empty:
        return int(table.loc[table["silhouette"].idxmax(), "k"])
    best = ok["silhouette"].max()
    return int(ok[ok["silhouette"] >= best * (1 - tolerance)]["k"].max())


def assign(profiles: pd.DataFrame, k: Optional[int] = None, seed: int = 0) -> Dict[str, int]:
    X = standardize(profiles)
    if k is None:
        k = choose_k(sweep(X, seed=seed))
    labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit(X).labels_
    return dict(zip(profiles.index, labels.astype(int)))
