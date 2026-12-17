"""Table builders for notebook cells. Nothing here reads labels."""

import numpy as np
import pandas as pd
from scipy import stats as sps

from . import stats as S


def shape_table(base, gaps):
    """Distribution summary of ten session features."""
    feats = [
        ("tool results per session", base.n_results), ("prompts per session", base.n_prompts),
        ("failed reads per session", base.n_enoent), ("rejections per session", base.n_reject),
        ("session duration (s)", base.duration_s), ("session cost (USD)", base.cost_usd),
        ("largest tool input (bytes)", base.max_input_bytes.dropna()), ("approval wait (s)", gaps.gap_s),
        ("prompted share of results", base.prompted_share), ("config share of results", base.config_share),
    ]
    rows = []
    for name, x in feats:
        x = np.asarray(x, dtype=float)
        c, s_, method = S.robust_scale(x)
        rows.append({"feature": name, "n": len(x), "zero share": float(np.mean(x == 0)), "mean": float(np.mean(x)),
                     "median": float(np.median(x)), "p99": float(np.quantile(x, 0.99)), "skew": float(sps.skew(x)),
                     "scale from": method})
    return pd.DataFrame(rows).set_index("feature")
