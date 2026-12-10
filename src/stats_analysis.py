"""Univariate statistical profiling and effect-size estimation."""

from __future__ import annotations

import logging
from typing import Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy import stats
from scipy.stats import pointbiserialr
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

DEFAULT_EXCLUDED = {"match_id", "blue_win", "snapshot_time", "minute", "time", "timestamp", "EGDI_raw"}


def run_univariate_analysis(
    df: pd.DataFrame,
    target_col: str = "blue_win",
    excluded_cols: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Compute Welch's t-test, Cohen's d (exact unequal-n SE), point-biserial r, and ROC-AUC."""
    excluded = set(excluded_cols) if excluded_cols is not None else set(DEFAULT_EXCLUDED)
    excluded.add(target_col)

    numeric_features: List[str] = [
        col
        for col in df.columns
        if col not in excluded and pd.api.types.is_numeric_dtype(df[col])
    ]

    records = []
    for feat in numeric_features:
        valid = df[[target_col, feat]].dropna()
        group_win = valid[valid[target_col] == 1][feat]
        group_loss = valid[valid[target_col] == 0][feat]

        n1, n2 = len(group_win), len(group_loss)
        if n1 < 5 or n2 < 5:
            logger.debug("Skipping '%s': insufficient group sample sizes (%d, %d)", feat, n1, n2)
            continue

        t_stat, p_val = stats.ttest_ind(group_win, group_loss, equal_var=False)

        s1, s2 = group_win.var(ddof=1), group_loss.var(ddof=1)
        pooled_var = ((n1 - 1) * s1 + (n2 - 1) * s2) / (n1 + n2 - 2)
        pooled_std = float(np.sqrt(pooled_var)) if pooled_var > 0 else 0.0
        cohen_d = float((group_win.mean() - group_loss.mean()) / pooled_std) if pooled_std > 0 else 0.0
        cohen_d_se = float(np.sqrt((n1 + n2) / (n1 * n2) + (cohen_d ** 2) / (2.0 * (n1 + n2))))

        r_pb, _ = pointbiserialr(valid[target_col], valid[feat])

        raw_auc = float(roc_auc_score(valid[target_col], valid[feat]))
        directed_auc = raw_auc if raw_auc >= 0.5 else 1.0 - raw_auc
        q1 = directed_auc / (2.0 - directed_auc)
        q2 = (2.0 * (directed_auc ** 2)) / (1.0 + directed_auc)
        auc_se = float(
            np.sqrt(
                (directed_auc * (1.0 - directed_auc) + (n1 - 1) * (q1 - directed_auc ** 2) + (n2 - 1) * (q2 - directed_auc ** 2))
                / (n1 * n2)
            )
        )

        records.append(
            {
                "Feature": feat,
                "AUC": directed_auc,
                "AUC_SE": auc_se,
                "Cohens_d": cohen_d,
                "Cohens_d_SE": cohen_d_se,
                "Point_Biserial_r": float(r_pb),
                "t_stat": float(t_stat),
                "p_value": float(p_val),
                "Mean_Win": float(group_win.mean()),
                "Mean_Loss": float(group_loss.mean()),
                "N_Win": n1,
                "N_Loss": n2,
            }
        )

    if not records:
        return pd.DataFrame()

    return pd.DataFrame(records).sort_values(by="AUC", ascending=False).reset_index(drop=True)
