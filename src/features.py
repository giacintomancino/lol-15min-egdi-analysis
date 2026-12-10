"""Leakage-free feature engineering and Early Game Dominance Index (EGDI) transformer."""

from __future__ import annotations

import logging
from typing import Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)

DEFAULT_EGDI_FEATURES: List[str] = ["team_gold_diff", "xp_diff", "ind_gold_diff", "cs"]
DEFAULT_EGDI_WEIGHTS: List[float] = [0.40, 0.25, 0.20, 0.15]


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clipped = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clipped))


class EGDITransformer(BaseEstimator, TransformerMixin):
    """Scikit-learn compatible transformer that computes EGDI without train/test leakage.

    Fits median imputation and z-score standardization strictly on training data,
    then projects standardized components onto normalized weights and maps via sigmoid.
    """

    def __init__(
        self,
        features: Optional[Sequence[str]] = None,
        weights: Optional[Sequence[float]] = None,
        drop_components: bool = False,
    ) -> None:
        self.features = list(features) if features is not None else list(DEFAULT_EGDI_FEATURES)
        self.weights = list(weights) if weights is not None else list(DEFAULT_EGDI_WEIGHTS)
        self.drop_components = drop_components

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> "EGDITransformer":
        if len(self.features) != len(self.weights):
            raise ValueError("`features` and `weights` must have the same length.")

        weight_arr = np.asarray(self.weights, dtype=float)
        if np.any(weight_arr < 0) or np.isclose(weight_arr.sum(), 0.0):
            raise ValueError("`weights` must be non-negative with a positive sum.")
        self.normalized_weights_ = weight_arr / weight_arr.sum()

        missing = [col for col in self.features if col not in X.columns]
        if missing:
            raise KeyError(f"Missing required EGDI columns in input DataFrame: {missing}")

        self.imputer_ = SimpleImputer(strategy="median")
        self.scaler_ = StandardScaler()

        subset = X[self.features].to_numpy(dtype=float)
        imputed = self.imputer_.fit_transform(subset)
        self.scaler_.fit(imputed)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not hasattr(self, "scaler_"):
            raise RuntimeError("EGDITransformer must be fitted before calling `transform`.")

        out = X.copy()
        subset = out[self.features].to_numpy(dtype=float)
        imputed = self.imputer_.transform(subset)
        scaled = self.scaler_.transform(imputed)

        egdi_raw = scaled @ self.normalized_weights_
        out["EGDI"] = _sigmoid(egdi_raw)

        if self.drop_components:
            out = out.drop(columns=self.features)
        return out


def compute_egdi_for_eda(
    df: pd.DataFrame,
    features: Iterable[str] = DEFAULT_EGDI_FEATURES,
    weights: Sequence[float] = DEFAULT_EGDI_WEIGHTS,
) -> pd.DataFrame:
    """Convenience helper to append EGDI on a full dataset for descriptive EDA only."""
    transformer = EGDITransformer(features=list(features), weights=list(weights), drop_components=False)
    return transformer.fit_transform(df)
