"""Leakage-free supervised & unsupervised predictive modeling pipeline."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, classification_report, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import DEFAULT_EGDI_FEATURES, DEFAULT_EGDI_WEIGHTS, EGDITransformer

try:
    from xgboost import XGBClassifier

    HAS_XGB = True
except ImportError:
    HAS_XGB = False

logger = logging.getLogger(__name__)


@dataclass
class ModelResult:
    name: str
    preds: np.ndarray
    probs: np.ndarray
    roc_auc: float
    brier_loss: float
    report: str


def split_dataset(
    df: pd.DataFrame,
    target_col: str = "blue_win",
    group_col: Optional[str] = "match_id",
    test_size: float = 0.20,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray, np.ndarray]:
    """Split dataset using group-aware splitting when duplicate match_ids exist, else stratified split."""
    y = df[target_col].to_numpy(dtype=int)

    if group_col and group_col in df.columns and df[group_col].nunique() < len(df):
        logger.info("Duplicate '%s' rows detected; using GroupShuffleSplit to prevent match leakage.", group_col)
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
        train_idx, test_idx = next(splitter.split(df, y, groups=df[group_col]))
        return df.iloc[train_idx].copy(), df.iloc[test_idx].copy(), y[train_idx], y[test_idx]

    train_df, test_df, y_train, y_test = train_test_split(
        df, y, test_size=test_size, random_state=random_state, stratify=y
    )
    return train_df.copy(), test_df.copy(), y_train, y_test


def train_and_evaluate_models(
    df: pd.DataFrame,
    feature_cols: List[str],
    egdi_features: Optional[List[str]] = None,
    egdi_weights: Optional[List[float]] = None,
    config: Optional[Dict[str, Any]] = None,
) -> tuple[Dict[str, ModelResult], np.ndarray]:
    """Fit EGDI transformer + models strictly on train split and evaluate on held-out test split."""
    cfg = config or {}
    test_size = float(cfg.get("test_size", 0.20))
    random_state = int(cfg.get("random_state", 42))

    train_df, test_df, y_train, y_test = split_dataset(
        df, target_col="blue_win", group_col="match_id", test_size=test_size, random_state=random_state
    )

    egdi_feats = egdi_features or DEFAULT_EGDI_FEATURES
    egdi_w = egdi_weights or DEFAULT_EGDI_WEIGHTS
    if all(col in train_df.columns for col in egdi_feats):
        egdi_tf = EGDITransformer(features=egdi_feats, weights=egdi_w, drop_components=False)
        train_df = egdi_tf.fit_transform(train_df)
        test_df = egdi_tf.transform(test_df)
        if "EGDI" not in feature_cols:
            feature_cols = [*feature_cols, "EGDI"]

    active_features = [c for c in feature_cols if c in train_df.columns]
    logger.info("Training models with %d leakage-free features: %s", len(active_features), active_features)

    X_train = train_df[active_features]
    X_test = test_df[active_features]

    results: Dict[str, ModelResult] = {}

    # 1. Logistic Regression (Baseline)
    lr_cfg = cfg.get("logistic_regression", {})
    lr_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=float(lr_cfg.get("C", 1.0)),
                    max_iter=int(lr_cfg.get("max_iter", 1000)),
                    random_state=random_state,
                ),
            ),
        ]
    )
    lr_pipe.fit(X_train, y_train)
    lr_preds = lr_pipe.predict(X_test)
    lr_probs = lr_pipe.predict_proba(X_test)[:, 1]
    results["Logistic Regression"] = _build_result("Logistic Regression", y_test, lr_preds, lr_probs)

    # 2. K-Means Clustering (Unsupervised Macro-State Baseline)
    km_cfg = cfg.get("kmeans", {})
    km_prep = Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])
    X_train_scaled = km_prep.fit_transform(X_train)
    X_test_scaled = km_prep.transform(X_test)

    kmeans = KMeans(
        n_clusters=int(km_cfg.get("n_clusters", 2)),
        n_init=int(km_cfg.get("n_init", 10)),
        random_state=random_state,
    )
    train_clusters = kmeans.fit_predict(X_train_scaled)
    test_clusters = kmeans.predict(X_test_scaled)

    win_rate_c1 = float(np.mean(y_train[train_clusters == 1])) if np.any(train_clusters == 1) else 0.0
    win_rate_c0 = float(np.mean(y_train[train_clusters == 0])) if np.any(train_clusters == 0) else 0.0
    winning_cluster = 1 if win_rate_c1 >= win_rate_c0 else 0
    losing_cluster = 1 - winning_cluster

    km_preds = (test_clusters == winning_cluster).astype(int)
    test_dist = kmeans.transform(X_test_scaled)
    # Softmax over negative Euclidean distances oriented toward `winning_cluster`
    d_win = test_dist[:, winning_cluster]
    d_lose = test_dist[:, losing_cluster]
    km_probs = 1.0 / (1.0 + np.exp(d_win - d_lose))
    results["K-Means Clustering"] = _build_result("K-Means Clustering", y_test, km_preds, km_probs)

    # 3. Random Forest Classifier
    rf_cfg = cfg.get("random_forest", {})
    rf_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=int(rf_cfg.get("n_estimators", 250)),
                    max_depth=int(rf_cfg.get("max_depth", 10)),
                    random_state=random_state,
                    n_jobs=-1,
                ),
            ),
        ]
    )
    rf_pipe.fit(X_train, y_train)
    rf_preds = rf_pipe.predict(X_test)
    rf_probs = rf_pipe.predict_proba(X_test)[:, 1]
    results["Random Forest"] = _build_result("Random Forest", y_test, rf_preds, rf_probs)

    # 4. Gradient Boosting / XGBoost
    gb_cfg = cfg.get("gradient_boosting", {})
    if HAS_XGB:
        gb_name = "XGBoost"
        estimator = XGBClassifier(
            n_estimators=int(gb_cfg.get("n_estimators", 200)),
            learning_rate=float(gb_cfg.get("learning_rate", 0.05)),
            max_depth=int(gb_cfg.get("max_depth", 5)),
            random_state=random_state,
            eval_metric="logloss",
        )
    else:
        gb_name = "Gradient Boosting"
        estimator = GradientBoostingClassifier(
            n_estimators=int(gb_cfg.get("n_estimators", 200)),
            learning_rate=float(gb_cfg.get("learning_rate", 0.05)),
            max_depth=int(gb_cfg.get("max_depth", 5)),
            random_state=random_state,
        )

    gb_pipe = Pipeline([("imputer", SimpleImputer(strategy="median")), ("clf", estimator)])
    gb_pipe.fit(X_train, y_train)
    gb_preds = gb_pipe.predict(X_test)
    gb_probs = gb_pipe.predict_proba(X_test)[:, 1]
    results[gb_name] = _build_result(gb_name, y_test, gb_preds, gb_probs)

    return results, y_test


def _build_result(name: str, y_true: np.ndarray, preds: np.ndarray, probs: np.ndarray) -> ModelResult:
    return ModelResult(
        name=name,
        preds=preds,
        probs=probs,
        roc_auc=float(roc_auc_score(y_true, probs)),
        brier_loss=float(brier_score_loss(y_true, probs)),
        report=classification_report(y_true, preds, digits=4),
    )
