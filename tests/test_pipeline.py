"""Unit tests for leakage-free EGDI computation, statistical profiling, and modeling."""

from __future__ import annotations

import numpy as np
import pytest

from src.data_loader import generate_synthetic_snapshot
from src.features import EGDITransformer
from src.models import train_and_evaluate_models
from src.stats_analysis import run_univariate_analysis


def test_egdi_transformer_no_leakage_and_bounded() -> None:
    df = generate_synthetic_snapshot(n_samples=200, random_state=7)
    train_df = df.iloc[:150].copy()
    test_df = df.iloc[150:].copy()

    # Inject an extreme outlier in test set to verify train-only scaling
    test_df.loc[test_df.index[0], "team_gold_diff"] = 1e7

    tf = EGDITransformer()
    train_out = tf.fit_transform(train_df)
    test_out = tf.transform(test_df)

    assert "EGDI" in train_out.columns
    assert np.all((train_out["EGDI"] > 0.0) & (train_out["EGDI"] < 1.0))
    assert np.isclose(test_out.loc[test_df.index[0], "EGDI"], 1.0)
    # Train scaling parameters must remain unaffected by test outlier
    assert tf.scaler_.mean_[0] < 5000.0


def test_univariate_analysis_outputs_valid_metrics() -> None:
    df = generate_synthetic_snapshot(n_samples=300, random_state=11)
    summary = run_univariate_analysis(df, target_col="blue_win")

    assert not summary.empty
    assert (summary["AUC"] >= 0.5).all() and (summary["AUC"] <= 1.0).all()
    assert (summary["AUC_SE"] > 0.0).all()
    assert (summary["Cohens_d_SE"] > 0.0).all()


def test_end_to_end_synthetic_modeling() -> None:
    df = generate_synthetic_snapshot(n_samples=400, random_state=21)
    features = ["team_gold_diff", "xp_diff", "ind_gold_diff", "cs", "dragons_secured", "towers_destroyed"]
    results, y_test = train_and_evaluate_models(df, feature_cols=features)

    assert len(y_test) == 80
    for name in ["Logistic Regression", "K-Means Clustering", "Random Forest"]:
        assert name in results
        assert 0.5 <= results[name].roc_auc <= 1.0
        assert 0.0 <= results[name].brier_loss <= 1.0
