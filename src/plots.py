"""Visualization utilities with unified Hextech dark presentation styling."""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, confusion_matrix, roc_curve

from src.models import ModelResult

GOLD = "#C89B3C"
BLUE = "#0BC4E3"
RED = "#E84057"
DARK = "#0A0E1A"
MID = "#141927"
LIGHT = "#1E2A3A"
TEXT = "#C8D4E3"
TEXT2 = "#7A8C9E"


def apply_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": DARK,
            "axes.facecolor": MID,
            "axes.edgecolor": LIGHT,
            "axes.labelcolor": TEXT,
            "xtick.color": TEXT2,
            "ytick.color": TEXT2,
            "text.color": TEXT,
            "font.family": "sans-serif",
            "grid.color": LIGHT,
            "grid.alpha": 0.3,
        }
    )


def save_egdi_stratified_means(df: pd.DataFrame, output_path: Path) -> None:
    apply_theme()
    fig, ax = plt.subplots(figsize=(7, 5))
    means = df.groupby("blue_win")["EGDI"].mean().reindex([0, 1])
    cis = df.groupby("blue_win")["EGDI"].sem().reindex([0, 1]) * 1.96

    ax.bar(
        ["Loss", "Win"],
        means,
        yerr=cis,
        color=[RED, BLUE],
        edgecolor=LIGHT,
        alpha=0.85,
        error_kw={"ecolor": GOLD, "linewidth": 2, "capsize": 5},
    )
    ax.set_title("EGDI Strategic Mean by Match Outcome (95% CI)", fontweight="bold", color=GOLD)
    ax.set_ylabel("Mean EGDI Score")
    ax.grid(axis="y")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_roc_auc_ranking(stats_df: pd.DataFrame, output_path: Path, top_n: int = 10) -> None:
    apply_theme()
    fig, ax = plt.subplots(figsize=(10, 6))
    top_auc = stats_df.head(top_n).sort_values(by="AUC", ascending=True)

    ax.barh(
        top_auc["Feature"],
        top_auc["AUC"],
        xerr=top_auc["AUC_SE"] * 1.96,
        color=GOLD,
        edgecolor=DARK,
        alpha=0.85,
        error_kw={"ecolor": TEXT, "linewidth": 1.2, "capsize": 3},
    )
    ax.axvline(0.50, color=RED, linestyle=":", label="Random Guess Benchmark (0.50)")
    ax.set_title("Top Predictors Ranked by Standalone ROC-AUC (95% CI)", fontweight="bold", color=GOLD)
    ax.set_xlabel("Area Under the Curve (ROC-AUC)")
    ax.set_xlim(0.45, 0.95)
    ax.grid(axis="x")
    ax.legend()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_cohens_d_ranking(stats_df: pd.DataFrame, output_path: Path, top_n: int = 10) -> None:
    apply_theme()
    fig, ax = plt.subplots(figsize=(10, 6))
    top_eff = stats_df.head(top_n).sort_values(by="Cohens_d", ascending=True)

    ax.barh(
        top_eff["Feature"],
        top_eff["Cohens_d"],
        xerr=top_eff["Cohens_d_SE"] * 1.96,
        color=BLUE,
        edgecolor=DARK,
        alpha=0.80,
        error_kw={"ecolor": GOLD, "linewidth": 1.5, "capsize": 3},
    )
    ax.set_title("Statistical Impact Magnitude (Cohen's d with 95% CI)", fontweight="bold", color=GOLD)
    ax.set_xlabel("Cohen's d Statistic")
    ax.grid(axis="x")
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_comparative_roc(results: Dict[str, ModelResult], y_test: np.ndarray, output_path: Path) -> None:
    apply_theme()
    fig, ax = plt.subplots(figsize=(8, 6))
    for label, res in results.items():
        fpr, tpr, _ = roc_curve(y_test, res.probs)
        ax.plot(fpr, tpr, label=f"{label} (AUC = {auc(fpr, tpr):.4f})", linewidth=2)

    ax.plot([0, 1], [0, 1], color=TEXT2, linestyle="--", alpha=0.7)
    ax.set_title("Comparative ROC-AUC Model Evaluation", fontweight="bold", color=GOLD)
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Sensitivity)")
    ax.legend(loc="lower right")
    ax.grid(True)
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def save_confusion_matrices(results: Dict[str, ModelResult], y_test: np.ndarray, figures_dir: Path, start_idx: int = 5) -> None:
    apply_theme()
    cmap = sns.dark_palette(BLUE, as_cmap=True)
    for idx, (label, res) in enumerate(results.items(), start=start_idx):
        fig, ax = plt.subplots(figsize=(6, 5))
        cm = confusion_matrix(y_test, res.preds)
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap=cmap,
            xticklabels=["Loss", "Win"],
            yticklabels=["Loss", "Win"],
            cbar=False,
            annot_kws={"size": 14, "weight": "bold"},
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix: {label}", fontweight="bold", color=GOLD)
        ax.set_ylabel("Actual Outcome")
        ax.set_xlabel("Predicted Outcome")
        slug = label.lower().replace(" ", "_")
        fig.savefig(figures_dir / f"{idx:02d}_confusion_matrix_{slug}.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
