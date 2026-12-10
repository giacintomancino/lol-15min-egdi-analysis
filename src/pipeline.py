"""Command-line entry point for the 15-minute LoL statistical & predictive pipeline."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any, Dict

import yaml

from src.data_loader import generate_synthetic_snapshot, load_snapshot_data
from src.features import compute_egdi_for_eda
from src.models import train_and_evaluate_models
from src.plots import (
    save_cohens_d_ranking,
    save_comparative_roc,
    save_confusion_matrices,
    save_egdi_stratified_means,
    save_roc_auc_ranking,
)
from src.stats_analysis import run_univariate_analysis

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def load_config(config_path: Path) -> Dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_pipeline(config_path: Path, use_synthetic: bool = False) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    cfg = load_config(config_path)

    paths_cfg = cfg["paths"]
    snap_cfg = cfg["snapshot"]
    egdi_cfg = cfg["egdi"]
    model_cfg = cfg["modeling"]

    data_dir = (repo_root / paths_cfg["data_dir"]).resolve()
    out_dir = (repo_root / paths_cfg["output_dir"]).resolve()
    figures_dir = out_dir / "figures"
    tables_dir = out_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    if use_synthetic:
        logger.info("Running pipeline in explicit synthetic demo mode.")
        df15 = generate_synthetic_snapshot(n_samples=4000, random_state=model_cfg["random_state"])
    else:
        df15 = load_snapshot_data(
            data_dir=data_dir,
            matches_filename=paths_cfg["matches_file"],
            intervals_filename=paths_cfg["intervals_file"],
            snapshot_minute=int(snap_cfg["minute"]),
            time_candidates=snap_cfg["time_column_candidates"],
            target_candidates=snap_cfg["target_column_candidates"],
            rename_map=cfg.get("column_mapping"),
            id_col=snap_cfg["id_column"],
        )

    # Part 1: Descriptive EDA & Univariate Statistical Profiling
    df_eda = compute_egdi_for_eda(df15, features=egdi_cfg["features"], weights=egdi_cfg["weights"])
    stats_df = run_univariate_analysis(df_eda, target_col="blue_win")
    stats_df.to_csv(tables_dir / "integrated_statistical_summary.csv", index=False)

    save_egdi_stratified_means(df_eda, figures_dir / "01_egdi_stratified_means.png")
    if not stats_df.empty:
        save_roc_auc_ranking(stats_df, figures_dir / "02_feature_roc_auc_ranking.png")
        save_cohens_d_ranking(stats_df, figures_dir / "03_cohens_d_effect_sizes.png")

    # Part 2: Leakage-Free Predictive Modeling
    top_k = int(model_cfg.get("top_k_features", 6))
    candidate_features = [f for f in stats_df["Feature"].tolist() if f != "EGDI"][:top_k]

    results, y_test = train_and_evaluate_models(
        df=df15,
        feature_cols=candidate_features,
        egdi_features=egdi_cfg["features"],
        egdi_weights=egdi_cfg["weights"],
        config=model_cfg,
    )

    save_comparative_roc(results, y_test, figures_dir / "04_comparative_roc_auc_curve.png")
    save_confusion_matrices(results, y_test, figures_dir, start_idx=5)

    for label, res in results.items():
        logger.info("%s | ROC-AUC: %.4f | Brier Loss: %.4f", label, res.roc_auc, res.brier_loss)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 15-minute LoL EGDI statistical and predictive pipeline.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parent.parent / "config" / "config.yaml",
        help="Path to YAML configuration file.",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run using generated synthetic data instead of raw CSV datasets.",
    )
    args = parser.parse_args()
    run_pipeline(config_path=args.config, use_synthetic=args.synthetic)


if __name__ == "__main__":
    main()
