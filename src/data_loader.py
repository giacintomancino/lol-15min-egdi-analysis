"""Data loading, schema harmonization, and synthetic data generation utilities."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_snapshot_data(
    data_dir: Path,
    matches_filename: str = "matches.csv",
    intervals_filename: str = "intervals.csv",
    snapshot_minute: int = 15,
    time_candidates: Optional[List[str]] = None,
    target_candidates: Optional[List[str]] = None,
    rename_map: Optional[Dict[str, str]] = None,
    id_col: str = "match_id",
) -> pd.DataFrame:
    """Load match outcomes and slice interval metrics at the specified minute.

    Raises:
        FileNotFoundError: If required CSV files are not found in ``data_dir``.
        KeyError: If target outcome column cannot be resolved.
    """
    time_candidates = time_candidates or ["snapshot_time", "minute", "time", "timestamp"]
    target_candidates = target_candidates or ["blue_win", "win", "outcome"]

    matches_path = data_dir / matches_filename
    intervals_path = data_dir / intervals_filename

    if not matches_path.exists():
        raise FileNotFoundError(f"Matches dataset not found at: {matches_path}")
    if not intervals_path.exists():
        raise FileNotFoundError(f"Intervals dataset not found at: {intervals_path}")

    logger.info("Loading datasets from %s", data_dir)
    df_matches = pd.read_csv(matches_path)
    df_intervals = pd.read_csv(intervals_path)

    if rename_map:
        df_intervals = df_intervals.rename(columns=rename_map)
        df_matches = df_matches.rename(columns=rename_map)

    time_col = next((c for c in time_candidates if c in df_intervals.columns), None)
    if time_col is not None:
        logger.info("Filtering intervals at minute %d using column '%s'", snapshot_minute, time_col)
        df_snap = df_intervals[df_intervals[time_col] == snapshot_minute].copy()
    else:
        logger.warning("No timestamp column found; assuming intervals are pre-filtered at minute %d", snapshot_minute)
        df_snap = df_intervals.copy()

    target_col = None
    for col in target_candidates:
        if col in df_snap.columns:
            target_col = col
            break
        if col in df_matches.columns:
            if id_col not in df_snap.columns or id_col not in df_matches.columns:
                raise KeyError(f"Cannot merge target '{col}': '{id_col}' missing in one of the tables.")
            df_snap = df_snap.merge(df_matches[[id_col, col]].drop_duplicates(subset=[id_col]), on=id_col, how="inner")
            target_col = col
            break

    if target_col is None:
        raise KeyError(f"Could not resolve target column from candidates: {target_candidates}")

    if target_col != "blue_win":
        df_snap["blue_win"] = df_snap[target_col]

    df_snap["blue_win"] = df_snap["blue_win"].astype(int)
    logger.info("Loaded %d snapshot records at minute %d", len(df_snap), snapshot_minute)
    return df_snap


def generate_synthetic_snapshot(n_samples: int = 4000, random_state: int = 42) -> pd.DataFrame:
    """Generate a synthetic 15-minute League of Legends snapshot dataset for demos/tests."""
    rng = np.random.default_rng(random_state)

    gold_diff = rng.normal(loc=500.0, scale=3100.0, size=n_samples)
    xp_diff = gold_diff * 0.45 + rng.normal(loc=120.0, scale=750.0, size=n_samples)
    ind_gold = gold_diff * 0.30 + rng.normal(loc=50.0, scale=400.0, size=n_samples)
    cs_score = rng.normal(loc=76.0, scale=12.0, size=n_samples)
    towers = np.clip(rng.poisson(lam=1.1, size=n_samples) + (gold_diff > 1500).astype(int), 0, 5)
    dragons = np.clip(rng.poisson(lam=0.7, size=n_samples) + (gold_diff > 2000).astype(int), 0, 3)
    kda = np.exp(rng.normal(loc=0.4, scale=0.4, size=n_samples)) + (gold_diff / 4200.0)

    log_odds = (gold_diff * 0.0005) + (xp_diff * 0.0003) + (dragons * 0.35)
    probs = 1.0 / (1.0 + np.exp(-log_odds))
    blue_win = rng.binomial(1, probs, size=n_samples)

    return pd.DataFrame(
        {
            "match_id": [f"SYNTH_{i:05d}" for i in range(n_samples)],
            "team_gold_diff": gold_diff,
            "xp_diff": xp_diff,
            "ind_gold_diff": ind_gold,
            "cs": cs_score,
            "towers_destroyed": towers,
            "dragons_secured": dragons,
            "kda_ratio": kda,
            "blue_win": blue_win,
        }
    )
