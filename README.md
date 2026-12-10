# Early Game Dominance Index (EGDI) & 15-Minute Match Outcome Prediction in High-Elo League of Legends

A modular, reproducible statistical analysis and machine learning pipeline designed to evaluate early-game state indicators at the **15-minute mark** in high-Elo *League of Legends* matches and predict final match outcomes (`blue_win`).

## 1. Overview & Research Question

In competitive *League of Legends*, the 15-minute mark represents the transition from the laning phase to mid-game macro play (herald/dragon control, outer turret plates expiring, and cross-map rotations).

**Core Research Questions:**

1. **Univariate Discriminative Power:** Which individual early-game resource or objective metrics at $t = 15\text{ min}$ exhibit the strongest statistical separation and standalone discriminative capacity (ROC-AUC, Welch's $t$-test, Cohen's $d$, and point-biserial correlation) between winning and losing teams?

2. **Composite Index Construction:** Can a bounded, interpretable composite metric—the **Early Game Dominance Index (EGDI)**—aggregate economic and experience differentials into a single probabilistic state indicator?

3. **Leakage-Free Predictive Modeling:** How well do linear baselines (Logistic Regression), unsupervised geometric clustering (K-Means), and non-linear tree ensembles (Random Forest, XGBoost / Gradient Boosting) generalize when evaluated under strict out-of-sample and group-aware validation?

## 2. Dataset & Schema

The source dataset is hosted on Kaggle: [**League of Legends Match Interval Snapshots 2026**](https://www.kaggle.com/datasets/nathansmallcalder/league-of-legends-match-interval-snapshots-2026) by Nathan Smallcalder.

### How to Obtain the Data

1. Visit the Kaggle dataset page: [League of Legends Match Interval Snapshots 2026](https://www.kaggle.com/datasets/nathansmallcalder/league-of-legends-match-interval-snapshots-2026) and download the dataset archive (requires a Kaggle account and acceptance of the dataset's terms/license).
2. Place the raw CSV files inside `data/raw/` (excluded from Git tracking via `.gitignore` due to file size—e.g., `intervals.csv` exceeds 280 MB—and licensing hygiene):
   * `data/raw/matches.csv`: Match-level metadata and final outcome labels (`match_id`, `blue_win`).
   * `data/raw/intervals.csv`: Time-indexed in-game state snapshots sliced at `snapshot_time == 15` (or `minute == 15`).
   * `data/raw/processed_summoner_data.csv`: Pre-processed summoner-level records (optional/auxiliary).
   * `data/raw/ChampionTbl.csv`: Champion reference lookup table (optional/auxiliary).
   * `data/raw/ItemTbl.csv`: Item reference lookup table (optional/auxiliary).
3. Review the dataset license and terms of use on Kaggle before redistributing or publishing derivative files.

> **Note on Data Privacy & Git Hygiene:** Raw datasets are ignored via `.gitignore`. A deterministic synthetic data generator (`--synthetic`) is included so reviewers can execute and test the full end-to-end pipeline immediately without downloading external archives.

### Core Features at $t = 15\text{ min}$

| Feature Name | Description | 
| ----- | ----- | 
| `team_gold_diff` | Cumulative team gold differential (Blue minus Red) at minute 15 | 
| `xp_diff` | Experience differential at minute 15 | 
| `ind_gold_diff` | Individual/lane-level gold differential | 
| `cs` | Creep Score (minions + jungle monsters farmed) | 
| `dragons_secured` | Elemental dragons secured prior to minute 15 | 
| `towers_destroyed` | Turrets destroyed prior to minute 15 | 
| `kda_ratio` | Kill-Death-Assist ratio at minute 15 | 

## 3. Methodology

### 3.1 Early Game Dominance Index (EGDI)

The **EGDI** combines four standardized core economic and farming indicators into a bounded score $\text{EGDI} \in (0, 1)$:

$$
z_j = \frac{x_j - \mu_j^{\text{train}}}{\sigma_j^{\text{train}}}, \quad j \in \{\text{team\_gold\_diff}, \text{xp\_diff}, \text{ind\_gold\_diff}, \text{cs}\}
$$

$$
\text{EGDI}_{\text{raw}} = \sum_{j=1}^{4} w_j z_j, \qquad \mathbf{w} = [0.40, 0.25, 0.20, 0.15]^\top
$$

$$
\text{EGDI} = \sigma(\text{EGDI}_{\text{raw}}) = \frac{1}{1 + e^{-\text{EGDI}_{\text{raw}}}}
$$

### 3.2 Univariate Statistical Profiling

For every numeric predictor at $t = 15\text{ min}$, the statistical module (`src/stats_analysis.py`) computes:

* **Welch's Two-Sample** $t$**-test** ($t$-statistic and two-sided $p$-value without assuming equal group variances).

* **Cohen's** $d$ **Effect Size** with exact unequal-sample-size standard error:
  

  $$
  \text{SE}(d) = \sqrt{\frac{n_1 + n_2}{n_1 n_2} + \frac{d^2}{2(n_1 + n_2)}}
  $$

* **Point-Biserial Correlation (**$r_{pb}$**)** against the binary outcome `blue_win`.

* **Standalone ROC-AUC** with Hanley–McNeil analytic standard errors and 95% confidence intervals.

### 3.3 Leakage-Free Modeling & Validation

To prevent optimistic bias and data leakage:

1. **Group-Aware Splitting:** If multiple rows share the same `match_id`, `GroupShuffleSplit` ensures all records from a given match reside strictly in either the training or test partition. Otherwise, stratified splitting (`stratify=y`) is applied.

2. **Train-Only Fitting:** `EGDITransformer` (implemented as a Scikit-Learn `BaseEstimator` / `TransformerMixin`), `SimpleImputer(strategy="median")`, and `StandardScaler` are fitted exclusively on `X_train` and applied to `X_test`.

3. **Model Suite (`src/models.py`):**

   * **Logistic Regression** ($L_2$-regularized linear baseline)

   * **K-Means Clustering** ($k = 2$ unsupervised macro-state clustering, with cluster orientation mapped via training win rates and soft probabilities derived from relative Euclidean distances to cluster centroids)

   * **Random Forest Classifier** (non-linear bagging ensemble)

   * **XGBoost / Gradient Boosting Classifier** (boosted decision trees)

4. **Evaluation Metrics:** Out-of-sample **ROC-AUC**, **Brier Score Loss** (probability calibration), precision/recall/F1 classification reports, and confusion matrices.

## 4. Repository Structure

```
lol-15min-egdi-analysis/
├── README.md                    # Project documentation, methodology, and quickstart
├── requirements.txt             # Python dependencies
├── .gitignore                   # Excludes raw datasets, virtual environments, and cache files
├── config/
│   └── config.yaml              # Paths, snapshot minute, EGDI weights, and model hyperparameters
├── data/
│   └── raw/                     # Place raw CSV files here (ignored by Git)
├── src/
│   ├── __init__.py
│   ├── data_loader.py           # CSV ingestion, minute-15 slicing, and synthetic generator
│   ├── features.py              # Leakage-free EGDITransformer
│   ├── stats_analysis.py        # Welch's t-test, Cohen's d, point-biserial r, and ROC-AUC profiling
│   ├── models.py                # Group/stratified splitting, pipelines, and model evaluation
│   ├── plots.py                 # Publication-ready visual exports
│   └── pipeline.py              # CLI entry point orchestrating EDA and ML workflows
├── outputs/
│   ├── tables/                  # Exported statistical summary CSVs
│   └── figures/                 # Exported high-DPI PNG figures
└── tests/
    └── test_pipeline.py         # Unit tests verifying leakage prevention and pipeline integrity

```

## 5. Quickstart

### 5.1 Environment Setup

```
git clone https://github.com/<your-username>/lol-15min-egdi-analysis.git
cd lol-15min-egdi-analysis

python -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install -r requirements.txt

```

### 5.2 Running with Real Data

1. Place `matches.csv` and `intervals.csv` inside `data/raw/`.

2. Adjust paths, EGDI weights, or hyperparameters in `config/config.yaml` if needed.

3. Execute the full pipeline:

```
python -m src.pipeline --config config/config.yaml

```

### 5.3 Running in Synthetic Demo Mode

To verify the pipeline and generate all statistical tables and figures without raw CSV files:

```
python -m src.pipeline --synthetic

```

### 5.4 Running Unit Tests

```
pytest -v

```

## 6. Generated Outputs

Running `src.pipeline` populates `outputs/` with:

* `outputs/tables/integrated_statistical_summary.csv`: Ranked univariate feature metrics (AUC, Cohen's $d$, $r_{pb}$, $t$-stat, $p$-value, group means).

* `outputs/figures/01_egdi_stratified_means.png`: Mean EGDI by match outcome with 95% confidence intervals.

* `outputs/figures/02_feature_roc_auc_ranking.png`: Top predictors ranked by standalone ROC-AUC with 95% CI error bars.

* `outputs/figures/03_cohens_d_effect_sizes.png`: Effect size magnitudes across features.

* `outputs/figures/04_comparative_roc_auc_curve.png`: Multi-model out-of-sample ROC curve comparison.

* `outputs/figures/05–08_confusion_matrix_*.png`: Individual model confusion matrices on the held-out test set.

## 7. Limitations & Future Work

* **Fixed Time Horizon (**$t = 15\text{ min}$**):** Single-snapshot evaluation does not capture momentum trajectories (e.g., gold velocity between minutes 10 and 15). Extending the feature space with temporal derivatives ($\Delta_{10 \to 15}$) is a natural next step.

* **Draft & Composition Context:** Current features capture resource and objective states without encoding champion scaling curves or team composition synergies.

* **Hyperparameter & Weight Calibration:** EGDI weights ($\mathbf{w} = [0.40, 0.25, 0.20, 0.15]^\top$) are domain-informed; nested cross-validation could benchmark learned linear weights against fixed domain weights.
