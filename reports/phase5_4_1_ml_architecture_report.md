# Phase 5.4.1 — Supervised ML Forecasting Architecture & Feature Audit

**Phase Scope:** Architecture specification, comprehensive feature & temporal-leakage audit, model comparison design, and Phase 5.4.2 execution plan. **Zero ML models were trained in this phase.**

**Audit Snapshot Environment:** Windows 11 CPU (`Python 3.13.1`, `12` logical CPUs, **`7.68 GB` RAM**), `scikit-learn 1.8.0`, `xgboost 3.2.0`, `pandas 2.3.3`, `pyarrow 21.0.0`, `PyYAML 6.0.3` (`lightgbm` not installed). Colab target CPU runtime: **`~12.67 GB` RAM**.

---

## 1. Existing Architecture Assessment (Phases 5.2 – 5.3.2)

### 1.1 Verified Modules & Prepared Dataset Schema
Inspection of `src/forecasting/` (`dataset_builder.py`, `feature_engineering.py`, `split_generator.py`, `baselines.py`, `metrics.py`, `baseline_experiment.py`) confirms a clean modular foundation:

- **Selective Assembly (`dataset_builder.py`):** Loads only required columns from the 4 Phase 3 Parquets in `data/processed/feature_store/` (`national_daily_features.parquet`, `state_daily_features.parquet`, `district_daily_features.parquet`, `district_summary_features.parquet` for canonical district list only).
- **Prepared Dataset Dimensions:** `(388,448, 36)` across `Sep 1 – Dec 31, 2025` (`122` calendar days × `2` targets × `2` horizons × `796` eligible units: `1` national + `36` states + `759` sufficiently observed districts; `214.43 MB` in uncompressed Pandas RAM; selective read `0.54s`, full assembly `12.56s`).
- **Missing vs. Zero Semantics:** Unobserved target days are preserved strictly as `NaN` (`target_observed == False`, `130,601` rows), while genuine observed zeros (`target_observed == True`, `target_value == 0`, `10` rows) remain eligible for scoring.
- **Metrics (`metrics.py`):** Evaluates `micro_wape` (zero-denominator guarded), `micro_mae`, `micro_rmse`, `mean_bias`, `forecast_coverage_rate_pct`, plus `macro_geo_mae` / `macro_geo_rmse` so high-volume states/districts do not mask small-district errors.

### 1.2 Phase 5.3.2 Frozen Baseline Benchmarks to Beat
Phase 5.4.2 supervised models must be benchmarked against the frozen validation selections and December held-out test benchmarks stored in `experiments/phase5/baselines/baseline_validation_selection_manifest.json` (`SHA-256: 863e67e7206737e0682c559f288b4d47bdf6214134d794be355415cba69e2809`) and `experiments/phase5/baselines/baseline_test_metrics.csv`:

| Target | H | Grain | Phase 5.3.2 Frozen Winner | Val WAPE | Test WAPE | Test Micro MAE | Test Macro Geo MAE |
|---|---:|---|---|---:|---:|---:|---:|
| `total_bio` | `h=1` | `district` | `expanding_mean` | 37.47% | **43.56%** | 193.5 | 190.3 |
| `total_bio` | `h=1` | `state` | `dow_median` | 33.30% | **43.70%** | 3,940.9 | 3,820.0 |
| `total_bio` | `h=1` | `national` | `expanding_mean` | 21.80% | **41.25%** | 128,535.7 | 128,535.7 |
| `total_bio` | `h=7` | `district` | `dow_median` | 38.82% | **46.13%** | 198.3 | 194.0 |
| `total_bio` | `h=7` | `state` | `dow_median` | 34.01% | **49.81%** | 4,295.2 | 4,119.9 |
| `total_bio` | `h=7` | `national` | `last_observation` | 22.17% | **54.15%** | 159,229.9 | 159,229.9 |
| `total_demo` | `h=1` | `district` | `expanding_mean` | 49.71% | **43.28%** | 146.5 | 145.0 |
| `total_demo` | `h=1` | `state` | `expanding_mean` | 44.07% | **37.27%** | 2,632.7 | 2,632.7 |
| `total_demo` | `h=1` | `national` | `dow_median` | 23.84% | **26.27%** | 66,808.1 | 66,808.1 |
| `total_demo` | `h=7` | `district` | `expanding_mean` | 52.49% | **45.21%** | 148.7 | 147.2 |
| `total_demo` | `h=7` | `state` | `expanding_mean` | 46.18% | **39.07%** | 2,681.5 | 2,681.5 |
| `total_demo` | `h=7` | `national` | `expanding_median` | 27.35% | **31.86%** | 78,715.3 | 78,715.3 |

---

## 2. Critical Leakage & Temporal Pitfalls Identified

Our code and data audit uncovered **four high-impact hazards** that Phase 5.4.2 must enforce programmatically:

### Finding 1 — Cross-Boundary Target Leakage via Naive `origin_split == "train_initial"` Filtering (HIGH SEVERITY FOR ML)
In `split_generator.py`, `origin_split == "train_initial"` selects forecast **origins** `2025-09-01..2025-11-09`. However, for `h=7`, origins `2025-11-03..2025-11-09` realize **`target_date = 2025-11-10..2025-11-16`**, which lie **inside the validation period**! Comparing `origin_split == "train_initial"` against strict `get_expanding_training_mask(df, "2025-11-09")` reveals:

| Target | H | Grain | Naive `train_initial` Rows | Strict `target_date <= Nov 09` Rows | Cross-Boundary Leaked Validation Targets |
|---|---:|---|---:|---:|---:|
| `total_bio` | `h=1` | `district` | 14,116 | 13,360 | **756** (`2025-11-10` targets) |
| `total_bio` | `h=7` | `district` | 10,259 | 4,973 | **5,286** (`51.5%` of naive train!) |
| `total_demo` | `h=1` | `district` | 14,772 | 14,015 | **757** (`2025-11-10` targets) |
| `total_demo` | `h=7` | `district` | 11,029 | 5,751 | **5,278** (`47.9%` of naive train!) |

Similarly, naive filtering before December test without checking `target_date <= cutoff` would leak `validation_purged_dec_overlap` (`Dec 1–6`) and `boundary_gap` (`Nov 30` at `h=7` -> **`Dec 7`**)!
- **Mandatory Guard:** All ML training fits in Phase 5.4.2 **must** use `get_expanding_training_mask(df, eval_origin_date=cutoff)`, never raw `origin_split` membership alone.

### Finding 2 — Phase 3 Precomputed Lags Leak `t+1..t+6` at `h=7`
As documented in Phase 5.2 and re-verified here, Phase 3 Parquets shift features relative to the target row date (`total_bio_lag_1` on `t+7` equals `y(t+6)`). Phase 5.4.2 **must consume exclusively** `feature_engineering.py` origin-`t` features (`hist_at_t` through `trailing_30d_obs_count`) and never merge Phase 3's raw `*_lag_1` / `*_rolling_*` or full-period static `district_summary_features.parquet` / `district_reporting_days` / `district_active_days`.

### Finding 3 — `origin_month` and `target_month` Regime Extrapolation Hazard
Although `origin_month` and `target_month` are deterministically known at origin `t`, across pre-December training and validation (`Sep–Nov`) they only take values `{9, 10, 11}`, whereas the held-out test set has **`month == 12`**, an unseen value. Feeding raw integer `month` into linear or tree models introduces extrapolation/split-boundary artifacts in December without any December training signal.
- **Decision:** Explicitly **EXCLUDE `origin_month` and `target_month`** from ML feature matrices; retain recurring within-week and within-month calendar features (`target_day_of_week`, `target_is_weekend`, `target_day_of_month`, `target_is_month_start`, `target_is_month_end`, `origin_day_of_week`, `origin_is_weekend`).

### Finding 4 — Informative Origin-Feature Missingness vs. Genuine Zeros
Across the `155,936` eligible scorable district/state/national rows in Sep–Dec, origin features exhibit non-trivial genuine reporting-gap missingness (`hist_at_t`: `9.01%`, `hist_at_t_minus_1`: `10.50%`, `hist_at_t_minus_7`: `14.50%`, `hist_at_t_minus_14`: `19.86%`, `trailing_7d_std`: `1.86%`, `trailing_7d_mean/median`: `0.78%`), while `last_obs_value`, `days_since_last_obs`, `trailing_*_obs_count`, and calendar columns have `0.00%` missingness. Missing lags **must never be replaced with zero**; linear models require `SimpleImputer(strategy="median", add_indicator=True)` inside the training fold, whereas tree models (`HistGradientBoostingRegressor`, `RandomForestRegressor`, optional `XGBRegressor`) branch natively on `NaN`.

Full feature-by-feature classification (`53` feature rows covering all `36` prepared dataset columns, `6` Phase 5.4.2 causal derivations, and all Phase 3 Parquet columns) is recorded in [`reports/phase5_4_1_feature_leakage_audit.csv`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_4_1_feature_leakage_audit.csv).

---

## 3. Recommended Model Architecture

### 3.1 Compact Model Suite (Selected for Skewness, Native Missingness & 7.68 GB RAM)
Empirical inspection of Sep–Dec operational counts reveals extreme positive skew across units:
- **District `total_bio`:** `min=1`, `median=256`, `mean=412.3`, `p95=1,345`, `max=7,228` (`skew=3.12`)
- **District `total_demo`:** `min=0` (`6` zeros), `median=190`, `mean=345.8`, `p95=1,198.6`, `max=9,314` (`skew=4.39`)
- **State `total_bio` / `total_demo`:** `median=3,046 / 2,468.5`, `max=101,413 / 131,852` (`skew=2.83 / 3.55`)

Therefore, Phase 5.4.2 evaluates a compact, interpretable 3-family Tier 1 suite (+ 1 optional Tier 2 GBDT), documented in [`reports/phase5_4_1_model_comparison_design.csv`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_4_1_model_comparison_design.csv):

1. **`Ridge` (`sklearn.linear_model.Ridge`, Tier 1 Linear Benchmark):**
   - Paired with `TransformedTargetRegressor(log1p, expm1)` + post-prediction `clip(min=0.0)` (validated against raw target) and `SimpleImputer(strategy="median", add_indicator=True) + StandardScaler`.
   - Geography encoding: `OneHotEncoder(parent_state)` (`36` cols) + train-fold `TargetEncoder(geography_id, cv=5, smooth="auto")`.
2. **`HistGradientBoostingRegressor` (`sklearn 1.8.0`, Tier 1 Primary GBDT):**
   - Histogram-based CPU GBDT with native `NaN` handling, `categorical_features` for `OrdinalEncoder(parent_state)`, and train-fold `TargetEncoder(geography_id)`.
   - Validates `loss="absolute_error"` (directly minimizing L1 error aligned with `MAE` / `WAPE`) vs `loss="squared_error"` strictly on Stage 1 validation.
3. **`RandomForestRegressor` (`sklearn 1.8.0`, Tier 1 Bagging Benchmark):**
   - Confirmed `sklearn 1.8.0` supports `NaN` natively (`RF_ACCEPTS_NAN: True`); bounded depth (`max_depth in [10, 14]`, `n_estimators=150`, `min_samples_leaf in [10, 25]`, `n_jobs=2`) to protect RAM.
4. **`XGBRegressor` (`xgboost 3.2.0`, Tier 2 Optional CPU Comparator):**
   - Configured with `tree_method="hist"`, `device="cpu"`, native `NaN`, and `reg:absoluteerror` vs `reg:squarederror` (run only if Tier 1 completes cleanly within time budget and Colab parity is confirmed).
5. **Explicit Exclusions:** `lightgbm` (not installed locally), neural sequence models (insufficient continuous daily length + excessive CPU cost), standalone national ML (`n_train = 8..19` pre-val, `n_val = 4..14`), and 759 isolated per-district models (`6..34` train rows each).

---

## 4. Training, Pooling & Validation Design

### 4.1 Model Partitioning & Geographic Pooling
Train **one pooled model per `(target_name, forecast_horizon, primary_grain)`**:
- **District Pooled (`4` models per estimator):** `total_bio h=1`, `total_bio h=7`, `total_demo h=1`, `total_demo h=7` across the `759` cohort districts (`4,973–14,015` strict pre-val rows; expanding to `13,281–25,316` pre-test rows). Global pooling lets low-observation districts borrow weekly seasonality and scale shrinkage while differentiating districts through causal rolling levels (`trailing_14d_mean`, `last_obs_value`), `parent_state`, and `TargetEncoder(geography_id)`.
- **State Pooled (`4` models per estimator):** Same `(target × horizon)` structure across `36` states (`274–679` strict pre-val rows; `670–1,219` pre-test rows).
- **Bottom-Up Hierarchical Diagnostic:** Aggregate pooled district predictions up to state (`sum by state, date`) and national (`sum by date`) to test whether bottom-up ML beats sparse direct state ML and Phase 5.3.2 national/state heuristics on matching target dates.

### 4.2 Expanding-Origin Weekly Cutoff Schedule (Zero Leakage + Practical Runtime)
Because `h=7` strictly pre-validation training (`target_date <= 2025-11-09`) has `4,973` rows (`total_bio`) while expanding through November reaches `13,281` rows by `2025-11-30`, Phase 5.4.2 uses **weekly expanding refit batches** enforced through `get_expanding_training_mask(df, eval_origin_date=cutoff)`:
- **Stage 1 Validation Batches (`target_date < 2025-12-01`):**
  - Batch V1 (`cutoff = 2025-11-09`): predict validation origins `2025-11-10..2025-11-16` using strictly `target_date <= 2025-11-09`.
  - Batch V2 (`cutoff = 2025-11-16`): predict validation origins `2025-11-17..2025-11-23` using strictly `target_date <= 2025-11-16`.
  - Batch V3 (`cutoff = 2025-11-23`, **`h=1` only** because `h=7` `Nov 24–29` are purged): predict `h=1` validation origins `2025-11-24..2025-11-29` using `target_date <= 2025-11-23`.
- **Stage 2 Held-Out Test Batches (`2025-12-01..2025-12-31`, run ONLY after freezing model choice & hyperparameters):**
  - Refit weekly at cutoffs `2025-11-30`, `2025-12-07`, `2025-12-14`, `2025-12-21`, `2025-12-28`, training exclusively on `target_date <= cutoff` and predicting `[cutoff + 1d, next_cutoff]`.
- **Pipeline Isolation Invariant:** All transformers (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`, `OrdinalEncoder`, `TargetEncoder`) live inside a `sklearn.pipeline.Pipeline` fitted **only inside each training cutoff slice**, guaranteeing zero geographic/target-encoding leakage across validation or test folds.

---

## 5. Memory & Runtime Estimates

Measured dataset footprint is `214.43 MB` across `388,448 × 36`. Filtering to a single `(target, horizon, grain)` with only the `~21` ML feature columns cast to `float32`/`int8` yields at most **`~25,316 × 21` (`~2.1 MB` dense float32 array)** per fit:
- **Peak ML Training RAM (Windows `7.68 GB` / Colab `12.67 GB`):** Estimated **`350–650 MB`** peak RSS including dataset load, Python overhead, and `RandomForestRegressor(max_depth=14, n_estimators=150, n_jobs=2)` — <10% of laptop RAM.
- **Estimated Wall-Clock Runtime (All `8` District+State combinations × Weekly Cutoffs):**
  - `Ridge`: `< 30 seconds` across all validation grid points + test refits.
  - `HistGradientBoostingRegressor`: `~2–4 minutes` across validation tuning grid (`16` configs × `8` combos × `2–3` cutoffs) + test refits.
  - `RandomForestRegressor`: `~4–8 minutes` with `n_jobs=2` and bounded depth (`[10, 14]`).
  - **Total Tier 1 End-to-End Runtime:** **`~8–15 minutes`** on Windows CPU (even faster on Colab), avoiding the `30+ minute` per-row Python loop overhead of Phase 5.3.2 by predicting vectorized cutoff batches.

---

## 6. Key Risks & Limitations

1. **December Distribution Shift:** Phase 5.3.2 observed biometric WAPE increasing by `+6.09 to +31.98 pp` in December while state/district demographic WAPE fell `-6.44 to -7.28 pp`. Pre-December `Sep–Nov` validation rankings could select models sensitive to November biometric scale levels; evaluating `raw` vs `log1p` and `absolute_error` vs `squared_error` on Stage 1 validation mitigates scale sensitivity without peeking at December.
2. **Boundary Reporting Gaps (`Nov 30`, early Dec):** Missing origin days create `~9–20%` missing point lags; weekly refit + native `NaN` GBDT handling ensures 100% prediction coverage across eligible origins (`predict_proba`/output always finite) instead of dropping rows like `SeasonalNaiveLag7Baseline`.
3. **National Grain Low Power:** Only `4` (`total_bio h=7`) to `10` (`total_bio h=1`) validation dates exist nationally; bottom-up reconciliation of district predictions provides a more data-rich comparison than fitting an 8-row national ML regression.
4. **No Exogenous Drivers:** Population denominators, school exam/holiday calendars beyond weekends/month-start/end, and camp schedules are absent (consistent with Phase 4 & 5.1 boundaries).

---

## 7. Exact Phase 5.4.2 Implementation Plan

1. **Feature Matrix & Config Loader (`src/forecasting/ml_features.py`):** Load [`configs/phase5_4_ml.yaml`](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase5_4_ml.yaml), validate excluded columns absent from `X`, derive the `6` audited causal features (`parent_state`, missingness flags, `trailing_7d_vs_14d_ratio`, `target_day_of_month`, `target_is_month_start`, `target_is_month_end`) cleanly in memory (`float32`) without modifying Phase 5.2 outputs.
2. **Leakage-Safe Sklearn Pipelines (`src/forecasting/ml_models.py`):** Build `Ridge`, `HistGradientBoostingRegressor`, `RandomForestRegressor`, and optional `XGBRegressor` pipeline factories with train-fold-only imputation, scaling, and `TargetEncoder`.
3. **Two-Stage Vectorized Weekly-Cutoff Runner (`src/forecasting/ml_experiment.py`):**
   - **Stage 1:** Tune hyperparameters strictly via `get_validation_eval_mask` and `get_expanding_training_mask` weekly cutoffs; select 1 winning ML model per `(target, horizon, grain)` and freeze `ml_validation_selection_manifest.json` (SHA-256) before touching December test rows.
   - **Stage 2:** Evaluate frozen ML selections (+ all-model retrospective reference & bottom-up state/national aggregation) on `get_test_eval_mask`, compare directly against Phase 5.3.2 frozen baseline WAPE/MAE/RMSE/coverage, and export under `experiments/phase5/ml/` and `reports/phase5/`.
4. **Colab Notebook & Regression Tests (`notebooks/phase5/phase5_4_2_ml_experiments.ipynb`, `tests/test_phase5_4_2_ml_experiments.py`):** Add strict leakage mutation tests (mutating `target_date > cutoff` leaves fitted Stage 1 ML models and predictions bitwise identical), excluded-column assertions, end-to-end determinism, and protected hash checks.
