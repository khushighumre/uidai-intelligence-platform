# Reproducibility Guide

Verified setup instructions, frozen-phase boundaries, SHA-256 manifests, and real repository execution commands inside `uidai-intelligence-platform/`.

Back to [README](../README.md).

---

## 1. Verified Environment & Dependencies

- **Reference Runtime:** Windows 11 (`x86_64`, `12` logical CPUs, `7.68 GB` RAM), **`Python 3.13.1`**.
- **Pinned Dependencies:** Listed in [requirements-colab.txt](../requirements-colab.txt) (`pandas==2.3.3`, `numpy==2.6.0`, `pyarrow==21.0.0`, `scikit-learn==1.8.0`, `xgboost==3.2.0`, `joblib==1.5.3`, `PyYAML==6.0.3`, `matplotlib==3.11.2`, `seaborn==0.13.2`, `psutil==6.1.1`, `pytest==9.1.1`, `nbformat==5.10.4`).

Install dependencies into an active virtual environment:

```bash
pip install -r requirements-colab.txt
```

---

## 2. Required Datasets & Frozen Artifacts

1. **`data/raw/` (`12` CSV files, `209.75 MB`):** Immutable inputs (`biometric/`, `demographic/`, `enrolment/`).
2. **`data/processed/feature_store/` (`5` Parquets):** Required downstream of Phase 3 (`district_daily_features.parquet`, `state_daily_features.parquet`, `national_daily_features.parquet`, `district_summary_features.parquet`, `district_calendar_features.parquet`).
3. **Frozen Forecasting Artifacts (`experiments/phase5/`):**
   - Baseline selection manifest SHA-256: `863e67e7206737e0682c559f288b4d47bdf6214134d794be355415cba69e2809`
   - ML selection manifest SHA-256: `5bb71db6c823f35d6009daf65d3715c69e1b25a5c43414d3b785f8d3c4ac9d5b`
   - Prepared forecasting dataset fingerprint: `53816c37c9c028146337cdcfdfe79ee3eb6400114c2716116f88c763ba53b1b8`
   - Phase 5.5 policy YAML SHA-256: `379e23fac4441dbe23cc96acb587a9bd03555fc5c0a5d41af81f731edaed514d`
4. **Frozen Anomaly Detection Artifacts (`configs/phase6/` & `experiments/phase6/`):**
   - Phase 6.5 calibration policy YAML SHA-256: `c42ff55d141df3e93bd4fc305510a0175e52da0ca8e3ce02cac81d767445113b`
   - District IF `.joblib` SHA-256: `d9718a9093e529a46953c1f70c146c40aff5ac54631f06f6bd8922e99214fe91`
   - State IF `.joblib` SHA-256: `ae0385385ef17f59284099a607ff1a2b05cfb6c394dd7147eb1c06b93cea0f2d`

**Frozen Status Rule:** Phases 1–6.7 code, raw data, Parquets, manifests, `.joblib` models, and configs are frozen; pass custom `--output-dir` / `--experiments-dir` / `--reports-dir` arguments if re-running exploratory scripts without touching frozen files.

---

## 3. Running Automated Test Suites

Run from `uidai-intelligence-platform/`:

```bash
# Phase 6 Anomaly Detection regression suite (Phases 6.2 - 6.7: 47 passed)
python -m pytest tests/test_phase6_2_anomaly_features.py tests/test_phase6_3_statistical_detectors.py tests/test_phase6_4_isolation_forest.py tests/test_phase6_5_calibration_and_severity.py tests/test_phase6_6_december_evaluation.py tests/test_phase6_7_post_evaluation.py -v

# Complete repository suite (153 tests: 152 passed, 1 pre-existing frozen Phase 5.5.2D float ULP failure)
python -m pytest tests/ -v
```

---

## 4. Verified CLI Pipeline Entry Points

Each existing pipeline module accepts custom output directories to avoid overwriting frozen artifacts:

```bash
# Phase 1: Dataset Discovery & Schema Audit
python -m src.data_engineering.inspect_datasets --raw-dir data/raw --output-dir <out_reports>

# Phase 2: Cleaning, Standardisation & Quarantine
python -m src.data_engineering.clean_datasets --raw-dir data/raw --processed-dir <out_proc> --reports-dir <out_reports>

# Phase 3: Unified Aggregation & Feature Store
python -m src.features.feature_store --processed-dir <out_proc> --reports-dir <out_reports>

# Phase 4: Statistical Analysis & Visualizations
python -m src.analysis.run_phase4 --processed-dir data/processed --reports-dir <out_reports>

# Phase 5.1: Forecasting Feasibility Audit
python -m src.analysis.forecasting_feasibility --processed-dir data/processed --reports-dir <out_reports>

# Phase 5.2: Forecasting Panel Construction
python -m src.forecasting.dataset_builder --processed-dir data/processed --output-dir <out_fc> --reports-dir <out_reports>

# Phase 5.3.2: Statistical Baseline Evaluation
python -m src.forecasting.baseline_experiment --processed-dir data/processed --experiments-dir <out_exp> --reports-dir <out_reports>

# Phase 5.4.2 Batch 2: ML Validation Grid (supports --pilot, --no-xgb, --n-jobs)
python -m src.forecasting.run_ml_experiments --processed-dir data/processed --experiments-dir <out_ml> --baseline-dir experiments/phase5/baselines --reports-dir <out_reports> --n-jobs 2

# Phase 5.4.2 Batch 3: Held-Out December Evaluation
python -m src.forecasting.ml_heldout_evaluation --processed-dir data/processed --ml-dir experiments/phase5/ml --baseline-preds experiments/phase5/baselines/baseline_test_predictions.parquet --reports-dir <out_reports>
```

Read-only Phase 6 programmatic entry points (preserving frozen inputs/artifacts):

```python
from src.anomaly_detection.december_evaluation import run_locked_december_evaluation
from src.anomaly_detection.post_evaluation_audit import run_phase6_7_post_evaluation_audit
```

---

## 5. Cross-OS Reproducibility Diagnostics & Google Colab Status

- **Windows vs. Google Colab Parity (`reports/phase5_windows_colab_reproducibility_final_closure.md`):** On the `(total_demo, h=1, state, cutoff=2025-11-09)` fold (`679` train, `252` val), prepared dataset tensors (`d063c1c8...`, `62f29b5f...`, `18ad698c...`, `57712b75...`) and `HistGradientBoostingRegressor` (`684763ad...`, `78d1d4c8...`) replicated **bit-for-bit** across Windows 11 and Linux Google Colab. However, `XGBRegressor(tree_method="hist")` diverged across OS binaries/OpenMP even at `n_jobs=1` (`MAE 2,364.89` Windows vs `2,226.13` Colab). Therefore, official `.joblib` artifact lineage is anchored to the Windows SHA-256 manifests.
- **Colab Notebooks (`notebooks/phase5/`):** Local readiness checks verified checksum parity on the `7` staged dataset files (`8.57 MB`); live interactive Colab VM + Google Drive execution remains `PENDING` ([phase5_3_1_1_live_colab_verification_report.md](../reports/phase5/phase5_3_1_1_live_colab_verification_report.md)).
