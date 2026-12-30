# Phase 5.3.1.2 — Google Colab Live Environment & Drive Execution Readiness Report

- **Phase Status:** **`READY_FOR_LIVE_EXECUTION (LIVE COLAB RUN PENDING USER APPROVAL)`**
- **Generated Date:** `2026-12-30`
- **Important Honesty Statement:** Live Google Colab CPU VM execution and interactive Google Drive mounting (`google.colab.drive.mount`) have **NOT** occurred in this offline Windows environment. Nothing in this report claims completed live Colab execution. All local files, manifests, checksums, dependency metadata, and offline readiness tests were executed and verified locally.
- **Model Training Status:** **`0` models retrained or modified** during this preparation task. Protected Phase 1–5.5.1 artifacts and read-only `UIDAI/` remain completely untouched.

---

## 1. Files Inspected

| Category | Exact Paths Inspected | Key Verification Findings |
|---|---|---|
| **Existing Colab Notebooks & Setup** | [phase5_3_1_colab_environment_setup.ipynb](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/notebooks/phase5/phase5_3_1_colab_environment_setup.ipynb), [phase5_3_2_baseline_experiments.ipynb](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/notebooks/phase5/phase5_3_2_baseline_experiments.ipynb) | Detected path nesting nuance: `5.3.1` stages inputs into `datasets/data/processed/feature_store/*.parquet`, whereas `5.3.2` queried `datasets/feature_store/*.parquet` (`5.3.1.2` aligns explicitly with `datasets/data/processed/`). |
| **Phase 5.3.2 Entrypoint** | [baseline_experiment.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/baseline_experiment.py) | Supports explicit `--processed-dir`, `--experiments-dir`, `--reports-dir`, `--cache-parquet` flags for full output isolation. |
| **Phase 5.4.2 Batch 2 Entrypoint** | [run_ml_experiments.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/run_ml_experiments.py), [phase5_4_ml.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase5_4_ml.yaml) | Supports `--processed-dir`, `--experiments-dir`, `--baseline-dir`, `--reports-dir`, `--pilot`, `--no-xgb`, `--n-jobs` (`LOKY_MAX_CPU_COUNT=2` default). Uses cutoffs `2025-11-09, 2025-11-16, 2025-11-23`; never trains on December (`target_date < 2025-12-01`). |
| **Phase 5.4.2 Batch 3 Entrypoint** | [ml_heldout_evaluation.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/forecasting/ml_heldout_evaluation.py) | Supports `--processed-dir`, `--ml-dir`, `--baseline-preds`, `--reports-dir`; writes `ml_heldout_december_predictions.parquet` inside `--ml-dir/heldout_december/` (requires isolated copy of `ml_dir` when verifying frozen artifacts without touching repo files). |
| **Frozen Manifests & Configs** | [baseline_validation_selection_manifest.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase5/baselines/baseline_validation_selection_manifest.json), [ml_validation_selection_manifest.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase5/ml/ml_validation_selection_manifest.json) | Exact SHA-256 checksums (`863e67e7...` and `5bb71db6...`) verified locally for all `20` Batch 2 `.joblib` artifacts and `7` prepared dataset files. |

---

## 2. Dependencies & Compatibility Notes ([requirements-colab.txt](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/requirements-colab.txt))

Observed exact local versions and `Requires-Python` constraints:

| Package | Local Pinned Version | `Requires-Python` | Colab Compatibility & Unpickling Caution |
|---|---|---|---|
| `pandas` | `2.3.3` | `>=3.9` | Compatible cleanly on Colab CPU runtimes. |
| `numpy` | `2.6.0` | **`>=3.12`** | Uses `numpy==2.6.0` on Python `>=3.12`; falls back to `<2.6.0` on Python `<3.12` (note: unpickling Python 3.13 / NumPy 2.6 `.joblib` files on older NumPy/sklearn should be tested or reproduced cleanly from source via Batch 2). |
| `pyarrow` | `21.0.0` | `>=3.9` | Selective Parquet reader & Snappy cache verified. |
| `scikit-learn` | `1.8.0` | **`>=3.11`** | Required for `TargetEncoder`, native `NaN` in `RandomForestRegressor`, and loading frozen Batch 2 `.joblib` pipelines cleanly. |
| `xgboost` | `3.2.0` | `>=3.10` | Histogram CPU comparator (`tree_method="hist"`). |
| `matplotlib` | `3.11.2` | `>=3.11` | Baseline comparison visualizations (`phase5_3_2`). |
| `seaborn` | `0.13.2` | `>=3.8` | EDA/chart styling support. |
| `psutil` | `6.1.1` | `>=2.7` | Process RSS & system memory telemetry. |
| `joblib` | `1.5.3` | `>=3.9` | Model artifact serialization/loading + SHA verification. |
| `PyYAML` | `6.0.3` | `>=3.8` | Loads `configs/phase5_4_ml.yaml`. |
| `pytest` / `nbformat` | `9.1.1` / `5.10.4` | `>=3.10` / `>=3.8` | Offline validation & notebook schema verification. |

---

## 3. Required Google Drive Folder Layout & Isolation Architecture

To prevent any Colab run from overwriting frozen Phase 1–5.5.1 repository artifacts or frozen `.joblib` models, inputs live under a read-only `datasets/` staging tree while all Colab outputs write into a timestamped or isolated `colab_runs/<RUN_ID>/` namespace:

```text
MyDrive/UIDAI_Intelligence_Platform/
├── datasets/
│   ├── cache/
│   │   └── forecast_dataset_phase5_2.parquet                 (optional 7.96 MB Snappy cache)
│   └── data/
│       └── processed/
│           ├── feature_store/
│           │   ├── national_daily_features.parquet           (68,761 B)
│           │   ├── state_daily_features.parquet              (754,243 B)
│           │   ├── district_daily_features.parquet           (7,542,009 B)
│           │   └── district_summary_features.parquet         (131,693 B)
│           └── forecasting/
│               ├── forecast_dataset_manifest.csv             (963 B)
│               ├── forecast_eligibility_summary.csv          (67,362 B)
│               └── forecast_split_summary.csv                (6,403 B)
├── frozen_reference/                                         (read-only copy for frozen Batch 3 parity check)
│   ├── baseline_test_predictions.parquet
│   ├── ml_validation_selection_manifest.json
│   └── artifacts/                                            (20 frozen .joblib + 20 .metadata.json files)
└── colab_runs/
    └── <RUN_ID>/                                             (isolated writable outputs per live Colab run)
        ├── experiments/
        │   └── phase5/
        │       ├── baselines/
        │       └── ml/
        │           ├── artifacts/
        │           └── heldout_december/
        ├── reports/
        │   └── phase5/
        └── logs/
```

---

## 4. Verified Input Checksums (`11` Critical Files)

All `11` required input, config, and frozen reference files were verified locally prior to Colab deployment:

| File Path | Size (Bytes) | Verified SHA-256 |
|---|---:|---|
| `data/processed/feature_store/national_daily_features.parquet` | 68,761 | `42b7c5c170ae162e202d0be767ff88bedab86c8ba7d17dc79ed240de7e316df1` |
| `data/processed/feature_store/state_daily_features.parquet` | 754,243 | `2d188be5c609f72bdb2d046fb7df1de5c3b14ef4889f8e1307040bdada629030` |
| `data/processed/feature_store/district_daily_features.parquet` | 7,542,009 | `ee73086e4efa16a19a3c8399d620ae36aba1b0c5edca9b20bd53137f1946ee0c` |
| `data/processed/feature_store/district_summary_features.parquet` | 131,693 | `41665dbb96fe2d41161cacad25a390aefaeec1497818f9ec38921ab4e1c563fe` |
| `data/processed/forecasting/forecast_dataset_manifest.csv` | 963 | `89192df38b8d7a765586680e48a2640d17ec721f82142e1c57bc572afd1b253e` |
| `data/processed/forecasting/forecast_eligibility_summary.csv` | 67,362 | `c9e5a146204f32be20491bb4bedd046e93ea7230df3288a86828be07475d89e5` |
| `data/processed/forecasting/forecast_split_summary.csv` | 6,403 | `c636322b13aa58c5d9d237276f307df1dd29caa687ab1953d81ad60c03405d89` |
| `configs/phase5_4_ml.yaml` | 6,036 | `acf308e73172f2ced9f3a9d3350273639e04bd670ca73f16f1c10935b1f6dfa1` |
| `experiments/phase5/baselines/baseline_validation_selection_manifest.json` | 12,597 | `863e67e7206737e0682c559f288b4d47bdf6214134d794be355415cba69e2809` |
| `experiments/phase5/baselines/baseline_test_predictions.parquet` | 1,373,117 | `4ec99b7e18c6e7da42c91613356e04624bfc1a51514ee72e5a97b1d06e1dee58` |
| `experiments/phase5/ml/ml_validation_selection_manifest.json` | 12,712 | `5bb71db6c823f35d6009daf65d3715c69e1b25a5c43414d3b785f8d3c4ac9d5b` |

---

## 5. Reproducible Isolated Execution Sequence (To Run Only When Approved in Colab)

Executed inside [phase5_3_1_2_colab_live_execution_readiness.ipynb](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/notebooks/phase5/phase5_3_1_2_colab_live_execution_readiness.ipynb) using explicit flags pointing all writes to `COLAB_RUN_DIR = /content/drive/MyDrive/UIDAI_Intelligence_Platform/colab_runs/<RUN_ID>`:

1. **Preflight (Safe Read-Only Diagnostics + Hash Verification):**
   ```bash
   python -m pytest tests/test_phase5_3_1_2_colab_readiness.py tests/test_phase5_4_2_ml_features.py -v
   ```
2. **Step A — Phase 5.3.2 Baseline Reproduction (Isolated Output):**
   ```bash
   python -m src.forecasting.baseline_experiment \
     --processed-dir "$COLAB_PROCESSED_DIR" \
     --experiments-dir "$COLAB_RUN_DIR/experiments/phase5/baselines" \
     --reports-dir "$COLAB_RUN_DIR/reports/phase5"
   ```
3. **Step B — Phase 5.4.2 Batch 2 Validation ML Reproduction (`target_date < 2025-12-01` Strictly):**
   ```bash
   python -m src.forecasting.run_ml_experiments \
     --processed-dir "$COLAB_PROCESSED_DIR" \
     --experiments-dir "$COLAB_RUN_DIR/experiments/phase5/ml" \
     --baseline-dir "$COLAB_RUN_DIR/experiments/phase5/baselines" \
     --reports-dir "$COLAB_RUN_DIR/reports" \
     --n-jobs 2
   ```
   *(Optional fast smoke check first: append `--pilot` to run `state | total_bio | h=1` pilot only without altering artifacts.)*
4. **Step C — Phase 5.4.2 Batch 3 Held-Out December Evaluation (Isolated Output):**
   ```bash
   python -m src.forecasting.ml_heldout_evaluation \
     --processed-dir "$COLAB_PROCESSED_DIR" \
     --ml-dir "$COLAB_RUN_DIR/experiments/phase5/ml" \
     --baseline-preds "$COLAB_RUN_DIR/experiments/phase5/baselines/baseline_test_predictions.parquet" \
     --reports-dir "$COLAB_RUN_DIR/reports"
   ```
   *(Note: No December target ever enters Step B; Step B asserts `december_test_accessed == False` and `december_test_evaluated == False` before persisting `20` cutoff models.)*

---

## 6. Expected Isolated Outputs & Benchmarks

| Stage | Expected Outputs Inside `$COLAB_RUN_DIR/` | Measured Local CPU Benchmark | Expected Colab Checks |
|---|---|---|---|
| **Baseline Reproduction** | `baseline_validation_selection_manifest.json`, `baseline_test_predictions.parquet`, `baseline_test_metrics.csv`, `5` plots | `1,852.39s`, `467.86 MB` peak traced RAM | Exact `12`-combo selection parity; `69,893` test rows (`100%` frozen cov) |
| **Batch 2 ML Validation** | `ml_validation_selection_manifest.json`, `ml_validation_predictions.parquet` (`341,256` rows, `0` Dec rows), `20` `.joblib` + `.metadata.json`, `240` cutoff rows, `96` comparisons | `616.86s`, `298.68 MB` max RSS | `dec_rows = 0`; `8` winning configs match `ml_validation_selection_manifest.json` |
| **Batch 3 Held-Out Test** | `ml_heldout_december_predictions.parquet`, `phase5_4_2_batch3_*` CSV/JSON/MD reports | `33.65s`, `194.15 MB` max RSS | `69,801` scored rows (`4` ML wins, `4` baseline wins on WAPE) |

---

## 7. Known Memory, Runtime & Environment Risks

1. **Google Colab Free-Tier CPU Count & Idle/Session Timeout Risk:** Phase 5.3.2 (`~31 min` on `12` CPUs) + Batch 2 (`~10.3 min` with `2` jobs) approaches `~42+ min` total wall-clock execution; a free-tier Colab VM (`2` vCPUs, `~12.67 GB` RAM) can take longer on the baseline loop (`~45–75 min`) and may disconnect if browser focus drops cleanly. Running Step A first cleanly to persistent Drive storage before Step B/C decouples checkpoint risk.
2. **Python / scikit-learn `.joblib` ABI Compatibility Risk:** Local frozen `.joblib` models were serialized under `Python 3.13.1`, `scikit-learn 1.8.0`, `numpy 2.6.0`, and `xgboost 3.2.0`. If the Colab VM uses an older Python runtime (`<3.11`), unpickling local `.joblib` binaries directly can raise `ValueError`/`AttributeError` — in that case, reproducing Batch 2 from source (Step B) inside the isolated Colab directory regenerates compatible native artifacts deterministically with `random_seed=42`.
3. **Google Drive I/O Latency:** Writing `20` `.joblib` models and large Parquet files (`~13–15 MB` total per run) over FUSE-mounted `/content/drive` is slower than local NVMe; running compute against `/content/` local VM scratch or selective Parquets and syncing checkpoints to Drive avoids FUSE stalls.
4. **Repository Clone Conflict Prevention:** Always isolate `--experiments-dir`, `--baseline-dir`, and `--reports-dir` outside `/content/uidai-intelligence-platform/` so git working tree and frozen Phase 1–5.5.1 artifacts remain clean.
