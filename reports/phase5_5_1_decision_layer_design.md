# Phase 5.5.1 — Forecasting Decision Layer Policy Design

- **Document Status:** `PROPOSED_DESIGN_ONLY` (Design & Output Contract Specification; Zero Code Implemented, Zero Models Retrained, Not Active Production)
- **Generated Date:** `2026-12-30`
- **Governing Config (Proposed):** [phase5_5_decision_policy.yaml](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/configs/phase5_5_decision_policy.yaml)
- **Structured Routing Ledger:** [phase5_5_1_routing_matrix.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_5_1_routing_matrix.csv)
- **Unified Schema Specification:** [phase5_5_1_forecast_output_contract.md](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_5_1_forecast_output_contract.md)

---

## 1. Executive Purpose & Non-Production Boundaries

Phase 5.4.2 Batch 3 proved that frozen validation-selected ML models outperform frozen Phase 5.3.2 statistical baselines on held-out December 2025 WAPE in **4 of 8 combinations** while underperforming baselines in the remaining **4 of 8 combinations**, with positive prediction bias across all 8 settings due to November-to-December shifts and frozen pre-December model cutoffs. Consequently, blanket ML deployment would degrade accuracy on half the operational forecasting surface.

This document specifies a **deterministic, auditable routing and abstention policy** grounded exclusively in:
- [PHASE_5_CONSOLIDATED_FORECASTING_RESEARCH_REPORT.md](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/PHASE_5_CONSOLIDATED_FORECASTING_RESEARCH_REPORT.md)
- [baseline_validation_selection_manifest.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase5/baselines/baseline_validation_selection_manifest.json) (`SHA-256: 863e67e7206737e0682c559f288b4d47bdf6214134d794be355415cba69e2809`) & [baseline_test_metrics.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase5/baselines/baseline_test_metrics.csv)
- [ml_validation_selection_manifest.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase5/ml/ml_validation_selection_manifest.json) (`SHA-256: 5bb71db6c823f35d6009daf65d3715c69e1b25a5c43414d3b785f8d3c4ac9d5b`)
- [phase5_4_2_batch3_heldout_test_results.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_4_2_batch3_heldout_test_results.csv), [phase5_4_2_batch3_ml_vs_baseline_comparison.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_4_2_batch3_ml_vs_baseline_comparison.csv), and [phase5_4_2_batch3_geography_error_analysis.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_4_2_batch3_geography_error_analysis.csv)

**Strict Non-Overclaiming Boundaries:**
- No model in this policy is declared production-ready; weekly rolling refits (`2025-11-30..2025-12-28`) and conformal uncertainty intervals remain **unvalidated future work**.
- Frozen validation selections are preserved untouched; retrospective December baseline comparisons are analyzed separately for risk assessment without replacing frozen benchmark pairs.
- National-grain forecasting remains strictly **`baseline-only`** (`n_train <= 19` pre-validation).

---

## 2. Routing Status Taxonomy

| Status Enum | Deterministic Assignment Rule | Operational Routing Semantics |
|---|---|---|
| `ML_CANDIDATE` | Frozen ML beats frozen baseline on **both** Stage 1 validation (`>1.5 pp`) and Stage 2 held-out December (`>1.0 pp`) AND improves MAE, RMSE, and macro-geography MAE simultaneously without conflicting retrospective risk flags. | Authorized as primary ML candidate in candidate evaluation (with explicit monitoring of positive bias & low-volume WAPE). |
| `CONDITIONAL_CANDIDATE` | Frozen ML improves December WAPE vs. frozen baseline, **but** fails one or more stability criteria (marginal `<1.0 pp` gain, Stage 1 validation loss, worse RMSE, elevated bias, or beaten meaningfully by retrospective `dow_median`). | **Conservative default routes to frozen baseline**; frozen ML is restricted to controlled shadow/diagnostic comparison until rolling-refit validation resolves drift/variance gaps. |
| `BASELINE_PREFERRED` | Frozen Phase 5.3.2 baseline outperforms frozen ML on held-out December WAPE, MAE, and macro-geography MAE. | Routes strictly to frozen Phase 5.3.2 statistical baseline; frozen ML model is retained only as historical benchmark reference. |
| `INSUFFICIENT_EVIDENCE` | Scope/cohort lacks valid empirical coverage or continuity (e.g., `total_enroll` December gap, `age_18_greater`, `h=14`/`h=30`, `48` excluded districts outside `759`-district cohort, or `national` standalone ML). | Requests are **abstained** (or routed to reference baseline strictly at national grain where documented) with an explicit reason code. |

---

## 3. Complete Policy Specification for All 8 Approved Combinations

### 3.1 Summary Matrix (`phase5_5_1_routing_matrix.csv`)

*(All validation metrics reflect the exact matched `individual_available` validation cohort in `baseline_validation_metrics.csv`; all December metrics reflect `100.0%` coverage on identical observed December targets `2025-12-02..2025-12-29`.)*

| Combo (`grain \| target \| h`) | Frozen ML Config (`Cutoff`) | Frozen Baseline | ML Val WAPE | Base Val WAPE | ML Dec WAPE | Base Dec WAPE | Dec WAPE Delta | ML / Base MAE | ML / Base Bias | ML / Base Macro Geo MAE | Routing Status | Active Routed Candidate |
|---|---|---|---:|---:|---:|---:|---:|---|---|---|---:|---|
| `district \| total_demo \| h=1` | `random_forest__d10` (`11-23`) | `expanding_mean` | 40.28% | 47.16% | 37.72% | 43.28% | **-5.56 pp** | 127.65 / 146.46 | +7.69 / +23.81 | 126.40 / 145.05 | **`ML_CANDIDATE`** | `random_forest__d10` (`ml`) |
| `state \| total_demo \| h=1` | `xgb_hist__l2_d4` (`11-23`) | `expanding_mean` | 36.25% | 41.86% | 34.41% | 37.27% | **-2.86 pp** | 2,430.54 / 2,632.73 | +537.59 / +493.70 | 2,430.54 / 2,632.73 | **`ML_CANDIDATE`** | `xgb_hist__l2_d4` (`ml`) |
| `district \| total_bio \| h=1` | `xgb_hist__l2_d4` (`11-23`) | `expanding_mean` | 35.65% | 37.48% | 43.32% | 43.56% | **-0.24 pp** | 192.42 / 193.46 | +56.21 / -24.34 | 189.50 / 190.29 | **`CONDITIONAL_CANDIDATE`** | `expanding_mean` (`baseline` safe default; ML shadow) |
| `state \| total_demo \| h=7` | `random_forest__d14` (`11-16`) | `expanding_mean` | 46.91% | 41.28% | 37.35% | 39.07% | **-1.72 pp** | 2,563.26 / 2,681.50 | +544.26 / +728.50 | 2,563.26 / 2,681.50 | **`CONDITIONAL_CANDIDATE`** | `expanding_mean` (`baseline` safe default; ML shadow) |
| `state \| total_bio \| h=1` | `random_forest__d10` (`11-23`) | `dow_median` | 33.91% | 33.30% | 46.08% | 43.70% | **+2.38 pp** | 4,155.50 / 3,940.85 | +959.90 / -247.17 | 4,027.53 / 3,820.02 | **`BASELINE_PREFERRED`** | `dow_median` (`baseline`) |
| `district \| total_bio \| h=7` | `xgb_hist__l2_d4` (`11-16`) | `dow_median` | 39.72% | 38.83% | 47.84% | 46.13% | **+1.71 pp** | 205.67 / 198.33 | +33.04 / -18.81 | 201.25 / 194.04 | **`BASELINE_PREFERRED`** | `dow_median` (`baseline`) |
| `state \| total_bio \| h=7` | `hist_gbr__l2_d6` (`11-16`) | `dow_median` | 37.55% | 34.01% | 54.41% | 49.81% | **+4.59 pp** | 4,691.24 / 4,295.18 | +1,139.71 / +362.75 | 4,522.47 / 4,119.89 | **`BASELINE_PREFERRED`** | `dow_median` (`baseline`) |
| `district \| total_demo \| h=7` | `xgb_hist__l1_d4` (`11-16`) | `expanding_mean` | 48.08% | 46.82% | 48.56% | 45.21% | **+3.35 pp** | 159.77 / 148.74 | +29.44 / +35.05 | 158.15 / 147.24 | **`BASELINE_PREFERRED`** | `expanding_mean` (`baseline`) |

### 3.2 Per-Combination Evidence & Policy Rationale (Including Retrospective `dow_median` Separation)

1. **`district | total_demo | h=1` -> `ML_CANDIDATE`**
   - **Evidence:** `random_forest__d10` (`cutoff=2025-11-23`, `20,271` Dec rows, `100%` coverage) dominates frozen `expanding_mean` across validation (`-6.88 pp`), December WAPE (`-5.56 pp`), MAE (`-18.82`), RMSE (`220.46` vs. `252.11`), macro-geo MAE (`126.40` vs. `145.05`), and bias (`+7.69` vs. `+23.81`), winning in `556 / 759` (`73.3%`) districts.
   - **Retrospective Comparison (Separate):** Outperforms even the strongest retrospective non-selected December baseline (`dow_median`: `39.58%` WAPE, `133.94` MAE, `132.64` macro-geo MAE) by `-1.86 pp`.
   - **Limitations:** `8 / 759` districts exceed `100%` WAPE (e.g., `Manipur | Tamenglong` `263.51%`, MAE `74.2`); model remains frozen at `2025-11-23` without calibrated intervals.

2. **`state | total_demo | h=1` -> `ML_CANDIDATE`**
   - **Evidence:** `xgb_hist__l2_d4` (`cutoff=2025-11-23`, `972` Dec rows) improves over frozen `expanding_mean` across Stage 1 validation (`-5.61 pp`) and December test WAPE (`-2.86 pp`), MAE (`-202.19`), RMSE (`5,054.34` vs. `5,437.63`), and macro-geo MAE (`2,430.54` vs. `2,632.73`), beating the baseline in `20 / 36` states.
   - **Retrospective Comparison (Separate):** Retrospective December `dow_median` (`34.24%` WAPE, `2,418.14` MAE, `+112.83` bias) virtually ties frozen ML (`34.41%`, `+0.18 pp`), reminding downstream monitors that `dow_median` offers a competitive low-complexity benchmark if drift increases.
   - **Limitations:** ML positive bias increased from `+38.70` (val) to `+537.59` (Dec); `9 / 36` low-volume states/UTs exceed `100%` WAPE (`Lakshadweep`: `3,259.46%` on MAE `350.1`).

3. **`district | total_bio | h=1` -> `CONDITIONAL_CANDIDATE` (Marginal & Retrospective Caution)**
   - **Evidence:** `xgb_hist__l2_d4` (`cutoff=2025-11-23`, `17,538` Dec rows) improved validation WAPE (`35.65%` vs. `37.48%`, `-1.82 pp`), yet yielded only a **marginal `-0.24 pp` advantage** over frozen `expanding_mean` in December (`43.32%` vs. `43.56%`; MAE `192.42` vs. `193.46`; macro-geo MAE `189.50` vs. `190.29`). Meanwhile, **RMSE deteriorated** (`330.74` vs. `320.46`), **positive bias worsened (`+56.21` vs. `-24.34`, positive in `591/759` districts)**, validation-to-test WAPE drifted `+7.67 pp`, and ML outperformed `expanding_mean` in barely half the cohort (`381 / 759` = `50.2%`).
   - **Retrospective `dow_median` Comparison (Critical Separate Check):** In Phase 5.3.2 Stage 1 validation, `dow_median` (`37.60%` individual / `37.59%` common) trailed `expanding_mean` (`37.48%`) by only `0.12%` (`competitive_with_dow_median_within_0.33pct`). On December test (`baseline_test_metrics.csv`, `retrospective_benchmark_only_not_for_selection=True`), **`dow_median` achieved `42.24%` WAPE, `187.61` MAE, `319.74` RMSE, and `184.53` macro-geo MAE—beating frozen ML by `1.08 pp` WAPE and `4.81` MAE**. Because retrospective results never replace frozen validation selections, the frozen benchmark pair (`expanding_mean`) stays intact, while `xgb_hist__l2_d4` is strictly downgraded to **`CONDITIONAL_CANDIDATE`** (safe default = frozen `expanding_mean`; ML authorized for shadow diagnostics only).

4. **`state | total_demo | h=7` -> `CONDITIONAL_CANDIDATE`**
   - **Evidence:** Although `random_forest__d14` (`cutoff=2025-11-16`, `756` Dec rows) beat frozen `expanding_mean` on December WAPE (`37.35%` vs. `39.07%`, `-1.72 pp`), MAE (`-118.24`), macro-geo MAE, and `26 / 36` states, it **lost Stage 1 validation by `+5.63 pp` (`46.91%` vs. `41.28%`)**, suffered **higher December RMSE** (`5,671.87` vs. `5,602.86`), carried `+544.26` positive bias, and trained on only `536` state-level rows due to `h=7` purging.
   - **Retrospective Comparison (Separate):** Retrospective December `dow_median` achieved `35.25%` WAPE (`2,418.96` MAE, `+319.06` bias), beating ML by `2.10 pp`. Accordingly, this combination is governed as `CONDITIONAL_CANDIDATE`.

5. **`state | total_bio | h=1` -> `BASELINE_PREFERRED` (`dow_median`)**
   - **Evidence:** Frozen `dow_median` beat `random_forest__d10` on both validation (`33.30%` vs. `33.91%`, `-0.61 pp`) and December test (`43.70%` vs. `46.08%`, `-2.38 pp` ML deterioration; MAE `3,940.85` vs. `4,155.50`; RMSE `7,819.66` vs. `8,348.80`; macro-geo MAE `3,820.02` vs. `4,027.53`). ML experienced `+12.17 pp` validation-to-test drift and `+959.90` bias (`33/36` states positive).

6. **`district | total_bio | h=7` -> `BASELINE_PREFERRED` (`dow_median`)**
   - **Evidence:** Frozen `dow_median` outperformed `xgb_hist__l2_d4` on both validation (`38.83%` vs. `39.72%`, `-0.89 pp`) and December (`46.13%` vs. `47.84%`, `-1.71 pp`; MAE `198.33` vs. `205.67`; macro-geo MAE `194.04` vs. `201.25`), winning in `467 / 759` districts. ML's `2025-11-16` purged cutoff (`10,259` train rows) could not adjust to December's lower biometric level (`+33.04` bias vs. `-18.81`).

7. **`state | total_bio | h=7` -> `BASELINE_PREFERRED` (`dow_median`)**
   - **Evidence:** Frozen `dow_median` cleanly beat `hist_gbr__l2_d6` in validation (`34.01%` vs. `37.55%`, `-3.54 pp`) and December (`49.81%` vs. `54.41%`, `-4.59 pp`; MAE `4,295.18` vs. `4,691.24`; macro-geo MAE `4,119.89` vs. `4,522.47`). ML exhibited the largest validation-to-test drift (`+16.86 pp`), `+1,139.71` bias, `13/36` states `>100%` WAPE (`Lakshadweep` `3,866.80%`), and beat the baseline in only `8 / 36` states.

8. **`district | total_demo | h=7` -> `BASELINE_PREFERRED` (`expanding_mean`)**
   - **Evidence:** Frozen `expanding_mean` outperformed `xgb_hist__l1_d4` on both validation (`46.82%` vs. `48.08%`, `-1.27 pp`) and December (`45.21%` vs. `48.56%`, `-3.35 pp`; MAE `148.74` vs. `159.77`; RMSE `255.46` vs. `306.43`; macro-geo MAE `147.24` vs. `158.15`), while retrospective `dow_median` reached `40.31%` WAPE descriptively.

### 3.3 National Grain Rule (`BASELINE_ONLY`)
All four national combinations (`total_bio`/`total_demo` × `h=1`/`h=7`) remain permanently barred from standalone ML routing (`UNSUPPORTED_NATIONAL_ML` if ML requested) because pre-validation history (`8–19` training points, `4–14` validation points) is severely underpowered. National operational reference forecasts route solely to Phase 5.3.2 frozen baselines (`expanding_mean` bio `h=1`, `last_observation` bio `h=7`, `dow_median` demo `h=1`, `expanding_median` demo `h=7`).

---

## 4. Decision Layer Architecture Diagrams

### 4.1 Forecast Request & Eligibility Validation

```mermaid
flowchart TD
    Req["Forecast Request: geography_level, geography_id, target_name, forecast_horizon, origin_date"] --> S1{"target in {total_bio, total_demo} AND h in {1, 7}?"}
    S1 -- "No" --> AB1["ABSTAIN: UNKNOWN_TARGET / UNKNOWN_HORIZON"]
    S1 -- "Yes" --> S2{"geography_level in {district, state, national}?"}
    S2 -- "No" --> AB2["ABSTAIN: UNKNOWN_GRAIN"]
    S2 -- "Yes" --> S3{"geography_id in Approved Cohort?"}
    S3 -- "No (Unknown or 48 Excluded Districts)" --> AB3["ABSTAIN: UNKNOWN_GEOGRAPHY_ID / EXCLUDED_DISTRICT_COHORT"]
    S3 -- "Yes" --> S4{"Observed History >= 14 of Last 30d at origin t?"}
    S4 -- "No" --> AB4["ABSTAIN: INSUFFICIENT_ORIGIN_HISTORY"]
    S4 -- "Yes" --> S5{"Predictor Schema Exact (26 cols) AND Zero +/-Inf?"}
    S5 -- "No" --> AB5["ABSTAIN: MISSING_REQUIRED_FEATURES / NON_FINITE_FEATURE_VALUE"]
    S5 -- "Yes" --> OK["ELIGIBLE: Forward to Deterministic Router"]
```

### 4.2 ML-versus-Baseline Routing Flow

```mermaid
flowchart TD
    EL["ELIGIBLE Request"] --> NAT{"geography_level == national?"}
    NAT -- "Yes" --> NB["Route: GENERATED_BASELINE (Phase 5.3.2 Frozen National Baseline)"]
    NAT -- "No (district or state)" --> LK{"Lookup (grain, target, h) in Phase 5.5.1 Routing Matrix"}
    LK -- "ML_CANDIDATE (demo h=1 district/state)" --> ART{"Artifact Present & SHA-256 Verified?"}
    ART -- "Yes" --> ML["Route: GENERATED_ML (Load Frozen Batch 2 Artifact)"]
    ART -- "No" --> AB_ART["ABSTAIN: MISSING_MODEL_ARTIFACT / ARTIFACT_HASH_MISMATCH (Do Not Silently Swap Model)"]
    LK -- "CONDITIONAL_CANDIDATE (bio h=1 dist; demo h=7 state)" --> MODE{"Conservative Production Mode (Default)?"}
    MODE -- "Yes (Default)" --> BASE["Route: GENERATED_BASELINE (Frozen Baseline Winner)"]
    MODE -- "Shadow Eval Flag Only" --> ART
    LK -- "BASELINE_PREFERRED (bio state h1/h7, bio dist h7, demo dist h7)" --> BASE
    LK -- "INSUFFICIENT_EVIDENCE" --> AB_IE["ABSTAIN: UNSUPPORTED_MODEL_CONFIG / INSUFFICIENT_EVIDENCE"]
```

### 4.3 Abstention & Semantic Preservation Handling

```mermaid
flowchart TD
    INP["Raw Origin Inputs & History Ledger"] --> CHK{"Evaluate Missingness & Eligibility"}
    CHK -- "Obs exists & value == 0.0" --> Z["Preserve Genuine Zero (target_observed=True; Eligible for Features/Scoring)"]
    CHK -- "Calendar Date Gap (No Source Record)" --> M["Preserve NaN Missing Observation (NEVER Coerce to 0.0)"]
    CHK -- "Missing Required Anchor (e.g., Seasonal lag-7)" --> U["ABSTAIN: UNOBSERVED_REQUIRED_LAG_NO_SUBSTITUTION"]
    CHK -- "48 Excluded Districts / Out-of-Scope" --> I["ABSTAIN: EXCLUDED_DISTRICT_COHORT / UNKNOWN_*"]
    M --> FE["Pass NaN to Tree Native Branching / Flag Indicator"]
    FE --> OUT["Emit ABSTAINED or GENERATED_* Record under Common Schema"]
```

### 4.4 Forecast Output Generation

```mermaid
flowchart LR
    R["Routed & Verified Model or Baseline"] --> P["Compute Point Prediction (ML clip>=0 or Stateless Baseline)"]
    P --> F{"Finite Non-Negative Float?"}
    F -- "No" --> AB["Emit forecast_status=ABSTAINED + Reason Code"]
    F -- "Yes" --> ATT["Attach Provenance: artifact_sha256, cutoff_date, routing_status, quality flags"]
    ATT --> UNC["Set uncertainty_status = UNAVAILABLE_NOT_CALIBRATED; intervals = null"]
    UNC --> VAL["Validate Against Output Contract Invariants"]
    VAL --> EMIT["Emit Unified Output Record (ML and Baseline Identical Schema)"]
```

---

## 5. Forecast Eligibility, Abstention & Semantic Preservation Rules

Every forecast request passes strict deterministic gates. **Missing observations (`NaN`) are NEVER coerced to `0.0`**, **observed zeroes (`0.0`) remain valid data**, and **invalid/corrupted artifacts NEVER silently fall back** to another unverified model without explicit `ABSTAINED` failure emission:

| Category | Reason Code | Trigger Condition | Semantic Rule Preserved |
|---|---|---|---|
| **Scope** | `UNKNOWN_TARGET`, `UNKNOWN_HORIZON`, `UNKNOWN_GRAIN` | Unsupported target/horizon/grain | Fail closed cleanly |
| **National ML Guard** | `UNSUPPORTED_NATIONAL_ML` | ML requested for `geography_level == 'national'` | National baseline-only invariant |
| **Geography Cohort** | `UNKNOWN_GEOGRAPHY_ID`, `EXCLUDED_DISTRICT_COHORT` | Absent from canonical `36` states/`807` districts/`ALL_INDIA`, or in `48` excluded districts (`<80` union or `<60` bio/demo Sep–Dec days) | Distinguishes ineligible geography cleanly from zero activity |
| **History Gate** | `INSUFFICIENT_ORIGIN_HISTORY`, `INSUFFICIENT_BASELINE_HISTORY` | `< 14` observed days in `[t-29, t]` for ML/framework or insufficient baseline history | Missing days kept `NaN`, not padded |
| **Feature & Numeric Integrity** | `MISSING_REQUIRED_FEATURES`, `NON_FINITE_FEATURE_VALUE`, `NEGATIVE_OR_INVALID_OBSERVED_TARGET` | Schema column missing or `+inf`/`-inf` encountered (whereas legitimate `NaN` lags remain allowed for tree models!) | Enforces Batch 1.1 `validate_numerical_finiteness` |
| **Unavailable Prediction** | `UNOBSERVED_REQUIRED_LAG_NO_SUBSTITUTION` | A lag-specific baseline anchor is unobserved | Distinguishes unavailable prediction from zero |
| **Artifact Security** | `MISSING_MODEL_ARTIFACT`, `ARTIFACT_HASH_MISMATCH`, `UNSUPPORTED_MODEL_CONFIG`, `FEATURE_SCHEMA_MISMATCH` | Missing `.joblib`/`.metadata.json`, SHA-256 mismatch vs. frozen Batch 2 manifest, or predictor list `!= 26` cols | Rejects tampered or mismatched artifacts immediately |

---

## 6. Geographic and Metric Safeguards

1. **Multi-Metric Mandatory Reporting:** Pooled `WAPE` is scale-weighted (`sum(|err|) / sum(actual)`), letting large jurisdictions dominate national aggregates. All policy reviews and future monitoring dashboards must require **`micro_wape` + `micro_mae` + `mean_bias` + `macro_geo_mae` (+ `macro_geo_median_mae`)** together.
2. **Low-Volume District & Small-State/UT Safeguards:** Units with low actual December totals (`actual_sum < 500` or island/NE states such as `Lakshadweep`, `Sikkim | North Sikkim`, `Madhya Pradesh | Pandhurna`, `Manipur`) trigger extreme WAPE percentages (`193%–3,867%`) on modest absolute residuals (`MAE = 12–762`). Policy dashboards must flag `low_volume_denominator_warning = True` when district/state expected volume falls below threshold and inspect `MAE` instead of ranking alarms solely by WAPE.
3. **High-Volume State Concentration Tracking:** District-level errors concentrate heavily in `Maharashtra` (up to `24.1%` error share on `total_demo h=7`), `Uttar Pradesh` (`14.4%–20.4%`), `Bihar`, `Tamil Nadu`, and `West Bengal`. Absolute error budgets should track state-summed residuals alongside individual district error ranks.
4. **Positive Bias Surveillance:** Frozen Batch 3 ML predictions carried universal positive bias (`+7.69` to `+56.21` district; `+537.59` to `+1,139.71` state). Forecasts must never be consumed as unbiased exact demand targets without bias telemetry.
5. **Domain Interpretation Prohibitions:** Operational event volumes reflect recorded biometric/demographic/enrolment transactions only—**never** unique Aadhaar residents, true demographic population denominators, enrolment-centre wait times, underserved service gaps, fraud, or causal policy effects.

---

## 7. Future Monitoring Requirements (Design Only — Not Implemented)

| Monitoring Dimension | Definition & Threshold Focus | Classification by Data Availability |
|---|---|---|
| **Rolling WAPE & MAE** | Track 7-day / 14-day trailing `micro_wape`, `micro_mae`, and `macro_geo_mae` per active `(grain, target, h)` vs. baseline benchmarks. | Available baseline in Phase 5.4.2 Batch 3 (`baseline` reference established); **requires future post-Dec 2025 realized targets** for live operation. |
| **Rolling Prediction Bias** | Track signed residual `mean(y_pred - y_true)` to trigger alerts when directional drift (e.g., Batch 3 `+56` to `+1,140`) persists across `>= 7` days. | Available baseline in Batch 3; **requires future live target outcomes**. |
| **Reporting Completeness** | Daily ratio `observed_units / cohort_size` (`759` districts, `36` states) and consecutive missing-day gap counter (`>= 3` outage days warning). | Baseline distribution computed in Phase 5.1/5.2; **requires future daily ingestion feeds**. |
| **Feature Distribution Drift** | Monitor shifts in `trailing_7d_vs_14d_ratio`, `days_since_last_obs`, and missing-lag fraction vs. `Sep–Nov` training quantiles (`PSI` / `KS`). | Training quantiles extractable from existing Batch 2 slices; live comparison **requires future inference inputs**. |
| **Prediction Distribution Changes** | Detect shifts in `predicted_value` quantiles (`p10, p50, p90`) or spike rate vs. Batch 2/3 empirical predictions (e.g., `>3x` shift alert). | Batch 2/3 distributions available; **requires future inference logs**. |
| **ML-vs-Baseline Champion/Challenger** | Side-by-side WAPE delta comparing active candidate vs. frozen baseline (`expanding_mean` / `dow_median`) and shadow weekly-refit challengers. | **Requires future walk-forward / live observations AND new Phase 5.5+ research validation** (weekly refits unvalidated today). |
| **Artifact SHA-256 Integrity** | Startup and per-load cryptographic hash check comparing `.joblib` + `.metadata.json` + manifest hashes against frozen ledger. | **Implemented verification logic exists (`load_and_verify_frozen_artifact`)**; automated scheduled health-check daemon **requires future engineering**. |

---

## 8. Testable Design Invariants for Future Implementation

Future Phase 5.5.2 unit and integration test suites must enforce all **`10`** deterministic invariants below:

1. **Scope Closed-World Invariant:** Any request with `target_name not in {'total_bio', 'total_demo'}`, `forecast_horizon not in {1, 7}`, or `geography_level not in {'district', 'state', 'national'}` must abstain (`forecast_status == 'ABSTAINED'`, non-null `abstention_reason_code`) and never raise an unhandled exception or return a silent fallback.
2. **Approved Cohort Boundary Invariant:** None of the `48` excluded districts outside the `759` sufficiently observed cohort (or unrecognised district/state strings) may silently enter ML or baseline prediction; all must emit `ABSTAINED` with `EXCLUDED_DISTRICT_COHORT` or `UNKNOWN_GEOGRAPHY_ID`.
3. **Zero-vs-Missing Semantic Invariant:** A genuine observed `0.0` does not trigger missing-feature abstention, whereas an unobserved `NaN` calendar day is never converted into `0.0` during feature assembly, eligibility gating, or metric calculation.
4. **Cryptographic Artifact Integrity Invariant:** Missing `.joblib`/`.metadata.json` files or any 1-byte tamper causing SHA-256 mismatch against `ml_validation_selection_manifest.json` must fail closed (`ARTIFACT_HASH_MISMATCH` / `MISSING_MODEL_ARTIFACT`)—never falling back silently to another model unless an explicit emergency fallback policy is triggered and logged cleanly as degraded.
5. **Frozen Selection Immutability Invariant:** Neither Phase 5.4.2 Batch 3 December metrics nor retrospective `dow_median` results may dynamically mutate Batch 2 or Phase 5.3.2 frozen validation manifests at runtime.
6. **Method Attribution Invariant:** Every generated prediction record must explicitly populate `prediction_method in {'ml', 'baseline'}`, `selected_model_or_baseline`, `routing_status`, and (for ML) non-null `artifact_sha256` and `training_cutoff_date`.
7. **Abstention Reason Invariant:** Every record with `forecast_status == 'ABSTAINED'` must set `predicted_value = null`, non-null `abstention_reason_code`, and `eligibility_status != 'ELIGIBLE'`.
8. **Unified Schema Contract Invariant:** Both `GENERATED_ML`, `GENERATED_BASELINE`, and `ABSTAINED` outputs must conform identically to the exact columns, dtypes, and enum constraints in [phase5_5_1_forecast_output_contract.md](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/reports/phase5_5_1_forecast_output_contract.md).
9. **Uncertainty Honesty Invariant:** Because calibrated intervals do not exist yet, `uncertainty_status` must always equal `'UNAVAILABLE_NOT_CALIBRATED'` and interval bound fields must remain `null`—never fabricated from heuristic standard deviations or uncalibrated quantiles.
10. **National Baseline-Only Invariant:** Any national forecast request (`geography_level == 'national'`) must never invoke an ML `.joblib` estimator (`prediction_method == 'baseline'` when routed for reference; `UNSUPPORTED_NATIONAL_ML` abstention if ML is explicitly forced).
