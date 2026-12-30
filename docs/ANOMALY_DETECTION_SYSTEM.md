# Anomaly Detection System (Phases 6.1 – 6.7)

This document details the causal unsupervised anomaly-detection architecture, feature contracts, statistical and ML detectors, empirical calibration, severity tiering, geographic rollups, and missing-data safeguards.

Back to [README](../README.md) | Consolidated research report: [phase6_final_anomaly_detection_research_report.md](../reports/phase6_final_anomaly_detection_research_report.md).

---

## 1. Problem Formulation & Decoupling (`Phase 6.1 – 6.2`)

- **Why Unsupervised:** Auditing the complete repository confirmed **`0`** verified operational anomaly or fraud labels (`89` Phase 2 records are ingestion quarantine errors; `540` Phase 4 flags are univariate heuristics). Every scored row emits `interpretation_caveat = "OPERATIONAL_ANOMALY_INDICATOR_NOT_FRAUD_OR_DEMAND"`.
- **Causal Data Prep (`src/anomaly_detection/data_prep.py`):** Reads strictly `2025-09-01` onward (via PyArrow column projection: `21/69` district cols, `18/64` state cols), isolates the `759` Tier-1 `sufficiently_observed` districts (`53,203` Sep–Nov rows) from `36` states (`2,563` Sep–Nov rows), enforces `NaN != 0.0` on missing sources, and rejects leaky full-period columns (`FORBIDDEN_FULL_PERIOD_COLUMNS`).
- **Causal Features (`src/anomaly_detection/feature_builder.py`):** Contiguous `(N_units, T_days)` NumPy `sliding_window_view` arrays compute strictly backward-looking **`[t - W, t - 1]`** medians, MADs, counts, `log1p` deviations, 8-week same-weekday references, per-active-pincode intensity, source-gated cross-category log ratios (`all_sources_observed` / dual observed), and district-to-parent-state share deviations (`99` derived district cols, `81` state cols). Current `y_t` never enters any historical window.

---

## 2. Implemented Detectors (`Phase 6.3 – 6.4`)

### Statistical Detectors (`src/anomaly_detection/statistical_detectors.py`)
All four run cleanly per grain/target (`total_bio`, `total_demo`, `total_enroll`), emitting exact `14`-column `DETECTOR_OUTPUT_COLUMNS`:
1. **Rolling Median + MAD (`score_rolling_median_mad`):** $MZ_t = \frac{0.6745 (x_t - \tilde{m}_{28,t-1})}{\text{MAD}_{28,t-1}}$ (`min_obs_28d = 10`; raw and `log1p` scales supported). Returns `NOT_SCORABLE` (`ZERO_HISTORICAL_MAD`) when $\text{MAD}_{28} = 0$ rather than fabricating a floor.
2. **Weekday-Stratified MAD (`score_weekday_stratified_mad`):** Compares `x_t` strictly against matching prior weekdays (`[t-56, t-7]`, `min_obs_dow = 2`), neutralizing legitimate Sunday operational dips (`total_demo` Sunday `HIGH+CRIT = 0.00%`).
3. **Two-Sided CUSUM Persistent Shift (`score_cusum_persistent_shift`):** Accumulates standardized `log1p` residuals (`allowance k = 0.5`, `h = 4.0`) with geometric gap attenuation (`gamma = 0.5 ** (gap - 1)` for `2–3`d gaps) and hard reset (`S+ = S- = 0.0`) on gaps `>= 4` calendar days.
4. **Two-Window Median Shift (`score_two_window_median_shift`):** Compares strictly `[t-7, t-1]` (`min_obs=3`) against `[t-28, t-1]` (`min_obs=10`) normalized by `MAD_28`, completely excluding current `y_t`.

### Multivariate Isolation Forests (`src/anomaly_detection/ml_detectors.py`)
Pooled per grain with `SimpleImputer(strategy="median", add_indicator=True) -> RobustScaler -> IsolationForest(n_estimators=100, max_samples=256, contamination=0.02, random_state=42, n_jobs=1)`, fitted strictly inside `2025-09-01..2025-11-09`:
- **District Model (`district__dual_update_core__iforest_c0p02_s42_v1`):** `9` scale-invariant predictors (`bio/demo_log1p_dev_28d`, `short_vs_long_log1p_trend`, `per_active_pincode_log1p_dev_28d`, `district_share_log1p_dev_28d`, `cross_bio_to_demo_log_ratio_dev_28d`; selected over `dual_update_calendar` [`0.2907` PR-AUC] and `tri_source_full` [`0.2413` PR-AUC] for achieving `0.9761` synthetic ROC-AUC / `0.6051` PR-AUC). Artifact SHA-256: `d9718a9093e529a4...`.
- **State Model (`state__state_dual_update__iforest_c0p02_s42_v1`):** `10` predictors (`state` dual-update deviations + weekday deviations + `is_weekend`, strictly isolated from district rows). Artifact SHA-256: `ae0385385ef17f59...`.
- **Undirected Contract:** Emits `raw_iforest_direction = "UNDIRECTED_MULTIVARIATE"` cleanly without fabricating high/low claims from tree depth.

---

## 3. Empirical Calibration, Three-Pillar Fusion & Severity (`Phase 6.5`)

Configured in [configs/phase6/phase6_5_anomaly_calibration.yaml](../configs/phase6/phase6_5_anomaly_calibration.yaml) (`calibration_locked: true`, `config_sha256: c42ff55d141df3e9...`):

1. **Empirical CDF Normalization (`calibration.py`):** Scores are mapped onto `[0, 1]` using `105`-knot piecewise linear empirical CDFs fitted **strictly on `2025-09-01..2025-11-09`**.
2. **Non-Redundant Pillar Fusion (`scoring.py`):** Avoids double-counting correlated detectors by grouping into three pillars (`P_point = 0.70*rolling + 0.30*weekday`, `P_shift = 0.65*cusum + 0.35*two_window`, `P_multi = iforest`) and computing the renormalized weighted average across currently scorable pillars (`weights: 0.40 point, 0.30 shift, 0.30 multivariate`). All raw scores and per-detector percentiles stay exposed separately.
3. **Hybrid Thresholds & Anti-Single-Detector Severity (`severity.py`):** Per-detector flags require both training empirical quantile (`0.95 / 0.98 / 0.99`) and physical robustness floor (`rolling >= 3.0/4.0/5.5`, `weekday >= 5.0/10.0/20.0`, `cusum >= 4.5/7.0/12.0`, `two_window >= 1.25/1.65/2.25`). Severity tiers enforce:
   - `NOT_SCORABLE`: Missing source, insufficient history (`<10/28d`), or zero MAD.
   - `CRITICAL`: `corroborating_pillar_count >= 2` AND `trailing_28d_obs_count >= 14` AND (`combined >= 0.98` or multi-critical triggers). Single extreme detectors can **never** escalate to `CRITICAL`.
   - `HIGH`: Multi-pillar corroboration (`>= 2` pillars with `combined >= 0.96` and `>= 1` high trigger, or multi-high triggers).
   - `WATCH`: `combined >= 0.93`, single-detector trigger, or `directional_conflict_flag == True` (`MIXED_CONFLICT`).
   - `NORMAL`: Scorable rows below `WATCH`.
4. **Geographic Aggregation (`geo_aggregator.py`):** Flags `multi_district_state_event = True` only when `>= 3` districts and `>= 25%` of scorable districts in a state show `HIGH+CRITICAL` on the same `(date, target)`, without inferring unverified spatial adjacency (`physical_adjacency_inferred = false`).

---

## 4. Locked Evaluation & Post-Evaluation Audits (`Phase 6.6 – 6.7`)

- `december_evaluation.py`: Executed preflight hash verification + non-refit December 1–31 scoring (`132.10s`, `507.76 MB`).
- `post_evaluation_audit.py`: Performed read-only `POST_HOC` Investigations A–E (`75.56s`, `536.19 MB`) explaining the `Dec 21–24` biometric contraction, `Dec 23` alert breakdown (`56` alerts), `two_window` solo noise, `7/7` controlled source-quality invariants, and `16/16` hash audit. See [EVALUATION_AND_RESULTS.md](EVALUATION_AND_RESULTS.md).
