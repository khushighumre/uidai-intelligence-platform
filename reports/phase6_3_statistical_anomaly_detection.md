# Phase 6.3 — Statistical Anomaly Detection Implementation Report

- **Phase:** `6.3` (Statistical Anomaly Detectors Only — Zero Isolation Forest / ML Training, Zero Severity Tiers, Zero Calibration)
- **Date:** `2026-12-30`
- **Development Window Evaluated:** `2025-09-01` to `2025-11-30` (`december_data_accessed = False`, `759` Tier-1 districts = `53,203` rows, `36` states = `2,563` rows)

---

## 1. Files Created & Modified

- **Created:** [src/anomaly_detection/statistical_detectors.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/anomaly_detection/statistical_detectors.py) — Implements all four causal statistical detectors (`score_rolling_median_mad`, `score_weekday_stratified_mad`, `score_cusum_persistent_shift`, `score_two_window_median_shift`, and `run_statistical_detectors`).
- **Created:** [tests/test_phase6_3_statistical_detectors.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/tests/test_phase6_3_statistical_detectors.py) — `7` deterministic synthetic and real-development-slice verification tests covering all `18` required synthetic scenarios.
- **Modified (exports only):** [src/anomaly_detection/__init__.py](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/anomaly_detection/__init__.py).

---

## 2. Common Output Contract (`14` Standardized Columns)

Every detector emits identical column schemas (`DETECTOR_OUTPUT_COLUMNS`):
`geography_level`, `geography_id`, `observation_date`, `target_name`, `detector_name`, `raw_observed_value`, `historical_reference_value`, `deviation`, `signed_anomaly_score`, `anomaly_direction` (`HIGH`, `LOW`, `NONE`, `NOT_SCORABLE`), `scorability_status` (`SCORABLE`, `NOT_SCORABLE`), `unscorable_reason` (`None` iff `SCORABLE`, else `SOURCE_UNOBSERVED`, `INSUFFICIENT_HISTORICAL_OBSERVATIONS`, `ZERO_HISTORICAL_MAD`, `ZERO_HISTORICAL_MAD_ALL_ZERO_WINDOW`, `ZERO_HISTORICAL_SCALE`), `historical_observation_count`, and `detector_config_version`.

---

## 3. Detector Formulations, Configurations & Missing-Data Rules

### A. Rolling Median + MAD (`score_rolling_median_mad`)
- **Consumes:** Phase 6.2 causal `{p}_trailing_28d_median`, `{p}_trailing_28d_mad`, `{p}_trailing_28d_obs_count` (`scale="raw"`), or strictly `[t-28, t-1]` `log1p` rolling median/MAD (`scale="log1p"`).
- **Formula:** $MZ_t = \frac{0.6745 \, (x_t - \tilde{m}_{28,t-1})}{\text{MAD}_{28,t-1}}$ (evaluated on `x` for `raw` or $\ln(1+x)$ for `log1p`; `raw_observed_value`, `historical_reference_value`, and `deviation` remain in raw event counts).
- **Default Config (`RollingMADConfig`):** `scale="raw"`, `min_obs_28d=10`, exploratory thresholds `upper_threshold=3.5`, `lower_threshold=-3.5`.
- **Zero-MAD Rule:** Never divides by zero and never adds an artificial floor; when $\text{MAD}_{28} = 0$, emits `NOT_SCORABLE` (`ZERO_HISTORICAL_MAD` or `ZERO_HISTORICAL_MAD_ALL_ZERO_WINDOW`) with `signed_anomaly_score = NaN` while preserving exact `deviation`.

### B. Weekday-Stratified Detector (`score_weekday_stratified_mad`)
- **Consumes:** Phase 6.2 `{p}_dow_hist_median`, `{p}_dow_hist_mad`, `{p}_dow_hist_obs_count` (`scale="raw"` or matching-weekday causal `log1p`).
- **Formula:** $MZ_{\text{dow}, t} = \frac{0.6745 \, (x_t - \tilde{m}_{\text{dow}, t-1})}{\text{MAD}_{\text{dow}, t-1}}$.
- **Default Config (`WeekdayMADConfig`):** `scale="raw"`, `lookback_weeks=8`, `min_obs_dow=2`, exploratory thresholds `[-3.5, +3.5]`.

### C. CUSUM Persistent-Shift Detector (`score_cusum_persistent_shift`)
- **Formula:** Causal standardized `log1p` residual $z_t = \frac{\ln(1+y_t) - \tilde{m}_{28,\log1p,t-1}}{\hat{\sigma}_{28,\log1p,t-1}}$ with $\hat{\sigma} = \text{MAD}_{28,\log1p} / 0.6745$; asymmetric two-sided accumulation:
  $$S^+_t = \max\big(0,\; \gamma_{\text{gap}} S^+_{t_{\text{prev}}} + (z_t - k)\big), \qquad S^-_t = \max\big(0,\; \gamma_{\text{gap}} S^-_{t_{\text{prev}}} + (-z_t - k)\big)$$
  returning `+S^+_t` when $S^+_t \ge S^-_t$, else `-S^-_t`.
- **Gap & Missingness Handling:** `gap == 1d` uses $\gamma = 1.0$; `2 <= gap < reset_gap_days` attenuates by `gap_attenuation_gamma ** (gap - 1)` (`0.5` per skipped day); `gap >= reset_gap_days` (`4` days) or regime boundary resets $S^+ = S^- = 0.0$. Unobserved days (`*_observed == False`) emit `NOT_SCORABLE ("SOURCE_UNOBSERVED")` without polluting accumulators.
- **Default Config (`CUSUMConfig`):** `allowance_k=0.5`, `decision_h=4.0`, `gap_attenuation_gamma=0.5`, `reset_gap_days=4`, `min_obs_28d=10`.

### D. Two-Window Median Shift Detector (`score_two_window_median_shift`)
- **Consumes:** Strictly `[t-7, t-1]` (`{p}_trailing_7d_median`) vs `[t-28, t-1]` (`{p}_trailing_28d_median`, `{p}_trailing_28d_mad`, `{p}_short_vs_long_median_diff`), completely excluding current `y_t` from both windows.
- **Formula:** $\text{ShiftScore}_t = \frac{0.6745 \, (\tilde{m}_{7,t-1} - \tilde{m}_{28,t-1})}{\text{MAD}_{28,t-1}}$.
- **Default Config (`TwoWindowShiftConfig`):** `min_obs_7d=3`, `min_obs_28d=10`, exploratory thresholds `[-2.0, +2.0]`.

---

## 4. Development-Data Evaluation (`Sep 1 – Nov 30`, Uncalibrated Exploratory Run)

### 4.1 Execution Performance
- **Combined Run (`all 4 detectors x 3 targets` on `53,203` Tier-1 district rows + `2,563` state rows + `total_demo` `log1p` runs):**
  - Runtime: **`18.499 s`** | Peak Traced Memory: **`195.73 MB`** (well within `8 GB` CPU-only constraint).

### 4.2 District-Level Coverage & Exploratory Distributions (`n = 53,203` Tier-1 rows)

| Target | Detector | Scorable (`n / %`) | Unscorable Breakdown | Exploratory `HIGH` / `LOW` | Score Quantiles (`q01` / `q50` / `q99`) |
|---|---|---:|---|---:|---:|
| `total_bio` | `rolling_median_mad` | `27,739` (`52.14%`) | `Insuff=15,180`, `Unobs=10,280`, `ZeroMAD=4` | `683` / `305` | `-3.63` / `+0.27` / `+4.95` |
| `total_bio` | `weekday_stratified_mad` | `32,005` (`60.16%`) | `Insuff=10,628`, `Unobs=10,280`, `ZeroMAD=290` | `3,903` / `3,554` | `-29.85` / `+0.01` / `+78.01` |
| `total_bio` | `cusum_persistent_shift` | `27,739` (`52.14%`) | `Insuff=15,180`, `Unobs=10,280`, `ZeroScale=4` | `1,429` / `4,203` | `-22.69` / `0.00` / `+8.08` |
| `total_bio` | `two_window_median_shift` | `26,980` (`50.71%`) | `Insuff=15,939`, `Unobs=10,280`, `ZeroMAD=4` | `113` / `110` | `-1.51` / `+0.11` / `+1.60` |
| `total_demo` | `rolling_median_mad` (`raw`) | `31,388` (`59.00%`) | `Insuff=15,180`, `Unobs=6,635` | `469` / `82` | `-2.53` / `+0.20` / `+3.96` |
| `total_demo` | `rolling_median_mad_log1p` | `31,388` (`59.00%`) | `Insuff=15,180`, `Unobs=6,635` | `23` / `920` | `-5.66` / `+0.19` / `+2.04` |
| `total_demo` | `weekday_stratified_mad` (`raw`) | `35,689` (`67.08%`) | `Insuff=10,627`, `Unobs=6,635`, `ZeroMAD=252` | `3,255` / `3,479` | `-20.06` / `-0.13` / `+33.72` |
| `total_demo` | `weekday_stratified_mad_log1p` | `35,689` (`67.08%`) | `Insuff=10,627`, `Unobs=6,635`, `ZeroMAD=252` | `1,923` / `5,722` | `-45.56` / `-0.10` / `+14.03` |
| `total_demo` | `cusum_persistent_shift` | `31,388` (`59.00%`) | `Insuff=15,180`, `Unobs=6,635` | `837` / `3,182` | `-12.74` / `0.00` / `+6.74` |
| `total_demo` | `two_window_median_shift` | `29,114` (`54.72%`) | `Insuff=17,454`, `Unobs=6,635` | `205` / `5` | `-0.90` / `+0.10` / `+1.75` |
| `total_enroll` | `rolling_median_mad` | `39,459` (`74.17%`) | `Insuff=7,984`, `Unobs=5,642`, `ZeroMAD=118` | `1,383` / `355` | `-3.39` / `-0.12` / `+5.40` |
| `total_enroll` | `weekday_stratified_mad` | `35,871` (`67.42%`) | `Insuff=10,639`, `Unobs=5,642`, `ZeroMAD=1,051` | `3,056` / `3,562` | `-17.15` / `-0.34` / `+18.62` |
| `total_enroll` | `cusum_persistent_shift` | `39,459` (`74.17%`) | `Insuff=7,984`, `Unobs=5,642`, `ZeroScale=118` | `560` / `11,352` | `-37.50` / `-0.60` / `+4.43` |
| `total_enroll` | `two_window_median_shift` | `36,517` (`68.64%`) | `Insuff=10,950`, `Unobs=5,642`, `ZeroMAD=94` | `124` / `18` | `-1.04` / `0.00` / `+1.46` |

### 4.3 State-Level Coverage & Exploratory Distributions (`n = 2,563` rows)

| Target | Detector | Scorable (`n / %`) | Unscorable Breakdown | Exploratory `HIGH` / `LOW` | Score Quantiles (`q01` / `q50` / `q99`) |
|---|---|---:|---|---:|---:|
| `total_bio` | `rolling_median_mad` | `1,355` (`52.87%`) | `Insuff=720`, `Unobs=488` | `28` / `21` | `-4.05` / `+0.31` / `+4.39` |
| `total_bio` | `weekday_stratified_mad` | `1,571` (`61.30%`) | `Insuff=504`, `Unobs=488` | `194` / `210` | `-39.01` / `+0.08` / `+104.21` |
| `total_bio` | `cusum_persistent_shift` | `1,355` (`52.87%`) | `Insuff=720`, `Unobs=488` | `27` / `207` | `-28.64` / `0.00` / `+5.56` |
| `total_bio` | `two_window_median_shift` | `1,319` (`51.46%`) | `Insuff=756`, `Unobs=488` | `3` / `6` | `-1.62` / `+0.12` / `+1.24` |
| `total_demo` | `rolling_median_mad` | `1,507` (`58.80%`) | `Insuff=720`, `Unobs=336` | `15` / `9` | `-2.77` / `+0.19` / `+3.50` |
| `total_demo` | `weekday_stratified_mad` | `1,720` (`67.11%`) | `Insuff=504`, `Unobs=336`, `ZeroMAD=3` | `157` / `197` | `-22.25` / `-0.13` / `+92.29` |
| `total_demo` | `cusum_persistent_shift` | `1,507` (`58.80%`) | `Insuff=720`, `Unobs=336` | `43` / `175` | `-13.08` / `0.00` / `+8.44` |
| `total_demo` | `two_window_median_shift` | `1,399` (`54.58%`) | `Insuff=828`, `Unobs=336` | `7` / `0` | `-0.91` / `+0.11` / `+1.46` |
| `total_enroll` | `rolling_median_mad` | `2,007` (`78.31%`) | `Insuff=370`, `Unobs=186` | `57` / `34` | `-4.26` / `-0.10` / `+4.65` |
| `total_enroll` | `weekday_stratified_mad` | `1,850` (`72.18%`) | `Insuff=504`, `Unobs=186`, `ZeroMAD=23` | `151` / `243` | `-35.64` / `-0.39` / `+27.12` |
| `total_enroll` | `cusum_persistent_shift` | `2,007` (`78.31%`) | `Insuff=370`, `Unobs=186` | `20` / `1,015` | `-54.58` / `-4.13` / `+3.99` |
| `total_enroll` | `two_window_median_shift` | `1,865` (`72.77%`) | `Insuff=512`, `Unobs=186` | `1` / `6` | `-1.19` / `0.00` / `+1.20` |

### 4.4 Empirical Insights & Sensitivity Findings (Development Data)

1. **`raw` vs. `log1p` Scale Asymmetry:** On skewed `total_demo` district counts, `scale="raw"` (`q99 = +3.96`) identifies `469` upper spikes vs `82` drops (`|MZ| > 3.5`), whereas `scale="log1p"` (`q01 = -5.66`, `q99 = +2.04`) compresses multiplicative spikes (`HIGH=23`) and exposes downward drops (`LOW=920`). Both scales provide complementary statistical views and require independent Phase 6.5 threshold calibration.
2. **Weekday-Stratified Small-Sample MAD Dispersion:** Requiring only `min_obs_dow = 2` matching weekdays yields `~67%` scorability early in the Sep–Nov window, but pairs of closely spaced prior weekdays produce very small `MAD_dow`, creating extreme tails (`q99 = +33.72` district, `+92.29` state on `total_demo`). Phase 6.5 should raise `min_obs_dow` (e.g., `>= 4`) or calibrate weekday quantiles separately.
3. **`CUSUM` Sensitivity on Downward Enrolment Regimes:** Because September enrolment started higher than Oct–Nov, `total_enroll` CUSUM accumulates negative drift (`11,352` district / `1,015` state `LOW` rows at `h=4.0`), demonstrating genuine sensitivity to sustained shifts while reinforcing that raw statistical scores are uncalibrated indicators.
4. **Source-Missingness Isolation:** Across `10,280` missing biometric and `6,635` missing demographic district-days inside `Sep–Nov`, zero rows are ever imputed as `0.0` or falsely flagged; all return `NOT_SCORABLE ("SOURCE_UNOBSERVED")`.

---

## 5. Verification Summary

Executed `python -m pytest tests/test_phase6_3_statistical_detectors.py tests/test_phase6_2_anomaly_features.py -v`:
- **Result:** **`14 passed` (`0` failed, `0` skipped) in `41.32s` (`0` warnings)** across all synthetic unit tests (`18` required edge/mathematical scenarios) and real `Sep–Nov` development checks.
- **Note:** Synthetic test assertions measure controlled detector correctness against hand-constructed perturbations and do not claim calibrated real-world precision or recall.

---

## 6. Known Limitations

1. Uncalibrated raw thresholds (`3.5`, `4.0`, `2.0`) are configurable defaults only—not calibrated alert boundaries (`Phase 6.5` scope).
2. `RollingMAD`, `CUSUM`, and `TwoWindowShift` require `>= 10` observations in `[t-28, t-1]`, rendering the first `~2` weeks of September `NOT_SCORABLE ("INSUFFICIENT_HISTORICAL_OBSERVATIONS")` (`20%–32%` of Sep–Nov rows).
3. Multivariate cross-category detection (`IsolationForest`), Phase 5 forecast residual scoring, and severity tiers remain outside Phase 6.3 scope (`Phases 6.4–6.5`).
