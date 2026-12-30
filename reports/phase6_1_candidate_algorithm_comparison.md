# Phase 6.1 — Candidate Algorithm Comparison

- **Phase:** `6.1` (Research Comparison Only — No Training or Code Implementation)
- **Date:** `2026-12-30`
- **Verified Environment Constraints:** Windows CPU (`12` cores, `7.68 GB` total RAM, `0.53 GB` available RAM during audit); installed libraries: `numpy 2.6.0`, `pandas 2.3.3`, `scipy 1.18.1`, `scikit-learn 1.8.0`, `xgboost 3.2.0`, `joblib 1.5.3`. External packages `statsmodels`, `ruptures`, and `pyod` are **not installed**.

---

## 1. Algorithmic Requirements Derived from UIDAI Data Structure

1. **Extreme Right-Skewness:** District volumes exhibit `skewness = 3.12` (`total_bio`) and `4.39` (`total_demo`), invalidating Gaussian covariance and naive mean/standard-deviation Z-scores.
2. **Calendar Gaps & Partial Sources (`NaN != 0`):** Algorithms must operate cleanly on intermittent series (`20%–35%` missing Sep–Dec slots) without requiring contiguous equidistant arrays or zero-imputation.
3. **Zero External Dependencies Where Possible:** Solutions must rely strictly on installed `numpy`, `scipy`, `pandas`, and `scikit-learn` (`1.8.0`).
4. **8 GB RAM / Low Memory Ceiling:** Peak Phase 6 runtime memory must remain well under `~200–300 MB` across `759` districts x `<= 122` days (`~70k` active rows) and `36` states (`~3.8k` rows).

---

## 2. Detailed Evaluation of All 8 Candidate Algorithms

### 2.1 Rolling Median and MAD-Based Detection (`Modified Z-Score`)

- **Mechanics:** At evaluation date `t`, computes trailing causal window median `m_t = median(y_{t-W:t-1})` and Median Absolute Deviation `MAD_t = median(|y_{t-W:t-1} - m_t|)`. Anomaly score is `MZ_t = 0.6745 * (y_t - m_t) / max(MAD_t, eps)` (computed on both raw scale and `log1p(y)` to symmetrize heavy right-tails and enable lower-drop detection).
- **Suitable Input Features:** Univariate counts (`total_bio`, `total_demo`, `total_enroll`), per-pincode intensity (`bio_per_active_pincode`), district-to-state volume shares, cross-category log-ratios (`log1p(bio) - log1p(demo)`).
- **Advantages:** `50%` breakdown point against historical spikes; handles `NaN` calendar gaps cleanly by counting observed elements in causal calendar `[t-W, t-1]`; trivial `O(N * W)` runtime (`< 1s` across `759` districts) and `< 20 MB` RAM; directly produces interpretable direction (`upper` vs `lower`) and reference median.
- **Limitations:** Purely univariate unless run per-channel; fails if `MAD_t == 0` on discrete low-count slices (`requires minimum non-zero MAD floor` or `log1p` smoothing); misses subtle joint cross-category shifts where each marginal remains inside bounds.
- **8 GB CPU Suitability & Verdict:** **Ideal — Selected as Primary Univariate Statistical Detector.**

### 2.2 Seasonal Residual-Based Anomaly Detection (Weekday / Calendar Stratified)

- **Mechanics:** Decomposes observed series into deterministic calendar expectation `E[y_t | day_of_week(t), trailing window]` (via trailing causal same-weekday median or weekday-normalized ratio `y_t / median_{dow}(y_{<= t-1})` since `statsmodels` STL is unavailable and `<1` year of data precludes annual harmonics), then scores residuals `(y_t - E_t)` using rolling residual MAD.
- **Suitable Input Features:** `total_demo` (verified `+111k` weekday-weekend effect in Phase 4.4), `total_bio`, `bio_per_active_pincode`, `demo_per_active_pincode`.
- **Advantages:** Prevents genuine Sunday volume dips (`~356k` national ops vs `~677k–705k` Tue/Thu) from triggering lower-tail false alarms and prevents Tuesday/Thursday operational busy days from masking weekend spikes; `O(N)` vectorized Pandas groupby/rolling; `< 20 MB` RAM; zero extra packages needed (`no statsmodels dependency`).
- **Limitations:** Sparse weekdays (only ~`4` Sundays or Tuesdays in a 28-day window) require a wider causal lookback (`[t-42, t-1]` or `[t-56, t-1]` when `>= 4` same-weekday observations exist) and fall back to overall causal median/MAD when `same_dow_obs < 3`.
- **8 GB CPU Suitability & Verdict:** **Ideal — Selected as Primary Calendar-Aware Detector.**

### 2.3 Robust Time-Series Forecasting Residuals (Phase 5 Integrated Detector)

- **Mechanics:** Uses predictions `y_hat_t` already generated strictly out-of-sample by frozen Phase 5.3–5.5 statistical baselines (`dow_median`, `expanding_mean`) or verified frozen ML pipelines (`random_forest__d10`, `xgb_hist__l2_d4` under [DecisionPolicyBundle](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/src/decision_layer/policy_loader.py)), computes signed residual `r_t = y_t - y_hat_t` and relative log error `log1p(y_t) - log1p(y_hat_t)`, and standardizes by causal trailing residual `MAD` (`|r_t - median(r_{<= t-1})| / MAD(r_{<= t-1})`).
- **Suitable Input Features:** Realized outcomes `y_t` paired with Phase 5 `GENERATED_ML` or `GENERATED_BASELINE` forecasts (`total_bio`, `total_demo` at `h=1` and `h=7`).
- **Advantages:** Captures nonlinear lag trajectories, weekday dynamics, and multi-day momentum already learned in Phase 5 (`h=1` RF beats baselines by `-5.56 pp` Dec WAPE on district `total_demo`); directly aligns anomaly alerts with forecasting surprise; reuses frozen artifacts without retraining (`< 30 MB` RAM).
- **Limitations:** Only defined where Phase 5 policy permits prediction (`ELIGIBLE`, `>= 14/30d` history, `total_bio`/`total_demo` — excludes `total_enroll` and `48` excluded districts); ML `h=1` predictions carry documented small positive bias (`+7.69` district, `+537.59` state), requiring **median-centered** residual scaling rather than assuming zero-mean error!
- **8 GB CPU Suitability & Verdict:** **High — Selected as Primary Phase-5-Coupled Detector (`with median-centered error MAD`).**

### 2.4 Isolation Forest (`sklearn.ensemble.IsolationForest`)

- **Mechanics:** Trains an ensemble of random axis-aligned isolation trees over subsamples of size `psi = 256`; points requiring shorter average path length `E[h(x)]` across trees receive higher anomaly scores (isolated early in sparse multivariate regions).
- **Suitable Input Features:** Scaled causal multivariate feature vectors combining log-deviations and cross-category ratios (`z_log_bio`, `z_log_demo`, `z_log_enroll`, `log_bio_demo_ratio_dev`, `log_bio_enroll_ratio_dev`, `district_state_share_dev`, `per_pincode_intensity_dev`, `origin_is_weekend`), strictly masked to `all_sources_observed == True` (`~35k–40k` pre-Dec rows).
- **Advantages:** Non-parametric, distribution-free (handles skewness without Gaussianity assumptions); linear training/scoring complexity `O(t * psi * log psi)` (`~0.5–1.5s` for `n_estimators=100`, `max_samples=256`, `< 50 MB` RAM); naturally captures **cross-category decouplings** invisible to marginal MAD tests.
- **Limitations:** Native sklearn `IsolationForest` does not isolate categorical missingness meaningfully (`missingness must be explicitly handled via source-observed cohorts or finite transformed deviations`); contamination hyperparameter shifts threshold calibration unless replaced by empirical calibration quantiles; individual feature-attribution requires post-hoc deviation decomposition.
- **8 GB CPU Suitability & Verdict:** **High — Selected as Primary Multivariate Unsupervised Detector (`pooled with causal normalization`).**

### 2.5 Change-Point Detection (Pure NumPy/SciPy Causal CUSUM & Binary-Segmentation / Pettitt)

- **Mechanics:** Detects sustained regime/mean/median shifts across consecutive observed days (e.g., two-sided cumulative sum of rank/log-median deviations `CUSUM` or sliding split-window Mann–Whitney / Hodges–Lehmann median difference between `[t-14, t-7]` and `[t-6, t]` on `log1p(y)`). Because `ruptures` is **not installed**, implemented cleanly in lightweight vectorized NumPy/SciPy (`~40–60` lines).
- **Suitable Input Features:** State daily `log1p(total_bio)`, `log1p(total_demo)`, national daily series, and dense Tier-1 district `log1p` series (`Oct 13 – Dec 31`).
- **Advantages:** Catches **sustained `+50%`–`+150%` multi-day plateaus** that quickly normalize inside single-day rolling MADs as the rolling window adapts! Negligible RAM (`< 10 MB`) and `O(N)` streaming runtime via CUSUM.
- **Limitations:** Reporting outages (`gap > 3` days) reset/distort sequential CUSUM accumulation unless state resets/attenuates across gaps; short `Sep–Dec` series (`79–90` observed days) limit maximum shift depth (`at most 1–2 structural breaks per 3-month window`).
- **8 GB CPU Suitability & Verdict:** **High (for State & Tier-1 Sustained Shifts) — Selected as Complementary Trend/Shift Detector (`pure NumPy/SciPy`).**

### 2.6 Local Outlier Factor (`sklearn.neighbors.LocalOutlierFactor`)

- **Mechanics:** Compares local k-nearest-neighbor reachability density of each observation against its `k` neighbors (`novelty=True` required for out-of-sample scoring).
- **Suitable Input Features:** Compact cross-sectional summaries (`n <= 807` districts) or state summaries (`n <= 36`), only after careful scaling.
- **Advantages:** Detects local density anomalies inside clustered subpopulations where global Isolation Forest thresholds might over-smooth.
- **Limitations:** Neighborhood distance queries scale poorly on `~45k–81k` multivariate panel rows (`O(N log N)` to `O(N^2)` distance checks, higher RAM/CPU footprint on `0.53 GB` headroom); Euclidean distance breaks down under skewed margins, mixed categorical encodings, and missing dimensions (`NaN`). Furthermore, `novelty=False` cannot score unseen new days causally.
- **8 GB CPU Suitability & Verdict:** **Rejected for Daily District Panel Scoring (`81k` rows); Optional Diagnostic Only on Static/Period District Summaries (`N <= 807`).**

### 2.7 One-Class SVM (`sklearn.svm.OneClassSVM`)

- **Mechanics:** Fits a maximum-margin hyperplane / RBF kernel enclosing the high-density support of normalized calibration vectors.
- **Advantages:** Smooth nonlinear decision boundaries in moderate dimensions (`< 10k` clean stationary samples).
- **Limitations:** Quadratic-to-cubic training scaling `O(N^2)`–`O(N^3)` makes kernel SVM unviable on `~45k–81k` rows under `0.53 GB` free RAM (`kernel cache explosion`); hyper-sensitive to RBF `gamma` and `nu`, scaling mismatches, `NaN` gaps, and heavy-tailed contamination in training folds.
- **8 GB CPU Suitability & Verdict:** **Rejected (`Scalability, Memory & Skewness Unsuitability`).**

### 2.8 Robust Covariance / Elliptic Envelope (`sklearn.covariance.EllipticEnvelope`)

- **Mechanics:** Estimates Minimum Covariance Determinant (`MCD`) location and scatter, scoring observations by squared Mahalanobis distance assuming an underlying unimodal elliptical Gaussian core.
- **Advantages:** Closed-form Mahalanobis geometry when multivariate Gaussian core holds (`d` small, `N` moderate).
- **Limitations:** **Mathematically mis-specified** for UIDAI counts (`skewness > 3`, multimodal weekday/state regimes) and compositional age-share columns (`collinearity` causes near-singular covariance matrices!); repeated `MCD` subsampling across correlated columns is fragile and slower than `IsolationForest`.
- **8 GB CPU Suitability & Verdict:** **Rejected (`Distributional & Collinearity Mismatch`).**

---

## 3. Side-by-Side Comparison Matrix

| Candidate | Scope / Anomaly Target | Handles Skew & Gaps? | Extra Packages Needed? | Est. RAM (`Sep–Dec` District) | Est. CPU Runtime | Phase 6 Verdict |
|---|---|---|---|---:|---:|---|
| **Rolling Median + MAD** | Volume spikes & source-active drops | Yes (`50%` breakdown, `NaN`-safe) | None (`NumPy`/`Pandas`) | `< 20 MB` | `< 1s` | **PRIMARY (Univariate)** |
| **Weekday / Seasonal Residual + MAD** | Calendar-adjusted spikes/drops (`demo`, `bio`) | Yes (`median`/`MAD` by `day_of_week`) | None (`no statsmodels`) | `< 20 MB` | `< 1s` | **PRIMARY (Calendar)** |
| **Phase 5 Forecast Residuals** | Forecasting surprise (`total_bio`, `total_demo`) | Yes (`Phase 5 handles gaps`, `error MAD`) | None (`uses existing manifests`) | `< 30 MB` | `~1–3s` | **PRIMARY (Forecast-Coupled)** |
| **Isolation Forest (`sklearn`)** | Multivariate cross-category & intensity | Yes (`with causal scaling + source mask`) | None (`sklearn 1.8.0`) | `< 50 MB` | `~1–2s` | **PRIMARY (Multivariate)** |
| **CUSUM / Sliding Median Change-Point** | Sustained `5–14d` regime shifts | Yes (`on log1p + gap reset`) | None (`no ruptures; pure NumPy/SciPy`) | `< 10 MB` | `< 1s` | **COMPLEMENTARY (Trend/Shift)** |
| **Local Outlier Factor (`LOF`)** | Local density clusters | Poor on `81k` `NaN`/skewed daily panel | None (`sklearn`) | `80–250+ MB` | `5–30s` | **REJECTED (Daily) / Optional (`<=807` summary)** |
| **One-Class SVM** | Nonlinear density boundary | No (`kernel O(N^2–N^3)` + skew sensitive) | None (`sklearn`) | `> 500 MB` (OOM risk) | `Minutes+` | **REJECTED** |
| **Elliptic Envelope (`MCD`)** | Elliptical Mahalanobis distance | No (`assumes unimodal Gaussianity`) | None (`sklearn`) | `40–100 MB` | `5–15s` | **REJECTED** |
