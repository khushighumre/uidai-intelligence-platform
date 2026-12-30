# UIDAI Intelligence Platform — Phase 6.7
## Post-Evaluation Analysis, Robustness Review & Finalization (`POST-HOC` Diagnostic Audit)

**Status:** Complete (`Phase 6.7 ONLY`)  
**Policy & Artifacts Status:** Strictly frozen and unmodified (`production_active = false`, `calibration_locked = true`, zero refitting, zero threshold edits).  
**Important Epistemic Label:** All December-based diagnostics below are explicitly **POST-HOC** explanations of locked December 1–31 outputs; they are **NOT** independent out-of-sample validation and must **NOT** be used to tune frozen Phase 6.4–6.5 parameters or be interpreted as proof of fraud or citizen demand.

---

## 1. Investigation A (`POST-HOC`): December 21–24 Reporting-Breadth Drop

Inspecting [phase6_7_reporting_breadth_analysis.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/post_evaluation/phase6_7_reporting_breadth_analysis.csv) and [phase6_7_reporting_breadth_state_gaps.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/post_evaluation/phase6_7_reporting_breadth_state_gaps.csv) separates **two distinct mechanisms** inside the `Dec 18–24` window compared against earlier December (`Dec 1–17`), late December (`Dec 25–29`), and November validation (`Nov 10–29`):

### 1.1 Timeline Comparison

| Window / Date | Bio Districts Observed (`/759`) | Demo Districts Observed (`/759`) | Enroll Districts Observed (`/759`) | District Bio Median / Sum | District Demo Median / Sum | District `H+C` (`bio / demo`) | State IF Flagged (`/36`) | Diagnostic Tag |
|---|---:|---:|---:|---|---|---:|---:|---|
| `Nov 10–25` (active bio days) | `752–759` | `737–759` | `735–758` | `197–478` / `237k–515k` | `78–263` / `88k–404k` | `0–10` / day | `0` | Normal coverage |
| `Nov 26–29` | **`0`** | `750–758` | `0` | `NaN` / `0` | `172–392` / `210k–468k` | `0` | `0` | Confirmed bio/enroll outage |
| `Dec 1–16` (`15` except Dec 15) | `743–759` | `742–759` | `0` (`Dec 15=747`) | `81–542` / `89k–517k` | `134–365` / `177k–408k` | `0–3` / day | `0–2` | Broad coverage; missing Dec enroll |
| **`Dec 18` (Thu)** | `724` | `729` | `0` | **`40.0` / `57,382`** | **`34.0` / `34,894`** | `6` (`3 / 3`) | **`32`** (`88.9%`) | Observed dual-source slump under broad breadth |
| `Dec 19–20` | `759 / 748` | `753 / 755` | `0` | `479 / 184` (`458k / 184k`) | `275 / 187` (`287k / 202k`) | `0` | `0 / 1` | Immediate rebound |
| **`Dec 21` (Sun)** | **`0`** | `745` | `733` | `NaN` / `0` | `110.0` / `129,904` | `0` | `0` | Confirmed biometric outage |
| **`Dec 22` (Mon)** | **`32`** (`12` states) | `755` | `733` | **`1.0` / `39`** | `154.0` / `193,523` | `9` (`7 / 2`) | `12 / 12` | Partial bio trickle + severe count drop |
| **`Dec 23` (Tue)** | **`188`** (`24` states) | `756` | `726` | **`1.0` / `289`** | `329.0` / `349,187` | **`56` (`40 / 16`)** | **`24 / 24`** | Partial bio trickle + 56 concentrated alerts |
| **`Dec 24` (Wed)** | **`0`** | `742` | `737` | `NaN` / `0` | `169.5` / `186,459` | `0` | `0` | Confirmed biometric outage |
| `Dec 25–29` | `736–754` | `740–752` | `740–744` | `137–495` / `143k–505k` | `146–284` / `169k–302k` | `1–7` / day | `0–4` | Full biometric restoration (`505,035` on Dec 25) |
| `Dec 31` | **`0`** | **`0`** | `752` | `NaN` / `0` | `NaN` / `0` | `0` | `0` | Biometric + demographic absent; enroll `752` |

### 1.2 Epistemic Classification of Findings

1. **Confirmed Source-Observation Gaps:**
   - Complete biometric non-reporting (`0 / 759` districts, `0 / 36` states) on `Nov 26–29`, `Dec 21`, `Dec 24`, and `Dec 31` — cleanly converted to `NOT_SCORABLE` with zero alerts.
   - `20 / 31` missing December enrolment days (`Dec 1–14, 16–20` missing; `Dec 15, 21–29, 31` observed), isolating enrolment scoring cleanly without zero-coercion.
   - On `Dec 23`, **`12` entire states/UTs reported `0%` biometric districts** (Northeast states `Arunachal Pradesh`, `Meghalaya`, `Manipur`, `Nagaland`, `Mizoram`, `Sikkim` + `Chandigarh`, `Goa`, `Ladakh`, `Lakshadweep`, `Andaman & Nicobar`, `DNH & DD`), while `demographic` stayed at `100%` retention (`62.5%` in Mizoram) and `enrolment` at `726 / 759`.
2. **Observed Reductions in Reported Operational Counts:**
   - On **`Dec 18`**, reporting breadth remained near-complete (`724` bio, `729` demo), yet national district totals fell sharply across BOTH update sources (`bio sum = 57,382`, `demo sum = 34,894`), triggering **`101` district IF flags and `32 / 36` state IF flags**.
   - On **`Dec 22` (`32` districts, `sum = 39`, `median = 1.0`) and `Dec 23` (`188` districts, `sum = 289`, `median = 1.0`, `max = 7.0`)**, every observed biometric district logged near-zero residual transactions (`1–7` vs `278–3,428` median) while `total_demo` remained completely normal (`median = 329.0`, `sum = 349,187`).
3. **Possible Reporting / Ingestion Irregularities (Verified Pattern Without Pipeline Source Telemetry):**
   - `Dec 21–24` exhibits the signature of a multi-day biometric-feed outage (`Dec 21` off -> `Dec 22–23` `1–7` event trickles across 12 then 24 states -> `Dec 24` off -> `Dec 25` instant rebound to `505,035`), explaining why `two_window` dropped `Dec 25` (`754 -> 718`) as partial 7-day history re-warmed and why all `Dec 22–23` biometric flags were extreme `LOW` drops.
4. **Unresolved Explanations:**
   - Raw UIDAI aggregate CSVs do not include ingestion batch logs, API latency counters, or field-center shutdown schedules; therefore, whether `Dec 18` reflects a real operational slowdown or partial sync cutoff, and why `1–7` residual biometric records survived on `Dec 22–23`, remains externally unverified.

---

## 2. Investigation B (`POST-HOC`): December 23 Alert Breakdown (`56 / 98` Alerts)

Every single one of the **`56`** district `bio+demo` `HIGH + CRITICAL` alerts on `2025-12-23` is documented in [phase6_7_december_23_alert_breakdown.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/post_evaluation/phase6_7_december_23_alert_breakdown.csv):

- **Composition (`56` alerts = `40 total_bio` [`24 CRIT, 16 HIGH`] + `16 total_demo` [`8 CRIT, 8 HIGH`]):**
  - **100% (`56 / 56`) Multi-Pillar Corroborated (`corroborating_pillar_count >= 2`)**, **0 (`0%`) Low-Volume Districts (`median28 = 278.5–3,428.5`)**, **100% Normal Prior Reporting Breadth (`19–21` Dec observed days pre-23; `20–26` trailing-28d obs)**, and **`100%` (`56 / 56`) State-Grain Agreement (`total_bio`: `32 CRIT, 5 HIGH, 3 WATCH`; `total_demo`: `5 HIGH, 11 WATCH`)**.
  - **Direction:** `54` `LOW` and `2` `MIXED_CONFLICT` (`Jammu And Kashmir | Anantnag` `CRITICAL`, `Bihar | Kishanganj` `HIGH`, both triggered by positive `two_window_score = +3.663 / +1.823` opposing negative `rolling/weekday/cusum`). `6` carried `multi_state_pincode_flag == True`.
  - **Diagnostic Categorization Counts:**
    - `STRONG_MULTI_PILLAR_CORROBORATION`: **`54`** (`38 total_bio`, `16 total_demo`)
    - `SOURCE_QUALITY_SENSITIVE_SIGNAL`: **`2`** (`2 total_bio` with directional conflict)
    - `STATISTICAL_ONLY_EVIDENCE` / `MULTIVARIATE_ONLY_EVIDENCE` / `LOW_VOLUME_SENSITIVE_SIGNAL` / `UNRESOLVED`: **`0`**
- **Critical Post-Hoc Distinction Between the `40 total_bio` and `16 total_demo` Alerts:**
  - **`40 total_bio` alerts:** Genuine extreme biometric count collapse (`raw_observed_value` `min = 1.0, median = 1.0, max = 7.0`; `rolling_mad = -1.62` to `-7.42`, `cusum = -15.3` to `-62.5`, `iforest_percentile = 0.986–0.9996`). Only **`1 / 40`** (`Anantnag`) stayed `HIGH/CRITICAL` in `Dec 25–29` (`39 / 40` reverted immediately to `WATCH`/`NORMAL` upon Dec 25 recovery).
  - **`16 total_demo` alerts (Cross-Source IF Attribution Spillover):** Marginal `total_demo` counts on `Dec 23` were **completely normal (`rolling_mad_score` `min = -0.147, median = +0.640, max = +2.612` = `NONE`)** (e.g., `Maharashtra | Solapur` `1,826` vs `1,346.0` median; `Tamil Nadu | Viluppuram` `927` vs `592.5`). These `16` demographic alerts occurred because (a) cumulative Oct–Dec negative `CUSUM` drift (`-13.57` to `-21.66`) triggered the demographic `shift` pillar, and (b) the **shared `dual_update_core` Isolation Forest** (`iforest_percentile = 0.9856–0.9990`, `UNDIRECTED_MULTIVARIATE`) spiked from the simultaneous biometric `1.0`-event crash (`bio_log1p_dev_28d`, `cross_bio_to_demo_log_ratio_dev_28d`). All **`16 / 16`** had `post23_high_crit_days = 0`. *(No rule is changed in frozen Phase 6; this identifies per-target IF decoupling as a key future Phase 7 improvement.)*

---

## 3. Investigation C: Reliability Review Across All Six Detectors

From [phase6_7_detector_reliability_summary.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/post_evaluation/phase6_7_detector_reliability_summary.csv) and Phase 6.3–6.6 records:

| Detector | Scorable (`Nov` / `Dec Bio+Demo` / `Dec Enroll`) | Dec `bio+demo` Triggers (`% Solo`) | `H+C` Membership | Low-Vol vs Std-Vol Trigger Rate | Reliability Verdict & Limitations |
|---|---:|---:|---:|---|---|
| **Rolling Median + MAD** | `86.29%` / `89.48%` / `3.11%` | `866` (`72.17%` solo) | `38` | `2.71%` vs `2.06%` | Most stable point baseline; led single-day spike synthetic `PR-AUC` (`0.5149` bio+cross); blind to gradual sustained drifts and requires `>=10/28d` history (dropping to `3.11%` on sparse Dec enrolment). |
| **Weekday-Stratified MAD** | `86.03%` / `89.34%` / **`36.01%`** | `54` (`72.22%` solo) | `3` | `0.16%` vs `0.13%` | Essential Sunday defense (`0.00%` Nov Sunday false `H+C`); unique survivability on sparse `Dec` enrolment (`36.01%` via 8-week DOW lookback); high training `q98` dispersion when `min_obs_dow=2` dampens Nov/Dec trigger volume. |
| **CUSUM Persistent Shift** | `86.29%` / `89.48%` / `3.11%` | `2,954` (`83.89%` solo) | **`87`** | `4.45%` vs `8.38%` | Strongest detector of multi-day drops and regime drifts (`gap_attenuation=0.5`, `reset=4d`); however, gradual Oct–Dec decline accumulates persistent negative scores (`83.89%` solo triggers), elevating baseline `WATCH` rates. |
| **Two-Window Median Shift** | `72.95%` / `84.11%` / `3.11%` | `1,611` (**`83.12%` solo**) | `32` | `5.04%` vs `4.17%` | **High solo WATCH noise, modest corroborated utility:** `1,339 / 1,611` Dec triggers were uncorroborated (`87.75%` solo on `total_bio`, `67.99%` on `total_demo`), and `Spearman` vs `rolling_mad` is `-0.014`–`-0.001`. It contributes `32` corroborated `H+C` shifts (`9` in `total_demo`), yet caused `2` `MIXED_CONFLICT` downgrades on Dec 23 (`Anantnag`, `Kishanganj`) and requires `>=14d` post-gap history. |
| **District Isolation Forest** | `72.59%` / `82.53%` / `0.00%` | `428` (**`43.22%` solo**) | **`82`** | Dual-update pooled | Strongest cross-category multivariate detector (`0.9761` synthetic ROC-AUC, `0.6051` PR-AUC, `rho=0.9581` stability); highest corroboration share (`56.78%` corroborated); **shared `dual_update_core` feature space causes `total_demo` spillover when `total_bio` suffers near-outages.** |
| **State Isolation Forest** | `73.33%` / `86.11%` / `0.00%` | `82` (`39.02%` solo) | `18` | `36` state-grain | Conservative in calm `Nov` (`0 / 396`), highly responsive to real state-wide synchronized shifts in `Dec` (`82 / 899`, notably `Dec 18` & `Dec 22–23`); `60.98%` corroborated by state statistical detectors. |

---

## 4. Investigation D: Severity & Source-Quality Robustness Verification

Verified deterministically through `evaluate_source_quality_robustness` in [phase6_7_source_quality_robustness.csv](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/post_evaluation/phase6_7_source_quality_robustness.csv) (`7 / 7` checks `PASSED`):

1. **Unobserved Source:** Produces `NOT_SCORABLE` (`combined_anomaly_score = NaN`), never `NORMAL` or zero-coerced.
2. **Insufficient Rolling History (`< 10` trailing obs):** Produces `NOT_SCORABLE` (`INSUFFICIENT_HISTORICAL_OBSERVATIONS`).
3. **Low Operational Volume (`median28 < 100`):** Sets `low_volume_flag = True` reliably without hiding real extremes or emitting fraud language.
4. **Directional Disagreement:** Forces `severity_tier = WATCH` (`CONFLICTING_DETECTOR_SIGNALS`) rather than arbitrary `HIGH`/`CRITICAL`.
5. **Single-Pillar Scorable Extreme (`combined = 0.999` with `1` pillar):** Capped strictly at `WATCH` (`SINGLE_DETECTOR_ELEVATION`); **anti-single-detector `CRITICAL` guarantee holds**.
6. **Multi-Pillar Corroboration (`pillars >= 2`):** Escalates cleanly to `HIGH`/`CRITICAL`.
7. **Regional Reporting Cluster:** Triggers `multi_district_state_event = True` via administrative state membership only (`physical_adjacency_inferred = False`, `OPERATIONAL_ANOMALY_INDICATOR_NOT_FRAUD_OR_DEMAND`).

---

## 5. Investigation E: Cross-Phase Integrity Audit

Persisted in [phase6_7_integrity_audit.json](file:///c:/Users/Khushi/Desktop/All%20Projects/New%20folder%20(3)/uidai-intelligence-platform/experiments/phase6/post_evaluation/phase6_7_integrity_audit.json):
- **`all_protected_hashes_unchanged = True`** across all **`16`** protected artifacts and Phase 6.1–6.5 modules.
- **`deterministic_replay_verified = True`** (`equals()` match on Dec 25–29 replay).
- **Exact schema, grain-separation, December-free calibration lock, and non-production guarantees all `True`.**

---

## 6. Test Execution & Unresolved Issues

- **Phase 6.7 Tests (`tests/test_phase6_7_post_evaluation.py`):** **`4 passed, 0 failed, 0 skipped`** (`7.84 s`).
- **Full Repository Suite (`python -m pytest tests/ -v`):** **`152 passed, 1 failed, 0 skipped`** in `497.99 s` (`8m 17s`). All **`47 / 47`** Phase 6 tests (`6.2`–`6.7`) and `105 / 106` Phase 1–5.5 tests passed; the single failure was the frozen Phase 5.5.2D dataclass float equality check (`test_phase5_5_2d_output_contract_and_engine.py::test_engine_executes_verified_frozen_ml_and_is_deterministic`: `96.22461734325226 != 96.22461734325229`, `3e-14` ULP parallel OpenMP variance left untouched under strict Phase 1–5.5 freeze rules).
- **Unresolved Operational Issues:** Absence of external ingestion-health logs prevents confirming whether `Dec 22–23` `1–7` biometric records reflect partial batch failures vs genuine localized activity, and shared-IF cross-source attribution (`total_demo` spillover during `total_bio` outage) remains an architectural design note for future Phase 7 iteration.
