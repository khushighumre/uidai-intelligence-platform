# Known Limitations, Open Risks & Future Work

An honest accounting of structural data constraints, methodological boundaries, observed failure modes, and prerequisites before any production deployment.

Back to [README](../README.md).

---

## 1. Data & Domain Limitations

1. **Zero Ground-Truth Operational Anomaly / Fraud Labels:** The repository contains **no** verified fraud logs, audit investigations, or operational incident tickets. Synthetic metrics (`ROC-AUC`, `PR-AUC`, injected recall) measure sensitivity only to hypothesized mathematical perturbations and **must never** be cited as real-world anomaly precision, recall, or fraud-detection accuracy.
2. **No Population Denominators or Unique Resident Counts:** Operational fields count Aadhaar transaction events (`total_bio`, `total_demo`, `total_enroll`), not unique citizens, catchment population, or centre staffing capacity. High counts do not imply fraud; low counts do not prove underserved regions.
3. **No External Ingestion / Sync Telemetry:** Raw aggregate CSVs exclude API downtime logs or batch sync receipts. As Phase 6.7 (`POST-HOC`) demonstrated for `2025-12-21..24`, partial ingestion failures (`1–7` biometric records across `32`/`188` districts on `Dec 22–23` amidst complete biometric blackouts on `Dec 21`/`24`) cannot be separated from localized operational halts without upstream pipeline heartbeats.
4. **Short Observed Regime (`Sep–Dec 2025` Only):** Sparse snapshot exports (`Mar–Jul`: `14/153` days) and an `Aug 2025` blackout limit continuous daily modeling to `122` days (`<= 101` active days), precluding yearly seasonal modelling and leaving `total_enroll` (`20/31` missing December days) unsuitable for continuous daily forecasting or anomaly `CUSUM`/`RollingMAD` (`3.11%` Dec scorable).

---

## 2. Forecasting & Decision-Layer Limitations

1. **Frozen Pre-December Positive ML Bias:** Because ML models trained through `2025-11-23` (`h=1`) or `2025-11-16` (`h=7`) were kept frozen during December evaluation, every one of the `8` ML combinations exhibited positive mean bias in December (`+7.69` to `+1,139.71`), hurting performance wherever December biometric activity shifted downward (`total_bio` and `h=7`). Online weekly expanding refits remain unvalidated future work.
2. **Small-Volume Percentage Blow-Up:** Low-volume jurisdictions (`Lakshadweep`, `North Sikkim`, `Pandhurna`, NE districts) inflate `WAPE` (`193%–3,867%`) on modest absolute residuals (`MAE = 12–762`). Decision reports require `low_volume_flag` and `MAE` alongside `WAPE`.
3. **Uncalibrated Point Uncertainty:** `uncertainty_status` is explicitly locked to `UNAVAILABLE_NOT_CALIBRATED` with null confidence bounds; conformal intervals or quantile models remain unimplemented.
4. **Cross-OS `XGBoost hist` Determinism:** `XGBRegressor(tree_method="hist")` differs across Windows MSVC vs Linux GNU builds (`n_jobs=1` and `2`), requiring single-OS artifact lineage.
5. **Frozen Phase 5.5.2D Float Equality Test Failure (Disclosed Unmodified):** During full-repository execution (`python -m pytest tests/ -v`), **`152` passed and `1` failed**: [test_phase5_5_2d_output_contract_and_engine.py](../tests/test_phase5_5_2d_output_contract_and_engine.py)`::test_engine_executes_verified_frozen_ml_and_is_deterministic` failed exact dataclass `==` equality by `3e-14` ULP (`predicted_value: 96.22461734325226 != 96.22461734325229`) due to multi-threaded floating-point summation order in `RandomForestRegressor.predict()` (`Phase 5.5.2E` already used `pytest.approx(rel=1e-12)`, whereas `5.5.2D` was left frozen untouched per strict preservation rules).

---

## 3. Anomaly Detection Limitations

1. **Shared `dual_update_core` IF Cross-Source Spillover:** During the `Dec 22–23` biometric contraction (`raw = 1–7`), **`16 / 56`** Dec 23 district `HIGH+CRITICAL` alerts appeared on `total_demo` despite normal marginal demographic volume (`rolling_mad_score` median `+0.64`) because biometric drop features pushed the shared `dual_update_core` IF above the `99th` percentile alongside negative `CUSUM` drift. Target-isolated multivariate attribution is a priority improvement before production triage.
2. **Two-Window & CUSUM `WATCH` Noise:** In December `bio+demo`, `83.12%` of `two_window_median_shift` triggers and `83.89%` of `CUSUM` triggers were solo uncorroborated elevations, inflating `WATCH` counts (`13.6%–17.9%` in Dec) even though the anti-single-detector safeguard blocked false `HIGH`/`CRITICAL` escalation.
3. **Low-Volume Volatility:** Low-volume districts (`median28 < 100`) saw `2.2x` higher `total_demo HIGH+CRITICAL` rates (`0.31%` vs `0.14%`) in December due to discrete log-ratio sensitivity.

---

## 4. Production Deployment Prerequisites (`production_active = false`)

The platform must **not** be deployed to automate live operational decisions until:
1. Human triage outcome labels are collected across a multi-month shadow period to measure empirical precision and false-alarm cost.
2. Upstream API/ETL heartbeat logs are joined to separate operational shutdowns from partial ingestion trickles (`Dec 21–24`).
3. Weekly rolling refit forecasting and conformal uncertainty bounds are empirically validated out-of-sample.
4. Per-target IF attribution prevents single-source outage spillover onto sibling channels.
