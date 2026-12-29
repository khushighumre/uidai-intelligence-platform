"""Stateless baseline forecasting interfaces for Phase 5.2 (no batch model training).

Every baseline enforces strict causal filtering (`history.index <= forecast_origin_date`)
and returns explicit status metadata whenever required history or seasonal anchors are absent.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BaselinePrediction:
    """Single point forecast output with provenance and missingness status."""

    model_name: str
    geography_id: str
    target_name: str
    forecast_origin_date: pd.Timestamp
    target_date: pd.Timestamp
    forecast_horizon: int
    y_pred: float
    status: str
    n_obs_used: int


class BaseBaseline(ABC):
    """Abstract base class for leakage-safe stateless baseline forecasters."""

    model_name: str = "base"

    @staticmethod
    def _filter_history(history_series: pd.Series, forecast_origin_date: str | pd.Timestamp) -> pd.Series:
        """Restrict history strictly to finite non-null observations at or before origin date."""
        origin = pd.Timestamp(forecast_origin_date)
        s = history_series.copy()
        s.index = pd.to_datetime(s.index)
        s = s.sort_index()
        s = s.loc[s.index <= origin]
        return pd.to_numeric(s, errors="coerce").dropna()

    def predict_one(
        self,
        history_series: pd.Series,
        forecast_origin_date: str | pd.Timestamp,
        forecast_horizon: int,
        target_name: str,
        geography_id: str,
    ) -> BaselinePrediction:
        origin = pd.Timestamp(forecast_origin_date)
        target_date = origin + pd.Timedelta(days=int(forecast_horizon))
        hist = self._filter_history(history_series, origin)
        y_pred, status, n_used = self._compute_prediction(hist, origin, target_date, int(forecast_horizon))
        return BaselinePrediction(
            model_name=self.model_name,
            geography_id=geography_id,
            target_name=target_name,
            forecast_origin_date=origin,
            target_date=target_date,
            forecast_horizon=int(forecast_horizon),
            y_pred=float(y_pred) if pd.notna(y_pred) else float(np.nan),
            status=status,
            n_obs_used=int(n_used),
        )

    @abstractmethod
    def _compute_prediction(
        self,
        hist: pd.Series,
        origin: pd.Timestamp,
        target_date: pd.Timestamp,
        horizon: int,
    ) -> tuple[float, str, int]:
        """Compute (y_pred, status, n_obs_used) using strictly filtered history `<= origin`."""


class LastObservationBaseline(BaseBaseline):
    """Persistence baseline returning the latest finite observation <= origin."""

    model_name = "last_observation"

    def _compute_prediction(
        self, hist: pd.Series, origin: pd.Timestamp, target_date: pd.Timestamp, horizon: int
    ) -> tuple[float, str, int]:
        if hist.empty:
            return (np.nan, "missing_history_no_obs_le_origin", 0)
        return (float(hist.iloc[-1]), "ok", 1)


class ExpandingMeanBaseline(BaseBaseline):
    """Expanding historical mean over observations <= origin."""

    model_name = "expanding_mean"

    def __init__(self, min_obs: int = 1) -> None:
        self.min_obs = min_obs

    def _compute_prediction(
        self, hist: pd.Series, origin: pd.Timestamp, target_date: pd.Timestamp, horizon: int
    ) -> tuple[float, str, int]:
        n = int(len(hist))
        if n < self.min_obs:
            return (np.nan, f"insufficient_history_lt_{self.min_obs}", n)
        return (float(hist.mean()), "ok", n)


class ExpandingMedianBaseline(BaseBaseline):
    """Expanding historical median over observations <= origin."""

    model_name = "expanding_median"

    def __init__(self, min_obs: int = 1) -> None:
        self.min_obs = min_obs

    def _compute_prediction(
        self, hist: pd.Series, origin: pd.Timestamp, target_date: pd.Timestamp, horizon: int
    ) -> tuple[float, str, int]:
        n = int(len(hist))
        if n < self.min_obs:
            return (np.nan, f"insufficient_history_lt_{self.min_obs}", n)
        return (float(hist.median()), "ok", n)


class DayOfWeekMedianBaseline(BaseBaseline):
    """Median of historical observations <= origin sharing target_date's day of week."""

    model_name = "dow_median"

    def __init__(self, min_same_dow_obs: int = 1) -> None:
        self.min_same_dow_obs = min_same_dow_obs

    def _compute_prediction(
        self, hist: pd.Series, origin: pd.Timestamp, target_date: pd.Timestamp, horizon: int
    ) -> tuple[float, str, int]:
        same_dow = hist.loc[hist.index.dayofweek == target_date.dayofweek]
        n = int(len(same_dow))
        if n < self.min_same_dow_obs:
            return (np.nan, f"insufficient_same_weekday_history_lt_{self.min_same_dow_obs}", n)
        return (float(same_dow.median()), "ok", n)


class SeasonalNaiveLag7Baseline(BaseBaseline):
    """Weekly seasonal naive baseline using exact observation at target_date - 7 calendar days.

    Never substitutes an earlier lag silently if (target_date - 7 days) is unobserved or > origin.
    """

    model_name = "seasonal_naive_lag7"

    def _compute_prediction(
        self, hist: pd.Series, origin: pd.Timestamp, target_date: pd.Timestamp, horizon: int
    ) -> tuple[float, str, int]:
        anchor_date = target_date - pd.Timedelta(days=7)
        if anchor_date > origin:
            return (np.nan, "anchor_date_after_origin_unavailable", 0)
        if anchor_date not in hist.index:
            return (np.nan, "missing_lag_7_anchor", 0)
        val = hist.loc[anchor_date]
        # Defensive check if duplicate index were ever passed
        scalar_val = float(val.iloc[-1]) if isinstance(val, pd.Series) else float(val)
        return (scalar_val, "ok", 1)
