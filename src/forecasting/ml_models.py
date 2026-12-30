"""Approved supervised ML model factories and controlled hyperparameter specs (Phase 5.4.2 Batch 2).

Supports ONLY the Phase 5.4.1 approved model families:
  - Ridge Regression (raw and log1p target transform)
  - HistGradientBoostingRegressor
  - RandomForestRegressor
  - Optional XGBRegressor (hist/CPU only when already installed)

Explicitly excludes LightGBM, deep learning, stacking, or unrestricted hyperparameter search.
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from src.forecasting.ml_preprocessing import (
    PreprocessingStrategy,
    TREE_PARENT_STATE_COL_INDEX,
    build_preprocessor,
)

APPROVED_MODEL_FAMILIES: tuple[str, ...] = (
    "ridge_raw",
    "ridge_log1p",
    "hist_gbr",
    "random_forest",
    "xgb_hist",
)

MODEL_PREPROCESSING_STRATEGY: dict[str, PreprocessingStrategy] = {
    "ridge_raw": "linear",
    "ridge_log1p": "linear",
    "hist_gbr": "tree",
    "random_forest": "tree",
    "xgb_hist": "tree",
}


def is_xgboost_available() -> bool:
    """Return True if xgboost is already installed cleanly in the active environment."""
    return importlib.util.find_spec("xgboost") is not None


@dataclass(frozen=True)
class ModelCandidateConfig:
    """Controlled candidate model configuration tested during chronological validation."""

    config_id: str
    model_family: str
    params: dict[str, Any]
    target_transform: str
    tier: str


def _validate_model_family(model_family: str) -> None:
    if model_family not in APPROVED_MODEL_FAMILIES:
        raise ValueError(
            f"Unapproved model_family {model_family!r}. Batch 2 allows only {APPROVED_MODEL_FAMILIES}."
        )


def build_estimator(
    model_family: str,
    *,
    params: dict[str, Any] | None = None,
    random_seed: int = 42,
    n_jobs: int = 2,
) -> Any:
    """Construct an unfitted sklearn-compatible estimator for an approved model family."""
    _validate_model_family(model_family)
    cfg = dict(params or {})

    if model_family == "ridge_raw":
        alpha = float(cfg.pop("alpha", 10.0))
        if cfg:
            raise ValueError(f"Unexpected parameters for ridge_raw: {sorted(cfg.keys())}")
        return Ridge(alpha=alpha, random_state=int(random_seed))

    if model_family == "ridge_log1p":
        alpha = float(cfg.pop("alpha", 10.0))
        if cfg:
            raise ValueError(f"Unexpected parameters for ridge_log1p: {sorted(cfg.keys())}")
        return TransformedTargetRegressor(
            regressor=Ridge(alpha=alpha, random_state=int(random_seed)),
            func=np.log1p,
            inverse_func=np.expm1,
            check_inverse=False,
        )

    if model_family == "hist_gbr":
        loss = str(cfg.pop("loss", "absolute_error"))
        max_depth = cfg.pop("max_depth", 4)
        learning_rate = float(cfg.pop("learning_rate", 0.05))
        min_samples_leaf = int(cfg.pop("min_samples_leaf", 20))
        max_iter = int(cfg.pop("max_iter", 200))
        early_stopping = bool(cfg.pop("early_stopping", True))
        if cfg:
            raise ValueError(f"Unexpected parameters for hist_gbr: {sorted(cfg.keys())}")
        return HistGradientBoostingRegressor(
            loss=loss,
            max_depth=int(max_depth) if max_depth is not None else None,
            learning_rate=learning_rate,
            min_samples_leaf=min_samples_leaf,
            max_iter=max_iter,
            early_stopping=early_stopping,
            validation_fraction=0.1,
            n_iter_no_change=10,
            categorical_features=[TREE_PARENT_STATE_COL_INDEX],
            random_state=int(random_seed),
        )

    if model_family == "random_forest":
        n_estimators = int(cfg.pop("n_estimators", 100))
        max_depth = cfg.pop("max_depth", 10)
        min_samples_leaf = int(cfg.pop("min_samples_leaf", 15))
        max_features = float(cfg.pop("max_features", 0.7))
        if cfg:
            raise ValueError(f"Unexpected parameters for random_forest: {sorted(cfg.keys())}")
        return RandomForestRegressor(
            n_estimators=n_estimators,
            max_depth=int(max_depth) if max_depth is not None else None,
            min_samples_leaf=min_samples_leaf,
            max_features=max_features,
            n_jobs=int(n_jobs),
            random_state=int(random_seed),
        )

    # Optional xgb_hist
    if not is_xgboost_available():
        raise ImportError("xgboost is not installed in the active environment.")
    from xgboost import XGBRegressor

    objective = str(cfg.pop("objective", "reg:absoluteerror"))
    max_depth = int(cfg.pop("max_depth", 4))
    learning_rate = float(cfg.pop("learning_rate", 0.05))
    n_estimators = int(cfg.pop("n_estimators", 200))
    subsample = float(cfg.pop("subsample", 0.8))
    colsample_bytree = float(cfg.pop("colsample_bytree", 0.8))
    if cfg:
        raise ValueError(f"Unexpected parameters for xgb_hist: {sorted(cfg.keys())}")
    return XGBRegressor(
        objective=objective,
        max_depth=max_depth,
        learning_rate=learning_rate,
        n_estimators=n_estimators,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        tree_method="hist",
        device="cpu",
        n_jobs=int(n_jobs),
        random_state=int(random_seed),
    )


def build_ml_pipeline(
    model_family: str,
    *,
    params: dict[str, Any] | None = None,
    random_seed: int = 42,
    target_encoder_cv: int = 5,
    n_jobs: int = 2,
) -> Pipeline:
    """Create a complete unfitted Pipeline(prep, model) for training on one chronological slice."""
    _validate_model_family(model_family)
    strategy = MODEL_PREPROCESSING_STRATEGY[model_family]
    preprocessor = build_preprocessor(
        strategy=strategy,
        target_encoder_cv=target_encoder_cv,
        random_seed=random_seed,
    )
    estimator = build_estimator(
        model_family=model_family,
        params=params,
        random_seed=random_seed,
        n_jobs=n_jobs,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("model", estimator)])


def get_controlled_candidate_configs(
    *,
    geography_level: str,
    include_xgb: bool = True,
) -> list[ModelCandidateConfig]:
    """Return the controlled Phase 5.4.2 candidate suite sized for CPU and 8 GB RAM."""
    if geography_level not in ("district", "state"):
        raise ValueError(f"Unsupported ML geography_level {geography_level!r}; expected 'district' or 'state'.")

    leaf_small = 20 if geography_level == "district" else 10
    leaf_large = 35 if geography_level == "district" else 15
    rf_leaf_a = 15 if geography_level == "district" else 5
    rf_leaf_b = 25 if geography_level == "district" else 10

    candidates: list[ModelCandidateConfig] = [
        ModelCandidateConfig(
            config_id="ridge_raw__a10",
            model_family="ridge_raw",
            params={"alpha": 10.0},
            target_transform="raw",
            tier="tier1",
        ),
        ModelCandidateConfig(
            config_id="ridge_log1p__a1",
            model_family="ridge_log1p",
            params={"alpha": 1.0},
            target_transform="log1p",
            tier="tier1",
        ),
        ModelCandidateConfig(
            config_id="ridge_log1p__a10",
            model_family="ridge_log1p",
            params={"alpha": 10.0},
            target_transform="log1p",
            tier="tier1",
        ),
        ModelCandidateConfig(
            config_id="ridge_log1p__a100",
            model_family="ridge_log1p",
            params={"alpha": 100.0},
            target_transform="log1p",
            tier="tier1",
        ),
        ModelCandidateConfig(
            config_id="hist_gbr__l1_d4",
            model_family="hist_gbr",
            params={
                "loss": "absolute_error",
                "max_depth": 4,
                "learning_rate": 0.05,
                "min_samples_leaf": leaf_small,
                "max_iter": 200,
                "early_stopping": True,
            },
            target_transform="raw",
            tier="tier1",
        ),
        ModelCandidateConfig(
            config_id="hist_gbr__l1_d6",
            model_family="hist_gbr",
            params={
                "loss": "absolute_error",
                "max_depth": 6,
                "learning_rate": 0.08,
                "min_samples_leaf": leaf_large,
                "max_iter": 200,
                "early_stopping": True,
            },
            target_transform="raw",
            tier="tier1",
        ),
        ModelCandidateConfig(
            config_id="hist_gbr__l2_d4",
            model_family="hist_gbr",
            params={
                "loss": "squared_error",
                "max_depth": 4,
                "learning_rate": 0.05,
                "min_samples_leaf": leaf_small,
                "max_iter": 200,
                "early_stopping": True,
            },
            target_transform="raw",
            tier="tier1",
        ),
        ModelCandidateConfig(
            config_id="hist_gbr__l2_d6",
            model_family="hist_gbr",
            params={
                "loss": "squared_error",
                "max_depth": 6,
                "learning_rate": 0.08,
                "min_samples_leaf": leaf_large,
                "max_iter": 200,
                "early_stopping": True,
            },
            target_transform="raw",
            tier="tier1",
        ),
        ModelCandidateConfig(
            config_id="random_forest__d10",
            model_family="random_forest",
            params={
                "n_estimators": 100,
                "max_depth": 10,
                "min_samples_leaf": rf_leaf_a,
                "max_features": 0.7,
            },
            target_transform="raw",
            tier="tier1",
        ),
        ModelCandidateConfig(
            config_id="random_forest__d14",
            model_family="random_forest",
            params={
                "n_estimators": 100,
                "max_depth": 14,
                "min_samples_leaf": rf_leaf_b,
                "max_features": 0.7,
            },
            target_transform="raw",
            tier="tier1",
        ),
    ]

    if include_xgb and is_xgboost_available():
        candidates.extend(
            [
                ModelCandidateConfig(
                    config_id="xgb_hist__l1_d4",
                    model_family="xgb_hist",
                    params={
                        "objective": "reg:absoluteerror",
                        "max_depth": 4,
                        "learning_rate": 0.05,
                        "n_estimators": 200,
                        "subsample": 0.8,
                        "colsample_bytree": 0.8,
                    },
                    target_transform="raw",
                    tier="tier2_optional",
                ),
                ModelCandidateConfig(
                    config_id="xgb_hist__l2_d4",
                    model_family="xgb_hist",
                    params={
                        "objective": "reg:squarederror",
                        "max_depth": 4,
                        "learning_rate": 0.05,
                        "n_estimators": 200,
                        "subsample": 0.8,
                        "colsample_bytree": 0.8,
                    },
                    target_transform="raw",
                    tier="tier2_optional",
                ),
            ]
        )

    return candidates


__all__ = [
    "APPROVED_MODEL_FAMILIES",
    "MODEL_PREPROCESSING_STRATEGY",
    "ModelCandidateConfig",
    "build_estimator",
    "build_ml_pipeline",
    "get_controlled_candidate_configs",
    "is_xgboost_available",
]
