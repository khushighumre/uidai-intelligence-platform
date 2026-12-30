"""Leakage-safe preprocessing builders for UIDAI supervised ML forecasting (Phase 5.4.2 Batch 2).

All transformers (SimpleImputer, StandardScaler, OneHotEncoder, OrdinalEncoder, TargetEncoder)
are returned unfitted inside sklearn `ColumnTransformer` objects so that every downstream
`Pipeline.fit(X_train, y_train)` fits strictly on the active chronological training fold.
Never converts missing historical observations to zero and never touches validation or test targets.
"""

from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler, TargetEncoder

from src.forecasting.ml_features import (
    ML_ALL_PREDICTOR_COLUMNS,
    ML_CATEGORICAL_PREDICTOR_COLUMNS,
    ML_NUMERIC_PREDICTOR_COLUMNS,
    validate_no_forbidden_columns,
)

PreprocessingStrategy = Literal["linear", "tree"]

# Deterministic column index of `parent_state` after build_tree_preprocessor:
# [0..N_num-1] = ML_NUMERIC_PREDICTOR_COLUMNS (24 cols)
# [N_num]      = TargetEncoder(geography_id)
# [N_num + 1]  = OrdinalEncoder(parent_state)
TREE_PARENT_STATE_COL_INDEX: int = len(ML_NUMERIC_PREDICTOR_COLUMNS) + 1


def validate_predictor_matrix_schema(
    X: pd.DataFrame,
    expected_columns: Sequence[str] = ML_ALL_PREDICTOR_COLUMNS,
) -> None:
    """Validate that predictor DataFrame X matches approved predictor columns and has zero forbidden fields."""
    validate_no_forbidden_columns(list(X.columns))
    if tuple(X.columns) != tuple(expected_columns):
        missing = [c for c in expected_columns if c not in X.columns]
        extra = [c for c in X.columns if c not in expected_columns]
        raise ValueError(
            f"Predictor matrix X schema mismatch: missing={missing}, extra={extra}, "
            f"expected deterministic order={list(expected_columns)}."
        )


def build_linear_preprocessor(
    *,
    target_encoder_cv: int = 5,
    random_seed: int = 42,
) -> ColumnTransformer:
    """Build unfitted train-fold preprocessor for linear models (Ridge).

    - Numeric predictors: median imputation WITH missingness indicator (`add_indicator=True`)
      plus standardization; missing observations are never blindly filled with zero.
    - `parent_state`: OneHotEncoder with `handle_unknown='ignore'` for safe validation inference.
    - `geography_id`: smoothed out-of-fold TargetEncoder + StandardScaler inside training fold only.
    """
    if int(target_encoder_cv) < 2:
        raise ValueError("target_encoder_cv must be >= 2 for TargetEncoder cross-fitting.")

    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
            ("scaler", StandardScaler()),
        ]
    )
    geo_pipe = Pipeline(
        steps=[
            (
                "target_encoder",
                TargetEncoder(
                    categories="auto",
                    target_type="continuous",
                    smooth="auto",
                    cv=int(target_encoder_cv),
                    shuffle=True,
                    random_state=int(random_seed),
                ),
            ),
            ("scaler", StandardScaler()),
        ]
    )
    state_encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)

    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, list(ML_NUMERIC_PREDICTOR_COLUMNS)),
            ("geo_te", geo_pipe, ["geography_id"]),
            ("state_ohe", state_encoder, ["parent_state"]),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_tree_preprocessor(
    *,
    target_encoder_cv: int = 5,
    random_seed: int = 42,
) -> ColumnTransformer:
    """Build unfitted train-fold preprocessor for tree models (HistGBR, RandomForest, XGBoost).

    - Numeric predictors: passed through unchanged so legitimate NaNs remain NaN for native branching.
    - `geography_id`: smoothed TargetEncoder inside training fold (`unseen -> global train mean`).
    - `parent_state`: OrdinalEncoder mapping unseen/missing states to `NaN` (avoiding negative category errors).
    """
    if int(target_encoder_cv) < 2:
        raise ValueError("target_encoder_cv must be >= 2 for TargetEncoder cross-fitting.")

    geo_te = TargetEncoder(
        categories="auto",
        target_type="continuous",
        smooth="auto",
        cv=int(target_encoder_cv),
        shuffle=True,
        random_state=int(random_seed),
    )
    state_ord = OrdinalEncoder(
        handle_unknown="use_encoded_value",
        unknown_value=np.nan,
        encoded_missing_value=np.nan,
    )

    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", list(ML_NUMERIC_PREDICTOR_COLUMNS)),
            ("geo_te", geo_te, ["geography_id"]),
            ("state_ord", state_ord, ["parent_state"]),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_preprocessor(
    strategy: PreprocessingStrategy,
    *,
    target_encoder_cv: int = 5,
    random_seed: int = 42,
) -> ColumnTransformer:
    """Dispatch unfitted linear or tree preprocessing transformer."""
    if strategy == "linear":
        return build_linear_preprocessor(target_encoder_cv=target_encoder_cv, random_seed=random_seed)
    if strategy == "tree":
        return build_tree_preprocessor(target_encoder_cv=target_encoder_cv, random_seed=random_seed)
    raise ValueError(f"Unsupported preprocessing strategy {strategy!r}; expected 'linear' or 'tree'.")


__all__ = [
    "ML_ALL_PREDICTOR_COLUMNS",
    "ML_CATEGORICAL_PREDICTOR_COLUMNS",
    "ML_NUMERIC_PREDICTOR_COLUMNS",
    "PreprocessingStrategy",
    "TREE_PARENT_STATE_COL_INDEX",
    "build_linear_preprocessor",
    "build_preprocessor",
    "build_tree_preprocessor",
    "validate_predictor_matrix_schema",
]
