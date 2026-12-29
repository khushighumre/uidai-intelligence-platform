"""Phase 5.2 Leakage-Safe Forecasting Framework for UIDAI Intelligence Platform."""

from src.forecasting.baselines import (
    BaseBaseline,
    BaselinePrediction,
    DayOfWeekMedianBaseline,
    ExpandingMeanBaseline,
    ExpandingMedianBaseline,
    LastObservationBaseline,
    SeasonalNaiveLag7Baseline,
)
from src.forecasting.feature_engineering import (
    ORIGIN_FEATURE_COLUMNS,
    TARGET_CALENDAR_COLUMNS,
    add_target_date_calendar_features,
    build_origin_features,
)
from src.forecasting.metrics import (
    compute_regression_metrics,
    evaluate_predictions_by_group,
    summarize_per_geography_errors,
)
from src.forecasting.split_generator import (
    BOUNDARY_GAP_DATE,
    STUDY_END,
    TEST_END,
    TEST_START,
    TRAIN_INITIAL_END,
    TRAIN_INITIAL_START,
    VAL_END,
    VAL_START,
    assign_origin_and_target_splits,
    get_expanding_training_mask,
    get_test_eval_mask,
    get_validation_eval_mask,
    summarize_chronological_splits,
)

__all__ = [
    "BOUNDARY_GAP_DATE",
    "STUDY_END",
    "TEST_END",
    "TEST_START",
    "TRAIN_INITIAL_END",
    "TRAIN_INITIAL_START",
    "VAL_END",
    "VAL_START",
    "ORIGIN_FEATURE_COLUMNS",
    "TARGET_CALENDAR_COLUMNS",
    "add_target_date_calendar_features",
    "build_origin_features",
    "assign_origin_and_target_splits",
    "get_expanding_training_mask",
    "get_validation_eval_mask",
    "get_test_eval_mask",
    "summarize_chronological_splits",
    "BaseBaseline",
    "BaselinePrediction",
    "LastObservationBaseline",
    "ExpandingMeanBaseline",
    "ExpandingMedianBaseline",
    "DayOfWeekMedianBaseline",
    "SeasonalNaiveLag7Baseline",
    "compute_regression_metrics",
    "evaluate_predictions_by_group",
    "summarize_per_geography_errors",
]
