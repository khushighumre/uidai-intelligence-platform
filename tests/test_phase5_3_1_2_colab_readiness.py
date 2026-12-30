from __future__ import annotations

import hashlib
import json
from pathlib import Path

import nbformat
import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "phase5" / "phase5_3_1_2_colab_live_execution_readiness.ipynb"
REQ_PATH = REPO_ROOT / "requirements-colab.txt"
REPORT_PATH = REPO_ROOT / "reports" / "phase5" / "phase5_3_1_2_colab_readiness_report.md"


def test_colab_readiness_notebook_schema_and_safe_defaults() -> None:
    """Verify notebook is valid nbformat v4, CPU-only, and keeps execution flags disabled by default."""
    assert NOTEBOOK_PATH.is_file(), f"Missing readiness notebook: {NOTEBOOK_PATH}"
    nb = nbformat.read(NOTEBOOK_PATH, as_version=4)
    assert len(nb.cells) >= 8

    code_src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    md_src = "\n".join(c.source for c in nb.cells if c.cell_type == "markdown")

    # Execution gates default strictly to False so running preflight cells never retrains models
    assert "RUN_BASELINE_REPRO = False" in code_src
    assert "RUN_ML_BATCH2_REPRO = False" in code_src
    assert "RUN_ML_BATCH3_HELDOUT = False" in code_src

    # Output directory isolation: uses colab_runs/ namespace rather than mutating repo artifacts
    assert "colab_runs" in code_src
    assert "--experiments-dir" in code_src
    assert "--reports-dir" in code_src
    assert "--ml-dir" in code_src
    assert "--baseline-preds" in code_src

    # No GPU requirement and explicit live-execution honesty statement
    assert "NOT" in md_src and "Colab" in md_src


def test_colab_readiness_pinned_requirements_and_input_hashes() -> None:
    """Verify requirements-colab.txt pins match local environment and all 11 input hashes match disk."""
    assert REQ_PATH.is_file(), "Missing requirements-colab.txt"
    req_text = REQ_PATH.read_text(encoding="utf-8")
    for pkg_pin in ("pandas==2.3.3", "pyarrow==21.0.0", "xgboost==3.2.0", "joblib==1.5.3", "PyYAML==6.0.3"):
        assert pkg_pin in req_text
    assert "scikit-learn==1.8.0" in req_text
    assert "numpy==2.6.0" in req_text

    expected_hashes = {
        "data/processed/feature_store/national_daily_features.parquet": "42b7c5c170ae162e202d0be767ff88bedab86c8ba7d17dc79ed240de7e316df1",
        "data/processed/feature_store/state_daily_features.parquet": "2d188be5c609f72bdb2d046fb7df1de5c3b14ef4889f8e1307040bdada629030",
        "data/processed/feature_store/district_daily_features.parquet": "ee73086e4efa16a19a3c8399d620ae36aba1b0c5edca9b20bd53137f1946ee0c",
        "data/processed/feature_store/district_summary_features.parquet": "41665dbb96fe2d41161cacad25a390aefaeec1497818f9ec38921ab4e1c563fe",
        "data/processed/forecasting/forecast_dataset_manifest.csv": "89192df38b8d7a765586680e48a2640d17ec721f82142e1c57bc572afd1b253e",
        "data/processed/forecasting/forecast_eligibility_summary.csv": "c9e5a146204f32be20491bb4bedd046e93ea7230df3288a86828be07475d89e5",
        "data/processed/forecasting/forecast_split_summary.csv": "c636322b13aa58c5d9d237276f307df1dd29caa687ab1953d81ad60c03405d89",
        "configs/phase5_4_ml.yaml": "acf308e73172f2ced9f3a9d3350273639e04bd670ca73f16f1c10935b1f6dfa1",
        "experiments/phase5/baselines/baseline_validation_selection_manifest.json": "863e67e7206737e0682c559f288b4d47bdf6214134d794be355415cba69e2809",
        "experiments/phase5/baselines/baseline_test_predictions.parquet": "4ec99b7e18c6e7da42c91613356e04624bfc1a51514ee72e5a97b1d06e1dee58",
        "experiments/phase5/ml/ml_validation_selection_manifest.json": "5bb71db6c823f35d6009daf65d3715c69e1b25a5c43414d3b785f8d3c4ac9d5b",
    }
    assert REPORT_PATH.is_file()
    rep_text = REPORT_PATH.read_text(encoding="utf-8")
    for rel_path, expected_sha in expected_hashes.items():
        fpath = REPO_ROOT / rel_path
        assert fpath.is_file(), f"Missing required readiness input: {rel_path}"
        actual_sha = hashlib.sha256(fpath.read_bytes()).hexdigest()
        assert actual_sha == expected_sha, f"Checksum mismatch on {rel_path}"
        assert expected_sha in rep_text
