"""Validation tests for Phase 5.3.1 Google Colab environment setup deliverables."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import nbformat

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def test_phase5_3_1_notebook_structure_and_no_training_calls() -> None:
    """Verify notebook parses cleanly, has Sections A-I, and executes no model training/prediction."""
    nb_path = PROJECT_ROOT / "notebooks" / "phase5" / "phase5_3_1_colab_environment_setup.ipynb"
    assert nb_path.is_file()
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    assert len(nb.cells) >= 18

    all_src = "\n".join(c.source for c in nb.cells)
    for section_letter in ("Section A", "Section B", "Section C", "Section D", "Section E", "Section F", "Section G", "Section H", "Section I"):
        assert section_letter in all_src

    assert "MyDrive/UIDAI_Intelligence_Platform" in all_src
    assert "get_validation_eval_mask" in all_src
    assert "get_test_eval_mask" in all_src
    assert "sha256_file" in all_src

    # Strict boundary check: code cells must NOT invoke .fit( or .predict_one(
    code_src = "\n".join(c.source for c in nb.cells if c.cell_type == "code")
    assert ".fit(" not in code_src
    assert ".predict_one(" not in code_src


def test_phase5_3_1_manifest_checksums_and_report() -> None:
    """Verify Phase 5.3.1 manifest JSON matches actual staged workspace SHA-256 digests."""
    man_path = PROJECT_ROOT / "reports" / "phase5" / "phase5_3_1_environment_manifest.json"
    rep_path = PROJECT_ROOT / "reports" / "phase5" / "phase5_3_1_colab_environment_setup_report.md"
    assert man_path.is_file() and rep_path.is_file()

    manifest = json.loads(man_path.read_text(encoding="utf-8"))
    assert manifest["model_training_executed"] is False
    assert manifest["random_seed"] == 42
    assert manifest["forecasting_scope"]["primary_targets"] == ["total_bio", "total_demo"]
    assert manifest["forecasting_scope"]["horizons"] == [1, 7]
    assert manifest["prepared_dataset"]["shape"] == [388448, 36]

    staged = manifest["staged_source_files"]
    assert len(staged) == 7
    for entry in staged:
        p = PROJECT_ROOT / entry["relative_path"]
        assert p.is_file()
        assert hashlib.sha256(p.read_bytes()).hexdigest() == entry["sha256"]

    rep_txt = rep_path.read_text(encoding="utf-8")
    assert "NOT yet executed in a live Google Colab runtime" in rep_txt
    assert "MyDrive/UIDAI_Intelligence_Platform/" in rep_txt
