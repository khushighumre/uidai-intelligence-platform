"""Unit and integration tests for Phase 1 dataset discovery and inspection."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_engineering.inspect_datasets import (  # noqa: E402
    compute_sha256,
    discover_datasets,
    inspect_all_datasets,
    main,
)


def _create_synthetic_raw_tree(base_dir: Path) -> Path:
    """Create a synthetic raw dataset tree covering anomalies and edge cases."""
    raw_dir = base_dir / "raw"
    for cat in ("biometric", "demographic", "enrolment"):
        (raw_dir / cat).mkdir(parents=True, exist_ok=True)

    # Biometric file 1: exact duplicate, key duplicate with different count, negative count, invalid date, bad pincode
    bio_1 = "\n".join(
        [
            "date,state,district,pincode,bio_age_5_17,bio_age_17_",
            "01-03-2025,Karnataka,Bengaluru,560001,10,20",
            "01-03-2025,Karnataka,Bengaluru,560001,10,20",  # exact duplicate within file
            "01-03-2025,Karnataka,Bengaluru,560001,15,25",  # same key, different count
            "32-03-2025,karnataka,Bengaluru,100000,-5,30",  # invalid date, lowercase state, bad pincode, negative count
            "02-03-2025,100000,?,ABC123,0,5",  # numeric state, punctuation district, non-numeric pincode
        ]
    )
    (raw_dir / "biometric" / "bio_part_1.csv").write_text(bio_1, encoding="utf-8")

    # Biometric file 2: cross-file exact duplicate, mixed date format, missing value
    bio_2 = "\n".join(
        [
            "date,state,district,pincode,bio_age_5_17,bio_age_17_",
            "01-03-2025,Karnataka,Bengaluru,560001,10,20",  # cross-file exact duplicate of bio_1 row 1
            "2025-03-03,Orissa,Khordha,751001,,40",  # YYYY-MM-DD format, missing bio_age_5_17
        ]
    )
    (raw_dir / "biometric" / "bio_part_2.csv").write_text(bio_2, encoding="utf-8")

    # Demographic files: schema mismatch in second file (extra column)
    demo_1 = "\n".join(
        [
            "date,state,district,pincode,demo_age_5_17,demo_age_17_",
            "05-04-2025,Maharashtra,Pune,411001,12,88",
        ]
    )
    demo_2 = "\n".join(
        [
            "date,state,district,pincode,demo_age_5_17,demo_age_17_,extra_col",
            "06-04-2025,Maharashtra,Pune,411001,3,7,unexpected",
        ]
    )
    (raw_dir / "demographic" / "demo_1.csv").write_text(demo_1, encoding="utf-8")
    (raw_dir / "demographic" / "demo_2.csv").write_text(demo_2, encoding="utf-8")

    # Enrolment file: valid baseline
    enrol_1 = "\n".join(
        [
            "date,state,district,pincode,age_0_5,age_5_17,age_18_greater",
            "01-05-2025,Delhi,New Delhi,110001,5,10,2",
        ]
    )
    (raw_dir / "enrolment" / "enrol_1.csv").write_text(enrol_1, encoding="utf-8")

    return raw_dir


def test_discover_datasets_missing_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        discover_datasets(tmp_path / "does_not_exist")


def test_discover_datasets_natural_sort_and_categories(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    bio_dir = raw_dir / "biometric"
    bio_dir.mkdir(parents=True)
    (bio_dir / "file_500000_1000000.csv").write_text("a\n1\n", encoding="utf-8")
    (bio_dir / "file_0_500000.csv").write_text("a\n1\n", encoding="utf-8")
    (raw_dir / "demographic").mkdir()

    discovered, meta = discover_datasets(raw_dir)
    assert [f.file_name for f in discovered["biometric"]] == [
        "file_0_500000.csv",
        "file_500000_1000000.csv",
    ]
    assert "enrolment" in meta["missing_category_dirs"]
    assert "demographic" in meta["empty_category_dirs"]


def test_inspect_all_datasets_chunked_quality_and_schema_checks(tmp_path: Path) -> None:
    raw_dir = _create_synthetic_raw_tree(tmp_path)
    out_dir = tmp_path / "reports"

    # Snapshot hashes to assert raw immutability
    raw_hashes_before = {p: compute_sha256(p) for p in raw_dir.rglob("*.csv")}

    # Use tiny chunk_size=2 to force multi-chunk processing
    summary = inspect_all_datasets(raw_dir=raw_dir, output_dir=out_dir, chunk_size=2)

    # Check deliverables exist
    inv_csv = out_dir / "phase1_dataset_inventory.csv"
    schema_json = out_dir / "phase1_schema_summary.json"
    report_md = out_dir / "phase1_validation_report.md"
    assert inv_csv.is_file()
    assert schema_json.is_file()
    assert report_md.is_file()

    # Check raw immutability
    raw_hashes_after = {p: compute_sha256(p) for p in raw_dir.rglob("*.csv")}
    assert raw_hashes_before == raw_hashes_after

    # Overall counts
    overall = summary["overall_summary"]
    assert overall["total_files"] == 5
    assert overall["total_rows"] == 10

    # Biometric checks
    bio = summary["categories"]["biometric"]
    assert bio["total_rows"] == 7
    assert bio["schema_consistent_across_files"] is True
    assert bio["date_coverage"]["invalid_date_count"] == 1
    assert bio["date_coverage"]["format_counts"]["DD-MM-YYYY"] == 6
    assert bio["date_coverage"]["format_counts"]["YYYY-MM-DD"] == 1
    assert bio["negative_operational_row_count"] == 1
    assert bio["numeric_summary"]["bio_age_5_17"]["min"] == -5
    assert bio["numeric_summary"]["bio_age_5_17"]["max"] == 15
    assert bio["numeric_summary"]["bio_age_5_17"]["negative_count"] == 1
    assert bio["total_missing_cells"] == 1

    # Duplicate checks: bio_1 has 1 within-file dup; bio_2 has 1 cross-file dup -> 2 total exact dups in biometric
    assert bio["duplicates"]["exact_duplicate_rows_within_files"] == 1
    assert bio["duplicates"]["exact_duplicate_rows_cross_file_only"] == 1
    assert bio["duplicates"]["exact_duplicate_rows_total_in_category"] == 2
    assert bio["duplicates"]["non_exact_key_collisions"] == 1

    # Geography & pincode checks
    assert bio["geography"]["numeric_state_value_counts"] == {"100000": 1}
    assert bio["geography"]["non_alpha_district_value_counts"] == {"?": 1}
    assert "karnataka" in bio["geography"]["state_case_whitespace_variants"]
    assert bio["numeric_summary"]["pincode"]["invalid_total_count"] == 2  # 100000 and ABC123

    # Demographic schema discrepancy check
    demo = summary["categories"]["demographic"]
    assert demo["schema_consistent_across_files"] is False
    assert len(demo["schema_discrepancies"]) == 1
    assert demo["schema_discrepancies"][0]["extra_vs_expected"] == ["extra_col"]

    # Inventory CSV check
    inv_df = pd.read_csv(inv_csv)
    assert len(inv_df) == 5
    assert set(inv_df["category"]) == {"biometric", "demographic", "enrolment"}

    # Schema JSON is valid JSON
    loaded_json = json.loads(schema_json.read_text(encoding="utf-8"))
    assert loaded_json["overall_summary"]["total_rows"] == 10


def test_cli_main_exit_codes(tmp_path: Path) -> None:
    raw_dir = _create_synthetic_raw_tree(tmp_path)
    out_dir = tmp_path / "reports"

    rc_ok = main(["--raw-dir", str(raw_dir), "--output-dir", str(out_dir), "--chunk-size", "3"])
    assert rc_ok == 0

    rc_missing = main(["--raw-dir", str(tmp_path / "missing"), "--output-dir", str(out_dir)])
    assert rc_missing == 1


def test_workspace_phase1_deliverables_if_present() -> None:
    """Verify the real Phase 1 outputs in the repository when raw data and reports exist."""
    raw_dir = PROJECT_ROOT / "data" / "raw"
    reports_dir = PROJECT_ROOT / "reports"
    if not raw_dir.exists() or not (reports_dir / "phase1_schema_summary.json").exists():
        pytest.skip("Real workspace datasets or reports not present")

    summary = json.loads((reports_dir / "phase1_schema_summary.json").read_text(encoding="utf-8"))
    inv_df = pd.read_csv(reports_dir / "phase1_dataset_inventory.csv")

    assert len(inv_df) == summary["overall_summary"]["total_files"]
    assert int(inv_df["row_count"].sum()) == summary["overall_summary"]["total_rows"]
    assert (reports_dir / "phase1_validation_report.md").stat().st_size > 0
