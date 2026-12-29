"""Automated unit and integration tests for Phase 2 data cleaning pipeline."""

from __future__ import annotations

import hashlib
from pathlib import Path
import sys

import pandas as pd
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data_engineering.clean_datasets import main, run_cleaning_pipeline  # noqa: E402
from src.data_engineering.date_cleaner import validate_and_parse_dates  # noqa: E402
from src.data_engineering.numeric_validator import validate_operational_counts  # noqa: E402
from src.data_engineering.pincode_validator import validate_pincode_format  # noqa: E402


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(65536):
            h.update(chunk)
    return h.hexdigest()


def _build_synthetic_workspace(base: Path) -> tuple[Path, Path, Path, Path]:
    raw_dir = base / "data" / "raw"
    processed_dir = base / "data" / "processed"
    reports_dir = base / "reports"
    geo_dir = PROJECT_ROOT / "configs" / "geography"

    for cat in ("biometric", "demographic", "enrolment"):
        (raw_dir / cat).mkdir(parents=True, exist_ok=True)

    # Biometric: within-file dup, cross-file dup, key collision w/ diff counts, district ?, negative count, extreme value
    bio_1 = "\n".join(
        [
            "date,state,district,pincode,bio_age_5_17,bio_age_17_",
            "01-03-2025,Orissa,Anugul,759122,10,20",
            "01-03-2025,Orissa,Anugul,759122,10,20",  # within-file exact dup
            "01-03-2025,Odisha,Angul,759122,15,25",  # same canonical key, different counts -> retained
            "02-03-2025,Jammu and Kashmir,?,181206,1,2",  # district '?' -> quarantined
            "03-03-2025,Maharashtra,Aurangabad,431010,5,10",  # Maharashtra Aurangabad -> Chhatrapati Sambhajinagar
            "07-03-2025,Maharashtra,Aurangabad,431010,6,11",  # Second Maharashtra 431010 row so MH is majority
            "04-03-2025,Bihar,Aurangabad,431010,1,1",  # non-adjacent pincode conflict (431010 is MH, not BR) -> quarantined
            "05-03-2025,Bihar,Aurangabad(BH),824101,0,12000",  # zero + extreme value >=10000 -> retained & flagged
        ]
    )
    bio_2 = "\n".join(
        [
            "date,state,district,pincode,bio_age_5_17,bio_age_17_",
            "01-03-2025,Orissa,Anugul,759122,10,20",  # cross-file exact dup
            "06-03-2025,Daman & Diu,Daman,396210,-2,5",  # negative count -> quarantined
        ]
    )
    (raw_dir / "biometric" / "bio_part1.csv").write_text(bio_1, encoding="utf-8")
    (raw_dir / "biometric" / "bio_part2.csv").write_text(bio_2, encoding="utf-8")

    # Demographic: unmapped city-in-state, invalid date, invalid pincodes, Telangana encoding corruption
    demo_1 = "\n".join(
        [
            "date,state,district,pincode,demo_age_5_17,demo_age_17_",
            "01-04-2025,BALANAGAR,IDPL COLONY,500037,2,3",  # unmapped city-in-state -> quarantined
            "2025-04-02,Telangana,Medchal?malkajgiri,500047,4,5",  # wrong date format -> quarantined
            "02-04-2025,Telangana,Medchal?malkajgiri,500047,4,5",  # valid date, corrupted hyphen mapped
            "03-04-2025,West Bangal,Hooghiy,712250,3,6",  # West Bangal -> West Bengal, Hooghiy -> Hooghly
            "04-04-2025,Chandigarh,Mohali,160055,1,2",  # cross-state district mismatch -> quarantined
        ]
    )
    (raw_dir / "demographic" / "demo_part1.csv").write_text(demo_1, encoding="utf-8")

    # Enrolment: 100000 placeholder, short pincode, 0-prefix pincode, valid border overlap
    enrol_1 = "\n".join(
        [
            "date,state,district,pincode,age_0_5,age_5_17,age_18_greater",
            "01-05-2025,100000,100000,100000,1,2,3",  # placeholder 100000 -> quarantined
            "02-05-2025,Karnataka,Bangalore,56001,2,3,4",  # 5-digit pincode (no zero padding!) -> quarantined
            "03-05-2025,Karnataka,Bangalore,056001,2,3,4",  # 0-prefix pincode -> quarantined
            "04-05-2025,Sikkim,East,737133,5,6,7",  # allowed border pincode (Sikkim/WB) -> retained
            "05-05-2025,West Bengal,Kalimpong,737133,1,1,1",  # allowed border pincode -> retained
        ]
    )
    (raw_dir / "enrolment" / "enrol_part1.csv").write_text(enrol_1, encoding="utf-8")

    return raw_dir, processed_dir, reports_dir, geo_dir


def test_date_parsing_boundaries() -> None:
    s = pd.Series(["01-01-2009", "31-12-2025", "32-12-2025", "2025-03-01", "01-01-2000", ""])
    res = validate_and_parse_dates(s)
    assert res.valid_mask.tolist() == [True, True, False, False, False, False]
    assert res.unparseable_mask.tolist() == [False, False, True, True, False, False]
    assert res.out_of_range_mask.tolist() == [False, False, False, False, True, False]
    assert res.missing_mask.tolist() == [False, False, False, False, False, True]


def test_pincode_format_no_fabrication() -> None:
    s = pd.Series(["560001", "100000", "56001", "056001", "912345", "56A001", "?"])
    res = validate_pincode_format(s)
    assert res.valid_mask.tolist() == [True, False, False, False, False, False, False]
    assert res.cleaned_pincode.iloc[0] == "560001"
    assert res.placeholder_mask.iloc[1]


def test_numeric_validation_preserves_zero_and_flags_extreme() -> None:
    df = pd.DataFrame({"c1": ["0", "15000", "-1", "abc", "1.5", ""]})
    res = validate_operational_counts(df, ["c1"], extreme_threshold=10_000)
    assert res.valid_mask.tolist() == [True, True, False, False, False, False]
    assert int(res.cleaned_columns["c1"].iloc[0]) == 0
    assert int(res.cleaned_columns["c1"].iloc[1]) == 15000
    assert res.extreme_value_mask.tolist() == [False, True, False, False, False, False]


def test_end_to_end_cleaning_reconciliation_immutability_and_idempotency(tmp_path: Path) -> None:
    raw_dir, processed_dir, reports_dir, geo_dir = _build_synthetic_workspace(tmp_path)
    raw_hashes_before = {p: _sha256(p) for p in raw_dir.rglob("*.csv")}

    res1 = run_cleaning_pipeline(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        reports_dir=reports_dir,
        geography_config_dir=geo_dir,
        chunk_size=3,
    )

    # Raw immutability
    raw_hashes_after = {p: _sha256(p) for p in raw_dir.rglob("*.csv")}
    assert raw_hashes_before == raw_hashes_after

    # Biometric reconciliation: 10 raw = 2 exact dups (1 within, 1 cross) + 3 quar (?, negative, 431010 Bihar) + 5 clean
    bio = res1["biometric"]
    assert bio["original_rows"] == 10
    assert bio["within_file_duplicates"] == 1
    assert bio["cross_file_duplicates"] == 1
    assert bio["exact_duplicates_removed"] == 2
    assert bio["quarantined_rows"] == 3
    assert bio["cleaned_rows"] == 5
    assert bio["post_standardization_key_collisions"] == 1  # Orissa/Anugul + Odisha/Angul on 01-03-2025
    assert bio["extreme_value_rows_flagged"] == 1

    bio_clean = pd.read_parquet(processed_dir / "biometric_clean.parquet")
    assert len(bio_clean) == 5
    # State-qualified Aurangabad check: Maharashtra -> Chhatrapati Sambhajinagar; Bihar -> Aurangabad
    assert set(bio_clean["district"]) == {"Angul", "Chhatrapati Sambhajinagar", "Aurangabad"}
    assert bio_clean["pincode"].dtype == object or str(bio_clean["pincode"].dtype) == "string"

    bio_quar = pd.read_parquet(processed_dir / "quarantine" / "biometric_quarantine.parquet")
    assert set(bio_quar["quarantine_reason"]) == {
        "invalid_district_placeholder_question_mark",
        "invalid_or_negative_numeric",
        "unresolved_pincode_state_conflict",
    }

    # Demographic reconciliation: 5 raw = 0 dups + 3 quar (BALANAGAR, bad date, Chandigarh/Mohali) + 2 clean
    demo = res1["demographic"]
    assert demo["original_rows"] == 5
    assert demo["quarantined_rows"] == 3
    assert demo["cleaned_rows"] == 2
    demo_clean = pd.read_parquet(processed_dir / "demographic_clean.parquet")
    assert set(demo_clean["state"]) == {"Telangana", "West Bengal"}
    assert set(demo_clean["district"]) == {"Medchal-Malkajgiri", "Hooghly"}

    # Enrolment reconciliation: 5 raw = 0 dups + 3 quar (100000, 56001, 056001) + 2 clean (737133 border retained)
    enrol = res1["enrolment"]
    assert enrol["original_rows"] == 5
    assert enrol["quarantined_rows"] == 3
    assert enrol["cleaned_rows"] == 2
    enrol_clean = pd.read_parquet(processed_dir / "enrolment_clean.parquet")
    assert bool(enrol_clean["pincode_multi_state_flag"].all()) is True

    # Reports exist
    for rpt in (
        "phase2_cleaning_report.md",
        "phase2_duplicate_summary.csv",
        "phase2_geography_mapping_summary.csv",
        "phase2_quarantine_summary.csv",
    ):
        assert (reports_dir / rpt).is_file()

    # Idempotency check: second run produces identical outputs
    res2 = run_cleaning_pipeline(
        raw_dir=raw_dir,
        processed_dir=processed_dir,
        reports_dir=reports_dir,
        geography_config_dir=geo_dir,
        chunk_size=3,
    )
    for cat in ("biometric", "demographic", "enrolment"):
        assert res1[cat]["cleaned_rows"] == res2[cat]["cleaned_rows"]
        assert res1[cat]["quarantined_rows"] == res2[cat]["quarantined_rows"]
        assert res1[cat]["exact_duplicates_removed"] == res2[cat]["exact_duplicates_removed"]

    bio_clean_2 = pd.read_parquet(processed_dir / "biometric_clean.parquet")
    pd.testing.assert_frame_equal(bio_clean, bio_clean_2)


def test_cli_exit_code_on_missing_dir(tmp_path: Path) -> None:
    rc = main(["--raw-dir", str(tmp_path / "nope")])
    assert rc == 1


def test_workspace_phase2_outputs_if_present() -> None:
    """Verify actual generated Phase 2 Parquet and report outputs when present."""
    processed_dir = PROJECT_ROOT / "data" / "processed"
    reports_dir = PROJECT_ROOT / "reports"
    if not (processed_dir / "biometric_clean.parquet").is_file():
        pytest.skip("Real Phase 2 Parquet outputs not generated yet")

    dup_df = pd.read_csv(reports_dir / "phase2_duplicate_summary.csv")
    totals = dup_df[dup_df["file_name"] == "__CATEGORY_TOTAL__"].set_index("category")

    for cat in ("biometric", "demographic", "enrolment"):
        clean_df = pd.read_parquet(processed_dir / f"{cat}_clean.parquet")
        quar_df = pd.read_parquet(processed_dir / "quarantine" / f"{cat}_quarantine.parquet")
        orig = int(totals.loc[cat, "raw_rows"])
        dups = int(totals.loc[cat, "total_duplicates_removed"])
        assert orig == len(clean_df) + len(quar_df) + dups
        assert clean_df["date"].notna().all()
        assert clean_df["pincode"].astype(str).str.fullmatch(r"[1-8]\d{5}").all()
