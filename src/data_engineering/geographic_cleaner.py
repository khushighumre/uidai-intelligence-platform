"""State and state-qualified district standardization using explicit alias tables."""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

MISSING_TOKENS: frozenset[str] = frozenset({"", "null", "none", "nan", "n/a", "na", "-", "?"})
PLACEHOLDER_GEO_VALUES: frozenset[str] = frozenset({"100000", "000000"})

# Verified cross-state district misassignments observed in raw UIDAI datasets.
CROSS_STATE_DISTRICT_MISMATCHES: frozenset[tuple[str, str]] = frozenset(
    {
        ("Chandigarh", "mohali"),
        ("Chandigarh", "rupnagar"),
        ("Meghalaya", "kamrup"),
        ("Puducherry", "cuddalore"),
        ("Puducherry", "viluppuram"),
    }
)


def normalize_lookup_key(value: str) -> str:
    """Normalize whitespace and casing for alias table lookup."""
    return re.sub(r"\s+", " ", value.strip().lower())


def collapse_whitespace(value: str) -> str:
    """Trim outer whitespace and collapse internal multi-spaces."""
    return re.sub(r"\s+", " ", value.strip())


@dataclass
class GeoCleaningResult:
    """Vectorized result of state and district cleaning on a chunk."""

    state_clean: pd.Series
    district_clean: pd.Series
    state_raw: pd.Series
    district_raw: pd.Series
    valid_mask: pd.Series
    missing_mask: pd.Series
    placeholder_100000_mask: pd.Series
    district_question_mark_mask: pd.Series
    unmapped_state_mask: pd.Series
    cross_state_district_mask: pd.Series
    invalid_district_mask: pd.Series


@dataclass
class GeographicCleaner:
    """Applies explicit state and state-qualified district alias mappings."""

    state_aliases_path: Path
    district_aliases_path: Path
    state_map: dict[str, tuple[str, str]] = field(init=False, default_factory=dict)
    district_exact_map: dict[tuple[str, str], tuple[str, str]] = field(init=False, default_factory=dict)
    district_norm_map: dict[tuple[str, str], tuple[str, str]] = field(init=False, default_factory=dict)
    state_mapping_counts: Counter[tuple[str, str, str]] = field(init=False, default_factory=Counter)
    district_mapping_counts: Counter[tuple[str, str, str, str]] = field(init=False, default_factory=Counter)

    def __post_init__(self) -> None:
        if not self.state_aliases_path.is_file():
            raise FileNotFoundError(f"State aliases CSV not found: {self.state_aliases_path}")
        if not self.district_aliases_path.is_file():
            raise FileNotFoundError(f"District aliases CSV not found: {self.district_aliases_path}")

        state_df = pd.read_csv(self.state_aliases_path, dtype=str, keep_default_na=False)
        for row in state_df.itertuples(index=False):
            key = normalize_lookup_key(row.raw_state_normalized)
            self.state_map[key] = (row.canonical_state.strip(), row.mapping_type.strip())

        dist_df = pd.read_csv(self.district_aliases_path, dtype=str, keep_default_na=False)
        for row in dist_df.itertuples(index=False):
            c_state = row.canonical_state.strip()
            raw_dist = row.raw_district.strip()
            c_dist = row.canonical_district.strip()
            m_type = row.mapping_type.strip()
            self.district_exact_map[(c_state, raw_dist)] = (c_dist, m_type)
            self.district_norm_map[(c_state, normalize_lookup_key(raw_dist))] = (c_dist, m_type)

    def clean_chunk(self, raw_states: pd.Series, raw_districts: pd.Series) -> GeoCleaningResult:
        """Clean state and district columns for one DataFrame chunk."""
        index = raw_states.index
        s_raw_stripped = raw_states.astype(str).str.strip()
        d_raw_stripped = raw_districts.astype(str).str.strip()

        s_lower = s_raw_stripped.str.lower()
        d_lower = d_raw_stripped.str.lower()

        s_placeholder = s_raw_stripped.isin(PLACEHOLDER_GEO_VALUES)
        d_placeholder = d_raw_stripped.isin(PLACEHOLDER_GEO_VALUES)
        placeholder_100000_mask = s_placeholder | d_placeholder

        district_question_mark_mask = d_raw_stripped == "?"
        s_missing = s_lower.isin(MISSING_TOKENS)
        d_missing = d_lower.isin(MISSING_TOKENS) & (~district_question_mark_mask)
        missing_mask = s_missing | d_missing

        # Vectorized unique-value lookup for speed on large chunks
        unique_states = s_raw_stripped.unique().tolist()
        state_lookup: dict[str, tuple[str, str, bool]] = {}
        for val in unique_states:
            if val.lower() in MISSING_TOKENS or val in PLACEHOLDER_GEO_VALUES:
                state_lookup[val] = (val, "invalid", False)
                continue
            norm_k = normalize_lookup_key(val)
            if norm_k in self.state_map:
                c_state, m_type = self.state_map[norm_k]
                state_lookup[val] = (c_state, m_type, True)
            else:
                state_lookup[val] = (val, "unmapped", False)

        mapped_states: list[str] = []
        unmapped_state_flags: list[bool] = []
        for val in s_raw_stripped.tolist():
            c_state, m_type, is_valid = state_lookup[val]
            mapped_states.append(c_state)
            unmapped_state_flags.append((not is_valid) and (val not in PLACEHOLDER_GEO_VALUES) and (val.lower() not in MISSING_TOKENS))
            if is_valid and val != c_state:
                self.state_mapping_counts[(val, c_state, m_type)] += 1

        state_clean_series = pd.Series(mapped_states, index=index, dtype="object")
        unmapped_state_mask = pd.Series(unmapped_state_flags, index=index)

        # State-qualified district lookup using unique (canonical_state, raw_district) pairs
        pair_df = pd.DataFrame({"cs": state_clean_series, "rd": d_raw_stripped, "s_ok": (~s_missing) & (~s_placeholder) & (~unmapped_state_mask)})
        unique_pairs = pair_df.drop_duplicates().itertuples(index=False, name=None)
        dist_lookup: dict[tuple[str, str], tuple[str, bool, bool, bool]] = {}
        # tuple: (canonical_district, is_cross_state, is_invalid_dist, is_valid_dist)

        for cs, rd, s_ok in unique_pairs:
            if rd == "?" or rd in PLACEHOLDER_GEO_VALUES or rd.lower() in MISSING_TOKENS:
                dist_lookup[(cs, rd)] = (rd, False, False, False)
                continue
            if not s_ok:
                dist_lookup[(cs, rd)] = (rd, False, False, False)
                continue

            norm_d = normalize_lookup_key(rd)
            if (cs, norm_d) in CROSS_STATE_DISTRICT_MISMATCHES:
                dist_lookup[(cs, rd)] = (rd, True, False, False)
                continue

            if (cs, rd) in self.district_exact_map:
                c_dist, m_type = self.district_exact_map[(cs, rd)]
                dist_lookup[(cs, rd)] = (c_dist, False, False, True)
            elif (cs, norm_d) in self.district_norm_map:
                c_dist, m_type = self.district_norm_map[(cs, norm_d)]
                dist_lookup[(cs, rd)] = (c_dist, False, False, True)
            elif re.fullmatch(r"\d+", rd) or re.fullmatch(r"[^A-Za-z0-9]+", rd):
                dist_lookup[(cs, rd)] = (rd, False, True, False)
            else:
                collapsed = collapse_whitespace(rd)
                dist_lookup[(cs, rd)] = (collapsed, False, False, True)

        mapped_districts: list[str] = []
        cross_state_flags: list[bool] = []
        invalid_dist_flags: list[bool] = []

        for cs, rd in zip(state_clean_series.tolist(), d_raw_stripped.tolist()):
            c_dist, is_cross, is_inv, is_ok = dist_lookup[(cs, rd)]
            mapped_districts.append(c_dist)
            cross_state_flags.append(is_cross)
            invalid_dist_flags.append(is_inv)
            if is_ok and rd != c_dist:
                if (cs, rd) in self.district_exact_map:
                    m_type = self.district_exact_map[(cs, rd)][1]
                elif (cs, normalize_lookup_key(rd)) in self.district_norm_map:
                    m_type = self.district_norm_map[(cs, normalize_lookup_key(rd))][1]
                else:
                    m_type = "whitespace_collapse"
                self.district_mapping_counts[(cs, rd, c_dist, m_type)] += 1

        district_clean_series = pd.Series(mapped_districts, index=index, dtype="object")
        cross_state_district_mask = pd.Series(cross_state_flags, index=index)
        invalid_district_mask = pd.Series(invalid_dist_flags, index=index)

        valid_mask = (
            (~missing_mask)
            & (~placeholder_100000_mask)
            & (~district_question_mark_mask)
            & (~unmapped_state_mask)
            & (~cross_state_district_mask)
            & (~invalid_district_mask)
        )

        return GeoCleaningResult(
            state_clean=state_clean_series,
            district_clean=district_clean_series,
            state_raw=s_raw_stripped,
            district_raw=d_raw_stripped,
            valid_mask=valid_mask,
            missing_mask=missing_mask,
            placeholder_100000_mask=placeholder_100000_mask,
            district_question_mark_mask=district_question_mark_mask,
            unmapped_state_mask=unmapped_state_mask,
            cross_state_district_mask=cross_state_district_mask,
            invalid_district_mask=invalid_district_mask,
        )

    def mapping_summary_rows(self) -> list[dict[str, object]]:
        """Export traceable counts for every applied state and district alias mapping."""
        rows: list[dict[str, object]] = []
        for (raw_val, canon_val, m_type), count in sorted(self.state_mapping_counts.items()):
            rows.append(
                {
                    "entity_type": "state",
                    "canonical_state": canon_val,
                    "raw_value": raw_val,
                    "canonical_value": canon_val,
                    "mapping_type": m_type,
                    "rows_mapped": count,
                }
            )
        for (c_state, raw_val, canon_val, m_type), count in sorted(self.district_mapping_counts.items()):
            rows.append(
                {
                    "entity_type": "district",
                    "canonical_state": c_state,
                    "raw_value": raw_val,
                    "canonical_value": canon_val,
                    "mapping_type": m_type,
                    "rows_mapped": count,
                }
            )
        return rows
