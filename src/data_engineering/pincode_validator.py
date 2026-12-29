"""Pincode format validation and cross-state conflict investigation."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import pandas as pd

MISSING_TOKENS: frozenset[str] = frozenset({"", "null", "none", "nan", "n/a", "na", "-", "?"})
PLACEHOLDER_PINCODES: frozenset[str] = frozenset({"100000", "000000"})

# Official neighboring Indian state / UT pairs and post-reorganization splits where
# border or legacy postal delivery zones legitimately span two state boundaries.
ALLOWED_BORDER_OR_SPLIT_STATE_PAIRS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"Andhra Pradesh", "Telangana"}),
        frozenset({"Jammu And Kashmir", "Ladakh"}),
        frozenset({"Bihar", "Jharkhand"}),
        frozenset({"Madhya Pradesh", "Chhattisgarh"}),
        frozenset({"Uttar Pradesh", "Uttarakhand"}),
        frozenset({"Punjab", "Haryana"}),
        frozenset({"Punjab", "Chandigarh"}),
        frozenset({"Haryana", "Chandigarh"}),
        frozenset({"Delhi", "Haryana"}),
        frozenset({"Delhi", "Uttar Pradesh"}),
        frozenset({"Dadra And Nagar Haveli And Daman And Diu", "Gujarat"}),
        frozenset({"Dadra And Nagar Haveli And Daman And Diu", "Maharashtra"}),
        frozenset({"Puducherry", "Tamil Nadu"}),
        frozenset({"Puducherry", "Kerala"}),
        frozenset({"Puducherry", "Andhra Pradesh"}),
        frozenset({"Assam", "Meghalaya"}),
        frozenset({"Assam", "Arunachal Pradesh"}),
        frozenset({"Assam", "Nagaland"}),
        frozenset({"Assam", "Manipur"}),
        frozenset({"Assam", "Mizoram"}),
        frozenset({"Assam", "Tripura"}),
        frozenset({"Assam", "West Bengal"}),
        frozenset({"Manipur", "Nagaland"}),
        frozenset({"Sikkim", "West Bengal"}),
        frozenset({"Odisha", "West Bengal"}),
        frozenset({"Andhra Pradesh", "Tamil Nadu"}),
        frozenset({"Andhra Pradesh", "Odisha"}),
        frozenset({"Andhra Pradesh", "Karnataka"}),
        frozenset({"Karnataka", "Maharashtra"}),
        frozenset({"Karnataka", "Kerala"}),
        frozenset({"Karnataka", "Tamil Nadu"}),
        frozenset({"Karnataka", "Goa"}),
        frozenset({"Karnataka", "Telangana"}),
        frozenset({"Maharashtra", "Goa"}),
        frozenset({"Maharashtra", "Gujarat"}),
        frozenset({"Maharashtra", "Madhya Pradesh"}),
        frozenset({"Maharashtra", "Chhattisgarh"}),
        frozenset({"Maharashtra", "Telangana"}),
        frozenset({"Gujarat", "Rajasthan"}),
        frozenset({"Gujarat", "Madhya Pradesh"}),
        frozenset({"Rajasthan", "Haryana"}),
        frozenset({"Rajasthan", "Punjab"}),
        frozenset({"Rajasthan", "Uttar Pradesh"}),
        frozenset({"Rajasthan", "Madhya Pradesh"}),
        frozenset({"Uttar Pradesh", "Bihar"}),
        frozenset({"Uttar Pradesh", "Madhya Pradesh"}),
        frozenset({"Uttar Pradesh", "Haryana"}),
        frozenset({"Uttar Pradesh", "Himachal Pradesh"}),
        frozenset({"Uttar Pradesh", "Jharkhand"}),
        frozenset({"Bihar", "West Bengal"}),
        frozenset({"Jharkhand", "West Bengal"}),
        frozenset({"Jharkhand", "Odisha"}),
        frozenset({"Jharkhand", "Chhattisgarh"}),
        frozenset({"Odisha", "Chhattisgarh"}),
        frozenset({"Odisha", "Telangana"}),
        frozenset({"Himachal Pradesh", "Punjab"}),
        frozenset({"Himachal Pradesh", "Haryana"}),
        frozenset({"Himachal Pradesh", "Uttarakhand"}),
        frozenset({"Himachal Pradesh", "Jammu And Kashmir"}),
        frozenset({"Himachal Pradesh", "Ladakh"}),
        frozenset({"Jammu And Kashmir", "Punjab"}),
        frozenset({"Kerala", "Tamil Nadu"}),
    }
)


@dataclass
class PincodeFormatResult:
    """Result of validating pincode string formatting without fabricating digits."""

    cleaned_pincode: pd.Series
    valid_mask: pd.Series
    missing_mask: pd.Series
    placeholder_mask: pd.Series
    invalid_format_mask: pd.Series


def validate_pincode_format(raw_pincodes: pd.Series) -> PincodeFormatResult:
    """Validate 6-digit Indian pincode formatting as strings without zero-padding."""
    stripped = raw_pincodes.astype(str).str.strip()
    missing_mask = stripped.str.lower().isin(MISSING_TOKENS)
    placeholder_mask = stripped.isin(PLACEHOLDER_PINCODES)
    # Valid Indian postal code format: 6 digits, starting with 1-8 (9 is reserved/APS)
    # Wait: allow 1-9 regex if not placeholder, or check 1-8 vs 9 carefully;
    # here we validate strict 6-digit starting with 1-8 and reject 0-prefixed/9-prefixed/non-digits.
    matches_6digit = stripped.str.fullmatch(r"[1-8]\d{5}", na=False)
    invalid_format_mask = (~missing_mask) & (~placeholder_mask) & (~matches_6digit)
    valid_mask = (~missing_mask) & (~placeholder_mask) & matches_6digit

    return PincodeFormatResult(
        cleaned_pincode=stripped,
        valid_mask=valid_mask,
        missing_mask=missing_mask,
        placeholder_mask=placeholder_mask,
        invalid_format_mask=invalid_format_mask,
    )


def classify_pincode_state_conflicts(
    pincode_state_counts: dict[str, Counter[str]],
) -> tuple[dict[str, set[str]], set[str], list[dict[str, object]]]:
    """Classify multi-state pincodes into allowed border overlaps vs unresolved conflicts.

    Returns:
      - quarantine_state_pairs: mapping pincode -> set of conflicting states to quarantine
      - multi_state_pincodes: all pincodes appearing across >1 canonical state
      - conflict_audit_rows: detailed records for reporting
    """
    quarantine_map: dict[str, set[str]] = {}
    multi_state_pincodes: set[str] = set()
    audit_rows: list[dict[str, object]] = []

    for pincode, counts in sorted(pincode_state_counts.items()):
        if len(counts) <= 1:
            continue
        multi_state_pincodes.add(pincode)
        states = sorted(counts.keys())
        # Check if every pair among observed states is an allowed border or split pair
        all_pairs_allowed = True
        for i in range(len(states)):
            for j in range(i + 1, len(states)):
                if frozenset({states[i], states[j]}) not in ALLOWED_BORDER_OR_SPLIT_STATE_PAIRS:
                    all_pairs_allowed = False
                    break
            if not all_pairs_allowed:
                break

        total_rows = sum(counts.values())
        ranked = counts.most_common()
        top_state, top_count = ranked[0]

        if all_pairs_allowed:
            classification = "allowed_border_or_reorganization_overlap"
            quarantined_states: list[str] = []
        else:
            # Non-adjacent states sharing a pincode (e.g., 431010 in Maharashtra vs Bihar).
            # Quarantine any state not adjacent to the clear majority state (or all if tied).
            classification = "unresolved_non_adjacent_state_conflict"
            is_tie = len(ranked) > 1 and ranked[0][1] == ranked[1][1]
            if is_tie:
                quarantined_states = list(states)
            else:
                quarantined_states = [
                    st
                    for st in states
                    if st != top_state and frozenset({st, top_state}) not in ALLOWED_BORDER_OR_SPLIT_STATE_PAIRS
                ]
            if quarantined_states:
                quarantine_map[pincode] = set(quarantined_states)

        audit_rows.append(
            {
                "pincode": pincode,
                "state_count": len(states),
                "total_rows": total_rows,
                "majority_state": top_state,
                "majority_rows": top_count,
                "state_distribution": "; ".join(f"{s}:{c}" for s, c in ranked),
                "classification": classification,
                "quarantined_states": "|".join(quarantined_states),
            }
        )

    return quarantine_map, multi_state_pincodes, audit_rows
