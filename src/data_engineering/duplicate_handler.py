"""Deterministic exact duplicate detection and removal within dataset categories."""

from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
import pandas as pd


def compute_row_hashes(df: pd.DataFrame) -> list[int]:
    """Compute 128-bit composite hashes for each row in a DataFrame."""
    if df.empty:
        return []
    h1 = pd.util.hash_pandas_object(df, index=False).to_numpy(dtype=np.uint64)
    rev = df.iloc[:, ::-1].copy()
    rev.columns = [f"s_{i}" for i in range(rev.shape[1])]
    h2 = pd.util.hash_pandas_object(rev, index=False).to_numpy(dtype=np.uint64)
    return [(int(a) << 64) | int(b) for a, b in zip(h1.tolist(), h2.tolist())]


@dataclass
class FileDuplicateStats:
    """Per-file exact duplicate statistics."""

    category: str
    file_name: str
    raw_rows: int = 0
    within_file_duplicates: int = 0
    cross_file_duplicates: int = 0
    retained_rows: int = 0

    @property
    def total_duplicates_removed(self) -> int:
        return self.within_file_duplicates + self.cross_file_duplicates


@dataclass
class CategoryDuplicateTracker:
    """Tracks exact full-row duplicates across chunks and files of one category."""

    category: str
    seen_category_hashes: set[int] = field(default_factory=set)
    file_stats: list[FileDuplicateStats] = field(default_factory=list)

    def deduplicate_chunk(
        self,
        chunk: pd.DataFrame,
        file_seen_hashes: set[int],
        file_stat: FileDuplicateStats,
    ) -> pd.DataFrame:
        """Filter exact full-row duplicates deterministically, keeping first seen."""
        if chunk.empty:
            return chunk

        row_hashes = compute_row_hashes(chunk)
        keep_mask = np.ones(len(row_hashes), dtype=bool)
        within_dups = 0
        cross_dups = 0

        for idx, rh in enumerate(row_hashes):
            if rh in file_seen_hashes:
                keep_mask[idx] = False
                within_dups += 1
            elif rh in self.seen_category_hashes:
                keep_mask[idx] = False
                cross_dups += 1
                file_seen_hashes.add(rh)
            else:
                file_seen_hashes.add(rh)
                self.seen_category_hashes.add(rh)

        file_stat.raw_rows += len(chunk)
        file_stat.within_file_duplicates += within_dups
        file_stat.cross_file_duplicates += cross_dups
        retained = int(np.sum(keep_mask))
        file_stat.retained_rows += retained
        return chunk.loc[keep_mask].copy()
