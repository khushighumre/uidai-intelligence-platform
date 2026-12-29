"""Quarantine writer and reason tracking for invalid or unresolved records."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


@dataclass
class QuarantineManager:
    """Streams invalid/unresolved records with audit metadata to Parquet."""

    output_path: Path
    category: str
    raw_columns: list[str]
    _writer: pq.ParquetWriter | None = field(init=False, default=None)
    _schema: pa.Schema | None = field(init=False, default=None)
    reason_counts: Counter[tuple[str, str]] = field(init=False, default_factory=Counter)
    total_quarantined: int = field(init=False, default=0)

    def write_chunk(
        self,
        raw_chunk: pd.DataFrame,
        source_file: str,
        reasons: list[str],
        rules: list[str],
    ) -> None:
        """Append quarantined rows preserving raw column values and audit fields."""
        if raw_chunk.empty:
            return

        out_df = raw_chunk[self.raw_columns].copy()
        for col in self.raw_columns:
            out_df[col] = out_df[col].astype(str)
        out_df["dataset_category"] = self.category
        out_df["source_file"] = source_file
        out_df["quarantine_reason"] = reasons
        out_df["triggering_rule"] = rules

        for r, rl in zip(reasons, rules):
            self.reason_counts[(r, rl)] += 1
        self.total_quarantined += len(out_df)

        table = pa.Table.from_pandas(out_df, preserve_index=False)
        if self._writer is None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            self._schema = table.schema
            self._writer = pq.ParquetWriter(self.output_path, self._schema, compression="snappy")
        else:
            table = table.cast(self._schema)
        self._writer.write_table(table)

    def close(self) -> None:
        """Finalize Parquet file even if zero rows were quarantined."""
        if self._writer is None:
            self.output_path.parent.mkdir(parents=True, exist_ok=True)
            empty_data: dict[str, list[str]] = {c: [] for c in self.raw_columns}
            empty_data["dataset_category"] = []
            empty_data["source_file"] = []
            empty_data["quarantine_reason"] = []
            empty_data["triggering_rule"] = []
            empty_df = pd.DataFrame(empty_data).astype(str)
            table = pa.Table.from_pandas(empty_df, preserve_index=False)
            self._writer = pq.ParquetWriter(self.output_path, table.schema, compression="snappy")
            self._writer.write_table(table)
        self._writer.close()
        self._writer = None
