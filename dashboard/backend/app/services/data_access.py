"""Shared read-only artifact loading, PyArrow projection, and pagination utilities."""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
import pyarrow.parquet as pq
import yaml

from ..core.config import BackendSettings
from ..core.errors import ArtifactReadError, DashboardApiError
from ..core.security import ArtifactRegistry
from ..schemas.common import PaginationMeta


def clean_float(val: Any, digits: int | None = None) -> float | None:
    """Convert scalar to finite float or None, preserving missingness semantics."""
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


def clean_int(val: Any) -> int | None:
    """Convert scalar to int or None without coercing missing values to zero."""
    if val is None or pd.isna(val):
        return None
    f = float(val)
    if not math.isfinite(f):
        return None
    return int(round(f))


def clean_bool(val: Any, default: bool = False) -> bool:
    if val is None or pd.isna(val):
        return default
    return bool(val)


def paginate_items(
    items: Sequence[Any], *, limit: int, offset: int
) -> tuple[list[Any], PaginationMeta]:
    """Slice list cleanly and attach standard PaginationMeta."""
    total = len(items)
    sliced = list(items[offset : offset + limit])
    return sliced, PaginationMeta(
        total=total,
        limit=limit,
        offset=offset,
        has_more=(offset + len(sliced)) < total,
    )


class BoundedLRUCache:
    """Thread-friendly bounded in-memory LRU cache preventing unbounded RAM growth."""

    def __init__(self, maxsize: int = 64) -> None:
        self._maxsize = max(1, maxsize)
        self._items: OrderedDict[Any, Any] = OrderedDict()

    def get(self, key: Any) -> Any:
        if key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]

    def set(self, key: Any, value: Any) -> None:
        if key in self._items:
            self._items.move_to_end(key)
        self._items[key] = value
        while len(self._items) > self._maxsize:
            self._items.popitem(last=False)


class ReadOnlyArtifactStore:
    """Centralized cached accessor backed strictly by ArtifactRegistry."""

    def __init__(self, settings: BackendSettings, registry: ArtifactRegistry) -> None:
        self._settings = settings
        self._registry = registry
        self._csv_cache: dict[str, pd.DataFrame] = {}
        self._json_cache: dict[str, Any] = {}
        self._yaml_cache: dict[str, Any] = {}

    @property
    def settings(self) -> BackendSettings:
        return self._settings

    @property
    def registry(self) -> ArtifactRegistry:
        return self._registry

    def resolve_path(self, artifact_id: str) -> Path:
        _, resolved = self._registry.resolve_registered_artifact(artifact_id)
        return resolved

    def read_csv(self, artifact_id: str) -> pd.DataFrame:
        """Read and cache small/medium CSV artifacts safely."""
        if artifact_id in self._csv_cache:
            return self._csv_cache[artifact_id].copy()
        path = self.resolve_path(artifact_id)
        try:
            df = pd.read_csv(path)
            self._csv_cache[artifact_id] = df
            return df.copy()
        except DashboardApiError:
            raise
        except Exception as exc:
            raise ArtifactReadError(artifact_id, str(exc)) from exc

    def read_json(self, artifact_id: str) -> Any:
        """Read and cache JSON manifest or artifact safely."""
        if artifact_id in self._json_cache:
            return self._json_cache[artifact_id]
        path = self.resolve_path(artifact_id)
        try:
            obj = json.loads(path.read_text(encoding="utf-8"))
            self._json_cache[artifact_id] = obj
            return obj
        except DashboardApiError:
            raise
        except Exception as exc:
            raise ArtifactReadError(artifact_id, str(exc)) from exc

    def read_yaml(self, artifact_id: str) -> Any:
        """Read and cache YAML configuration safely."""
        if artifact_id in self._yaml_cache:
            return self._yaml_cache[artifact_id]
        path = self.resolve_path(artifact_id)
        try:
            obj = yaml.safe_load(path.read_text(encoding="utf-8"))
            self._yaml_cache[artifact_id] = obj
            return obj
        except DashboardApiError:
            raise
        except Exception as exc:
            raise ArtifactReadError(artifact_id, str(exc)) from exc

    def read_parquet_projected(
        self,
        artifact_id: str,
        *,
        columns: list[str] | None = None,
        filters: list[tuple[str, str, Any]] | None = None,
    ) -> pd.DataFrame:
        """Read Parquet selectively via PyArrow column projection & predicate pushdown."""
        path = self.resolve_path(artifact_id)
        try:
            table = pq.read_table(
                path,
                columns=columns,
                filters=filters,
                use_threads=False,
            )
            return table.to_pandas()
        except DashboardApiError:
            raise
        except Exception as exc:
            raise ArtifactReadError(artifact_id, str(exc)) from exc

    def parquet_row_count(self, artifact_id: str) -> int:
        """Read row count strictly from Parquet footer metadata."""
        path = self.resolve_path(artifact_id)
        try:
            return int(pq.ParquetFile(path).metadata.num_rows)
        except DashboardApiError:
            raise
        except Exception as exc:
            raise ArtifactReadError(artifact_id, str(exc)) from exc
