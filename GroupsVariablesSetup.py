from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Iterable


MODULE_NAME = "ClusteringModule"
SCHEMA_VERSION = "1.2"
GROUPS_SETUP_FILE_NAME = "groups_setup.json"
GROUPS_SETUP_SCRIPT = "GroupsSetup.py"
PREPROCESSING_SCRIPT = "CRDataPreproc.py"
OUTPUT_FILE_NAME = "groups_variables_setup.json"

AR_DATA_CATEGORIES = (
    "daily",
    "monthly",
    "yearly",
    "versioned",
    "longterm",
)

CATEGORY_LABELS = {
    "daily": "Daily",
    "monthly": "Monthly",
    "yearly": "Yearly",
    "versioned": "Versioned",
    "longterm": "Long term",
}

DEFAULT_STRUCTURAL_FIELDS = {
    "date",
    "datetime",
    "time",
    "timestamp",
    "year",
    "month",
    "day",
    "key",
    "geometry",
}


class GroupsVariablesSetupError(RuntimeError):
    """Raised when group variable assignment cannot continue."""


@dataclass(frozen=True)
class GroupDefinition:
    group_id: str
    name: str
    key_codes: tuple[str, ...]
    order: int

    @property
    def key_code_text(self) -> str:
        return ";".join(self.key_codes)


@dataclass
class VariableRecord:
    variable_id: str
    name: str
    base_name: str
    category: str
    timestamp: str | None = None
    assigned_group_id: str | None = None
    assignment_origin: str = "unassigned_auto"
    matched_key_code: str | None = None
    match_type: str | None = None
    candidate_matches: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class MatchCandidate:
    group_id: str
    group_name: str
    key_code: str
    match_type: str
    match_rank: int
    key_length: int
    group_order: int

    @property
    def ranking_key(self) -> tuple[int, int, int]:
        return (self.match_rank, self.key_length, -self.group_order)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise GroupsVariablesSetupError(f"JSON file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise GroupsVariablesSetupError(f"Invalid JSON in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise GroupsVariablesSetupError(f"Expected a JSON object in {path}.")
    return data


def write_json_atomic(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            json.dump(data, handle, indent=2, ensure_ascii=False)
            handle.write("\n")
            temporary_path = Path(handle.name)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def normalize_category(value: Any) -> str | None:
    normalized = re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())
    mapping = {
        "daily": "daily",
        "monthly": "monthly",
        "yearly": "yearly",
        "annual": "yearly",
        "versioned": "versioned",
        "longterm": "longterm",
    }
    return mapping.get(normalized)


def normalize_key_codes(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        raw_values = value.split(";")
    elif isinstance(value, (list, tuple)):
        raw_values = [str(item) for item in value]
    else:
        raw_values = []

    result: list[str] = []
    seen: set[str] = set()
    for raw in raw_values:
        key = str(raw).strip()
        if not key:
            continue
        folded = key.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        result.append(key)
    return tuple(result)


def get_logs_directory(project_dir: Path, config: dict[str, Any]) -> Path:
    logs_name = (
        config.get("project", {})
        .get("subdirectories", {})
        .get("logs", "logs")
    )
    return project_dir / logs_name


def resolve_runtime_context(
    project_dir: Path,
    config_path: Path,
) -> tuple[Path, Path, dict[str, Any], dict[str, Any], Path, dict[str, Any]]:
    project_dir = project_dir.expanduser().resolve()
    config_path = config_path.expanduser().resolve()

    if not project_dir.is_dir():
        raise GroupsVariablesSetupError(f"Project directory not found: {project_dir}")
    if not config_path.is_file():
        raise GroupsVariablesSetupError(f"Configuration file not found: {config_path}")

    config = read_json(config_path)
    manifest_name = config.get("project", {}).get("manifest_name", "project_manifest.json")
    manifest_path = project_dir / manifest_name
    manifest = read_json(manifest_path)

    groups_setup_path = get_logs_directory(project_dir, config) / GROUPS_SETUP_FILE_NAME
    if not groups_setup_path.is_file():
        generation = manifest.get("clustering_ready_generation", {})
        if isinstance(generation, dict):
            groups_setup = generation.get("groups_setup", {})
            if isinstance(groups_setup, dict):
                relative_path = groups_setup.get("path")
                if isinstance(relative_path, str) and relative_path.strip():
                    candidate = project_dir / relative_path
                    if candidate.is_file():
                        groups_setup_path = candidate.resolve()

    if not groups_setup_path.is_file():
        raise GroupsVariablesSetupError(
            "Group configuration not found. Confirm the groups before assigning variables."
        )

    groups_setup = read_json(groups_setup_path)
    return project_dir, config_path, config, manifest, groups_setup_path, groups_setup


def load_group_definitions(groups_setup: dict[str, Any]) -> list[GroupDefinition]:
    raw_groups = groups_setup.get("groups")
    if not isinstance(raw_groups, list) or not raw_groups:
        raise GroupsVariablesSetupError("groups_setup.json contains no groups.")

    groups: list[GroupDefinition] = []
    for order, item in enumerate(raw_groups):
        if not isinstance(item, dict):
            continue
        group_id = str(item.get("group_id", "")).strip()
        name = str(item.get("name", "")).strip()
        key_codes = normalize_key_codes(item.get("key_codes") or item.get("key_code"))
        if not group_id or not name or not key_codes:
            raise GroupsVariablesSetupError(
                "Every confirmed group must have group_id, name, and at least one KEY_CODE."
            )
        groups.append(
            GroupDefinition(
                group_id=group_id,
                name=name,
                key_codes=key_codes,
                order=order,
            )
        )

    if not groups:
        raise GroupsVariablesSetupError("No valid groups were found in groups_setup.json.")
    return groups


def selected_categories_from_setup(groups_setup: dict[str, Any]) -> tuple[str, ...]:
    raw = groups_setup.get("selected_ar_data_categories")
    if not isinstance(raw, list):
        raise GroupsVariablesSetupError(
            "Selected ARData categories are missing from groups_setup.json."
        )

    found = {normalize_category(value) for value in raw}
    selected = tuple(category for category in AR_DATA_CATEGORIES if category in found)
    if not selected:
        raise GroupsVariablesSetupError("No selected temporal products were found.")
    return selected


def locate_data_files_metadata(
    groups_setup: dict[str, Any],
    manifest: dict[str, Any],
) -> Path | None:
    metadata_sources = groups_setup.get("metadata_sources", {})
    if isinstance(metadata_sources, dict):
        value = metadata_sources.get("data_files")
        if isinstance(value, str) and value.strip():
            path = Path(value).expanduser()
            if path.is_file():
                return path.resolve()

    source = manifest.get("source", {})
    if isinstance(source, dict):
        selected_sources = source.get("selected_ar_data_sources", {})
        if isinstance(selected_sources, dict):
            for item in selected_sources.values():
                if not isinstance(item, dict):
                    continue
                metadata_path = item.get("metadata_path")
                if isinstance(metadata_path, str) and metadata_path.strip():
                    path = Path(metadata_path).expanduser()
                    if path.is_file() and path.name.casefold() == "data_files.json":
                        return path.resolve()
    return None


def infer_uid_field(
    groups_setup: dict[str, Any],
    manifest: dict[str, Any],
) -> str:
    metadata_sources = groups_setup.get("metadata_sources", {})
    if isinstance(metadata_sources, dict):
        for logical_name in ("ar_data_config", "generation_config_snapshot"):
            value = metadata_sources.get(logical_name)
            if not isinstance(value, str) or not value.strip():
                continue
            path = Path(value).expanduser()
            if not path.is_file():
                continue
            try:
                payload = read_json(path)
            except GroupsVariablesSetupError:
                continue
            grid = payload.get("grid")
            if isinstance(grid, dict):
                uid = grid.get("cell_id_field")
                if isinstance(uid, str) and uid.strip():
                    return uid.strip()

    source = manifest.get("source", {})
    if isinstance(source, dict):
        uid = source.get("uid_field")
        if isinstance(uid, str) and uid.strip():
            return uid.strip()
    return "LMB0A_IDcu"


def _columns_from_data_files(
    metadata_path: Path,
    selected_categories: Iterable[str],
) -> dict[str, list[str]]:
    payload = read_json(metadata_path)
    result: dict[str, list[str]] = {}

    for category in selected_categories:
        entry = payload.get(category)
        if not isinstance(entry, dict):
            continue

        columns = entry.get("columns")
        if isinstance(columns, list) and columns:
            result[category] = [str(value) for value in columns if str(value).strip()]
            continue

        output_files = entry.get("output_files")
        if isinstance(output_files, list):
            union: list[str] = []
            seen: set[str] = set()
            for output_file in output_files:
                if not isinstance(output_file, dict):
                    continue
                file_columns = output_file.get("columns")
                if not isinstance(file_columns, list):
                    continue
                for value in file_columns:
                    text = str(value).strip()
                    if text and text not in seen:
                        seen.add(text)
                        union.append(text)
            if union:
                result[category] = union
    return result


def _schema_columns_from_source(path: Path) -> list[str]:
    try:
        import pyarrow.dataset as ds
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise GroupsVariablesSetupError(
            "Reading ARData schemas without data_files.json requires pyarrow."
        ) from exc

    try:
        if path.is_dir():
            dataset = ds.dataset(str(path), format="parquet")
            return list(dataset.schema.names)
        if path.is_file():
            return list(pq.ParquetFile(path).schema_arrow.names)
    except Exception as exc:  # noqa: BLE001
        raise GroupsVariablesSetupError(f"Could not read schema from {path}: {exc}") from exc

    raise GroupsVariablesSetupError(f"Selected ARData source not found: {path}")


def _columns_from_manifest_sources(
    manifest: dict[str, Any],
    selected_categories: Iterable[str],
) -> dict[str, list[str]]:
    source = manifest.get("source", {})
    if not isinstance(source, dict):
        return {}

    selected_sources = source.get("selected_ar_data_sources", {})
    path_only = source.get("selected_ar_data_files", {})
    result: dict[str, list[str]] = {}

    for category in selected_categories:
        path_value: str | None = None
        if isinstance(selected_sources, dict):
            item = selected_sources.get(category)
            if isinstance(item, dict):
                value = item.get("path")
                if isinstance(value, str) and value.strip():
                    path_value = value
        if path_value is None and isinstance(path_only, dict):
            value = path_only.get(category)
            if isinstance(value, str) and value.strip():
                path_value = value
        if path_value is None:
            continue
        result[category] = _schema_columns_from_source(Path(path_value).expanduser().resolve())
    return result


def _selected_source_path(manifest: dict[str, Any], category: str) -> Path | None:
    source = manifest.get("source", {})
    if not isinstance(source, dict):
        return None

    selected_sources = source.get("selected_ar_data_sources", {})
    if isinstance(selected_sources, dict):
        item = selected_sources.get(category)
        if isinstance(item, dict):
            value = item.get("path")
            if isinstance(value, str) and value.strip():
                path = Path(value).expanduser()
                if path.exists():
                    return path.resolve()

    selected_files = source.get("selected_ar_data_files", {})
    if isinstance(selected_files, dict):
        value = selected_files.get(category)
        if isinstance(value, str) and value.strip():
            path = Path(value).expanduser()
            if path.exists():
                return path.resolve()
    return None


def _calendar_dates_for_year(year: int) -> list[str]:
    start = date(year, 1, 1)
    end = date(year + 1, 1, 1)
    values: list[str] = []
    current = start
    while current < end:
        values.append(current.strftime("%Y%m%d"))
        current += timedelta(days=1)
    return values


def _month_range(start_value: str, end_value: str) -> list[str]:
    start_match = re.fullmatch(r"(\d{4})[-/]?(\d{2})", str(start_value).strip())
    end_match = re.fullmatch(r"(\d{4})[-/]?(\d{2})", str(end_value).strip())
    if not start_match or not end_match:
        return []
    year, month = int(start_match.group(1)), int(start_match.group(2))
    end_year, end_month = int(end_match.group(1)), int(end_match.group(2))
    result: list[str] = []
    while (year, month) <= (end_year, end_month):
        result.append(f"{year:04d}{month:02d}")
        month += 1
        if month == 13:
            month = 1
            year += 1
    return result


def _fallback_periods_from_metadata(
    metadata_entry: dict[str, Any],
    category: str,
    value_columns: list[str],
) -> tuple[dict[str, list[str]], set[str]]:
    """
    Infer periods from data_files.json without reading the ARData table.

    Returns both the periods that are explicitly recoverable from metadata and
    the variables for which metadata states that the period is stored in a data
    column. Those variables require a table scan because a null scalar year is
    not missing information, it means the year must be read from the column.
    """
    result: dict[str, set[str]] = {name: set() for name in value_columns}
    requires_column_scan: set[str] = set()
    source_files = metadata_entry.get("source_files")
    if not isinstance(source_files, list):
        return {name: [] for name in value_columns}, requires_column_scan

    for item in source_files:
        if not isinstance(item, dict):
            continue
        item_columns = item.get("value_columns")
        if not isinstance(item_columns, list):
            item_columns = []
        relevant = [str(value) for value in item_columns if str(value) in result]
        if not relevant:
            continue

        periods: list[str] = []
        if category == "daily":
            raw_year = item.get("year")
            try:
                periods = _calendar_dates_for_year(int(raw_year))
            except (TypeError, ValueError):
                periods = []
        elif category == "monthly":
            periods = _month_range(
                str(item.get("year_month_min", "")),
                str(item.get("year_month_max", "")),
            )
        elif category == "yearly":
            raw_min = item.get("year_min")
            raw_max = item.get("year_max")
            try:
                start_year, end_year = int(raw_min), int(raw_max)
                periods = [str(year) for year in range(start_year, end_year + 1)]
            except (TypeError, ValueError):
                periods = []
        elif category == "versioned":
            year_info = item.get("year_info")
            raw_year = year_info.get("year") if isinstance(year_info, dict) else None
            year_source = (
                str(year_info.get("source", "")).strip().casefold()
                if isinstance(year_info, dict)
                else ""
            )
            if raw_year is not None:
                try:
                    periods = [str(int(raw_year))]
                except (TypeError, ValueError):
                    periods = []
            elif year_source == "column":
                requires_column_scan.update(relevant)

        for variable_name in relevant:
            result[variable_name].update(periods)

    return (
        {name: sorted(values) for name, values in result.items()},
        requires_column_scan,
    )


def _period_values_from_frame(frame: Any, category: str) -> Any:
    """Build normalized period labels from a pandas DataFrame."""
    if category == "monthly":
        valid_time = frame["year"].notna() & frame["month"].notna()
        period = (
            frame["year"].astype("Int64").astype(str).str.zfill(4)
            + frame["month"].astype("Int64").astype(str).str.zfill(2)
        )
        return valid_time, period

    valid_time = frame["year"].notna()
    period = frame["year"].astype("Int64").astype(str).str.zfill(4)
    return valid_time, period


def _periods_from_frame(
    frame: Any,
    category: str,
    value_columns: list[str],
) -> dict[str, list[str]]:
    result: dict[str, set[str]] = {name: set() for name in value_columns}
    if frame.empty:
        return {name: [] for name in value_columns}

    valid_time, period = _period_values_from_frame(frame, category)
    for variable_name in value_columns:
        if variable_name not in frame.columns:
            continue
        mask = valid_time & frame[variable_name].notna()
        if mask.any():
            result[variable_name].update(period.loc[mask].drop_duplicates().tolist())
    return {name: sorted(values) for name, values in result.items()}


def _scan_periods_with_pyarrow(
    source_path: Path,
    category: str,
    value_columns: list[str],
) -> dict[str, list[str]]:
    import pyarrow.dataset as ds

    temporal_fields = {
        "monthly": ("year", "month"),
        "yearly": ("year",),
        "versioned": ("year",),
    }.get(category)
    if temporal_fields is None:
        return {name: [] for name in value_columns}

    dataset = ds.dataset(str(source_path), format="parquet")
    available = set(dataset.schema.names)
    if any(field_name not in available for field_name in temporal_fields):
        return {name: [] for name in value_columns}

    scan_values = [name for name in value_columns if name in available]
    result: dict[str, set[str]] = {name: set() for name in value_columns}
    scanner = dataset.scanner(
        columns=list(temporal_fields) + scan_values,
        batch_size=65536,
    )

    for batch in scanner.to_batches():
        frame = batch.to_pandas()
        batch_periods = _periods_from_frame(frame, category, scan_values)
        for variable_name, periods in batch_periods.items():
            result[variable_name].update(periods)

    return {name: sorted(values) for name, values in result.items()}


def _scan_periods_with_pandas(
    source_path: Path,
    category: str,
    value_columns: list[str],
) -> dict[str, list[str]]:
    """Fallback scanner using the Parquet engine already available to pandas."""
    import pandas as pd

    temporal_fields = {
        "monthly": ["year", "month"],
        "yearly": ["year"],
        "versioned": ["year"],
    }.get(category)
    if temporal_fields is None:
        return {name: [] for name in value_columns}

    requested = temporal_fields + list(value_columns)
    frame = pd.read_parquet(source_path, columns=requested)
    return _periods_from_frame(frame, category, value_columns)


def _scan_periods_by_variable(
    source_path: Path,
    category: str,
    value_columns: list[str],
) -> tuple[dict[str, list[str]], list[str]]:
    """
    Read temporal keys and candidate values from the selected ARData product.

    PyArrow is attempted first. Pandas is then used as an independent fallback
    so an environment using a different Parquet engine can still resolve periods.
    Errors are returned to the caller instead of being silently discarded.
    """
    errors: list[str] = []

    try:
        values = _scan_periods_with_pyarrow(source_path, category, value_columns)
        return values, errors
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pyarrow scan failed: {exc}")

    try:
        values = _scan_periods_with_pandas(source_path, category, value_columns)
        return values, errors
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pandas Parquet scan failed: {exc}")

    return {name: [] for name in value_columns}, errors


def _scan_metadata_source_files(
    metadata_entry: dict[str, Any],
    category: str,
    value_columns: list[str],
) -> tuple[dict[str, list[str]], list[str]]:
    """
    Final fallback for metadata entries whose year is explicitly stored in a source column.

    Only source files that contribute requested variables are opened. This is
    particularly relevant to versioned multi-year files such as land-cover data.
    """
    result: dict[str, set[str]] = {name: set() for name in value_columns}
    errors: list[str] = []
    source_files = metadata_entry.get("source_files")
    if not isinstance(source_files, list):
        return {name: [] for name in value_columns}, errors

    for item in source_files:
        if not isinstance(item, dict):
            continue
        item_columns = item.get("value_columns")
        if not isinstance(item_columns, list):
            continue
        relevant = [name for name in value_columns if name in {str(v) for v in item_columns}]
        if not relevant:
            continue

        if category == "versioned":
            year_info = item.get("year_info")
            year_source = (
                str(year_info.get("source", "")).strip().casefold()
                if isinstance(year_info, dict)
                else ""
            )
            if year_source != "column":
                continue

        file_value = item.get("file_path")
        if not isinstance(file_value, str) or not file_value.strip():
            continue
        raw_path = Path(file_value).expanduser()
        if not raw_path.exists():
            errors.append(f"metadata source file not found: {raw_path}")
            continue

        suffix = raw_path.suffix.casefold()
        try:
            if suffix == ".parquet":
                scanned, scan_errors = _scan_periods_by_variable(
                    raw_path, category, relevant
                )
                errors.extend(
                    f"{raw_path.name}: {message}" for message in scan_errors
                )
            elif suffix == ".gpkg":
                import geopandas as gpd

                temporal_fields = ["year", "month"] if category == "monthly" else ["year"]
                frame = gpd.read_file(
                    raw_path,
                    columns=temporal_fields + relevant,
                    ignore_geometry=True,
                )
                scanned = _periods_from_frame(frame, category, relevant)
            else:
                continue
        except Exception as exc:  # noqa: BLE001
            errors.append(f"could not scan metadata source {raw_path}: {exc}")
            continue

        for variable_name, periods in scanned.items():
            result[variable_name].update(periods)

    return {name: sorted(values) for name, values in result.items()}, errors


def _periods_by_variable(
    category: str,
    value_columns: list[str],
    metadata_entry: dict[str, Any] | None,
    source_path: Path | None,
) -> dict[str, list[str | None]]:
    if category == "longterm":
        return {name: [None] for name in value_columns}

    metadata_entry = metadata_entry or {}
    metadata_periods, requires_column_scan = _fallback_periods_from_metadata(
        metadata_entry, category, value_columns
    )

    if category == "daily":
        missing = [name for name in value_columns if not metadata_periods.get(name)]
        if missing:
            raise GroupsVariablesSetupError(
                "Could not infer daily dates for: " + ", ".join(missing)
            )
        return {name: list(metadata_periods[name]) for name in value_columns}

    need_scan = [
        name
        for name in value_columns
        if name in requires_column_scan or not metadata_periods.get(name)
    ]

    scanned: dict[str, list[str]] = {name: [] for name in value_columns}
    scan_errors: list[str] = []
    if source_path is not None and need_scan:
        scanned_subset, scan_errors = _scan_periods_by_variable(
            source_path, category, need_scan
        )
        for name, periods in scanned_subset.items():
            scanned[name] = periods

    unresolved_after_ar = [
        name
        for name in need_scan
        if not scanned.get(name)
    ]

    raw_scanned: dict[str, list[str]] = {name: [] for name in value_columns}
    raw_errors: list[str] = []
    if unresolved_after_ar:
        raw_subset, raw_errors = _scan_metadata_source_files(
            metadata_entry, category, unresolved_after_ar
        )
        for name, periods in raw_subset.items():
            raw_scanned[name] = periods

    result: dict[str, list[str | None]] = {}
    for name in value_columns:
        combined = set(metadata_periods.get(name, []))
        combined.update(scanned.get(name, []))
        combined.update(raw_scanned.get(name, []))

        if name in requires_column_scan:
            # For source=column metadata, the scanned periods are authoritative.
            column_periods = set(scanned.get(name, [])) | set(raw_scanned.get(name, []))
            if column_periods:
                combined.update(column_periods)

        if not combined:
            diagnostic = scan_errors + raw_errors
            detail = ""
            if diagnostic:
                detail = " Details: " + " | ".join(diagnostic[:4])
            if name in requires_column_scan:
                detail = (
                    " Metadata indicates that the period is stored in a data column."
                    + detail
                )
            raise GroupsVariablesSetupError(
                f"Could not infer temporal periods for {name} in {CATEGORY_LABELS[category]}."
                + detail
            )

        result[name] = sorted(combined)

    return result

def _feature_name(base_name: str, category: str, timestamp: str | None) -> str:
    if category == "longterm" or timestamp is None:
        return base_name
    return f"{base_name}_{timestamp}"


def collect_selected_variables(
    groups_setup: dict[str, Any],
    manifest: dict[str, Any],
) -> tuple[list[VariableRecord], Path | None, str]:
    selected_categories = selected_categories_from_setup(groups_setup)
    uid_field = infer_uid_field(groups_setup, manifest)
    metadata_path = locate_data_files_metadata(groups_setup, manifest)

    columns_by_category: dict[str, list[str]] = {}
    metadata_payload: dict[str, Any] = {}
    if metadata_path is not None:
        metadata_payload = read_json(metadata_path)
        columns_by_category = _columns_from_data_files(metadata_path, selected_categories)

    missing_categories = [
        category for category in selected_categories if category not in columns_by_category
    ]
    if missing_categories:
        fallback = _columns_from_manifest_sources(manifest, missing_categories)
        columns_by_category.update(fallback)

    still_missing = [
        category for category in selected_categories if category not in columns_by_category
    ]
    if still_missing:
        raise GroupsVariablesSetupError(
            "Could not determine variables for selected temporal products: "
            + ", ".join(CATEGORY_LABELS[value] for value in still_missing)
        )

    structural_folded = {value.casefold() for value in DEFAULT_STRUCTURAL_FIELDS}
    structural_folded.add(uid_field.casefold())

    variables: list[VariableRecord] = []
    sequence = 1
    for category in selected_categories:
        value_columns = [
            str(column).strip()
            for column in columns_by_category[category]
            if str(column).strip()
            and str(column).strip().casefold() not in structural_folded
        ]
        metadata_entry = metadata_payload.get(category)
        if not isinstance(metadata_entry, dict):
            metadata_entry = None
        source_path = _selected_source_path(manifest, category)
        periods_map = _periods_by_variable(
            category=category,
            value_columns=value_columns,
            metadata_entry=metadata_entry,
            source_path=source_path,
        )

        for base_name in value_columns:
            for timestamp in periods_map[base_name]:
                variables.append(
                    VariableRecord(
                        variable_id=f"V{sequence:06d}",
                        name=_feature_name(base_name, category, timestamp),
                        base_name=base_name,
                        category=category,
                        timestamp=timestamp,
                    )
                )
                sequence += 1

    if not variables:
        raise GroupsVariablesSetupError(
            "No clustering candidate variables were found in the selected temporal products."
        )
    return variables, metadata_path, uid_field


def _complete_key_match(variable_name: str, key_code: str) -> bool:
    pattern = re.compile(
        rf"(?<![A-Za-z0-9]){re.escape(key_code)}(?![A-Za-z0-9])",
        flags=re.IGNORECASE,
    )
    return pattern.search(variable_name) is not None


def matching_candidates(
    variable_name: str,
    groups: Iterable[GroupDefinition],
) -> list[MatchCandidate]:
    folded_variable = variable_name.casefold()
    candidates: list[MatchCandidate] = []

    for group in groups:
        for key_code in group.key_codes:
            if key_code.casefold() not in folded_variable:
                continue
            complete = _complete_key_match(variable_name, key_code)
            candidates.append(
                MatchCandidate(
                    group_id=group.group_id,
                    group_name=group.name,
                    key_code=key_code,
                    match_type="complete" if complete else "partial",
                    match_rank=2 if complete else 1,
                    key_length=len(key_code),
                    group_order=group.order,
                )
            )

    candidates.sort(
        key=lambda item: (
            -item.match_rank,
            -item.key_length,
            item.group_order,
            item.key_code.casefold(),
        )
    )
    return candidates


def initialize_assignments(
    variables: list[VariableRecord],
    groups: list[GroupDefinition],
) -> None:
    for variable in variables:
        candidates = matching_candidates(variable.base_name, groups)
        variable.candidate_matches = [
            {
                "group_id": item.group_id,
                "group_name": item.group_name,
                "key_code": item.key_code,
                "match_type": item.match_type,
                "match_rank": item.match_rank,
                "key_length": item.key_length,
            }
            for item in candidates
        ]
        if not candidates:
            variable.assigned_group_id = None
            variable.assignment_origin = "unassigned_auto"
            continue

        winner = candidates[0]
        variable.assigned_group_id = winner.group_id
        variable.assignment_origin = "automatic_key_code"
        variable.matched_key_code = winner.key_code
        variable.match_type = winner.match_type


def group_by_id(groups: Iterable[GroupDefinition]) -> dict[str, GroupDefinition]:
    return {group.group_id: group for group in groups}


def validate_assignments(
    variables: Iterable[VariableRecord],
    groups: Iterable[GroupDefinition],
) -> None:
    valid_group_ids = {group.group_id for group in groups}
    seen_ids: set[str] = set()
    for variable in variables:
        if variable.variable_id in seen_ids:
            raise GroupsVariablesSetupError(
                f"Duplicate variable identifier: {variable.variable_id}"
            )
        seen_ids.add(variable.variable_id)
        if variable.assigned_group_id is not None and variable.assigned_group_id not in valid_group_ids:
            raise GroupsVariablesSetupError(
                f"Variable {variable.name} refers to an unknown group."
            )


class GroupsVariablesSetupApp(tk.Tk):
    def __init__(
        self,
        project_dir: Path,
        config_path: Path,
        config: dict[str, Any],
        manifest: dict[str, Any],
        groups_setup_path: Path,
        groups_setup: dict[str, Any],
    ) -> None:
        super().__init__()
        self.project_dir = project_dir
        self.config_path = config_path
        self.config = config
        self.manifest = manifest
        self.groups_setup_path = groups_setup_path
        self.groups_setup = groups_setup
        self.groups = load_group_definitions(groups_setup)
        self.group_lookup = group_by_id(self.groups)
        self.selected_categories = selected_categories_from_setup(groups_setup)
        self.variables, self.data_files_metadata_path, self.uid_field = collect_selected_variables(
            groups_setup, manifest
        )
        initialize_assignments(self.variables, self.groups)

        self.current_group_id = tk.StringVar(value=self.groups[0].group_id)
        self.move_target_name = tk.StringVar(value=self.groups[0].name)
        self.status_var = tk.StringVar()
        self.dirty = False

        self.group_tree: ttk.Treeview | None = None
        self.assigned_tree: ttk.Treeview | None = None
        self.unassigned_tree: ttk.Treeview | None = None

        self.title("CLIMA CARE WP2 | Group variable assignment")
        self.geometry("1380x760")
        self.minsize(1120, 650)
        self.protocol("WM_DELETE_WINDOW", self._request_close)

        self._build_gui()
        self._refresh_all()

    def _build_gui(self) -> None:
        outer = ttk.Frame(self, padding=16)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(3, weight=1)

        ttk.Label(
            outer,
            text="Assign variables to clustering groups",
            font=("TkDefaultFont", 14, "bold"),
        ).grid(row=0, column=0, sticky="w")

        ttk.Label(
            outer,
            text=(
                "Variables are initialized from the selected temporal products and expanded into time specific features. Yearly and versioned features use _yyyy, monthly features use _yyyymm, and daily features use _yyyymmdd. Automatic assignment uses KEY_CODE matching in the original variable name. "
                "Complete matches are preferred over partial matches. Manual changes override the automatic assignment."
            ),
            wraplength=1320,
            justify="left",
        ).grid(row=1, column=0, sticky="w", pady=(6, 5))

        ttk.Label(
            outer,
            text=(
                "Selected products: "
                + ", ".join(CATEGORY_LABELS[value] for value in self.selected_categories)
                + f"    |    Observation UID: {self.uid_field}"
            ),
        ).grid(row=2, column=0, sticky="w", pady=(0, 10))

        content = ttk.Frame(outer)
        content.grid(row=3, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1)
        content.columnconfigure(1, weight=2)
        content.columnconfigure(2, weight=2)
        content.rowconfigure(0, weight=1)

        self._build_groups_panel(content)
        self._build_assigned_panel(content)
        self._build_unassigned_panel(content)

        footer = ttk.Frame(outer)
        footer.grid(row=4, column=0, sticky="ew", pady=(12, 0))
        footer.columnconfigure(0, weight=1)
        ttk.Label(footer, textvariable=self.status_var).grid(row=0, column=0, sticky="w")
        ttk.Button(
            footer,
            text="Back to groups setup",
            command=self._back_to_groups_setup,
        ).grid(row=0, column=1, padx=(8, 0))
        ttk.Button(footer, text="Cancel", command=self._request_close).grid(
            row=0, column=2, padx=(8, 0)
        )
        ttk.Button(footer, text="Save assignments", command=self._save_assignments).grid(
            row=0, column=3, padx=(8, 0)
        )
        ttk.Button(
            footer,
            text="Confirm assignments and close",
            command=self._save_and_close,
        ).grid(row=0, column=4, padx=(8, 0))

    def _build_groups_panel(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Groups", padding=8)
        frame.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        tree = ttk.Treeview(
            frame,
            columns=("name", "keys", "count"),
            show="headings",
            selectmode="browse",
        )
        tree.heading("name", text="Group")
        tree.heading("keys", text="KEY_CODE")
        tree.heading("count", text="N")
        tree.column("name", width=210, anchor="w")
        tree.column("keys", width=155, anchor="w")
        tree.column("count", width=45, anchor="center")
        scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        tree.configure(yscrollcommand=scroll.set)
        tree.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        tree.bind("<<TreeviewSelect>>", self._on_group_selected)
        self.group_tree = tree

    def _build_assigned_panel(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Variables in selected group", padding=8)
        frame.grid(row=0, column=1, sticky="nsew", padx=6)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        tree = ttk.Treeview(
            frame,
            columns=("variable", "product", "key", "match", "origin"),
            show="headings",
            selectmode="extended",
        )
        headings = {
            "variable": "Variable",
            "product": "Temporal product",
            "key": "Matched KEY_CODE",
            "match": "Match",
            "origin": "Assignment",
        }
        for key, value in headings.items():
            tree.heading(key, text=value)
        tree.column("variable", width=230, anchor="w")
        tree.column("product", width=105, anchor="w")
        tree.column("key", width=125, anchor="w")
        tree.column("match", width=80, anchor="w")
        tree.column("origin", width=120, anchor="w")

        y_scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        x_scroll = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.assigned_tree = tree

        actions = ttk.Frame(frame)
        actions.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        actions.columnconfigure(1, weight=1)
        ttk.Button(
            actions,
            text="Remove selected to unassigned",
            command=self._remove_selected,
        ).grid(row=0, column=0, sticky="w")

        ttk.Label(actions, text="Move selected to").grid(
            row=1, column=0, sticky="w", pady=(8, 0)
        )
        target_combo = ttk.Combobox(
            actions,
            textvariable=self.move_target_name,
            values=[group.name for group in self.groups],
            state="readonly",
        )
        target_combo.grid(row=1, column=1, sticky="ew", padx=(8, 6), pady=(8, 0))
        ttk.Button(actions, text="Move", command=self._move_selected).grid(
            row=1, column=2, pady=(8, 0)
        )

    def _build_unassigned_panel(self, parent: ttk.Frame) -> None:
        frame = ttk.LabelFrame(parent, text="Unassigned variables", padding=8)
        frame.grid(row=0, column=2, sticky="nsew", padx=(6, 0))
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)

        tree = ttk.Treeview(
            frame,
            columns=("variable", "product", "candidates"),
            show="headings",
            selectmode="extended",
        )
        tree.heading("variable", text="Feature")
        tree.heading("product", text="Temporal product")
        tree.heading("candidates", text="Automatic candidates")
        tree.column("variable", width=245, anchor="w")
        tree.column("product", width=110, anchor="w")
        tree.column("candidates", width=260, anchor="w")

        y_scroll = ttk.Scrollbar(frame, orient="vertical", command=tree.yview)
        x_scroll = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.unassigned_tree = tree

        actions = ttk.Frame(frame)
        actions.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(8, 0))
        actions.columnconfigure(0, weight=1)
        ttk.Label(
            actions,
            text="Select a group in the Groups panel, then assign the selected variables.",
            wraplength=420,
            justify="left",
        ).grid(row=0, column=0, sticky="w")
        ttk.Button(
            actions,
            text="Assign selected to current group",
            command=self._assign_unassigned,
        ).grid(row=1, column=0, sticky="w", pady=(8, 0))

    def _variable_by_id(self, variable_id: str) -> VariableRecord:
        for variable in self.variables:
            if variable.variable_id == variable_id:
                return variable
        raise GroupsVariablesSetupError(f"Variable not found: {variable_id}")

    def _current_group(self) -> GroupDefinition:
        group_id = self.current_group_id.get()
        group = self.group_lookup.get(group_id)
        if group is None:
            raise GroupsVariablesSetupError("Select a target group.")
        return group

    def _on_group_selected(self, _event=None) -> None:
        if self.group_tree is None:
            return
        selected = self.group_tree.selection()
        if not selected:
            return
        self.current_group_id.set(selected[0])
        self._refresh_assigned_tree()

    def _refresh_all(self) -> None:
        self._refresh_group_tree()
        self._refresh_assigned_tree()
        self._refresh_unassigned_tree()
        assigned = sum(variable.assigned_group_id is not None for variable in self.variables)
        unassigned = len(self.variables) - assigned
        self.status_var.set(
            f"{len(self.variables)} variables, {assigned} assigned, {unassigned} unassigned"
        )

    def _refresh_group_tree(self) -> None:
        if self.group_tree is None:
            return
        current = self.current_group_id.get()
        for item in self.group_tree.get_children():
            self.group_tree.delete(item)
        for group in self.groups:
            count = sum(variable.assigned_group_id == group.group_id for variable in self.variables)
            self.group_tree.insert(
                "",
                "end",
                iid=group.group_id,
                values=(group.name, group.key_code_text, count),
            )
        if self.group_tree.exists(current):
            self.group_tree.selection_set(current)
            self.group_tree.see(current)

    def _refresh_assigned_tree(self) -> None:
        if self.assigned_tree is None:
            return
        for item in self.assigned_tree.get_children():
            self.assigned_tree.delete(item)
        group_id = self.current_group_id.get()
        for variable in self.variables:
            if variable.assigned_group_id != group_id:
                continue
            self.assigned_tree.insert(
                "",
                "end",
                iid=variable.variable_id,
                values=(
                    variable.name,
                    CATEGORY_LABELS.get(variable.category, variable.category),
                    variable.matched_key_code or "",
                    variable.match_type or "",
                    "Automatic" if variable.assignment_origin == "automatic_key_code" else "Manual",
                ),
            )

    def _refresh_unassigned_tree(self) -> None:
        if self.unassigned_tree is None:
            return
        for item in self.unassigned_tree.get_children():
            self.unassigned_tree.delete(item)
        for variable in self.variables:
            if variable.assigned_group_id is not None:
                continue
            candidate_text = "; ".join(
                f"{item['group_name']} [{item['key_code']}, {item['match_type']}]"
                for item in variable.candidate_matches[:4]
            )
            self.unassigned_tree.insert(
                "",
                "end",
                iid=variable.variable_id,
                values=(
                    variable.name,
                    CATEGORY_LABELS.get(variable.category, variable.category),
                    candidate_text,
                ),
            )

    def _remove_selected(self) -> None:
        if self.assigned_tree is None:
            return
        selected = self.assigned_tree.selection()
        if not selected:
            messagebox.showinfo("Remove variables", "Select one or more variables.", parent=self)
            return
        for variable_id in selected:
            variable = self._variable_by_id(variable_id)
            variable.assigned_group_id = None
            variable.assignment_origin = "manual_unassigned"
            variable.matched_key_code = None
            variable.match_type = None
        self.dirty = True
        self._refresh_all()

    def _assign_unassigned(self) -> None:
        if self.unassigned_tree is None:
            return
        selected = self.unassigned_tree.selection()
        if not selected:
            messagebox.showinfo("Assign variables", "Select one or more unassigned variables.", parent=self)
            return
        try:
            group = self._current_group()
        except GroupsVariablesSetupError as exc:
            messagebox.showerror("Assign variables", str(exc), parent=self)
            return
        for variable_id in selected:
            variable = self._variable_by_id(variable_id)
            variable.assigned_group_id = group.group_id
            variable.assignment_origin = "manual"
            variable.matched_key_code = None
            variable.match_type = None
        self.dirty = True
        self._refresh_all()

    def _move_selected(self) -> None:
        if self.assigned_tree is None:
            return
        selected = self.assigned_tree.selection()
        if not selected:
            messagebox.showinfo("Move variables", "Select one or more assigned variables.", parent=self)
            return
        target_name = self.move_target_name.get().strip()
        target = next((group for group in self.groups if group.name == target_name), None)
        if target is None:
            messagebox.showerror("Move variables", "Select a valid target group.", parent=self)
            return
        for variable_id in selected:
            variable = self._variable_by_id(variable_id)
            variable.assigned_group_id = target.group_id
            variable.assignment_origin = "manual"
            variable.matched_key_code = None
            variable.match_type = None
        self.current_group_id.set(target.group_id)
        self.dirty = True
        self._refresh_all()

    def _output_path(self) -> Path:
        return get_logs_directory(self.project_dir, self.config) / OUTPUT_FILE_NAME

    def _payload(self) -> dict[str, Any]:
        validate_assignments(self.variables, self.groups)
        grouped_variables: list[dict[str, Any]] = []
        for group in self.groups:
            members = [
                variable for variable in self.variables if variable.assigned_group_id == group.group_id
            ]
            grouped_variables.append(
                {
                    "group_id": group.group_id,
                    "name": group.name,
                    "key_code": group.key_code_text,
                    "key_codes": list(group.key_codes),
                    "n_variables": len(members),
                    "variable_ids": [variable.variable_id for variable in members],
                    "variables": [
                        {
                            "variable_id": variable.variable_id,
                            "name": variable.name,
                            "base_name": variable.base_name,
                            "timestamp": variable.timestamp,
                            "temporal_product": variable.category,
                            "assignment_origin": variable.assignment_origin,
                            "matched_key_code": variable.matched_key_code,
                            "match_type": variable.match_type,
                        }
                        for variable in members
                    ],
                }
            )

        unassigned = [variable for variable in self.variables if variable.assigned_group_id is None]
        return {
            "schema_version": SCHEMA_VERSION,
            "module": MODULE_NAME,
            "stage": "clustering_ready_group_variable_assignment",
            "saved_at": utc_now_iso(),
            "project_dir": str(self.project_dir.resolve()),
            "groups_setup_path": str(self.groups_setup_path.resolve()),
            "selected_ar_data_categories": list(self.selected_categories),
            "data_files_metadata_path": (
                str(self.data_files_metadata_path.resolve())
                if self.data_files_metadata_path is not None
                else None
            ),
            "uid_field": self.uid_field,
            "temporal_feature_naming": {
                "daily": "{variable}_yyyymmdd",
                "monthly": "{variable}_yyyymm",
                "yearly": "{variable}_yyyy",
                "versioned": "{variable}_yyyy",
                "longterm": "{variable}",
            },
            "matching_rule": {
                "case_sensitive": False,
                "key_must_be_present_in_variable_name": True,
                "complete_match_preferred_over_partial": True,
                "complete_match_definition": "KEY_CODE bounded by non alphanumeric characters or string boundaries",
                "tie_breaking": "longer KEY_CODE first, then confirmed group order",
            },
            "groups": grouped_variables,
            "variables": [
                {
                    "variable_id": variable.variable_id,
                    "name": variable.name,
                    "base_name": variable.base_name,
                    "timestamp": variable.timestamp,
                    "temporal_product": variable.category,
                    "assigned_group_id": variable.assigned_group_id,
                    "assigned_group_name": (
                        self.group_lookup[variable.assigned_group_id].name
                        if variable.assigned_group_id is not None
                        else None
                    ),
                    "assignment_origin": variable.assignment_origin,
                    "matched_key_code": variable.matched_key_code,
                    "match_type": variable.match_type,
                    "candidate_matches": variable.candidate_matches,
                }
                for variable in self.variables
            ],
            "unassigned_variables": [
                {
                    "variable_id": variable.variable_id,
                    "name": variable.name,
                    "base_name": variable.base_name,
                    "timestamp": variable.timestamp,
                    "temporal_product": variable.category,
                    "assignment_origin": variable.assignment_origin,
                    "candidate_matches": variable.candidate_matches,
                }
                for variable in unassigned
            ],
            "validation": {
                "n_variables": len(self.variables),
                "n_assigned": len(self.variables) - len(unassigned),
                "n_unassigned": len(unassigned),
                "n_groups": len(self.groups),
                "each_variable_has_at_most_one_group": True,
            },
        }

    def _update_manifest(self, output_path: Path) -> None:
        manifest_name = self.config.get("project", {}).get(
            "manifest_name", "project_manifest.json"
        )
        manifest_path = self.project_dir / manifest_name
        manifest = read_json(manifest_path)
        generation = manifest.setdefault("clustering_ready_generation", {})
        generation["groups_variables_setup"] = {
            "status": "completed",
            "path": output_path.relative_to(self.project_dir).as_posix(),
            "n_variables": len(self.variables),
            "n_assigned": sum(variable.assigned_group_id is not None for variable in self.variables),
            "n_unassigned": sum(variable.assigned_group_id is None for variable in self.variables),
            "updated_at": utc_now_iso(),
        }
        manifest["status"] = "cr_group_variables_configured"
        manifest["updated_at"] = utc_now_iso()
        write_json_atomic(manifest_path, manifest)

    def _save_assignments(self, show_confirmation: bool = True) -> Path | None:
        try:
            output_path = self._output_path()
            write_json_atomic(output_path, self._payload())
            self._update_manifest(output_path)
            self.dirty = False
            self._refresh_all()
            self.status_var.set(f"Assignments saved to {output_path}")
            if show_confirmation:
                messagebox.showinfo(
                    "Assignments saved",
                    f"Group variable assignments saved to:\n{output_path}",
                    parent=self,
                )
            return output_path
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Cannot save assignments", str(exc), parent=self)
            return None

    def _launch_preprocessing(self) -> None:
        script_path = Path(__file__).resolve().parent / PREPROCESSING_SCRIPT
        if not script_path.is_file():
            raise GroupsVariablesSetupError(
                f"Preprocessing script not found: {script_path}"
            )

        interpreter = str(
            self.config.get("runtime", {}).get("python_interpreter", "")
            or sys.executable
        ).strip()
        command = [
            interpreter,
            str(script_path),
            "--project-dir",
            str(self.project_dir),
            "--config",
            str(self.config_path),
        ]
        try:
            subprocess.Popen(command, cwd=script_path.parent)
        except OSError as exc:
            raise GroupsVariablesSetupError(
                f"Could not launch {PREPROCESSING_SCRIPT}: {exc}"
            ) from exc

    def _save_and_close(self) -> None:
        output_path = self._save_assignments(show_confirmation=False)
        if output_path is None:
            return

        try:
            self._launch_preprocessing()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(
                "Cannot start preprocessing setup",
                (
                    "Variable assignments were saved successfully, but the preprocessing "
                    f"GUI could not be started.\n\n{exc}"
                ),
                parent=self,
            )
            self.status_var.set(
                f"Assignments saved, preprocessing GUI not started: {output_path}"
            )
            return

        self.destroy()

    def _invalidate_saved_assignments(self) -> None:
        output_path = self._output_path()
        if output_path.exists():
            output_path.unlink()

        manifest_name = self.config.get("project", {}).get(
            "manifest_name", "project_manifest.json"
        )
        manifest_path = self.project_dir / manifest_name
        manifest = read_json(manifest_path)
        generation = manifest.get("clustering_ready_generation")
        if isinstance(generation, dict):
            generation.pop("groups_variables_setup", None)
        manifest["status"] = "cr_groups_configured"
        manifest["updated_at"] = utc_now_iso()
        write_json_atomic(manifest_path, manifest)

    def _launch_groups_setup(self) -> None:
        script_path = Path(__file__).resolve().parent / GROUPS_SETUP_SCRIPT
        if not script_path.is_file():
            raise GroupsVariablesSetupError(
                f"Groups setup script not found: {script_path}"
            )

        interpreter = str(
            self.config.get("runtime", {}).get("python_interpreter", "")
            or sys.executable
        ).strip()
        command = [
            interpreter,
            str(script_path),
            "--project-dir",
            str(self.project_dir),
            "--config",
            str(self.config_path),
        ]
        try:
            subprocess.Popen(command, cwd=script_path.parent)
        except OSError as exc:
            raise GroupsVariablesSetupError(
                f"Could not launch {GROUPS_SETUP_SCRIPT}: {exc}"
            ) from exc

    def _back_to_groups_setup(self) -> None:
        answer = messagebox.askyesno(
            "Return to groups setup",
            (
                "Return to the groups setup window?\n\n"
                "The latest saved group definitions will be loaded. "
                "Any variable assignment changes made in this window, including unsaved "
                "manual removals or reassignments, will be discarded and will not be "
                "carried back to the groups setup stage."
            ),
            parent=self,
        )
        if not answer:
            return

        try:
            self._invalidate_saved_assignments()
            self._launch_groups_setup()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(
                "Cannot return to groups setup",
                str(exc),
                parent=self,
            )
            return

        self.destroy()

    def _request_close(self) -> None:
        if not self.dirty:
            self.destroy()
            return
        answer = messagebox.askyesnocancel(
            "Unsaved changes",
            "Save variable assignments before closing?",
            parent=self,
        )
        if answer is None:
            return
        if answer:
            if self._save_assignments(show_confirmation=False) is None:
                return
        self.destroy()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Assign selected ARData variables to confirmed clustering groups."
    )
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    try:
        (
            project_dir,
            config_path,
            config,
            manifest,
            groups_setup_path,
            groups_setup,
        ) = resolve_runtime_context(
            project_dir=Path(args.project_dir),
            config_path=Path(args.config),
        )
        app = GroupsVariablesSetupApp(
            project_dir=project_dir,
            config_path=config_path,
            config=config,
            manifest=manifest,
            groups_setup_path=groups_setup_path,
            groups_setup=groups_setup,
        )
    except Exception as exc:  # noqa: BLE001
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Cannot start group variable assignment", str(exc), parent=root)
        root.destroy()
        return 1

    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())