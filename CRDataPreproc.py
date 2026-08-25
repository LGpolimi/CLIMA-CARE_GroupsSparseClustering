from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd


MODULE_NAME = "ClusteringModule"
SCHEMA_VERSION = "2.1"
OUTPUT_FILE_NAME = "cr_data_preprocessing.json"
GROUP_VARIABLES_FILE_NAME = "groups_variables_setup.json"
FINAL_PARQUET_NAME = "clustering_data.parquet"
FINAL_GROUPS_NAME = "variable_groups.json"
INSUFFICIENT_DISTRIBUTION_THRESHOLD = 0.90
DEFAULT_CORRELATION_THRESHOLD = 0.80
NORMALITY_ABS_SKEWNESS_THRESHOLD = 1.0
NORMALITY_ABS_EXCESS_KURTOSIS_THRESHOLD = 1.0
CORRELATION_SELECTION_METHOD = "range_normalized_variance"
CORRELATION_SELECTION_METHOD_LABEL = "Range-normalized variance"


class CRDataPreprocError(RuntimeError):
    """Raised when clustering ready preprocessing cannot continue."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise CRDataPreprocError(f"JSON file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise CRDataPreprocError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise CRDataPreprocError(f"Expected a JSON object in {path}.")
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


def write_parquet_atomic(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.parent / f".{path.stem}.{os.getpid()}.tmp.parquet"
    try:
        frame.to_parquet(temporary_path, index=False)
        os.replace(temporary_path, path)
    except ImportError as exc:
        raise CRDataPreprocError(
            "A Parquet engine is required. Install pyarrow in the Python environment used by the clustering module."
        ) from exc
    finally:
        temporary_path.unlink(missing_ok=True)


def get_project_subdirectory(project_dir: Path, config: dict[str, Any], key: str, fallback: str) -> Path:
    relative = (
        config.get("project", {})
        .get("subdirectories", {})
        .get(key, fallback)
    )
    path = project_dir / str(relative)
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_logs_directory(project_dir: Path, config: dict[str, Any]) -> Path:
    return get_project_subdirectory(project_dir, config, "logs", "logs")


def get_clustering_ready_directory(project_dir: Path, config: dict[str, Any]) -> Path:
    return get_project_subdirectory(project_dir, config, "clustering_ready", "clustering_ready")


def resolve_runtime_context(
    project_dir: Path,
    config_path: Path,
) -> tuple[Path, Path, dict[str, Any], Path, dict[str, Any], Path, dict[str, Any]]:
    project_dir = project_dir.expanduser().resolve()
    config_path = config_path.expanduser().resolve()
    if not project_dir.is_dir():
        raise CRDataPreprocError(f"Project directory not found: {project_dir}")
    if not config_path.is_file():
        raise CRDataPreprocError(f"Configuration file not found: {config_path}")

    config = read_json(config_path)
    manifest_name = config.get("project", {}).get("manifest_name", "project_manifest.json")
    manifest_path = project_dir / manifest_name
    manifest = read_json(manifest_path)

    groups_variables_path = get_logs_directory(project_dir, config) / GROUP_VARIABLES_FILE_NAME
    if not groups_variables_path.is_file():
        generation = manifest.get("clustering_ready_generation", {})
        if isinstance(generation, dict):
            setup = generation.get("groups_variables_setup", {})
            if isinstance(setup, dict):
                relative_path = setup.get("path")
                if isinstance(relative_path, str) and relative_path.strip():
                    candidate = project_dir / relative_path
                    if candidate.is_file():
                        groups_variables_path = candidate.resolve()

    if not groups_variables_path.is_file():
        raise CRDataPreprocError(
            "Group variable assignment not found. Complete GroupsVariablesSetup.py first."
        )

    groups_variables = read_json(groups_variables_path)
    return (
        project_dir,
        config_path,
        config,
        groups_variables_path,
        groups_variables,
        manifest_path,
        manifest,
    )


def parse_float(value: str, label: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise CRDataPreprocError(f"{label} must be numeric.") from exc
    if not math.isfinite(parsed):
        raise CRDataPreprocError(f"{label} must be finite.")
    return parsed


def _path_from_metadata(value: Any) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    candidate = Path(value).expanduser()
    return candidate.resolve() if candidate.exists() else candidate


def locate_data_files_metadata(
    project_dir: Path,
    groups_variables: dict[str, Any],
) -> tuple[Path, dict[str, Any]]:
    direct = _path_from_metadata(groups_variables.get("data_files_metadata_path"))
    if direct is not None and direct.is_file():
        return direct, read_json(direct)

    candidates = sorted(project_dir.rglob("data_files.json"))
    if candidates:
        return candidates[0].resolve(), read_json(candidates[0])

    raise CRDataPreprocError(
        "Could not locate data_files.json. The ARData metadata is required to materialize the selected variables."
    )


def _selected_source_path(manifest: dict[str, Any], category: str) -> Path | None:
    source = manifest.get("source", {})
    if not isinstance(source, dict):
        return None

    structured = source.get("selected_ar_data_sources", {})
    if isinstance(structured, dict):
        item = structured.get(category)
        if isinstance(item, dict):
            path = _path_from_metadata(item.get("path"))
            if path is not None:
                return path

    legacy = source.get("selected_ar_data_files", {})
    if isinstance(legacy, dict):
        path = _path_from_metadata(legacy.get(category))
        if path is not None:
            return path

    return None


def resolve_source_path(
    category: str,
    manifest: dict[str, Any],
    data_files: dict[str, Any],
) -> Path:
    manifest_path = _selected_source_path(manifest, category)
    if manifest_path is not None and manifest_path.exists():
        return manifest_path.resolve()

    entry = data_files.get(category)
    if isinstance(entry, dict):
        for key in ("absolute_path", "relative_path"):
            raw = entry.get(key)
            if not isinstance(raw, str) or not raw.strip():
                continue
            candidate = Path(raw).expanduser()
            if candidate.exists():
                return candidate.resolve()

    source = manifest.get("source", {})
    root_text = None
    if isinstance(source, dict):
        root_text = source.get("path") or source.get("data_loader_project_path")
    if isinstance(root_text, str) and root_text.strip() and isinstance(entry, dict):
        relative = entry.get("relative_path")
        if isinstance(relative, str) and relative.strip():
            candidate = Path(root_text).expanduser() / relative
            if candidate.exists():
                return candidate.resolve()

    raise CRDataPreprocError(f"Could not locate the selected ARData source for {category}.")


def resolve_uid_frame(
    uid_field: str,
    data_files: dict[str, Any],
    manifest: dict[str, Any],
    selected_records: list[dict[str, Any]],
) -> pd.DataFrame:
    grid = data_files.get("grid")
    if isinstance(grid, dict):
        for key in ("absolute_path", "relative_path"):
            raw = grid.get(key)
            if not isinstance(raw, str) or not raw.strip():
                continue
            candidate = Path(raw).expanduser()
            if not candidate.exists() and key == "relative_path":
                source = manifest.get("source", {})
                if isinstance(source, dict):
                    root_text = source.get("path") or source.get("data_loader_project_path")
                    if isinstance(root_text, str) and root_text.strip():
                        candidate = Path(root_text).expanduser() / raw
            if candidate.is_file():
                try:
                    frame = pd.read_parquet(candidate, columns=[uid_field])
                except Exception as exc:  # noqa: BLE001
                    raise CRDataPreprocError(f"Could not read grid UID data from {candidate}: {exc}") from exc
                return validate_uid_frame(frame, uid_field, candidate)

    categories = []
    for record in selected_records:
        category = str(record.get("temporal_product", ""))
        if category and category not in categories:
            categories.append(category)
    for category in categories:
        source_path = resolve_source_path(category, manifest, data_files)
        try:
            frame = pd.read_parquet(source_path, columns=[uid_field])
        except Exception:
            continue
        frame = frame.drop_duplicates(subset=[uid_field])
        if not frame.empty:
            return validate_uid_frame(frame, uid_field, source_path)

    raise CRDataPreprocError("Could not construct the observation UID frame from ARData.")


def validate_uid_frame(frame: pd.DataFrame, uid_field: str, source: Path) -> pd.DataFrame:
    if uid_field not in frame.columns:
        raise CRDataPreprocError(f"UID field {uid_field} is missing from {source}.")
    frame = frame[[uid_field]].copy()
    if frame[uid_field].isna().any():
        raise CRDataPreprocError(f"UID field {uid_field} contains missing values in {source}.")
    if frame[uid_field].duplicated().any():
        raise CRDataPreprocError(f"UID field {uid_field} contains duplicate observations in {source}.")
    return frame.reset_index(drop=True)


def assigned_variable_records(groups_variables: dict[str, Any]) -> list[dict[str, Any]]:
    variables = groups_variables.get("variables")
    if not isinstance(variables, list):
        raise CRDataPreprocError("groups_variables_setup.json does not contain a variables list.")

    assigned: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for item in variables:
        if not isinstance(item, dict):
            continue
        group_id = item.get("assigned_group_id")
        if group_id is None:
            continue
        name = str(item.get("name", "")).strip()
        base_name = str(item.get("base_name", "")).strip()
        category = str(item.get("temporal_product", "")).strip().lower()
        if not name or not base_name or not category:
            raise CRDataPreprocError("An assigned variable has incomplete metadata.")
        if name in seen_names:
            raise CRDataPreprocError(f"Duplicate final feature name in variable setup: {name}")
        seen_names.add(name)
        assigned.append(dict(item))

    if not assigned:
        raise CRDataPreprocError(
            "No variables are assigned to groups. At least one assigned variable is required to generate clustering ready data."
        )
    return assigned


def _normalize_date_key(series: pd.Series) -> pd.Series:
    if pd.api.types.is_datetime64_any_dtype(series):
        return series.dt.strftime("%Y%m%d")
    parsed = pd.to_datetime(series, errors="coerce")
    if parsed.notna().any():
        return parsed.dt.strftime("%Y%m%d")
    text = series.astype("string").str.replace(r"[^0-9]", "", regex=True)
    return text.str.slice(0, 8)


def _read_parquet_columns(path: Path, columns: list[str], filters: Any = None) -> pd.DataFrame:
    try:
        return pd.read_parquet(path, columns=columns, filters=filters)
    except TypeError:
        return pd.read_parquet(path, columns=columns)
    except ImportError as exc:
        raise CRDataPreprocError(
            "A Parquet engine is required. Install pyarrow in the Python environment used by the clustering module."
        ) from exc


def _reindex_feature(
    slice_frame: pd.DataFrame,
    uid_field: str,
    value_column: str,
    uid_index: pd.Index,
    feature_name: str,
) -> pd.Series:
    subset = slice_frame[[uid_field, value_column]].copy()
    subset = subset.dropna(subset=[uid_field])
    if subset[uid_field].duplicated().any():
        duplicate_count = int(subset[uid_field].duplicated(keep=False).sum())
        raise CRDataPreprocError(
            f"Feature {feature_name} has {duplicate_count} duplicate UID rows for its temporal period."
        )
    series = subset.set_index(uid_field)[value_column]
    return series.reindex(uid_index)


def materialize_selected_features(
    uid_frame: pd.DataFrame,
    uid_field: str,
    records: list[dict[str, Any]],
    data_files: dict[str, Any],
    manifest: dict[str, Any],
    progress: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    uid_index = pd.Index(uid_frame[uid_field], name=uid_field)
    feature_series: dict[str, pd.Series] = {}
    provenance: dict[str, dict[str, Any]] = {}

    by_category: dict[str, list[dict[str, Any]]] = {}
    for record in records:
        by_category.setdefault(str(record["temporal_product"]).lower(), []).append(record)

    for category, category_records in by_category.items():
        if progress:
            progress(f"Materializing {category} variables")
        source_path = resolve_source_path(category, manifest, data_files)
        base_columns = sorted({str(item["base_name"]) for item in category_records})

        if category == "longterm":
            frame = _read_parquet_columns(source_path, [uid_field] + base_columns)
            for record in category_records:
                feature_name = str(record["name"])
                base_name = str(record["base_name"])
                if base_name not in frame.columns:
                    raise CRDataPreprocError(f"Column {base_name} not found in {source_path}.")
                feature_series[feature_name] = _reindex_feature(
                    frame, uid_field, base_name, uid_index, feature_name
                )
                provenance[feature_name] = {
                    "base_name": base_name,
                    "temporal_product": category,
                    "timestamp": None,
                    "source_path": str(source_path),
                    "group_id": record.get("assigned_group_id"),
                    "group_name": record.get("assigned_group_name"),
                }
            continue

        if category in {"yearly", "versioned"}:
            frame = _read_parquet_columns(source_path, [uid_field, "year"] + base_columns)
            if "year" not in frame.columns:
                raise CRDataPreprocError(f"Temporal field year not found in {source_path}.")
            year_numeric = pd.to_numeric(frame["year"], errors="coerce").astype("Int64")
            for record in category_records:
                feature_name = str(record["name"])
                base_name = str(record["base_name"])
                timestamp = str(record.get("timestamp") or "")
                if len(timestamp) != 4 or not timestamp.isdigit():
                    raise CRDataPreprocError(f"Invalid yearly timestamp for {feature_name}: {timestamp}")
                mask = year_numeric == int(timestamp)
                feature_series[feature_name] = _reindex_feature(
                    frame.loc[mask], uid_field, base_name, uid_index, feature_name
                )
                provenance[feature_name] = {
                    "base_name": base_name,
                    "temporal_product": category,
                    "timestamp": timestamp,
                    "source_path": str(source_path),
                    "group_id": record.get("assigned_group_id"),
                    "group_name": record.get("assigned_group_name"),
                }
            continue

        if category == "monthly":
            frame = _read_parquet_columns(source_path, [uid_field, "year", "month"] + base_columns)
            if "year" not in frame.columns or "month" not in frame.columns:
                raise CRDataPreprocError(f"Temporal fields year and month not found in {source_path}.")
            year_numeric = pd.to_numeric(frame["year"], errors="coerce").astype("Int64")
            month_numeric = pd.to_numeric(frame["month"], errors="coerce").astype("Int64")
            for record in category_records:
                feature_name = str(record["name"])
                base_name = str(record["base_name"])
                timestamp = str(record.get("timestamp") or "")
                if len(timestamp) != 6 or not timestamp.isdigit():
                    raise CRDataPreprocError(f"Invalid monthly timestamp for {feature_name}: {timestamp}")
                year = int(timestamp[:4])
                month = int(timestamp[4:6])
                mask = (year_numeric == year) & (month_numeric == month)
                feature_series[feature_name] = _reindex_feature(
                    frame.loc[mask], uid_field, base_name, uid_index, feature_name
                )
                provenance[feature_name] = {
                    "base_name": base_name,
                    "temporal_product": category,
                    "timestamp": timestamp,
                    "source_path": str(source_path),
                    "group_id": record.get("assigned_group_id"),
                    "group_name": record.get("assigned_group_name"),
                }
            continue

        if category == "daily":
            by_year: dict[str, list[dict[str, Any]]] = {}
            for record in category_records:
                timestamp = str(record.get("timestamp") or "")
                if len(timestamp) != 8 or not timestamp.isdigit():
                    raise CRDataPreprocError(f"Invalid daily timestamp for {record.get('name')}: {timestamp}")
                by_year.setdefault(timestamp[:4], []).append(record)

            for year, year_records in by_year.items():
                year_base_columns = sorted({str(item["base_name"]) for item in year_records})
                daily_path = source_path
                daily_metadata = data_files.get("daily")
                if isinstance(daily_metadata, dict):
                    output_files = daily_metadata.get("output_files")
                    if isinstance(output_files, list):
                        for output_item in output_files:
                            if not isinstance(output_item, dict):
                                continue
                            try:
                                item_year = int(output_item.get("year"))
                            except (TypeError, ValueError):
                                continue
                            if item_year != int(year):
                                continue
                            for path_key in ("absolute_path", "relative_path"):
                                raw_path = output_item.get(path_key)
                                if not isinstance(raw_path, str) or not raw_path.strip():
                                    continue
                                candidate = Path(raw_path).expanduser()
                                if not candidate.exists() and path_key == "relative_path":
                                    candidate = source_path / Path(raw_path).name
                                if candidate.is_file():
                                    daily_path = candidate.resolve()
                                    break
                            if daily_path != source_path:
                                break
                if daily_path == source_path and source_path.is_dir():
                    exact = source_path / f"daily_{year}.parquet"
                    if exact.is_file():
                        daily_path = exact
                requested_dates = sorted({str(item["timestamp"]) for item in year_records})
                filters = None
                # The ARData daily field is normally a date type or ISO date string. The filter is
                # attempted first, and the code falls back to the full yearly file if the engine
                # cannot push this predicate down.
                iso_dates = [f"{value[:4]}-{value[4:6]}-{value[6:8]}" for value in requested_dates]
                try:
                    frame = _read_parquet_columns(
                        daily_path,
                        [uid_field, "date"] + year_base_columns,
                        filters=[("date", "in", iso_dates)],
                    )
                    date_keys = _normalize_date_key(frame["date"])
                    if not set(requested_dates).intersection(set(date_keys.dropna().astype(str).unique())):
                        frame = _read_parquet_columns(daily_path, [uid_field, "date"] + year_base_columns)
                        date_keys = _normalize_date_key(frame["date"])
                except Exception:
                    frame = _read_parquet_columns(daily_path, [uid_field, "date"] + year_base_columns)
                    date_keys = _normalize_date_key(frame["date"])

                for record in year_records:
                    feature_name = str(record["name"])
                    base_name = str(record["base_name"])
                    timestamp = str(record["timestamp"])
                    mask = date_keys == timestamp
                    feature_series[feature_name] = _reindex_feature(
                        frame.loc[mask], uid_field, base_name, uid_index, feature_name
                    )
                    provenance[feature_name] = {
                        "base_name": base_name,
                        "temporal_product": category,
                        "timestamp": timestamp,
                        "source_path": str(daily_path),
                        "group_id": record.get("assigned_group_id"),
                        "group_name": record.get("assigned_group_name"),
                    }
            continue

        raise CRDataPreprocError(f"Unsupported temporal product: {category}")

    if len(feature_series) != len(records):
        raise CRDataPreprocError(
            f"Materialization produced {len(feature_series)} features for {len(records)} assigned variable records."
        )

    values = pd.DataFrame(feature_series, index=uid_index)
    values.index.name = uid_field
    output = values.reset_index()
    return output, provenance


def apply_non_numerical_variables(
    frame: pd.DataFrame,
    uid_field: str,
    settings: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Detect and optionally remove feature columns with a non numerical dtype."""
    result = frame.copy()
    feature_columns = [column for column in result.columns if column != uid_field]
    detected = [
        column
        for column in feature_columns
        if not pd.api.types.is_numeric_dtype(result[column])
    ]
    report: dict[str, Any] = {
        "enabled": bool(settings.get("enabled")),
        "method": settings.get("method") if settings.get("enabled") else None,
        "detected_features": detected,
        "n_detected_features": len(detected),
        "dropped_features": [],
    }

    if not settings.get("enabled"):
        return result, report

    method = settings.get("method")
    if method == "delete":
        if detected:
            result = result.drop(columns=detected)
        report["dropped_features"] = detected
        return result, report

    if method == "dummy_transform":
        raise CRDataPreprocError(
            "Dummy transform for non numerical variables is not implemented yet. Select Delete or disable this preprocessing panel."
        )

    raise CRDataPreprocError("Select a valid non numerical variable handling method.")


def prepare_numeric_features(frame: pd.DataFrame, uid_field: str) -> pd.DataFrame:
    """Cast numerical feature columns to float and convert infinities to missing values."""
    result = frame.copy()
    numeric_columns = [
        column
        for column in result.columns
        if column != uid_field and pd.api.types.is_numeric_dtype(result[column])
    ]
    for column in numeric_columns:
        result[column] = result[column].astype(float)
    if numeric_columns:
        result.loc[:, numeric_columns] = result[numeric_columns].replace([np.inf, -np.inf], np.nan)
    return result


def apply_missing_values(
    frame: pd.DataFrame,
    uid_field: str,
    settings: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    result = frame.copy()
    feature_columns = [column for column in result.columns if column != uid_field]
    missing_before = {column: int(result[column].isna().sum()) for column in feature_columns}
    missing_before = {column: count for column, count in missing_before.items() if count > 0}
    report: dict[str, Any] = {
        "enabled": bool(settings.get("enabled")),
        "missing_cells_before": int(sum(missing_before.values())),
        "features_with_missing_before": list(missing_before.keys()),
        "dropped_features": [],
        "imputed_cells": 0,
    }

    if not settings.get("enabled"):
        report["method"] = None
        return result, report

    method = settings.get("method")
    report["method"] = method
    if method == "deletion":
        dropped = list(missing_before.keys())
        if dropped:
            result = result.drop(columns=dropped)
        report["dropped_features"] = dropped
        return result, report

    if method != "inference":
        raise CRDataPreprocError("Unsupported missing value handling method.")

    inference_method = settings.get("inference_method")
    report["inference_method"] = inference_method
    if inference_method == "zero_inflation":
        report["imputed_cells"] = int(result[feature_columns].isna().sum().sum())
        result.loc[:, feature_columns] = result[feature_columns].fillna(0.0)
        return result, report

    if inference_method == "median":
        medians = result[feature_columns].median(axis=0, skipna=True)
        undefined = [column for column in feature_columns if pd.isna(medians[column]) and result[column].isna().any()]
        if undefined:
            preview = ", ".join(undefined[:10])
            suffix = "" if len(undefined) <= 10 else f" and {len(undefined) - 10} more"
            raise CRDataPreprocError(
                "Median inference cannot be applied to variables with no finite observed values: "
                f"{preview}{suffix}."
            )
        report["imputed_cells"] = int(result[feature_columns].isna().sum().sum())
        result.loc[:, feature_columns] = result[feature_columns].fillna(medians)
        return result, report

    raise CRDataPreprocError("Select a valid missing value inference method.")


def apply_insufficient_distribution_filter(
    frame: pd.DataFrame,
    uid_field: str,
    dominance_threshold: float = INSUFFICIENT_DISTRIBUTION_THRESHOLD,
    stage: str = "pre_outlier",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Automatically remove insufficiently distributed numerical features.

    A feature is classified as insufficiently distributed when more than the
    configured share of its finite observations have the same value. This is a
    mandatory quality filter because such features provide very limited
    discriminatory information and may become non-standardizable, especially
    after outlier flattening.
    """
    result = frame.copy()
    columns = [column for column in result.columns if column != uid_field]
    dropped: list[str] = []
    details: dict[str, Any] = {}

    for column in columns:
        values = pd.to_numeric(result[column], errors="coerce").replace([np.inf, -np.inf], np.nan)
        finite = values.dropna()
        n_finite = int(len(finite))

        if n_finite == 0:
            dropped.append(column)
            details[column] = {
                "reason": "no_finite_observations",
                "n_finite": 0,
                "n_unique_finite": 0,
                "dominant_value": None,
                "dominant_count": 0,
                "dominant_fraction": None,
            }
            continue

        counts = finite.value_counts(dropna=False)
        dominant_value = counts.index[0]
        dominant_count = int(counts.iloc[0])
        dominant_fraction = float(dominant_count / n_finite)
        n_unique = int(finite.nunique(dropna=True))

        if dominant_fraction > dominance_threshold:
            dropped.append(column)
            details[column] = {
                "reason": "dominant_value_share_above_threshold",
                "n_finite": n_finite,
                "n_unique_finite": n_unique,
                "dominant_value": float(dominant_value) if np.isscalar(dominant_value) and pd.notna(dominant_value) else str(dominant_value),
                "dominant_count": dominant_count,
                "dominant_fraction": dominant_fraction,
            }

    if dropped:
        result = result.drop(columns=dropped)

    report = {
        "filter_name": "insufficiently_distributed_variables",
        "stage": stage,
        "automatic": True,
        "dominance_threshold": float(dominance_threshold),
        "criterion": "remove when the most frequent finite value represents more than the dominance threshold",
        "dropped_features": dropped,
        "n_dropped_features": len(dropped),
        "excluded_feature_details": details,
    }
    return result, report


def _outlier_bounds_iqr(frame: pd.DataFrame, columns: list[str], multiplier: float) -> tuple[pd.Series, pd.Series]:
    q1 = frame[columns].quantile(0.25)
    q3 = frame[columns].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - multiplier * iqr
    upper = q3 + multiplier * iqr
    return lower, upper


def _outlier_bounds_percentile(
    frame: pd.DataFrame,
    columns: list[str],
    lower_percentile: float,
    upper_percentile: float,
) -> tuple[pd.Series, pd.Series]:
    lower = frame[columns].quantile(lower_percentile / 100.0)
    upper = frame[columns].quantile(upper_percentile / 100.0)
    return lower, upper


def apply_outliers(
    frame: pd.DataFrame,
    uid_field: str,
    settings: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    result = frame.copy()
    columns = [column for column in result.columns if column != uid_field]
    report: dict[str, Any] = {
        "enabled": bool(settings.get("enabled")),
        "method": settings.get("method") if settings.get("enabled") else None,
        "outcome": settings.get("outcome") if settings.get("enabled") else None,
        "dropped_features": [],
        "flattened_cells": 0,
        "features_with_outliers": [],
        "bounds": {},
    }
    if not settings.get("enabled") or not columns:
        return result, report

    method = settings.get("method")
    if method == "z_index":
        multiplier = float(settings["iqr_multiplier"])
        lower, upper = _outlier_bounds_iqr(result, columns, multiplier)
        report["implementation"] = "non_parametric_iqr_fences"
        report["iqr_multiplier"] = multiplier
    elif method == "percentile":
        lower_pct = float(settings["lower_percentile"])
        upper_pct = float(settings["upper_percentile"])
        lower, upper = _outlier_bounds_percentile(result, columns, lower_pct, upper_pct)
        report["implementation"] = "empirical_percentile_bounds"
        report["lower_percentile"] = lower_pct
        report["upper_percentile"] = upper_pct
    else:
        raise CRDataPreprocError("Unsupported outlier detection method.")

    low_mask = result[columns].lt(lower, axis="columns")
    high_mask = result[columns].gt(upper, axis="columns")
    outlier_mask = low_mask | high_mask
    features_with_outliers = [column for column in columns if bool(outlier_mask[column].any())]
    report["features_with_outliers"] = features_with_outliers
    report["n_outlier_cells"] = int(outlier_mask.sum().sum())
    report["bounds"] = {
        column: {
            "lower": None if pd.isna(lower[column]) else float(lower[column]),
            "upper": None if pd.isna(upper[column]) else float(upper[column]),
        }
        for column in columns
    }

    outcome = settings.get("outcome")
    if outcome == "delete":
        if features_with_outliers:
            result = result.drop(columns=features_with_outliers)
        report["dropped_features"] = features_with_outliers
        return result, report

    if outcome == "flatten":
        report["flattened_cells"] = int(outlier_mask.sum().sum())
        result.loc[:, columns] = result[columns].clip(lower=lower, upper=upper, axis="columns")
        return result, report

    raise CRDataPreprocError("Unsupported outlier handling outcome.")



def _current_group_features(
    groups_variables: dict[str, Any],
    available_columns: list[str],
) -> list[dict[str, Any]]:
    """Return current group memberships while preserving configured feature order."""
    groups_payload = groups_variables.get("groups")
    if not isinstance(groups_payload, list):
        raise CRDataPreprocError(
            "Group definitions are missing from groups_variables_setup.json."
        )

    available = set(available_columns)
    covered: set[str] = set()
    groups: list[dict[str, Any]] = []
    for group_position, group in enumerate(groups_payload):
        if not isinstance(group, dict):
            continue
        group_name = str(group.get("name", "")).strip()
        group_id = str(group.get("group_id", "")).strip()
        variables = group.get("variables", [])
        if not group_name or not isinstance(variables, list):
            continue
        feature_names: list[str] = []
        for item in variables:
            if not isinstance(item, dict):
                continue
            name = str(item.get("name", "")).strip()
            if name and name in available:
                if name in covered:
                    raise CRDataPreprocError(
                        f"Variable {name} occurs in more than one group during cross-correlation filtering."
                    )
                covered.add(name)
                feature_names.append(name)
        groups.append(
            {
                "group_position": group_position,
                "group_id": group_id,
                "group_name": group_name,
                "feature_names": feature_names,
            }
        )

    missing = available.difference(covered)
    if missing:
        preview = ", ".join(sorted(missing)[:10])
        suffix = "" if len(missing) <= 10 else f" and {len(missing) - 10} more"
        raise CRDataPreprocError(
            "Every variable must belong to exactly one group before within-group "
            f"cross-correlation filtering. Unassigned variables: {preview}{suffix}."
        )
    return groups


def _feature_distribution_statistics(
    series: pd.Series,
    feature_order: int,
) -> dict[str, Any]:
    """Calculate the fixed distribution diagnostics used by correlation filtering."""
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=np.float64, copy=False)
    if values.size < 2:
        raise CRDataPreprocError(
            "Within-group cross-correlation filtering requires at least two observations "
            f"per variable. Feature order {feature_order} has only {values.size}."
        )
    if not np.isfinite(values).all():
        raise CRDataPreprocError(
            "Within-group cross-correlation filtering requires complete finite values. "
            "Enable missing-value handling before this step."
        )

    numeric = pd.Series(values)
    raw_variance = float(numeric.var(ddof=1))
    minimum = float(numeric.min())
    maximum = float(numeric.max())
    value_range = float(maximum - minimum)
    if not math.isfinite(raw_variance) or not math.isfinite(value_range) or value_range <= 0.0:
        raise CRDataPreprocError(
            "Range-normalized variance cannot be calculated for a feature with zero or "
            "non-finite range. The mandatory insufficient-distribution filter should have "
            "removed such a feature before cross-correlation filtering."
        )
    normalized_variance = float(raw_variance / (value_range * value_range))
    skewness = float(numeric.skew())
    excess_kurtosis = float(numeric.kurt())
    if not math.isfinite(skewness) or not math.isfinite(excess_kurtosis):
        raise CRDataPreprocError(
            "Normality classification produced a non-finite skewness or excess kurtosis."
        )
    approximately_normal = bool(
        abs(skewness) < NORMALITY_ABS_SKEWNESS_THRESHOLD
        and abs(excess_kurtosis) < NORMALITY_ABS_EXCESS_KURTOSIS_THRESHOLD
    )
    return {
        "feature_order": int(feature_order),
        "n_observations": int(values.size),
        "skewness": skewness,
        "excess_kurtosis": excess_kurtosis,
        "normality_classification": "approximately_normal" if approximately_normal else "non_normal",
        "approximately_normal": approximately_normal,
        "raw_sample_variance": raw_variance,
        "minimum": minimum,
        "maximum": maximum,
        "range": value_range,
        "range_normalized_sample_variance": normalized_variance,
        "final_status": "retained",
    }


def apply_within_group_cross_correlation_filter(
    frame: pd.DataFrame,
    uid_field: str,
    groups_variables: dict[str, Any],
    settings: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Greedily remove strongly cross-correlated variables within each predefined group.

    Pearson correlation is used only when both variables are approximately normal,
    based on |skewness| < 1 and |excess kurtosis| < 1. Spearman correlation is used
    otherwise. Pairs are processed by descending absolute correlation. When neither
    member was removed earlier, the feature with lower range-normalized sample variance
    is removed. Ties retain the earlier feature in the current feature order.
    """
    result = frame.copy()
    enabled = bool(settings.get("enabled"))
    method = settings.get("selection_method") if enabled else None
    threshold_raw = settings.get("correlation_threshold", DEFAULT_CORRELATION_THRESHOLD)
    threshold = (
        DEFAULT_CORRELATION_THRESHOLD
        if threshold_raw is None
        else float(threshold_raw)
    )

    report: dict[str, Any] = {
        "enabled": enabled,
        "selection_method": method,
        "selection_method_label": CORRELATION_SELECTION_METHOD_LABEL if enabled else None,
        "correlation_threshold": threshold,
        "threshold_rule": "absolute_correlation_strictly_greater_than_threshold",
        "normality_method": "distribution_shape",
        "normality_rule": (
            "approximately normal when absolute skewness < 1 and absolute Fisher excess kurtosis < 1"
        ),
        "normality_abs_skewness_threshold": NORMALITY_ABS_SKEWNESS_THRESHOLD,
        "normality_abs_excess_kurtosis_threshold": NORMALITY_ABS_EXCESS_KURTOSIS_THRESHOLD,
        "pearson_rule": "use Pearson r only when both variables are approximately normal",
        "spearman_rule": "use Spearman rho when either variable is non-normal",
        "variance_ddof": 1,
        "variance_definition": "sample_variance / squared_observed_range",
        "processing_order": "descending_absolute_correlation_then_feature_pair_order",
        "dropped_features": [],
        "n_dropped_features": 0,
        "groups": [],
    }
    if not enabled:
        return result, report

    if method != CORRELATION_SELECTION_METHOD:
        raise CRDataPreprocError(
            "Unsupported within-group correlation feature selection method."
        )
    if not 0.0 <= threshold <= 1.0:
        raise CRDataPreprocError("Correlation threshold must be between 0 and 1 inclusive.")

    feature_columns = [column for column in result.columns if column != uid_field]
    if not feature_columns:
        return result, report

    matrix = result[feature_columns].to_numpy(dtype=np.float64, copy=False)
    if not np.isfinite(matrix).all():
        raise CRDataPreprocError(
            "Within-group cross-correlation filtering requires complete finite values. "
            "Enable missing-value handling before this step."
        )

    feature_order = {name: index for index, name in enumerate(feature_columns)}
    statistics: dict[str, dict[str, Any]] = {
        name: _feature_distribution_statistics(result[name], feature_order[name])
        for name in feature_columns
    }

    removed_global: list[str] = []
    current_groups = _current_group_features(groups_variables, feature_columns)
    for group in current_groups:
        features = list(group["feature_names"])
        group_report: dict[str, Any] = {
            "group_position": int(group["group_position"]),
            "group_id": group["group_id"],
            "group_name": group["group_name"],
            "initial_feature_count": len(features),
            "initial_features": features,
            "n_pairwise_comparisons": 0,
            "n_pairs_above_threshold": 0,
            "variable_statistics": [],
            "pairwise_correlations": [],
            "removed_features": [],
            "retained_features": [],
            "final_feature_count": 0,
        }

        for feature in features:
            entry = {"variable_name": feature, **statistics[feature]}
            group_report["variable_statistics"].append(entry)

        if len(features) >= 2:
            group_frame = result[features].astype(float)
            pearson_matrix = group_frame.corr(method="pearson")
            spearman_matrix = group_frame.corr(method="spearman")
            pair_records: list[dict[str, Any]] = []
            pair_order = 0
            for first_index in range(len(features)):
                for second_index in range(first_index + 1, len(features)):
                    first = features[first_index]
                    second = features[second_index]
                    first_stats = statistics[first]
                    second_stats = statistics[second]
                    use_pearson = bool(
                        first_stats["approximately_normal"]
                        and second_stats["approximately_normal"]
                    )
                    correlation_method = "pearson_r" if use_pearson else "spearman_rho"
                    correlation = float(
                        pearson_matrix.loc[first, second]
                        if use_pearson
                        else spearman_matrix.loc[first, second]
                    )
                    if not math.isfinite(correlation):
                        raise CRDataPreprocError(
                            "An undefined within-group pairwise correlation was encountered for "
                            f"{first} and {second}."
                        )
                    # Numerical correlation implementations can exceed +/-1 by tiny floating error.
                    correlation = float(np.clip(correlation, -1.0, 1.0))
                    absolute = float(abs(correlation))
                    above = bool(absolute > threshold)
                    pair_records.append(
                        {
                            "pair_order": pair_order,
                            "variable_A": first,
                            "variable_B": second,
                            "feature_order_A": int(feature_order[first]),
                            "feature_order_B": int(feature_order[second]),
                            "normality_A": first_stats["normality_classification"],
                            "normality_B": second_stats["normality_classification"],
                            "correlation_method": correlation_method,
                            "correlation": correlation,
                            "absolute_correlation": absolute,
                            "threshold": threshold,
                            "above_threshold": above,
                            "raw_sample_variance_A": first_stats["raw_sample_variance"],
                            "raw_sample_variance_B": second_stats["raw_sample_variance"],
                            "range_normalized_sample_variance_A": first_stats["range_normalized_sample_variance"],
                            "range_normalized_sample_variance_B": second_stats["range_normalized_sample_variance"],
                            "processing_rank": None,
                            "processing_status": "pending" if above else "below_threshold",
                            "removed_variable": None,
                            "retained_variable": None,
                            "decision_reason": None,
                        }
                    )
                    pair_order += 1

            group_report["n_pairwise_comparisons"] = len(pair_records)
            eligible_indices = [
                index for index, item in enumerate(pair_records) if item["above_threshold"]
            ]
            eligible_indices.sort(
                key=lambda index: (
                    -float(pair_records[index]["absolute_correlation"]),
                    int(pair_records[index]["pair_order"]),
                )
            )
            group_report["n_pairs_above_threshold"] = len(eligible_indices)

            removed: set[str] = set()
            removed_ordered: list[str] = []
            for processing_rank, pair_index in enumerate(eligible_indices, start=1):
                item = pair_records[pair_index]
                item["processing_rank"] = processing_rank
                first = str(item["variable_A"])
                second = str(item["variable_B"])
                first_removed = first in removed
                second_removed = second in removed

                if first_removed or second_removed:
                    if first_removed and second_removed:
                        item["processing_status"] = "skipped_both_previously_removed"
                    elif first_removed:
                        item["processing_status"] = "skipped_A_previously_removed"
                    else:
                        item["processing_status"] = "skipped_B_previously_removed"
                    item["decision_reason"] = (
                        "At least one member of the pair had already been removed by a stronger correlation pair."
                    )
                    continue

                first_variance = float(
                    statistics[first]["range_normalized_sample_variance"]
                )
                second_variance = float(
                    statistics[second]["range_normalized_sample_variance"]
                )
                variance_tie = math.isclose(
                    first_variance,
                    second_variance,
                    rel_tol=1e-12,
                    abs_tol=1e-15,
                )
                if variance_tie:
                    if feature_order[first] <= feature_order[second]:
                        removed_variable = second
                        retained_variable = first
                    else:
                        removed_variable = first
                        retained_variable = second
                    item["processing_status"] = "removed_later_feature_variance_tie"
                    item["decision_reason"] = (
                        "Range-normalized variances were tied within numerical tolerance; "
                        "the later feature in feature order was removed."
                    )
                elif first_variance < second_variance:
                    removed_variable = first
                    retained_variable = second
                    item["processing_status"] = "removed_A_lower_normalized_variance"
                    item["decision_reason"] = (
                        "Variable A had the lower range-normalized sample variance."
                    )
                else:
                    removed_variable = second
                    retained_variable = first
                    item["processing_status"] = "removed_B_lower_normalized_variance"
                    item["decision_reason"] = (
                        "Variable B had the lower range-normalized sample variance."
                    )

                removed.add(removed_variable)
                removed_ordered.append(removed_variable)
                item["removed_variable"] = removed_variable
                item["retained_variable"] = retained_variable
                statistics[removed_variable]["final_status"] = "removed_cross_correlated"

            group_report["pairwise_correlations"] = pair_records
            group_report["removed_features"] = removed_ordered
            group_report["retained_features"] = [
                feature for feature in features if feature not in removed
            ]
        else:
            group_report["retained_features"] = features.copy()

        group_report["final_feature_count"] = len(group_report["retained_features"])
        removed_global.extend(group_report["removed_features"])
        # Reflect the final status in the per-group variable-statistics copy.
        for item in group_report["variable_statistics"]:
            item["final_status"] = statistics[item["variable_name"]]["final_status"]
        report["groups"].append(group_report)

    if removed_global:
        result = result.drop(columns=removed_global)
    report["dropped_features"] = removed_global
    report["n_dropped_features"] = len(removed_global)
    report["retained_features"] = [column for column in result.columns if column != uid_field]
    report["n_retained_features"] = len(report["retained_features"])
    return result, report

def apply_scaling(
    frame: pd.DataFrame,
    uid_field: str,
    settings: dict[str, Any],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    result = frame.copy()
    columns = [column for column in result.columns if column != uid_field]
    report: dict[str, Any] = {
        "enabled": bool(settings.get("enabled")),
        "method": settings.get("method") if settings.get("enabled") else None,
        "ddof": 1 if settings.get("enabled") else None,
    }
    if not settings.get("enabled") or not columns:
        return result, report

    means = result[columns].mean(axis=0, skipna=True)
    stds = result[columns].std(axis=0, skipna=True, ddof=1)
    invalid = [
        column
        for column in columns
        if pd.isna(stds[column]) or not np.isfinite(stds[column]) or float(stds[column]) == 0.0
    ]
    if invalid:
        preview = ", ".join(invalid[:10])
        suffix = "" if len(invalid) <= 10 else f" and {len(invalid) - 10} more"
        raise CRDataPreprocError(
            "Zero mean and unit variance standardization cannot be applied because insufficiently distributed "
            f"variables remain after the automatic distribution filter: {preview}{suffix}."
        )

    scaled = ((result[columns].astype(float) - means) / stds).astype(float)
    result = result.drop(columns=columns)
    for column in columns:
        result[column] = scaled[column].to_numpy()
    report["pre_scaling_mean"] = {column: float(means[column]) for column in columns}
    report["pre_scaling_std"] = {column: float(stds[column]) for column in columns}
    return result, report


def final_groups_lookup(
    groups_variables: dict[str, Any],
    retained_columns: set[str],
) -> tuple[dict[str, list[str]], list[dict[str, Any]]]:
    groups_payload = groups_variables.get("groups")
    if not isinstance(groups_payload, list):
        raise CRDataPreprocError("Group definitions are missing from groups_variables_setup.json.")

    groups: dict[str, list[str]] = {}
    detailed: list[dict[str, Any]] = []
    covered: set[str] = set()
    for group in groups_payload:
        if not isinstance(group, dict):
            continue
        name = str(group.get("name", "")).strip()
        group_id = str(group.get("group_id", "")).strip()
        variables = group.get("variables", [])
        if not name or not isinstance(variables, list):
            continue
        retained = [
            str(item.get("name"))
            for item in variables
            if isinstance(item, dict) and str(item.get("name")) in retained_columns
        ]
        if not retained:
            continue
        overlap = covered.intersection(retained)
        if overlap:
            raise CRDataPreprocError(
                f"Variables occur in more than one retained group: {', '.join(sorted(overlap))}"
            )
        covered.update(retained)
        groups[name] = retained
        detailed.append(
            {
                "group_id": group_id,
                "name": name,
                "key_code": group.get("key_code"),
                "key_codes": group.get("key_codes", []),
                "variables": retained,
                "n_variables": len(retained),
            }
        )

    missing = retained_columns.difference(covered)
    if missing:
        preview = ", ".join(sorted(missing)[:10])
        suffix = "" if len(missing) <= 10 else f" and {len(missing) - 10} more"
        raise CRDataPreprocError(
            f"Retained clustering variables are not represented by the final group lookup: {preview}{suffix}."
        )
    return groups, detailed


def validate_final_matrix(
    frame: pd.DataFrame,
    uid_field: str,
    groups: dict[str, list[str]],
    scaling_enabled: bool,
) -> dict[str, Any]:
    if uid_field not in frame.columns:
        raise CRDataPreprocError(f"Final clustering matrix is missing UID field {uid_field}.")
    if frame[uid_field].isna().any():
        raise CRDataPreprocError("Final clustering matrix contains missing UIDs.")
    if frame[uid_field].duplicated().any():
        raise CRDataPreprocError("Final clustering matrix contains duplicate UIDs.")

    feature_columns = [column for column in frame.columns if column != uid_field]
    if not feature_columns:
        raise CRDataPreprocError("No clustering variables remain after preprocessing.")

    non_numeric = [column for column in feature_columns if not pd.api.types.is_numeric_dtype(frame[column])]
    if non_numeric:
        raise CRDataPreprocError(
            "Final clustering variables must be numeric: " + ", ".join(non_numeric[:10])
        )

    grouped = [variable for values in groups.values() for variable in values]
    if len(grouped) != len(set(grouped)):
        raise CRDataPreprocError("The final variable group lookup is overlapping.")
    if set(grouped) != set(feature_columns):
        raise CRDataPreprocError("The final Parquet variables and group lookup do not match exactly.")

    missing_cells = int(frame[feature_columns].isna().sum().sum())
    infinite_cells = int(np.isinf(frame[feature_columns].to_numpy(dtype=float, copy=False)).sum())
    report: dict[str, Any] = {
        "n_observations": len(frame),
        "n_features": len(feature_columns),
        "n_groups": len(groups),
        "missing_cells": missing_cells,
        "infinite_cells": infinite_cells,
        "uid_unique": True,
        "group_coverage_exact": True,
        "groups_non_overlapping": True,
    }

    if scaling_enabled and missing_cells == 0 and infinite_cells == 0:
        means = frame[feature_columns].mean(axis=0)
        stds = frame[feature_columns].std(axis=0, ddof=1)
        max_abs_mean = float(means.abs().max())
        max_abs_std_error = float((stds - 1.0).abs().max())
        report["scaling_check"] = {
            "max_absolute_mean": max_abs_mean,
            "max_absolute_unit_std_error": max_abs_std_error,
            "passed": bool(max_abs_mean < 1e-8 and max_abs_std_error < 1e-8),
        }
    return report


def _data_loader_version(manifest: dict[str, Any]) -> str | None:
    source = manifest.get("source", {})
    if isinstance(source, dict):
        value = source.get("data_loader_version")
        if isinstance(value, str) and value.strip():
            return value.strip()
    value = manifest.get("data_loader_version")
    return value.strip() if isinstance(value, str) and value.strip() else None


def execute_preprocessing(
    project_dir: Path,
    config: dict[str, Any],
    groups_variables_path: Path,
    groups_variables: dict[str, Any],
    manifest_path: Path,
    manifest: dict[str, Any],
    settings: dict[str, Any],
    progress: Callable[[str], None] | None = None,
) -> tuple[Path, Path, Path, dict[str, Any]]:
    started_at = utc_now_iso()
    uid_field = str(groups_variables.get("uid_field", "LMB0A_IDcu")).strip() or "LMB0A_IDcu"
    records = assigned_variable_records(groups_variables)

    if progress:
        progress("Reading ARData metadata")
    data_files_path, data_files = locate_data_files_metadata(project_dir, groups_variables)
    uid_frame = resolve_uid_frame(uid_field, data_files, manifest, records)

    if progress:
        progress("Building the selected clustering feature matrix")
    materialized, provenance = materialize_selected_features(
        uid_frame=uid_frame,
        uid_field=uid_field,
        records=records,
        data_files=data_files,
        manifest=manifest,
        progress=progress,
    )

    initial_features = [column for column in materialized.columns if column != uid_field]

    if progress:
        progress("Handling non numerical variables")
    after_non_numerical, non_numerical_report = apply_non_numerical_variables(
        materialized, uid_field, settings["non_numerical_variables"]
    )

    remaining_non_numerical = [
        column
        for column in after_non_numerical.columns
        if column != uid_field and not pd.api.types.is_numeric_dtype(after_non_numerical[column])
    ]
    if remaining_non_numerical:
        preview = ", ".join(remaining_non_numerical[:10])
        suffix = "" if len(remaining_non_numerical) <= 10 else f" and {len(remaining_non_numerical) - 10} more"
        raise CRDataPreprocError(
            "Non numerical variables remain in the clustering matrix: "
            f"{preview}{suffix}. Enable Non numerical variables handling with Delete before continuing."
        )

    numeric = prepare_numeric_features(after_non_numerical, uid_field)

    if progress:
        progress("Applying missing value handling")
    after_missing, missing_report = apply_missing_values(
        numeric, uid_field, settings["missing_values"]
    )

    if progress:
        progress("Excluding insufficiently distributed variables")
    after_distribution_pre, distribution_pre_report = apply_insufficient_distribution_filter(
        after_missing,
        uid_field,
        dominance_threshold=INSUFFICIENT_DISTRIBUTION_THRESHOLD,
        stage="before_outlier_handling",
    )

    if progress:
        progress("Applying outlier handling")
    after_outliers, outlier_report = apply_outliers(
        after_distribution_pre, uid_field, settings["outliers"]
    )

    if progress:
        progress("Rechecking variable distribution after outlier handling")
    after_distribution_post, distribution_post_report = apply_insufficient_distribution_filter(
        after_outliers,
        uid_field,
        dominance_threshold=INSUFFICIENT_DISTRIBUTION_THRESHOLD,
        stage="after_outlier_handling",
    )

    if progress:
        progress("Filtering strongly cross-correlated variables within groups")
    after_correlation, correlation_report = apply_within_group_cross_correlation_filter(
        after_distribution_post,
        uid_field,
        groups_variables,
        settings.get(
            "within_group_cross_correlation",
            {
                "enabled": False,
                "selection_method": None,
                "correlation_threshold": DEFAULT_CORRELATION_THRESHOLD,
            },
        ),
    )

    if progress:
        progress("Applying data scaling")
    final_frame, scaling_report = apply_scaling(
        after_correlation, uid_field, settings["data_scaling"]
    )

    retained_columns = {column for column in final_frame.columns if column != uid_field}
    final_groups, detailed_groups = final_groups_lookup(groups_variables, retained_columns)
    validation = validate_final_matrix(
        final_frame,
        uid_field,
        final_groups,
        bool(settings["data_scaling"].get("enabled")),
    )

    output_dir = get_clustering_ready_directory(project_dir, config)
    parquet_path = output_dir / FINAL_PARQUET_NAME
    groups_path = output_dir / FINAL_GROUPS_NAME
    log_path = get_logs_directory(project_dir, config) / OUTPUT_FILE_NAME

    dropped_non_numerical = set(non_numerical_report.get("dropped_features", []))
    dropped_missing = set(missing_report.get("dropped_features", []))
    dropped_insufficient_distribution_pre = set(distribution_pre_report.get("dropped_features", []))
    dropped_outliers = set(outlier_report.get("dropped_features", []))
    dropped_insufficient_distribution_post = set(distribution_post_report.get("dropped_features", []))
    dropped_insufficient_distribution = (
        dropped_insufficient_distribution_pre.union(dropped_insufficient_distribution_post)
    )
    dropped_cross_correlated = set(correlation_report.get("dropped_features", []))
    dropped_all = (
        dropped_non_numerical
        .union(dropped_missing)
        .union(dropped_insufficient_distribution)
        .union(dropped_outliers)
        .union(dropped_cross_correlated)
    )

    lookup_payload = {
        "schema_version": "1.0",
        "structure_type": "clustering_ready_variable_groups",
        "module": MODULE_NAME,
        "created_at": utc_now_iso(),
        "uid_field": uid_field,
        "data_loader_version": _data_loader_version(manifest),
        "clustering_version": manifest.get("version"),
        "groups": final_groups,
        "groups_detailed": detailed_groups,
        "n_groups": len(final_groups),
        "n_variables": len(retained_columns),
        "source_group_variables_setup": str(groups_variables_path.resolve()),
        "preprocessing_log": str(log_path.resolve()),
    }

    execution_report = {
        "schema_version": SCHEMA_VERSION,
        "module": MODULE_NAME,
        "stage": "clustering_ready_preprocessing_execution",
        "started_at": started_at,
        "completed_at": utc_now_iso(),
        "project_dir": str(project_dir.resolve()),
        "groups_variables_setup_path": str(groups_variables_path.resolve()),
        "data_files_metadata_path": str(data_files_path.resolve()),
        "uid_field": uid_field,
        "preprocessing": settings,
        "feature_counts": {
            "assigned_before_materialization": len(records),
            "materialized": len(initial_features),
            "retained_final": len(retained_columns),
            "dropped_non_numerical": len(dropped_non_numerical),
            "dropped_missing": len(dropped_missing),
            "dropped_insufficiently_distributed": len(dropped_insufficient_distribution),
            "dropped_outliers": len(dropped_outliers),
            "dropped_cross_correlated": len(dropped_cross_correlated),
        },
        "non_numerical_variables_report": non_numerical_report,
        "missing_values_report": missing_report,
        "insufficiently_distributed_variables_report": {
            "automatic": True,
            "dominance_threshold": INSUFFICIENT_DISTRIBUTION_THRESHOLD,
            "before_outlier_handling": distribution_pre_report,
            "after_outlier_handling": distribution_post_report,
            "dropped_features": sorted(dropped_insufficient_distribution),
            "n_dropped_features": len(dropped_insufficient_distribution),
        },
        "outliers_report": outlier_report,
        "within_group_cross_correlation_report": correlation_report,
        "scaling_report": scaling_report,
        "dropped_features": sorted(dropped_all),
        "retained_features": [column for column in final_frame.columns if column != uid_field],
        "feature_provenance": {
            name: provenance[name]
            for name in final_frame.columns
            if name != uid_field and name in provenance
        },
        "validation": validation,
        "outputs": {
            "clustering_data": str(parquet_path.resolve()),
            "variable_groups": str(groups_path.resolve()),
        },
        "execution_status": "completed",
    }

    if progress:
        progress("Saving clustering ready data")
    write_parquet_atomic(parquet_path, final_frame)
    write_json_atomic(groups_path, lookup_payload)
    write_json_atomic(log_path, execution_report)

    generation = manifest.setdefault("clustering_ready_generation", {})
    generation["preprocessing_setup"] = {
        "status": "completed",
        "path": log_path.relative_to(project_dir).as_posix(),
        "enabled_steps": [
            key for key, value in settings.items() if bool(value.get("enabled"))
        ],
        "disabled_steps": [
            key for key, value in settings.items() if not bool(value.get("enabled"))
        ],
        "updated_at": utc_now_iso(),
    }
    generation["clustering_ready_data"] = {
        "status": "generated",
        "parquet_path": parquet_path.relative_to(project_dir).as_posix(),
        "variable_groups_path": groups_path.relative_to(project_dir).as_posix(),
        "n_observations": len(final_frame),
        "n_variables": len(retained_columns),
        "n_groups": len(final_groups),
        "updated_at": utc_now_iso(),
    }
    manifest["status"] = "clustering_ready_generated"
    manifest["updated_at"] = utc_now_iso()
    write_json_atomic(manifest_path, manifest)

    return parquet_path, groups_path, log_path, execution_report


class SwitchablePanel(ttk.LabelFrame):
    """A LabelFrame whose title is also an enable or disable checkbox."""

    def __init__(
        self,
        master,
        title: str,
        enabled_var: tk.BooleanVar,
        toggle_callback,
        *args,
        **kwargs,
    ) -> None:
        super().__init__(master, *args, **kwargs)
        self.title_check = ttk.Checkbutton(
            self,
            text=title,
            variable=enabled_var,
            command=toggle_callback,
        )
        self.configure(labelwidget=self.title_check)


class CRDataPreprocApp(tk.Tk):
    """GUI for configuring and executing clustering ready preprocessing."""

    def __init__(
        self,
        project_dir: Path,
        config_path: Path,
        config: dict[str, Any],
        groups_variables_path: Path,
        groups_variables: dict[str, Any],
        manifest_path: Path,
        manifest: dict[str, Any],
    ) -> None:
        super().__init__()
        self.project_dir = project_dir
        self.config_path = config_path
        self.config = config
        self.groups_variables_path = groups_variables_path
        self.groups_variables = groups_variables
        self.manifest_path = manifest_path
        self.manifest = manifest

        validation = groups_variables.get("validation", {})
        self.n_variables = int(validation.get("n_variables", 0) or 0)
        self.n_assigned = int(validation.get("n_assigned", 0) or 0)
        self.n_unassigned = int(validation.get("n_unassigned", 0) or 0)

        self.non_numerical_enabled = tk.BooleanVar(value=True)
        self.missing_enabled = tk.BooleanVar(value=True)
        self.outliers_enabled = tk.BooleanVar(value=True)
        self.correlation_enabled = tk.BooleanVar(value=True)
        self.scaling_enabled = tk.BooleanVar(value=True)

        self.non_numerical_method = tk.StringVar(value="delete")
        self.missing_method = tk.StringVar(value="deletion")
        self.inference_method = tk.StringVar(value="zero_inflation")
        self.outlier_method = tk.StringVar(value="z_index")
        self.outlier_outcome = tk.StringVar(value="flatten")
        self.correlation_selection_method = tk.StringVar(value=CORRELATION_SELECTION_METHOD_LABEL)
        self.correlation_threshold = tk.StringVar(value=f"{DEFAULT_CORRELATION_THRESHOLD:.2f}")

        self.iqr_multiplier = tk.StringVar(value="1.5")
        self.lower_percentile = tk.StringVar(value="1.0")
        self.upper_percentile = tk.StringVar(value="99.0")

        self.status_var = tk.StringVar(value="Configure preprocessing steps")
        self.processing = False

        self.non_numerical_body: ttk.Frame | None = None
        self.non_numerical_dynamic: ttk.Frame | None = None
        self.missing_body: ttk.Frame | None = None
        self.missing_dynamic: ttk.Frame | None = None
        self.outliers_body: ttk.Frame | None = None
        self.outliers_dynamic: ttk.Frame | None = None
        self.correlation_body: ttk.Frame | None = None
        self.correlation_method_combo: ttk.Combobox | None = None
        self.scaling_body: ttk.Frame | None = None
        self.confirm_button: ttk.Button | None = None
        self.progress_bar: ttk.Progressbar | None = None

        self.title("CLIMA CARE WP2 | Clustering Ready Data Preprocessing")
        self.geometry("940x980")
        self.minsize(840, 820)
        self._build_gui()
        self._refresh_non_numerical_panel()
        self._refresh_missing_panel()
        self._refresh_outliers_panel()
        self._refresh_correlation_panel()
        self._refresh_scaling_panel()
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_gui(self) -> None:
        outer = ttk.Frame(self, padding=18)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)

        ttk.Label(
            outer,
            text="Clustering ready data preprocessing",
            font=("TkDefaultFont", 14, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 6))

        ttk.Label(
            outer,
            text=(
                "Configure and execute the preprocessing operations used to generate the final clustering ready matrix. "
                "Only variables assigned to confirmed groups are materialized. Each preprocessing block can be enabled or disabled independently. "
                "A mandatory quality filter automatically excludes insufficiently distributed variables when more than 90 percent of finite observations share the same value. "
                "The optional within-group correlation filter removes strongly redundant variables before scaling."
            ),
            wraplength=870,
            justify="left",
        ).grid(row=1, column=0, sticky="w", pady=(0, 10))

        ttk.Label(
            outer,
            text=(
                f"Current variable setup: {self.n_variables} candidate features, "
                f"{self.n_assigned} assigned to groups, {self.n_unassigned} unassigned and excluded."
            ),
        ).grid(row=2, column=0, sticky="w", pady=(0, 14))

        self._build_non_numerical_panel(outer, 3)
        self._build_missing_panel(outer, 4)
        self._build_outliers_panel(outer, 5)
        self._build_correlation_panel(outer, 6)
        self._build_scaling_panel(outer, 7)

        footer = ttk.Frame(outer)
        footer.grid(row=8, column=0, sticky="ew", pady=(18, 0))
        footer.columnconfigure(0, weight=1)

        ttk.Label(footer, textvariable=self.status_var).grid(
            row=0, column=0, sticky="w", padx=(0, 12)
        )
        ttk.Button(
            footer,
            text="Back to variable selection",
            command=self._back_to_variable_selection,
        ).grid(row=0, column=1, sticky="e", padx=(0, 12), ipadx=8, ipady=5)
        self.progress_bar = ttk.Progressbar(footer, mode="indeterminate", length=160)
        self.progress_bar.grid(row=0, column=2, sticky="e", padx=(0, 12))
        self.confirm_button = ttk.Button(
            footer,
            text="Run preprocessing and generate data",
            command=self._confirm,
        )
        self.confirm_button.grid(row=0, column=3, sticky="e", ipadx=12, ipady=5)

    def _build_non_numerical_panel(self, parent: ttk.Frame, row: int) -> None:
        panel = SwitchablePanel(
            parent,
            title="Non numerical variables",
            enabled_var=self.non_numerical_enabled,
            toggle_callback=self._refresh_non_numerical_panel,
            padding=12,
        )
        panel.grid(row=row, column=0, sticky="ew", pady=(0, 12))
        panel.columnconfigure(0, weight=1)

        body = ttk.Frame(panel)
        body.grid(row=0, column=0, sticky="ew")
        body.columnconfigure(1, weight=1)
        self.non_numerical_body = body

        ttk.Label(body, text="Method").grid(row=0, column=0, sticky="nw", padx=(0, 18), pady=3)
        method_frame = ttk.Frame(body)
        method_frame.grid(row=0, column=1, sticky="w")
        ttk.Radiobutton(
            method_frame,
            text="Delete",
            variable=self.non_numerical_method,
            value="delete",
            command=self._refresh_non_numerical_dynamic,
        ).grid(row=0, column=0, sticky="w", padx=(0, 18))
        ttk.Radiobutton(
            method_frame,
            text="Dummy transform, not implemented",
            variable=self.non_numerical_method,
            value="dummy_transform",
            state="disabled",
        ).grid(row=0, column=1, sticky="w")

        self.non_numerical_dynamic = ttk.Frame(body)
        self.non_numerical_dynamic.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.non_numerical_dynamic.columnconfigure(0, weight=1)

    def _build_missing_panel(self, parent: ttk.Frame, row: int) -> None:
        panel = SwitchablePanel(
            parent,
            title="Missing values handling",
            enabled_var=self.missing_enabled,
            toggle_callback=self._refresh_missing_panel,
            padding=12,
        )
        panel.grid(row=row, column=0, sticky="ew", pady=(0, 12))
        panel.columnconfigure(0, weight=1)

        body = ttk.Frame(panel)
        body.grid(row=0, column=0, sticky="ew")
        body.columnconfigure(1, weight=1)
        self.missing_body = body

        ttk.Label(body, text="Method").grid(row=0, column=0, sticky="nw", padx=(0, 18), pady=3)
        method_frame = ttk.Frame(body)
        method_frame.grid(row=0, column=1, sticky="w")
        ttk.Radiobutton(
            method_frame,
            text="I. Deletion",
            variable=self.missing_method,
            value="deletion",
            command=self._refresh_missing_dynamic,
        ).grid(row=0, column=0, sticky="w", padx=(0, 18))
        ttk.Radiobutton(
            method_frame,
            text="II. Inference",
            variable=self.missing_method,
            value="inference",
            command=self._refresh_missing_dynamic,
        ).grid(row=0, column=1, sticky="w")

        self.missing_dynamic = ttk.Frame(body)
        self.missing_dynamic.grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.missing_dynamic.columnconfigure(0, weight=1)

    def _build_outliers_panel(self, parent: ttk.Frame, row: int) -> None:
        panel = SwitchablePanel(
            parent,
            title="Outliers handling",
            enabled_var=self.outliers_enabled,
            toggle_callback=self._refresh_outliers_panel,
            padding=12,
        )
        panel.grid(row=row, column=0, sticky="ew", pady=(0, 12))
        panel.columnconfigure(0, weight=1)

        body = ttk.Frame(panel)
        body.grid(row=0, column=0, sticky="ew")
        body.columnconfigure(1, weight=1)
        self.outliers_body = body

        ttk.Label(body, text="Detection method").grid(row=0, column=0, sticky="nw", padx=(0, 18), pady=3)
        method_frame = ttk.Frame(body)
        method_frame.grid(row=0, column=1, sticky="w")
        ttk.Radiobutton(
            method_frame,
            text="Z-index, non-parametric IQR",
            variable=self.outlier_method,
            value="z_index",
            command=self._refresh_outliers_dynamic,
        ).grid(row=0, column=0, sticky="w", padx=(0, 18))
        ttk.Radiobutton(
            method_frame,
            text="Percentile-based",
            variable=self.outlier_method,
            value="percentile",
            command=self._refresh_outliers_dynamic,
        ).grid(row=0, column=1, sticky="w")

        ttk.Label(body, text="Outcome").grid(row=1, column=0, sticky="nw", padx=(0, 18), pady=(10, 3))
        outcome_frame = ttk.Frame(body)
        outcome_frame.grid(row=1, column=1, sticky="w", pady=(10, 3))
        ttk.Radiobutton(
            outcome_frame,
            text="Delete",
            variable=self.outlier_outcome,
            value="delete",
            command=self._refresh_outliers_dynamic,
        ).grid(row=0, column=0, sticky="w", padx=(0, 18))
        ttk.Radiobutton(
            outcome_frame,
            text="Flatten",
            variable=self.outlier_outcome,
            value="flatten",
            command=self._refresh_outliers_dynamic,
        ).grid(row=0, column=1, sticky="w")

        self.outliers_dynamic = ttk.Frame(body)
        self.outliers_dynamic.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        self.outliers_dynamic.columnconfigure(0, weight=1)

    def _build_correlation_panel(self, parent: ttk.Frame, row: int) -> None:
        panel = SwitchablePanel(
            parent,
            title="Within-group cross-correlation filtering",
            enabled_var=self.correlation_enabled,
            toggle_callback=self._refresh_correlation_panel,
            padding=12,
        )
        panel.grid(row=row, column=0, sticky="ew", pady=(0, 12))
        panel.columnconfigure(0, weight=1)

        body = ttk.Frame(panel)
        body.grid(row=0, column=0, sticky="ew")
        body.columnconfigure(1, weight=1)
        self.correlation_body = body

        ttk.Label(body, text="Selection criterion").grid(
            row=0, column=0, sticky="w", padx=(0, 18), pady=3
        )
        self.correlation_method_combo = ttk.Combobox(
            body,
            textvariable=self.correlation_selection_method,
            values=[CORRELATION_SELECTION_METHOD_LABEL],
            state="readonly",
            width=34,
        )
        self.correlation_method_combo.grid(row=0, column=1, sticky="w", pady=3)
        self.correlation_method_combo.set(CORRELATION_SELECTION_METHOD_LABEL)

        ttk.Label(body, text="Correlation threshold, absolute R").grid(
            row=1, column=0, sticky="w", padx=(0, 18), pady=3
        )
        ttk.Entry(body, textvariable=self.correlation_threshold, width=12).grid(
            row=1, column=1, sticky="w", pady=3
        )
        ttk.Label(
            body,
            text=(
                "Pairs are evaluated separately within each group. Pearson r is used when both "
                "variables are approximately normal, based on |skewness| < 1 and |excess kurtosis| < 1; "
                "Spearman rho is used otherwise. Pairs with |R| strictly above the threshold are processed "
                "from strongest to weakest. The lower range-normalized variance variable is removed."
            ),
            wraplength=820,
            justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(8, 0))

    def _build_scaling_panel(self, parent: ttk.Frame, row: int) -> None:
        panel = SwitchablePanel(
            parent,
            title="Data scaling",
            enabled_var=self.scaling_enabled,
            toggle_callback=self._refresh_scaling_panel,
            padding=12,
        )
        panel.grid(row=row, column=0, sticky="ew", pady=(0, 12))
        panel.columnconfigure(0, weight=1)
        body = ttk.Frame(panel)
        body.grid(row=0, column=0, sticky="ew")
        self.scaling_body = body
        ttk.Radiobutton(
            body,
            text="Standardize each variable to zero mean and unit variance",
            value="standardize_zero_mean_unit_variance",
            variable=tk.StringVar(value="standardize_zero_mean_unit_variance"),
            state="disabled",
        ).grid(row=0, column=0, sticky="w")
        ttk.Label(
            body,
            text="The standard deviation uses ddof = 1, consistent with sample standardization.",
        ).grid(row=1, column=0, sticky="w", pady=(6, 0))

    @staticmethod
    def _clear_frame(frame: ttk.Frame | None) -> None:
        if frame is None:
            return
        for child in frame.winfo_children():
            child.destroy()

    @staticmethod
    def _set_children_enabled(widget: tk.Misc, enabled: bool) -> None:
        for child in widget.winfo_children():
            try:
                if isinstance(child, (ttk.Entry, ttk.Radiobutton, ttk.Checkbutton, ttk.Combobox, ttk.Button)):
                    child.configure(state="normal" if enabled else "disabled")
            except tk.TclError:
                pass
            CRDataPreprocApp._set_children_enabled(child, enabled)

    def _refresh_non_numerical_panel(self) -> None:
        if self.non_numerical_body is None:
            return
        self._set_children_enabled(self.non_numerical_body, self.non_numerical_enabled.get())
        # Dummy transform is intentionally unavailable even while the panel is enabled.
        for child in self.non_numerical_body.winfo_children():
            if isinstance(child, ttk.Frame):
                for grandchild in child.winfo_children():
                    if isinstance(grandchild, ttk.Radiobutton) and "Dummy transform" in str(grandchild.cget("text")):
                        grandchild.configure(state="disabled")
        self._refresh_non_numerical_dynamic()

    def _refresh_non_numerical_dynamic(self) -> None:
        if self.non_numerical_dynamic is None:
            return
        self._clear_frame(self.non_numerical_dynamic)
        if not self.non_numerical_enabled.get():
            ttk.Label(
                self.non_numerical_dynamic,
                text="Non numerical variable handling is disabled.",
            ).grid(row=0, column=0, sticky="w")
            return
        ttk.Label(
            self.non_numerical_dynamic,
            text=(
                "Delete removes every feature automatically detected as non numerical before missing value, outlier, and scaling operations. "
                "Dummy transformation is reserved for a later implementation."
            ),
            wraplength=820,
            justify="left",
        ).grid(row=0, column=0, sticky="w")

    def _refresh_missing_panel(self) -> None:
        if self.missing_body is None:
            return
        self._set_children_enabled(self.missing_body, self.missing_enabled.get())
        self._refresh_missing_dynamic()

    def _refresh_missing_dynamic(self) -> None:
        if self.missing_dynamic is None:
            return
        self._clear_frame(self.missing_dynamic)
        if not self.missing_enabled.get():
            ttk.Label(self.missing_dynamic, text="Missing values handling is disabled.").grid(row=0, column=0, sticky="w")
            return

        if self.missing_method.get() == "deletion":
            ttk.Label(
                self.missing_dynamic,
                text="Delete every feature containing at least one missing or non-finite value.",
                wraplength=820,
                justify="left",
            ).grid(row=0, column=0, sticky="w")
            return

        ttk.Label(self.missing_dynamic, text="Inference option").grid(row=0, column=0, sticky="w", padx=(0, 16), pady=3)
        options = ttk.Frame(self.missing_dynamic)
        options.grid(row=0, column=1, sticky="w")
        ttk.Radiobutton(
            options,
            text="Zero inflation",
            variable=self.inference_method,
            value="zero_inflation",
        ).grid(row=0, column=0, sticky="w", padx=(0, 18))
        ttk.Radiobutton(
            options,
            text="Median",
            variable=self.inference_method,
            value="median",
        ).grid(row=0, column=1, sticky="w")
        ttk.Label(
            self.missing_dynamic,
            text=(
                "Zero inflation assigns 0 to each missing value. Median assigns the median of the same variable across all observations."
            ),
            wraplength=820,
            justify="left",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(8, 0))

    def _refresh_outliers_panel(self) -> None:
        if self.outliers_body is None:
            return
        self._set_children_enabled(self.outliers_body, self.outliers_enabled.get())
        self._refresh_outliers_dynamic()

    def _refresh_outliers_dynamic(self) -> None:
        if self.outliers_dynamic is None:
            return
        self._clear_frame(self.outliers_dynamic)
        if not self.outliers_enabled.get():
            ttk.Label(self.outliers_dynamic, text="Outliers handling is disabled.").grid(row=0, column=0, sticky="w")
            return

        if self.outlier_method.get() == "z_index":
            ttk.Label(self.outliers_dynamic, text="IQR multiplier").grid(row=0, column=0, sticky="w", padx=(0, 12), pady=3)
            ttk.Entry(self.outliers_dynamic, textvariable=self.iqr_multiplier, width=12).grid(row=0, column=1, sticky="w", pady=3)
            ttk.Label(
                self.outliers_dynamic,
                text="Thresholds are Q1 minus multiplier times IQR and Q3 plus multiplier times IQR.",
            ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(3, 8))
        else:
            ttk.Label(self.outliers_dynamic, text="Lower percentile").grid(row=0, column=0, sticky="w", padx=(0, 12), pady=3)
            ttk.Entry(self.outliers_dynamic, textvariable=self.lower_percentile, width=12).grid(row=0, column=1, sticky="w", pady=3)
            ttk.Label(self.outliers_dynamic, text="Upper percentile").grid(row=1, column=0, sticky="w", padx=(0, 12), pady=3)
            ttk.Entry(self.outliers_dynamic, textvariable=self.upper_percentile, width=12).grid(row=1, column=1, sticky="w", pady=3)

        if self.outlier_outcome.get() == "delete":
            outcome_text = "Delete every feature containing at least one value outside the applicable thresholds."
        else:
            outcome_text = "Flatten values below the lower threshold to that threshold and values above the upper threshold to that threshold."
        ttk.Label(
            self.outliers_dynamic,
            text=outcome_text,
            wraplength=820,
            justify="left",
        ).grid(row=3, column=0, columnspan=2, sticky="w", pady=(8, 0))

    def _refresh_correlation_panel(self) -> None:
        if self.correlation_body is None:
            return
        enabled = self.correlation_enabled.get()
        self._set_children_enabled(self.correlation_body, enabled)
        if self.correlation_method_combo is not None:
            self.correlation_method_combo.configure(state="readonly" if enabled else "disabled")

    def _refresh_scaling_panel(self) -> None:
        if self.scaling_body is None:
            return
        # The method itself is fixed, only the panel enable state is user controlled.
        for child in self.scaling_body.winfo_children():
            if isinstance(child, ttk.Label):
                child.configure(state="normal" if self.scaling_enabled.get() else "disabled")

    def _validated_settings(self) -> dict[str, Any]:
        non_numerical: dict[str, Any] = {
            "enabled": self.non_numerical_enabled.get(),
            "method": self.non_numerical_method.get() if self.non_numerical_enabled.get() else None,
        }
        if self.non_numerical_enabled.get():
            if self.non_numerical_method.get() == "delete":
                non_numerical["detection"] = "pandas_non_numeric_dtype"
            elif self.non_numerical_method.get() == "dummy_transform":
                raise CRDataPreprocError("Dummy transform for non numerical variables is not implemented yet.")
            else:
                raise CRDataPreprocError("Select a non numerical variable handling method.")

        missing: dict[str, Any] = {
            "enabled": self.missing_enabled.get(),
            "method": self.missing_method.get() if self.missing_enabled.get() else None,
        }
        if self.missing_enabled.get():
            if self.missing_method.get() == "deletion":
                missing["deletion_scope"] = "feature_any_missing"
            elif self.missing_method.get() == "inference":
                method = self.inference_method.get()
                if method not in {"zero_inflation", "median"}:
                    raise CRDataPreprocError("Select a missing value inference option.")
                missing["inference_method"] = method
            else:
                raise CRDataPreprocError("Select a missing values handling method.")

        outliers: dict[str, Any] = {
            "enabled": self.outliers_enabled.get(),
            "method": self.outlier_method.get() if self.outliers_enabled.get() else None,
            "outcome": self.outlier_outcome.get() if self.outliers_enabled.get() else None,
        }
        if self.outliers_enabled.get():
            if self.outlier_method.get() == "z_index":
                multiplier = parse_float(self.iqr_multiplier.get().strip(), "IQR multiplier")
                if multiplier <= 0:
                    raise CRDataPreprocError("IQR multiplier must be greater than zero.")
                outliers["iqr_multiplier"] = multiplier
                outliers["implementation"] = "non_parametric_iqr_fences"
            elif self.outlier_method.get() == "percentile":
                lower = parse_float(self.lower_percentile.get().strip(), "Lower percentile")
                upper = parse_float(self.upper_percentile.get().strip(), "Upper percentile")
                if not 0 <= lower < upper <= 100:
                    raise CRDataPreprocError("Percentiles must satisfy 0 <= lower < upper <= 100.")
                outliers["lower_percentile"] = lower
                outliers["upper_percentile"] = upper
            else:
                raise CRDataPreprocError("Select an outlier detection method.")
            if self.outlier_outcome.get() not in {"delete", "flatten"}:
                raise CRDataPreprocError("Select an outlier handling outcome.")

        correlation_enabled = self.correlation_enabled.get()
        correlation_threshold = (
            parse_float(self.correlation_threshold.get().strip(), "Correlation threshold")
            if correlation_enabled
            else DEFAULT_CORRELATION_THRESHOLD
        )
        correlation_filter: dict[str, Any] = {
            "enabled": correlation_enabled,
            "selection_method": CORRELATION_SELECTION_METHOD if correlation_enabled else None,
            "selection_method_label": (
                self.correlation_selection_method.get() if correlation_enabled else None
            ),
            "correlation_threshold": correlation_threshold,
            "normality_method": "distribution_shape",
            "normality_abs_skewness_threshold": NORMALITY_ABS_SKEWNESS_THRESHOLD,
            "normality_abs_excess_kurtosis_threshold": NORMALITY_ABS_EXCESS_KURTOSIS_THRESHOLD,
            "variance_ddof": 1,
        }
        if correlation_enabled:
            if self.correlation_selection_method.get() != CORRELATION_SELECTION_METHOD_LABEL:
                raise CRDataPreprocError(
                    "Select a valid within-group cross-correlation feature selection method."
                )
            if not 0.0 <= correlation_threshold <= 1.0:
                raise CRDataPreprocError(
                    "Correlation threshold must be between 0 and 1 inclusive."
                )

        scaling = {
            "enabled": self.scaling_enabled.get(),
            "method": "standardize_zero_mean_unit_variance" if self.scaling_enabled.get() else None,
            "ddof": 1 if self.scaling_enabled.get() else None,
        }
        return {
            "non_numerical_variables": non_numerical,
            "missing_values": missing,
            "outliers": outliers,
            "within_group_cross_correlation": correlation_filter,
            "data_scaling": scaling,
        }

    def _disabled_steps(self) -> list[str]:
        disabled: list[str] = []
        if not self.non_numerical_enabled.get():
            disabled.append("Non numerical variables")
        if not self.missing_enabled.get():
            disabled.append("Missing values handling")
        if not self.outliers_enabled.get():
            disabled.append("Outliers handling")
        if not self.correlation_enabled.get():
            disabled.append("Within-group cross-correlation filtering")
        if not self.scaling_enabled.get():
            disabled.append("Data scaling")
        return disabled

    def _invalidate_preprocessing_outputs(self) -> None:
        """Remove preprocessing outputs that would become stale after variable edits."""
        logs_dir = get_logs_directory(self.project_dir, self.config)
        ready_dir = get_clustering_ready_directory(self.project_dir, self.config)
        for path in (
            logs_dir / OUTPUT_FILE_NAME,
            ready_dir / FINAL_PARQUET_NAME,
            ready_dir / FINAL_GROUPS_NAME,
        ):
            path.unlink(missing_ok=True)

        generation = self.manifest.get("clustering_ready_generation")
        if isinstance(generation, dict):
            generation.pop("preprocessing_setup", None)
            generation.pop("clustering_ready_data", None)
        self.manifest["status"] = "cr_group_variables_configured"
        self.manifest["updated_at"] = utc_now_iso()
        write_json_atomic(self.manifest_path, self.manifest)

    def _back_to_variable_selection(self) -> None:
        if self.processing:
            messagebox.showwarning(
                "Preprocessing in progress",
                "Variable selection cannot be reopened while preprocessing is running.",
                parent=self,
            )
            return

        proceed = messagebox.askyesno(
            "Return to variable selection",
            (
                "Return to the variable selection setup?\n\n"
                "The preprocessing choices currently shown in this window will not be retained. "
                "Any previously generated clustering ready data and preprocessing log will also be invalidated, "
                "because variable assignments may change.\n\nContinue?"
            ),
            parent=self,
        )
        if not proceed:
            return

        script_path = Path(__file__).resolve().parent / "GroupsVariablesSetup.py"
        if not script_path.is_file():
            messagebox.showerror(
                "Cannot return to variable selection",
                f"GroupsVariablesSetup.py was not found at:\n{script_path}",
                parent=self,
            )
            return

        self._invalidate_preprocessing_outputs()
        interpreter = (
            self.config.get("runtime", {}).get("python_interpreter", "")
            if isinstance(self.config.get("runtime", {}), dict)
            else ""
        )
        interpreter = str(interpreter).strip() or sys.executable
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
            messagebox.showerror(
                "Cannot return to variable selection",
                f"Could not launch GroupsVariablesSetup.py: {exc}",
                parent=self,
            )
            return
        self.destroy()

    def _confirm(self) -> None:
        if self.processing:
            return
        try:
            settings = self._validated_settings()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Cannot start preprocessing", str(exc), parent=self)
            return

        disabled = self._disabled_steps()
        if disabled:
            text = "\n".join(f"• {step}" for step in disabled)
            proceed = messagebox.askyesno(
                "Preprocessing steps disabled",
                (
                    "One or more preprocessing steps are disabled:\n\n"
                    f"{text}\n\n"
                    "Proceed with these steps disabled? The resulting clustering ready data may retain non numerical variables, missing values, outliers, strongly cross-correlated variables, or original scales."
                ),
                parent=self,
            )
            if not proceed:
                return

        if self.n_assigned > 5000:
            proceed = messagebox.askyesno(
                "Large feature matrix",
                (
                    f"The current setup contains {self.n_assigned:,} assigned time specific features. "
                    "Materializing and preprocessing this matrix may require substantial memory and disk space.\n\nProceed?"
                ),
                parent=self,
            )
            if not proceed:
                return

        self.processing = True
        if self.confirm_button is not None:
            self.confirm_button.configure(state="disabled")
        if self.progress_bar is not None:
            self.progress_bar.start(10)
        self.status_var.set("Starting preprocessing")

        worker = threading.Thread(
            target=self._worker,
            args=(settings,),
            daemon=True,
        )
        worker.start()

    def _worker(self, settings: dict[str, Any]) -> None:
        try:
            result = execute_preprocessing(
                project_dir=self.project_dir,
                config=self.config,
                groups_variables_path=self.groups_variables_path,
                groups_variables=self.groups_variables,
                manifest_path=self.manifest_path,
                manifest=self.manifest,
                settings=settings,
                progress=lambda text: self.after(0, self.status_var.set, text),
            )
        except Exception as exc:  # noqa: BLE001
            self.after(0, self._processing_failed, exc)
            return
        self.after(0, self._processing_completed, result)

    def _processing_failed(self, exc: Exception) -> None:
        self.processing = False
        if self.progress_bar is not None:
            self.progress_bar.stop()
        if self.confirm_button is not None:
            self.confirm_button.configure(state="normal")
        self.status_var.set("Preprocessing failed")
        messagebox.showerror("Cannot generate clustering ready data", str(exc), parent=self)

    def _processing_completed(self, result: tuple[Path, Path, Path, dict[str, Any]]) -> None:
        parquet_path, groups_path, log_path, report = result
        self.processing = False
        if self.progress_bar is not None:
            self.progress_bar.stop()
        if self.confirm_button is not None:
            self.confirm_button.configure(state="normal")
        validation = report.get("validation", {})
        self.status_var.set("Clustering ready data generated")
        messagebox.showinfo(
            "Clustering ready data generated",
            (
                "Preprocessing completed successfully.\n\n"
                f"Observations: {int(validation.get('n_observations', 0)):,}\n"
                f"Variables: {int(validation.get('n_features', 0)):,}\n"
                f"Groups: {int(validation.get('n_groups', 0)):,}\n\n"
                f"Parquet:\n{parquet_path}\n\n"
                f"Group lookup:\n{groups_path}\n\n"
                f"Preprocessing log:\n{log_path}"
            ),
            parent=self,
        )

    def _on_close(self) -> None:
        if self.processing:
            messagebox.showwarning(
                "Preprocessing in progress",
                "The preprocessing task is still running. Close the window only after it completes.",
                parent=self,
            )
            return
        self.destroy()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Configure, execute, and save clustering ready preprocessing."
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
            groups_variables_path,
            groups_variables,
            manifest_path,
            manifest,
        ) = resolve_runtime_context(
            project_dir=Path(args.project_dir),
            config_path=Path(args.config),
        )
        app = CRDataPreprocApp(
            project_dir=project_dir,
            config_path=config_path,
            config=config,
            groups_variables_path=groups_variables_path,
            groups_variables=groups_variables,
            manifest_path=manifest_path,
            manifest=manifest,
        )
    except Exception as exc:  # noqa: BLE001
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Cannot start clustering ready preprocessing",
            str(exc),
            parent=root,
        )
        root.destroy()
        return 1

    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())