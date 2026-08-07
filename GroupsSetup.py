from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Iterable


MODULE_NAME = "ClusteringModule"
GROUPS_SETUP_SCHEMA_VERSION = "1.0"
GROUPS_SETUP_FILE_NAME = "groups_setup.json"
SELECTION_FILE_NAME = "cr_data_generation_selection.json"
GROUPS_VARIABLES_SETUP_SCRIPT = "GroupsVariablesSetup.py"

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

METADATA_FILE_NAMES = {
    "data_files": ("data_files.json",),
    "discovery_matching_report": ("discovery_matching_report.json",),
    "loaded_files": ("loaded_files.json",),
    "generation_config_snapshot": ("generation_config_snapshot.json",),
    "ar_data_config": ("config.json",),
}

FAMILY_COLUMN_ALIASES = {
    "family",
    "datafamily",
    "variablefamily",
    "familyname",
}

CODE_COLUMN_ALIASES = {
    "code",
    "datacode",
    "variablecode",
    "datasetcode",
}


class GroupsSetupError(RuntimeError):
    """Raised when group initialization or validation cannot continue."""


@dataclass(frozen=True)
class DictionaryRow:
    """One nonempty row read from the Data Loader data dictionary."""

    excel_row: int
    family: str
    code: str
    temporal_products: tuple[str, ...]
    selected_temporal_products: tuple[str, ...]
    initialized_by_default: bool

    @property
    def default_group_name(self) -> str:
        return f"{self.family}_{self.code}"


@dataclass
class GroupRecord:
    """One editable group definition."""

    uid: str
    name: str
    key_codes: list[str]
    origin: str
    source_dictionary_rows: list[int] = field(default_factory=list)
    source_family: str | None = None
    source_code: str | None = None
    temporal_products: list[str] = field(default_factory=list)
    selected_temporal_products: list[str] = field(default_factory=list)
    initialized_by_default: bool = False

    @property
    def key_code_text(self) -> str:
        return ";".join(self.key_codes)


@dataclass(frozen=True)
class DictionaryLoadResult:
    """Data dictionary rows plus the workbook schema used to read them."""

    rows: tuple[tuple[int, str, str], ...]
    sheet_name: str
    header_excel_row: int
    family_column: str
    code_column: str


@dataclass(frozen=True)
class MetadataContext:
    """Metadata inferred from one ARData structure."""

    metadata_paths: dict[str, Path]
    metadata_payloads: dict[str, dict[str, Any]]
    temporal_code_map: dict[str, set[str]]
    data_dictionary_path: Path
    data_dictionary_reference: str
    data_dictionary_reference_source: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise GroupsSetupError(f"JSON file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise GroupsSetupError(f"Invalid JSON in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise GroupsSetupError(f"Expected a JSON object in {path}.")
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


def normalize_header(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())


def normalize_category(value: Any) -> str | None:
    normalized = re.sub(r"[^a-z0-9]+", "", str(value).strip().lower())
    mapping = {
        "daily": "daily",
        "monthly": "monthly",
        "yearly": "yearly",
        "annual": "yearly",
        "versioned": "versioned",
        "longterm": "longterm",
        "longtermtime": "longterm",
    }
    return mapping.get(normalized)


def cell_to_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        if math.isnan(value):
            return ""
        if value.is_integer():
            return str(int(value))
    text = str(value).strip()
    if text.lower() == "nan":
        return ""
    return text


def normalize_key_codes(value: str | Iterable[str]) -> list[str]:
    """Normalize KEY_CODE values while preserving the user's case and order."""
    if isinstance(value, str):
        raw_values = value.split(";")
    else:
        raw_values = [str(item) for item in value]

    normalized: list[str] = []
    seen: set[str] = set()
    for raw in raw_values:
        key = str(raw).strip()
        if not key:
            continue
        folded = key.casefold()
        if folded in seen:
            continue
        seen.add(folded)
        normalized.append(key)
    return normalized


def locate_named_file(root: Path, names: Iterable[str]) -> Path | None:
    """Locate a named metadata file, preferring shallow conventional locations."""
    for name in names:
        direct_candidates = (
            root / name,
            root / "metadata" / name,
            root / "logs" / name,
        )
        for candidate in direct_candidates:
            if candidate.is_file():
                return candidate.resolve()

    matches: list[Path] = []
    for name in names:
        matches.extend(path.resolve() for path in root.rglob(name) if path.is_file())
    matches.sort(key=lambda path: (len(path.relative_to(root).parts), str(path).lower()))
    return matches[0] if matches else None


def get_logs_directory(project_dir: Path, config: dict[str, Any]) -> Path:
    logs_name = (
        config.get("project", {})
        .get("subdirectories", {})
        .get("logs", "logs")
    )
    return project_dir / logs_name


def get_source_snapshot_directory(project_dir: Path, config: dict[str, Any]) -> Path:
    snapshot_name = (
        config.get("project", {})
        .get("subdirectories", {})
        .get("source_snapshot", "source_snapshot")
    )
    return project_dir / snapshot_name


def _extract_data_loader_root(manifest: dict[str, Any]) -> Path | None:
    source = manifest.get("source", {})
    if not isinstance(source, dict):
        return None
    for key in ("data_loader_input_root", "path", "data_loader_project_path"):
        value = source.get(key)
        if isinstance(value, str) and value.strip():
            return Path(value).expanduser()
    return None


def _extract_data_loader_version(manifest: dict[str, Any]) -> str:
    source = manifest.get("source", {})
    if isinstance(source, dict):
        value = source.get("data_loader_version")
        if isinstance(value, str) and value.strip():
            return value.strip()

    lineage = manifest.get("version_lineage", {})
    if isinstance(lineage, dict):
        value = lineage.get("data_loader_version")
        if isinstance(value, str) and value.strip():
            return value.strip()
    return ""


def resolve_runtime_context(
    project_dir: Path,
    config_path: Path,
    cli_data_loader_input_root: str | None,
) -> tuple[Path, Path, Path, str, dict[str, Any], dict[str, Any]]:
    project_dir = project_dir.expanduser().resolve()
    config_path = config_path.expanduser().resolve()

    if not project_dir.is_dir():
        raise GroupsSetupError(f"Project directory not found: {project_dir}")
    if not config_path.is_file():
        raise GroupsSetupError(f"Configuration file not found: {config_path}")

    config = read_json(config_path)
    manifest_name = config.get("project", {}).get("manifest_name", "project_manifest.json")
    manifest_path = project_dir / manifest_name
    manifest = read_json(manifest_path)

    if cli_data_loader_input_root:
        data_loader_input_root = Path(cli_data_loader_input_root).expanduser()
    else:
        data_loader_input_root = _extract_data_loader_root(manifest)
        if data_loader_input_root is None:
            configured = config.get("paths", {}).get("data_loader_input_root")
            if isinstance(configured, str) and configured.strip():
                data_loader_input_root = Path(configured).expanduser()

    if data_loader_input_root is None:
        raise GroupsSetupError(
            "Could not resolve the Data Loader input root from the project manifest or configuration."
        )
    data_loader_input_root = data_loader_input_root.resolve()
    if not data_loader_input_root.is_dir():
        raise GroupsSetupError(
            f"Data Loader input root not found: {data_loader_input_root}"
        )

    return (
        project_dir,
        config_path,
        data_loader_input_root,
        _extract_data_loader_version(manifest),
        config,
        manifest,
    )


def load_selected_categories(
    project_dir: Path,
    config: dict[str, Any],
    manifest: dict[str, Any],
) -> tuple[str, ...]:
    """Load the temporal products selected in CRDataGenerationGUI.py."""
    selection_path = get_logs_directory(project_dir, config) / SELECTION_FILE_NAME
    selected_values: list[Any] | None = None

    if selection_path.is_file():
        selection = read_json(selection_path)
        values = selection.get("selected_categories")
        if isinstance(values, list):
            selected_values = values

    if selected_values is None:
        source = manifest.get("source", {})
        if isinstance(source, dict):
            values = source.get("selected_ar_data_categories")
            if isinstance(values, list):
                selected_values = values

    selected_set: set[str] = set()
    for value in selected_values or []:
        category = normalize_category(value)
        if category is not None:
            selected_set.add(category)

    selected = tuple(category for category in AR_DATA_CATEGORIES if category in selected_set)
    if not selected:
        raise GroupsSetupError(
            "No selected ARData products were found. Return to the source selection step first."
        )
    return selected


def load_metadata_payloads(
    data_loader_input_root: Path,
) -> tuple[dict[str, Path], dict[str, dict[str, Any]]]:
    paths: dict[str, Path] = {}
    payloads: dict[str, dict[str, Any]] = {}

    for logical_name, file_names in METADATA_FILE_NAMES.items():
        path = locate_named_file(data_loader_input_root, file_names)
        if path is None:
            continue
        paths[logical_name] = path
        payloads[logical_name] = read_json(path)

    if not payloads:
        raise GroupsSetupError(
            "No ARData metadata files were found under the Data Loader input root."
        )
    return paths, payloads


def _add_temporal_code(
    temporal_code_map: dict[str, set[str]],
    category_value: Any,
    code_value: Any,
) -> None:
    category = normalize_category(category_value)
    code = cell_to_text(code_value)
    if category is None or not code:
        return
    temporal_code_map[category].add(code)


def infer_temporal_code_map(
    metadata_payloads: dict[str, dict[str, Any]],
) -> dict[str, set[str]]:
    """Infer code membership in daily, monthly, yearly, versioned, and longterm products."""
    temporal_code_map = {category: set() for category in AR_DATA_CATEGORIES}

    data_files = metadata_payloads.get("data_files", {})
    for category in AR_DATA_CATEGORIES:
        entry = data_files.get(category)
        if not isinstance(entry, dict):
            continue
        source_files = entry.get("source_files")
        if isinstance(source_files, list):
            for source_file in source_files:
                if isinstance(source_file, dict):
                    _add_temporal_code(
                        temporal_code_map,
                        category,
                        source_file.get("matched_code") or source_file.get("code"),
                    )
        direct_codes = entry.get("matched_codes") or entry.get("source_codes")
        if isinstance(direct_codes, list):
            for code in direct_codes:
                _add_temporal_code(temporal_code_map, category, code)

    discovery = metadata_payloads.get("discovery_matching_report", {})
    matched_files = discovery.get("matched_files")
    if isinstance(matched_files, list):
        for item in matched_files:
            if isinstance(item, dict):
                _add_temporal_code(
                    temporal_code_map,
                    item.get("layer_name"),
                    item.get("matched_code"),
                )

    loaded = metadata_payloads.get("loaded_files", {})
    matched_raw_files = loaded.get("matched_raw_files")
    if isinstance(matched_raw_files, list):
        for item in matched_raw_files:
            if isinstance(item, dict):
                _add_temporal_code(
                    temporal_code_map,
                    item.get("layer_name"),
                    item.get("matched_code"),
                )

    return temporal_code_map


def _metadata_dictionary_references(
    metadata_payloads: dict[str, dict[str, Any]],
) -> list[tuple[str, str]]:
    references: list[tuple[str, str]] = []

    for logical_name in ("ar_data_config", "generation_config_snapshot"):
        payload = metadata_payloads.get(logical_name, {})
        paths = payload.get("paths")
        if isinstance(paths, dict):
            value = paths.get("input_lut_path")
            if isinstance(value, str) and value.strip():
                references.append((f"{logical_name}.paths.input_lut_path", value.strip()))

    discovery = metadata_payloads.get("discovery_matching_report", {})
    value = discovery.get("input_lut_path")
    if isinstance(value, str) and value.strip():
        references.append(("discovery_matching_report.input_lut_path", value.strip()))

    loaded = metadata_payloads.get("loaded_files", {})
    value = loaded.get("input_lut")
    if isinstance(value, str) and value.strip():
        references.append(("loaded_files.input_lut", value.strip()))

    data_files = metadata_payloads.get("data_files", {})
    for key in ("input_lut_path", "input_lut", "data_dictionary_path"):
        value = data_files.get(key)
        if isinstance(value, str) and value.strip():
            references.append((f"data_files.{key}", value.strip()))

    return references


def _resolve_dictionary_reference(
    raw_reference: str,
    reference_metadata_path: Path | None,
    data_loader_input_root: Path,
) -> Path | None:
    expanded = Path(os.path.expandvars(raw_reference)).expanduser()
    candidates: list[Path] = []

    if expanded.is_absolute():
        candidates.append(expanded)
    else:
        if reference_metadata_path is not None:
            candidates.append(reference_metadata_path.parent / expanded)
        candidates.append(data_loader_input_root / expanded)

    basename = expanded.name
    if basename:
        candidates.extend(
            [
                data_loader_input_root / basename,
                data_loader_input_root / "metadata" / basename,
                data_loader_input_root.parent / basename,
                data_loader_input_root.parent / "Source" / basename,
                data_loader_input_root.parent / "source" / basename,
            ]
        )

    for candidate in candidates:
        if candidate.is_file():
            return candidate.resolve()

    if basename:
        root_matches = sorted(
            (path.resolve() for path in data_loader_input_root.rglob(basename) if path.is_file()),
            key=lambda path: (len(path.relative_to(data_loader_input_root).parts), str(path).lower()),
        )
        if root_matches:
            return root_matches[0]

        for sibling_name in ("Source", "source"):
            sibling = data_loader_input_root.parent / sibling_name
            if sibling.is_dir():
                matches = sorted(
                    (path.resolve() for path in sibling.rglob(basename) if path.is_file()),
                    key=lambda path: str(path).lower(),
                )
                if matches:
                    return matches[0]

    return None


def infer_data_dictionary_path(
    data_loader_input_root: Path,
    metadata_paths: dict[str, Path],
    metadata_payloads: dict[str, dict[str, Any]],
) -> tuple[Path, str, str]:
    references = _metadata_dictionary_references(metadata_payloads)
    for source_key, raw_reference in references:
        logical_name = source_key.split(".", 1)[0]
        resolved = _resolve_dictionary_reference(
            raw_reference=raw_reference,
            reference_metadata_path=metadata_paths.get(logical_name),
            data_loader_input_root=data_loader_input_root,
        )
        if resolved is not None:
            return resolved, raw_reference, source_key

    fallback_patterns = (
        "DATA_DICTIONARY.xlsx",
        "DATA_DICTIONARY*.xlsx",
        "*data*dictionary*.xlsx",
    )
    fallback_matches: list[Path] = []
    for pattern in fallback_patterns:
        fallback_matches.extend(
            path.resolve()
            for path in data_loader_input_root.rglob(pattern)
            if path.is_file()
        )
        for sibling_name in ("Source", "source"):
            sibling = data_loader_input_root.parent / sibling_name
            if sibling.is_dir():
                fallback_matches.extend(
                    path.resolve() for path in sibling.rglob(pattern) if path.is_file()
                )
    unique_matches = sorted(set(fallback_matches), key=lambda path: str(path).lower())
    if unique_matches:
        selected = unique_matches[0]
        return selected, str(selected), "filesystem_fallback"

    referenced = "\n".join(f"{source}: {value}" for source, value in references)
    detail = f"\n\nMetadata references inspected:\n{referenced}" if referenced else ""
    raise GroupsSetupError(
        "Could not locate the data dictionary referenced by the ARData metadata."
        + detail
    )


def build_metadata_context(data_loader_input_root: Path) -> MetadataContext:
    metadata_paths, metadata_payloads = load_metadata_payloads(data_loader_input_root)
    temporal_code_map = infer_temporal_code_map(metadata_payloads)
    dictionary_path, raw_reference, reference_source = infer_data_dictionary_path(
        data_loader_input_root=data_loader_input_root,
        metadata_paths=metadata_paths,
        metadata_payloads=metadata_payloads,
    )
    return MetadataContext(
        metadata_paths=metadata_paths,
        metadata_payloads=metadata_payloads,
        temporal_code_map=temporal_code_map,
        data_dictionary_path=dictionary_path,
        data_dictionary_reference=raw_reference,
        data_dictionary_reference_source=reference_source,
    )


def load_data_dictionary(path: Path) -> DictionaryLoadResult:
    """Read the first worksheet containing Family and Code columns."""
    try:
        import pandas as pd
    except ImportError as exc:
        raise GroupsSetupError(
            "Reading the data dictionary requires pandas and an Excel engine such as openpyxl."
        ) from exc

    try:
        excel_file = pd.ExcelFile(path)
    except Exception as exc:  # noqa: BLE001
        raise GroupsSetupError(f"Could not open data dictionary {path}: {exc}") from exc

    selected_sheet: str | None = None
    selected_header_index: int | None = None
    selected_family_column: Any = None
    selected_code_column: Any = None

    for sheet_name in excel_file.sheet_names:
        try:
            preview = pd.read_excel(
                excel_file,
                sheet_name=sheet_name,
                header=None,
                nrows=20,
                dtype=object,
            )
        except Exception:
            continue

        for row_index in range(len(preview.index)):
            row_values = list(preview.iloc[row_index].values)
            normalized = [normalize_header(value) for value in row_values]
            family_positions = [
                index for index, value in enumerate(normalized)
                if value in FAMILY_COLUMN_ALIASES
            ]
            code_positions = [
                index for index, value in enumerate(normalized)
                if value in CODE_COLUMN_ALIASES
            ]
            if family_positions and code_positions:
                selected_sheet = sheet_name
                selected_header_index = row_index
                selected_family_column = row_values[family_positions[0]]
                selected_code_column = row_values[code_positions[0]]
                break
        if selected_sheet is not None:
            break

    if selected_sheet is None or selected_header_index is None:
        raise GroupsSetupError(
            f"No worksheet containing Family and Code columns was found in {path}."
        )

    try:
        table = pd.read_excel(
            excel_file,
            sheet_name=selected_sheet,
            header=selected_header_index,
            dtype=object,
        )
    except Exception as exc:  # noqa: BLE001
        raise GroupsSetupError(
            f"Could not read worksheet {selected_sheet} from {path}: {exc}"
        ) from exc

    normalized_columns = {normalize_header(column): column for column in table.columns}
    family_column = next(
        (normalized_columns[alias] for alias in FAMILY_COLUMN_ALIASES if alias in normalized_columns),
        selected_family_column,
    )
    code_column = next(
        (normalized_columns[alias] for alias in CODE_COLUMN_ALIASES if alias in normalized_columns),
        selected_code_column,
    )

    rows: list[tuple[int, str, str]] = []
    incomplete_rows: list[int] = []
    for dataframe_index, record in table.iterrows():
        family = cell_to_text(record.get(family_column))
        code = cell_to_text(record.get(code_column))
        excel_row = selected_header_index + 2 + int(dataframe_index)

        if not family and not code:
            continue
        if not family or not code:
            incomplete_rows.append(excel_row)
            continue
        rows.append((excel_row, family, code))

    if incomplete_rows:
        row_text = ", ".join(str(value) for value in incomplete_rows)
        raise GroupsSetupError(
            f"Data dictionary rows with an incomplete Family or Code value: {row_text}"
        )
    if not rows:
        raise GroupsSetupError(f"The data dictionary contains no usable rows: {path}")

    duplicate_codes: dict[str, list[int]] = {}
    for excel_row, _, code in rows:
        duplicate_codes.setdefault(code.casefold(), []).append(excel_row)
    duplicates = {key: values for key, values in duplicate_codes.items() if len(values) > 1}
    if duplicates:
        details = ", ".join(
            f"{key}: rows {', '.join(str(row) for row in row_numbers)}"
            for key, row_numbers in duplicates.items()
        )
        raise GroupsSetupError(
            "Duplicate Code values were found in the data dictionary. "
            f"Automatic KEY_CODE assignment would be ambiguous, {details}"
        )

    return DictionaryLoadResult(
        rows=tuple(rows),
        sheet_name=selected_sheet,
        header_excel_row=selected_header_index + 1,
        family_column=str(family_column),
        code_column=str(code_column),
    )


def supplement_temporal_map_from_columns(
    temporal_code_map: dict[str, set[str]],
    metadata_payloads: dict[str, dict[str, Any]],
    dictionary_codes: Iterable[str],
) -> None:
    """
    Supplement direct matched_code metadata using output column prefixes.

    Longest code matching prevents PM25_WUSTL columns from being assigned to PM25.
    """
    code_lookup = sorted(
        ((code.casefold(), code) for code in dictionary_codes),
        key=lambda item: len(item[0]),
        reverse=True,
    )
    data_files = metadata_payloads.get("data_files", {})

    for category in AR_DATA_CATEGORIES:
        entry = data_files.get(category)
        if not isinstance(entry, dict):
            continue
        columns = entry.get("columns")
        if not isinstance(columns, list):
            continue

        for raw_column in columns:
            column = cell_to_text(raw_column)
            if not column:
                continue
            folded = column.casefold()
            for code_folded, original_code in code_lookup:
                if folded == code_folded or folded.startswith(code_folded + "_"):
                    temporal_code_map[category].add(original_code)
                    break


def build_dictionary_rows(
    dictionary: DictionaryLoadResult,
    temporal_code_map: dict[str, set[str]],
    selected_categories: tuple[str, ...],
) -> list[DictionaryRow]:
    folded_map = {
        category: {code.casefold() for code in codes}
        for category, codes in temporal_code_map.items()
    }
    rows: list[DictionaryRow] = []

    for excel_row, family, code in dictionary.rows:
        included = tuple(
            category
            for category in AR_DATA_CATEGORIES
            if code.casefold() in folded_map.get(category, set())
        )
        selected_included = tuple(
            category for category in selected_categories if category in included
        )
        rows.append(
            DictionaryRow(
                excel_row=excel_row,
                family=family,
                code=code,
                temporal_products=included,
                selected_temporal_products=selected_included,
                initialized_by_default=bool(selected_included),
            )
        )
    return rows


def temporal_membership_for_keys(
    key_codes: Iterable[str],
    temporal_code_map: dict[str, set[str]],
    selected_categories: tuple[str, ...],
) -> tuple[list[str], list[str]]:
    key_set = {key.casefold() for key in key_codes}
    temporal: list[str] = []
    for category in AR_DATA_CATEGORIES:
        category_codes = {code.casefold() for code in temporal_code_map.get(category, set())}
        if key_set.intersection(category_codes):
            temporal.append(category)
    selected = [category for category in selected_categories if category in temporal]
    return temporal, selected


def build_default_groups(
    dictionary_rows: list[DictionaryRow],
) -> list[GroupRecord]:
    groups: list[GroupRecord] = []
    sequence = 1
    for row in dictionary_rows:
        if not row.initialized_by_default:
            continue
        groups.append(
            GroupRecord(
                uid=f"G{sequence:03d}",
                name=row.default_group_name,
                key_codes=[row.code],
                origin="data_dictionary",
                source_dictionary_rows=[row.excel_row],
                source_family=row.family,
                source_code=row.code,
                temporal_products=list(row.temporal_products),
                selected_temporal_products=list(row.selected_temporal_products),
                initialized_by_default=True,
            )
        )
        sequence += 1
    return groups


def validate_groups(groups: list[GroupRecord]) -> None:
    if not groups:
        raise GroupsSetupError("At least one group must be defined.")

    names: dict[str, str] = {}
    key_owners: dict[str, str] = {}
    for group in groups:
        group.name = group.name.strip()
        group.key_codes = normalize_key_codes(group.key_codes)
        if not group.name:
            raise GroupsSetupError("Every group must have a nonempty name.")
        if not group.key_codes:
            raise GroupsSetupError(
                f"Group '{group.name}' must have at least one KEY_CODE."
            )

        folded_name = group.name.casefold()
        if folded_name in names:
            raise GroupsSetupError(
                f"Duplicate group name: '{group.name}' and '{names[folded_name]}'."
            )
        names[folded_name] = group.name

        for key in group.key_codes:
            folded_key = key.casefold()
            owner = key_owners.get(folded_key)
            if owner is not None:
                raise GroupsSetupError(
                    f"KEY_CODE '{key}' is assigned to both '{owner}' and '{group.name}'."
                )
            key_owners[folded_key] = group.name


class GroupEditorDialog(tk.Toplevel):
    """Modal editor used for both new and existing groups."""

    def __init__(
        self,
        parent: tk.Misc,
        title: str,
        initial_name: str = "",
        initial_key_code: str = "",
    ) -> None:
        super().__init__(parent)
        self.result: tuple[str, list[str]] | None = None
        self.name_var = tk.StringVar(value=initial_name)
        self.key_var = tk.StringVar(value=initial_key_code)

        self.title(title)
        self.resizable(False, False)
        self.transient(parent)
        self.grab_set()

        frame = ttk.Frame(self, padding=16)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)

        ttk.Label(frame, text="Group name").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=5
        )
        name_entry = ttk.Entry(frame, textvariable=self.name_var, width=54)
        name_entry.grid(row=0, column=1, sticky="ew", pady=5)

        ttk.Label(frame, text="KEY_CODE").grid(
            row=1, column=0, sticky="w", padx=(0, 10), pady=5
        )
        ttk.Entry(frame, textvariable=self.key_var, width=54).grid(
            row=1, column=1, sticky="ew", pady=5
        )

        ttk.Label(
            frame,
            text="Use ; as separator when a group has multiple keys, for example NO2;PM25.",
            wraplength=520,
            justify="left",
        ).grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 12))

        buttons = ttk.Frame(frame)
        buttons.grid(row=3, column=0, columnspan=2, sticky="e")
        ttk.Button(buttons, text="Cancel", command=self._cancel).pack(
            side="right", padx=(8, 0)
        )
        ttk.Button(buttons, text="Apply", command=self._apply).pack(side="right")

        self.bind("<Return>", lambda _event: self._apply())
        self.bind("<Escape>", lambda _event: self._cancel())
        self.protocol("WM_DELETE_WINDOW", self._cancel)
        name_entry.focus_set()
        self.wait_visibility()
        self.wait_window()

    def _apply(self) -> None:
        name = self.name_var.get().strip()
        keys = normalize_key_codes(self.key_var.get())
        if not name:
            messagebox.showerror("Invalid group", "Enter a group name.", parent=self)
            return
        if not keys:
            messagebox.showerror(
                "Invalid group",
                "Enter at least one KEY_CODE.",
                parent=self,
            )
            return
        self.result = (name, keys)
        self.destroy()

    def _cancel(self) -> None:
        self.result = None
        self.destroy()


class GroupsSetupApp(tk.Tk):
    """Step 2 GUI, initialize and edit nonoverlapping variable groups."""

    def __init__(
        self,
        project_dir: Path,
        config_path: Path,
        data_loader_input_root: Path,
        data_loader_version: str,
        config: dict[str, Any],
        manifest: dict[str, Any],
    ) -> None:
        super().__init__()

        self.project_dir = project_dir
        self.config_path = config_path
        self.data_loader_input_root = data_loader_input_root
        self.data_loader_version = data_loader_version
        self.config = config
        self.manifest = manifest
        self.selected_categories = load_selected_categories(
            project_dir=self.project_dir,
            config=self.config,
            manifest=self.manifest,
        )

        self.metadata_context = build_metadata_context(self.data_loader_input_root)
        self.dictionary_load = load_data_dictionary(
            self.metadata_context.data_dictionary_path
        )
        supplement_temporal_map_from_columns(
            temporal_code_map=self.metadata_context.temporal_code_map,
            metadata_payloads=self.metadata_context.metadata_payloads,
            dictionary_codes=(code for _, _, code in self.dictionary_load.rows),
        )
        self.dictionary_rows = build_dictionary_rows(
            dictionary=self.dictionary_load,
            temporal_code_map=self.metadata_context.temporal_code_map,
            selected_categories=self.selected_categories,
        )
        self.default_groups = build_default_groups(self.dictionary_rows)
        self.groups = self._load_existing_or_default_groups()
        self.next_group_sequence = self._next_sequence()
        self.dirty = False

        self.status_var = tk.StringVar()
        self.groups_tree: ttk.Treeview | None = None
        self.coverage_tree: ttk.Treeview | None = None

        self.title("CLIMA CARE WP2 | Variable Groups Setup")
        self.geometry("1260x780")
        self.minsize(1050, 650)
        self.protocol("WM_DELETE_WINDOW", self._request_close)

        self._build_gui()
        self._refresh_groups_tree()
        self._populate_coverage_tree()
        self._update_status()

    def _groups_setup_path(self) -> Path:
        return get_logs_directory(self.project_dir, self.config) / GROUPS_SETUP_FILE_NAME

    def _load_existing_or_default_groups(self) -> list[GroupRecord]:
        path = self._groups_setup_path()
        if not path.is_file():
            return [self._clone_group(group) for group in self.default_groups]

        try:
            payload = read_json(path)
            saved_categories = payload.get("selected_ar_data_categories")
            if saved_categories != list(self.selected_categories):
                return [self._clone_group(group) for group in self.default_groups]

            saved_dictionary = payload.get("data_dictionary", {})
            saved_path = saved_dictionary.get("resolved_path")
            if isinstance(saved_path, str):
                if Path(saved_path).name.casefold() != self.metadata_context.data_dictionary_path.name.casefold():
                    return [self._clone_group(group) for group in self.default_groups]

            records = payload.get("groups")
            if not isinstance(records, list):
                return [self._clone_group(group) for group in self.default_groups]

            groups: list[GroupRecord] = []
            for index, item in enumerate(records, start=1):
                if not isinstance(item, dict):
                    continue
                name = cell_to_text(item.get("name"))
                key_codes = normalize_key_codes(
                    item.get("key_codes")
                    if isinstance(item.get("key_codes"), list)
                    else cell_to_text(item.get("key_code"))
                )
                if not name or not key_codes:
                    continue
                temporal, selected = temporal_membership_for_keys(
                    key_codes,
                    self.metadata_context.temporal_code_map,
                    self.selected_categories,
                )
                groups.append(
                    GroupRecord(
                        uid=cell_to_text(item.get("group_id")) or f"G{index:03d}",
                        name=name,
                        key_codes=key_codes,
                        origin=cell_to_text(item.get("origin")) or "manual",
                        source_dictionary_rows=[
                            int(value)
                            for value in item.get("source_dictionary_rows", [])
                            if isinstance(value, int)
                        ],
                        source_family=cell_to_text(item.get("source_family")) or None,
                        source_code=cell_to_text(item.get("source_code")) or None,
                        temporal_products=temporal,
                        selected_temporal_products=selected,
                        initialized_by_default=bool(item.get("initialized_by_default", False)),
                    )
                )

            validate_groups(groups)
            return groups
        except Exception:
            return [self._clone_group(group) for group in self.default_groups]

    @staticmethod
    def _clone_group(group: GroupRecord) -> GroupRecord:
        return GroupRecord(
            uid=group.uid,
            name=group.name,
            key_codes=list(group.key_codes),
            origin=group.origin,
            source_dictionary_rows=list(group.source_dictionary_rows),
            source_family=group.source_family,
            source_code=group.source_code,
            temporal_products=list(group.temporal_products),
            selected_temporal_products=list(group.selected_temporal_products),
            initialized_by_default=group.initialized_by_default,
        )

    def _next_sequence(self) -> int:
        values: list[int] = []
        for group in self.groups:
            match = re.fullmatch(r"G(\d+)", group.uid)
            if match:
                values.append(int(match.group(1)))
        return max(values, default=0) + 1

    def _build_gui(self) -> None:
        outer = ttk.Frame(self, padding=16)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)
        outer.rowconfigure(5, weight=1)

        ttk.Label(
            outer,
            text="Variable groups setup",
            font=("TkDefaultFont", 14, "bold"),
        ).grid(row=0, column=0, sticky="w", pady=(0, 5))

        ttk.Label(
            outer,
            text=(
                "Step 2, initialize groups from the ARData data dictionary. "
                "Only dictionary rows represented in at least one selected temporal product are initialized by default."
            ),
            wraplength=1180,
            justify="left",
        ).grid(row=1, column=0, sticky="w", pady=(0, 10))

        info = ttk.Frame(outer)
        info.grid(row=2, column=0, sticky="ew")
        info.columnconfigure(1, weight=1)

        ttk.Label(info, text="Data dictionary").grid(
            row=0, column=0, sticky="w", padx=(0, 10), pady=3
        )
        dictionary_entry = ttk.Entry(info)
        dictionary_entry.insert(0, str(self.metadata_context.data_dictionary_path))
        dictionary_entry.configure(state="readonly")
        dictionary_entry.grid(row=0, column=1, sticky="ew", pady=3)

        ttk.Label(info, text="Selected temporal products").grid(
            row=1, column=0, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Label(
            info,
            text=", ".join(CATEGORY_LABELS[value] for value in self.selected_categories),
        ).grid(row=1, column=1, sticky="w", pady=3)

        ttk.Label(info, text="Metadata sources").grid(
            row=2, column=0, sticky="nw", padx=(0, 10), pady=3
        )
        source_text = "; ".join(
            f"{name}={path.name}"
            for name, path in sorted(self.metadata_context.metadata_paths.items())
        )
        ttk.Label(info, text=source_text, wraplength=1030, justify="left").grid(
            row=2, column=1, sticky="w", pady=3
        )

        ttk.Label(
            outer,
            text="KEY_CODE is used in the next stage to assign variables automatically. Use ; as separator for multiple keys.",
            wraplength=1180,
            justify="left",
        ).grid(row=3, column=0, sticky="w", pady=(8, 8))

        ttk.Separator(outer, orient="horizontal").grid(
            row=4, column=0, sticky="ew", pady=(0, 10)
        )

        notebook = ttk.Notebook(outer)
        notebook.grid(row=5, column=0, sticky="nsew")

        groups_tab = ttk.Frame(notebook, padding=8)
        coverage_tab = ttk.Frame(notebook, padding=8)
        notebook.add(groups_tab, text="Groups")
        notebook.add(coverage_tab, text="Dictionary coverage")

        self._build_groups_tab(groups_tab)
        self._build_coverage_tab(coverage_tab)

        footer = ttk.Frame(outer)
        footer.grid(row=6, column=0, sticky="ew", pady=(12, 0))
        footer.columnconfigure(0, weight=1)

        ttk.Label(footer, textvariable=self.status_var).grid(
            row=0, column=0, sticky="w"
        )
        ttk.Button(footer, text="Cancel", command=self._request_close).grid(
            row=0, column=1, padx=(8, 0)
        )
        ttk.Button(footer, text="Save groups", command=self._save_groups).grid(
            row=0, column=2, padx=(8, 0)
        )
        ttk.Button(
            footer,
            text="Confirm groups and continue",
            command=self._save_and_close,
        ).grid(row=0, column=3, padx=(8, 0))

    def _build_groups_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)

        columns = ("name", "key_code", "origin", "all_products", "selected_products")
        tree = ttk.Treeview(
            parent,
            columns=columns,
            show="headings",
            selectmode="extended",
        )
        tree.heading("name", text="Group name")
        tree.heading("key_code", text="KEY_CODE")
        tree.heading("origin", text="Origin")
        tree.heading("all_products", text="Available in ARData")
        tree.heading("selected_products", text="Selected products")
        tree.column("name", width=280, anchor="w")
        tree.column("key_code", width=210, anchor="w")
        tree.column("origin", width=130, anchor="w")
        tree.column("all_products", width=230, anchor="w")
        tree.column("selected_products", width=230, anchor="w")

        y_scroll = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
        x_scroll = ttk.Scrollbar(parent, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)

        tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.groups_tree = tree
        tree.bind("<Double-1>", lambda _event: self._edit_selected_group())

        buttons = ttk.Frame(parent)
        buttons.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(10, 0))
        ttk.Button(buttons, text="Add group", command=self._add_group).pack(
            side="left", padx=(0, 8)
        )
        ttk.Button(
            buttons,
            text="Edit selected",
            command=self._edit_selected_group,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(
            buttons,
            text="Delete selected",
            command=self._delete_selected_groups,
        ).pack(side="left", padx=(0, 8))
        ttk.Button(
            buttons,
            text="Reset from metadata",
            command=self._reset_from_metadata,
        ).pack(side="left")

    def _build_coverage_tab(self, parent: ttk.Frame) -> None:
        parent.columnconfigure(0, weight=1)
        parent.rowconfigure(0, weight=1)

        columns = (
            "row",
            "family",
            "code",
            "daily",
            "monthly",
            "yearly",
            "versioned",
            "longterm",
            "selected",
            "initialized",
        )
        tree = ttk.Treeview(parent, columns=columns, show="headings")
        headings = {
            "row": "Excel row",
            "family": "Family",
            "code": "Code",
            "daily": "Daily",
            "monthly": "Monthly",
            "yearly": "Yearly",
            "versioned": "Versioned",
            "longterm": "Long term",
            "selected": "In selected products",
            "initialized": "Initialized",
        }
        for column, heading in headings.items():
            tree.heading(column, text=heading)

        tree.column("row", width=75, anchor="center")
        tree.column("family", width=160, anchor="w")
        tree.column("code", width=175, anchor="w")
        for column in ("daily", "monthly", "yearly", "versioned", "longterm"):
            tree.column(column, width=85, anchor="center")
        tree.column("selected", width=230, anchor="w")
        tree.column("initialized", width=90, anchor="center")

        y_scroll = ttk.Scrollbar(parent, orient="vertical", command=tree.yview)
        x_scroll = ttk.Scrollbar(parent, orient="horizontal", command=tree.xview)
        tree.configure(yscrollcommand=y_scroll.set, xscrollcommand=x_scroll.set)
        tree.grid(row=0, column=0, sticky="nsew")
        y_scroll.grid(row=0, column=1, sticky="ns")
        x_scroll.grid(row=1, column=0, sticky="ew")
        self.coverage_tree = tree

    def _format_products(self, values: Iterable[str]) -> str:
        return ", ".join(CATEGORY_LABELS[value] for value in values)

    def _refresh_groups_tree(self) -> None:
        if self.groups_tree is None:
            return
        selected = set(self.groups_tree.selection())
        for item in self.groups_tree.get_children():
            self.groups_tree.delete(item)

        for group in self.groups:
            self.groups_tree.insert(
                "",
                "end",
                iid=group.uid,
                values=(
                    group.name,
                    group.key_code_text,
                    "Data dictionary" if group.origin == "data_dictionary" else "Manual",
                    self._format_products(group.temporal_products),
                    self._format_products(group.selected_temporal_products),
                ),
            )
        for uid in selected:
            if self.groups_tree.exists(uid):
                self.groups_tree.selection_add(uid)
        self._update_status()

    def _populate_coverage_tree(self) -> None:
        if self.coverage_tree is None:
            return
        for item in self.coverage_tree.get_children():
            self.coverage_tree.delete(item)

        for row in self.dictionary_rows:
            membership = set(row.temporal_products)
            self.coverage_tree.insert(
                "",
                "end",
                values=(
                    row.excel_row,
                    row.family,
                    row.code,
                    "Yes" if "daily" in membership else "No",
                    "Yes" if "monthly" in membership else "No",
                    "Yes" if "yearly" in membership else "No",
                    "Yes" if "versioned" in membership else "No",
                    "Yes" if "longterm" in membership else "No",
                    self._format_products(row.selected_temporal_products),
                    "Yes" if row.initialized_by_default else "No",
                ),
            )

    def _group_by_uid(self, uid: str) -> GroupRecord:
        for group in self.groups:
            if group.uid == uid:
                return group
        raise GroupsSetupError(f"Group not found: {uid}")

    def _validate_candidate(
        self,
        name: str,
        key_codes: list[str],
        excluded_uid: str | None = None,
    ) -> None:
        folded_name = name.casefold()
        folded_keys = {key.casefold() for key in key_codes}
        for group in self.groups:
            if group.uid == excluded_uid:
                continue
            if group.name.casefold() == folded_name:
                raise GroupsSetupError(f"A group named '{name}' already exists.")
            overlap = folded_keys.intersection(key.casefold() for key in group.key_codes)
            if overlap:
                duplicate = next(
                    key for key in key_codes if key.casefold() in overlap
                )
                raise GroupsSetupError(
                    f"KEY_CODE '{duplicate}' is already assigned to group '{group.name}'."
                )

    def _add_group(self) -> None:
        dialog = GroupEditorDialog(self, title="Create group")
        if dialog.result is None:
            return
        name, key_codes = dialog.result
        try:
            self._validate_candidate(name, key_codes)
        except GroupsSetupError as exc:
            messagebox.showerror("Cannot create group", str(exc), parent=self)
            return

        temporal, selected = temporal_membership_for_keys(
            key_codes,
            self.metadata_context.temporal_code_map,
            self.selected_categories,
        )
        uid = f"G{self.next_group_sequence:03d}"
        self.next_group_sequence += 1
        self.groups.append(
            GroupRecord(
                uid=uid,
                name=name,
                key_codes=key_codes,
                origin="manual",
                temporal_products=temporal,
                selected_temporal_products=selected,
            )
        )
        self.dirty = True
        self._refresh_groups_tree()
        if self.groups_tree is not None:
            self.groups_tree.selection_set(uid)
            self.groups_tree.see(uid)

    def _edit_selected_group(self) -> None:
        if self.groups_tree is None:
            return
        selected = self.groups_tree.selection()
        if len(selected) != 1:
            messagebox.showinfo(
                "Edit group",
                "Select exactly one group to edit.",
                parent=self,
            )
            return

        group = self._group_by_uid(selected[0])
        dialog = GroupEditorDialog(
            self,
            title="Edit group",
            initial_name=group.name,
            initial_key_code=group.key_code_text,
        )
        if dialog.result is None:
            return
        name, key_codes = dialog.result
        try:
            self._validate_candidate(name, key_codes, excluded_uid=group.uid)
        except GroupsSetupError as exc:
            messagebox.showerror("Cannot edit group", str(exc), parent=self)
            return

        temporal, selected_products = temporal_membership_for_keys(
            key_codes,
            self.metadata_context.temporal_code_map,
            self.selected_categories,
        )
        group.name = name
        group.key_codes = key_codes
        group.temporal_products = temporal
        group.selected_temporal_products = selected_products
        self.dirty = True
        self._refresh_groups_tree()
        self.groups_tree.selection_set(group.uid)

    def _delete_selected_groups(self) -> None:
        if self.groups_tree is None:
            return
        selected = set(self.groups_tree.selection())
        if not selected:
            messagebox.showinfo(
                "Delete groups",
                "Select one or more groups to delete.",
                parent=self,
            )
            return

        if not messagebox.askyesno(
            "Delete groups",
            f"Delete {len(selected)} selected group(s)?",
            parent=self,
        ):
            return
        self.groups = [group for group in self.groups if group.uid not in selected]
        self.dirty = True
        self._refresh_groups_tree()

    def _reset_from_metadata(self) -> None:
        if not messagebox.askyesno(
            "Reset groups",
            "Discard all edits and recreate the default groups from the data dictionary and selected temporal products?",
            parent=self,
        ):
            return
        self.groups = [self._clone_group(group) for group in self.default_groups]
        self.next_group_sequence = self._next_sequence()
        self.dirty = True
        self._refresh_groups_tree()

    def _update_status(self) -> None:
        initialized_rows = sum(row.initialized_by_default for row in self.dictionary_rows)
        suffix = ", unsaved changes" if self.dirty else ""
        self.status_var.set(
            f"{len(self.groups)} group(s), {initialized_rows} initialized dictionary row(s){suffix}"
        )

    def _snapshot_data_dictionary(self) -> Path:
        destination_directory = (
            get_source_snapshot_directory(self.project_dir, self.config)
            / "metadata"
        )
        destination_directory.mkdir(parents=True, exist_ok=True)
        destination = destination_directory / self.metadata_context.data_dictionary_path.name

        source = self.metadata_context.data_dictionary_path.resolve()
        try:
            same_file = destination.exists() and source.samefile(destination)
        except OSError:
            same_file = False

        if not same_file:
            shutil.copy2(source, destination)
        return destination.resolve()

    def _payload(self, dictionary_snapshot_path: Path) -> dict[str, Any]:
        validate_groups(self.groups)
        for group in self.groups:
            temporal, selected = temporal_membership_for_keys(
                group.key_codes,
                self.metadata_context.temporal_code_map,
                self.selected_categories,
            )
            group.temporal_products = temporal
            group.selected_temporal_products = selected

        return {
            "schema_version": GROUPS_SETUP_SCHEMA_VERSION,
            "module": MODULE_NAME,
            "stage": "clustering_ready_groups_setup",
            "saved_at": utc_now_iso(),
            "project_dir": str(self.project_dir.resolve()),
            "data_loader_input_root": str(self.data_loader_input_root.resolve()),
            "data_loader_version": self.data_loader_version,
            "selected_ar_data_categories": list(self.selected_categories),
            "data_dictionary": {
                "resolved_path": str(self.metadata_context.data_dictionary_path.resolve()),
                "snapshot_path": str(dictionary_snapshot_path.resolve()),
                "metadata_reference": self.metadata_context.data_dictionary_reference,
                "reference_source": self.metadata_context.data_dictionary_reference_source,
                "worksheet": self.dictionary_load.sheet_name,
                "header_excel_row": self.dictionary_load.header_excel_row,
                "family_column": self.dictionary_load.family_column,
                "code_column": self.dictionary_load.code_column,
                "n_rows": len(self.dictionary_rows),
            },
            "metadata_sources": {
                name: str(path.resolve())
                for name, path in sorted(self.metadata_context.metadata_paths.items())
            },
            "temporal_code_membership": {
                category: sorted(
                    self.metadata_context.temporal_code_map.get(category, set()),
                    key=str.casefold,
                )
                for category in AR_DATA_CATEGORIES
            },
            "dictionary_rows": [
                {
                    "excel_row": row.excel_row,
                    "family": row.family,
                    "code": row.code,
                    "default_group_name": row.default_group_name,
                    "temporal_products": list(row.temporal_products),
                    "selected_temporal_products": list(row.selected_temporal_products),
                    "initialized_by_default": row.initialized_by_default,
                }
                for row in self.dictionary_rows
            ],
            "groups": [
                {
                    "group_id": group.uid,
                    "name": group.name,
                    "key_code": group.key_code_text,
                    "key_codes": list(group.key_codes),
                    "origin": group.origin,
                    "source_dictionary_rows": list(group.source_dictionary_rows),
                    "source_family": group.source_family,
                    "source_code": group.source_code,
                    "temporal_products": list(group.temporal_products),
                    "selected_temporal_products": list(group.selected_temporal_products),
                    "initialized_by_default": group.initialized_by_default,
                }
                for group in self.groups
            ],
            "validation": {
                "n_groups": len(self.groups),
                "all_groups_named": True,
                "all_groups_have_key_code": True,
                "unique_group_names": True,
                "nonoverlapping_key_codes": True,
            },
        }

    def _update_project_manifest(
        self,
        output_path: Path,
        dictionary_snapshot_path: Path,
    ) -> None:
        manifest_name = self.config.get("project", {}).get(
            "manifest_name", "project_manifest.json"
        )
        manifest_path = self.project_dir / manifest_name
        manifest = read_json(manifest_path)

        generation = manifest.setdefault("clustering_ready_generation", {})
        generation["groups_setup"] = {
            "status": "completed",
            "path": output_path.relative_to(self.project_dir).as_posix(),
            "n_groups": len(self.groups),
            "data_dictionary_path": str(
                self.metadata_context.data_dictionary_path.resolve()
            ),
            "data_dictionary_snapshot_path": str(dictionary_snapshot_path.resolve()),
            "selected_categories": list(self.selected_categories),
            "updated_at": utc_now_iso(),
        }
        source = manifest.setdefault("source", {})
        source["data_dictionary_path"] = str(
            self.metadata_context.data_dictionary_path.resolve()
        )
        source["data_dictionary_reference"] = (
            self.metadata_context.data_dictionary_reference
        )
        source["data_dictionary_snapshot_path"] = str(
            dictionary_snapshot_path.resolve()
        )

        manifest["status"] = "cr_groups_configured"
        manifest["updated_at"] = utc_now_iso()
        write_json_atomic(manifest_path, manifest)

    def _save_groups(self, show_confirmation: bool = True) -> Path | None:
        try:
            dictionary_snapshot_path = self._snapshot_data_dictionary()
            payload = self._payload(dictionary_snapshot_path)
            output_path = self._groups_setup_path()
            write_json_atomic(output_path, payload)
            self._update_project_manifest(output_path, dictionary_snapshot_path)
            self.dirty = False
            self._refresh_groups_tree()
            self.status_var.set(f"Groups saved to {output_path}")
            if show_confirmation:
                messagebox.showinfo(
                    "Groups saved",
                    (
                        f"Saved {len(self.groups)} group(s).\n\n"
                        f"Configuration file:\n{output_path}\n\n"
                        f"Data dictionary snapshot:\n{dictionary_snapshot_path}"
                    ),
                    parent=self,
                )
            return output_path
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Cannot save groups", str(exc), parent=self)
            return None

    def _launch_groups_variables_setup(self) -> None:
        script_path = Path(__file__).resolve().parent / GROUPS_VARIABLES_SETUP_SCRIPT
        if not script_path.is_file():
            raise GroupsSetupError(
                f"Group variable assignment script not found: {script_path}"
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
            raise GroupsSetupError(
                f"Could not launch {GROUPS_VARIABLES_SETUP_SCRIPT}: {exc}"
            ) from exc

    def _save_and_close(self) -> None:
        if self._save_groups(show_confirmation=False) is None:
            return
        try:
            self._launch_groups_variables_setup()
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(
                "Cannot continue",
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
            "Save group changes before closing?",
            parent=self,
        )
        if answer is None:
            return
        if answer:
            if self._save_groups(show_confirmation=False) is None:
                return
        self.destroy()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Initialize and edit variable groups for clustering ready data generation."
    )
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-loader-input-root", required=False, default=None)
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()

    try:
        (
            project_dir,
            config_path,
            data_loader_input_root,
            data_loader_version,
            config,
            manifest,
        ) = resolve_runtime_context(
            project_dir=Path(args.project_dir),
            config_path=Path(args.config),
            cli_data_loader_input_root=args.data_loader_input_root,
        )

        app = GroupsSetupApp(
            project_dir=project_dir,
            config_path=config_path,
            data_loader_input_root=data_loader_input_root,
            data_loader_version=data_loader_version,
            config=config,
            manifest=manifest,
        )
    except Exception as exc:  # noqa: BLE001
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Cannot start group setup",
            str(exc),
            parent=root,
        )
        root.destroy()
        return 1

    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())