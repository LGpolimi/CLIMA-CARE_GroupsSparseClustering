from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any


MODULE_NAME = "ClusteringModule"
SELECTION_SCHEMA_VERSION = "2.1"
SELECTION_FILE_NAME = "cr_data_generation_selection.json"
GROUPS_SETUP_SCRIPT = "GroupsSetup.py"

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

CATEGORY_ALIASES = {
    "daily": ("daily",),
    "monthly": ("monthly",),
    "yearly": ("yearly", "annual"),
    "versioned": ("versioned",),
    "longterm": ("longterm", "long_term", "long-term", "long term"),
}

DATA_FILES_METADATA_NAME = "data_files.json"


class CRDataGenerationError(RuntimeError):
    """Raised when clustering ready source selection cannot continue."""


@dataclass(frozen=True)
class ARDataSource:
    """One logical Analysis Ready Data product available for selection."""

    category: str
    path: Path
    format: str
    discovery_source: str
    metadata_path: Path | None = None

    @property
    def is_dataset_directory(self) -> bool:
        return self.path.is_dir()


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise CRDataGenerationError(f"JSON file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise CRDataGenerationError(f"Invalid JSON in {path}: {exc}") from exc

    if not isinstance(data, dict):
        raise CRDataGenerationError(f"Expected a JSON object in {path}.")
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


def normalize_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def normalize_category(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    normalized = normalize_text(value)
    for category, aliases in CATEGORY_ALIASES.items():
        if normalized == normalize_text(category):
            return category
        if normalized in {normalize_text(alias) for alias in aliases}:
            return category
    return None


def locate_named_file(root: Path, file_name: str) -> Path | None:
    """Locate a metadata file, preferring shallow paths."""
    direct = root / file_name
    if direct.is_file():
        return direct.resolve()

    candidates = sorted(
        (path.resolve() for path in root.rglob(file_name) if path.is_file()),
        key=lambda path: (len(path.relative_to(root).parts), str(path).lower()),
    )
    return candidates[0] if candidates else None


def resolve_metadata_entry_path(
    root: Path,
    metadata_path: Path,
    entry: dict[str, Any],
) -> Path | None:
    """Resolve absolute_path or relative_path recorded in data_files.json."""
    absolute_value = entry.get("absolute_path")
    if isinstance(absolute_value, str) and absolute_value.strip():
        absolute_candidate = Path(absolute_value).expanduser()
        if absolute_candidate.exists():
            return absolute_candidate.resolve()

    relative_value = entry.get("relative_path")
    if isinstance(relative_value, str) and relative_value.strip():
        relative_path = Path(relative_value)
        candidates = (
            root / relative_path,
            metadata_path.parent / relative_path,
            metadata_path.parent.parent / relative_path,
        )
        for candidate in candidates:
            if candidate.exists():
                return candidate.resolve()

    return None


def source_contains_parquet(path: Path) -> bool:
    if path.is_file():
        return path.suffix.lower() == ".parquet"
    if path.is_dir():
        return any(candidate.is_file() for candidate in path.rglob("*.parquet"))
    return False


def discover_from_data_files_metadata(root: Path) -> dict[str, list[ARDataSource]]:
    """Use data_files.json as the authoritative source inventory when available."""
    resolved: dict[str, list[ARDataSource]] = {
        category: [] for category in AR_DATA_CATEGORIES
    }

    metadata_path = locate_named_file(root, DATA_FILES_METADATA_NAME)
    if metadata_path is None:
        return resolved

    payload = read_json(metadata_path)

    for key, value in payload.items():
        category = normalize_category(key)
        if category is None or not isinstance(value, dict):
            continue

        logical_name = normalize_category(value.get("logical_name"))
        if logical_name is not None:
            category = logical_name

        source_path = resolve_metadata_entry_path(root, metadata_path, value)
        if source_path is None or not source_contains_parquet(source_path):
            continue

        source_format = str(value.get("format") or (
            "parquet_dataset" if source_path.is_dir() else "parquet"
        ))
        resolved[category].append(
            ARDataSource(
                category=category,
                path=source_path,
                format=source_format,
                discovery_source="data_files.json",
                metadata_path=metadata_path,
            )
        )

    for category in AR_DATA_CATEGORIES:
        deduplicated: dict[str, ARDataSource] = {}
        for source in resolved[category]:
            deduplicated[str(source.path).casefold()] = source
        resolved[category] = sorted(
            deduplicated.values(), key=lambda item: str(item.path).lower()
        )

    return resolved


def category_match_score(path: Path, root: Path, category: str) -> int:
    aliases = CATEGORY_ALIASES[category]
    alias_norms = {normalize_text(alias) for alias in aliases}

    name = path.stem if path.is_file() else path.name
    name_norm = normalize_text(name)
    try:
        relative = path.relative_to(root)
        parent_norms = [normalize_text(part) for part in relative.parts[:-1]]
    except ValueError:
        parent_norms = []

    if name_norm in alias_norms:
        return 100

    tokens = set(name_norm.split("_"))
    if any(alias in tokens for alias in alias_norms):
        return 90

    for alias in alias_norms:
        if name_norm.startswith(alias + "_") or name_norm.endswith("_" + alias):
            return 80

    for parent in reversed(parent_norms):
        if parent in alias_norms:
            return 70
        if any(alias in set(parent.split("_")) for alias in alias_norms):
            return 60

    return 0


def discover_from_filesystem(root: Path) -> dict[str, list[ARDataSource]]:
    """Fallback discovery for older ARData structures without data_files.json."""
    matches: dict[str, list[tuple[int, ARDataSource]]] = {
        category: [] for category in AR_DATA_CATEGORIES
    }

    candidates: list[Path] = []
    candidates.extend(path.resolve() for path in root.rglob("*.parquet") if path.is_file())

    for directory in (path.resolve() for path in root.rglob("*") if path.is_dir()):
        if source_contains_parquet(directory):
            candidates.append(directory)

    seen: set[str] = set()
    for candidate in candidates:
        key = str(candidate).casefold()
        if key in seen:
            continue
        seen.add(key)

        for category in AR_DATA_CATEGORIES:
            score = category_match_score(candidate, root, category)
            if score <= 0:
                continue
            matches[category].append(
                (
                    score,
                    ARDataSource(
                        category=category,
                        path=candidate,
                        format="parquet_dataset" if candidate.is_dir() else "parquet",
                        discovery_source="filesystem_fallback",
                    ),
                )
            )

    resolved: dict[str, list[ARDataSource]] = {}
    for category, values in matches.items():
        values.sort(key=lambda item: (-item[0], str(item[1].path).lower()))
        resolved[category] = [source for _, source in values]
    return resolved


def discover_ar_data_sources(root: Path) -> dict[str, list[ARDataSource]]:
    """Discover logical ARData products, preferring metadata over filename inference."""
    metadata_sources = discover_from_data_files_metadata(root)
    fallback_sources = discover_from_filesystem(root)

    resolved: dict[str, list[ARDataSource]] = {}
    for category in AR_DATA_CATEGORIES:
        if metadata_sources[category]:
            resolved[category] = metadata_sources[category]
        else:
            resolved[category] = fallback_sources[category]
    return resolved


def relative_display(path: Path, root: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _extract_data_loader_root(manifest: dict[str, Any]) -> Path | None:
    source = manifest.get("source", {})
    if isinstance(source, dict):
        for key in (
            "data_loader_input_root",
            "path",
            "data_loader_project_path",
        ):
            value = source.get(key)
            if isinstance(value, str) and value.strip():
                return Path(value).expanduser()
    return None


def _extract_data_loader_version(manifest: dict[str, Any]) -> str:
    source = manifest.get("source", {})
    if isinstance(source, dict):
        value = source.get("data_loader_version")
        if isinstance(value, str) and re.fullmatch(r"\d+\.\d+\.\d+", value.strip()):
            return value.strip()

    lineage = manifest.get("lineage", {})
    if isinstance(lineage, dict):
        value = lineage.get("data_loader_version")
        if isinstance(value, str) and re.fullmatch(r"\d+\.\d+\.\d+", value.strip()):
            return value.strip()

    version = manifest.get("version")
    if isinstance(version, str):
        match = re.fullmatch(r"(\d+\.\d+\.\d+)\.\d+", version.strip())
        if match:
            return match.group(1)

    raise CRDataGenerationError(
        "Could not resolve the three component Data Loader version from the project manifest."
    )


def resolve_runtime_context(
    project_dir: Path,
    config_path: Path,
    cli_data_loader_input_root: str | None,
    cli_data_loader_version: str | None,
) -> tuple[Path, Path, Path, str, dict[str, Any], dict[str, Any]]:
    project_dir = project_dir.expanduser().resolve()
    config_path = config_path.expanduser().resolve()

    if not project_dir.is_dir():
        raise CRDataGenerationError(f"Project directory not found: {project_dir}")
    if not config_path.is_file():
        raise CRDataGenerationError(f"Configuration file not found: {config_path}")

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
        raise CRDataGenerationError(
            "Could not resolve the Data Loader input root from the project manifest or configuration."
        )

    data_loader_input_root = data_loader_input_root.resolve()
    if not data_loader_input_root.is_dir():
        raise CRDataGenerationError(
            f"Data Loader input root not found: {data_loader_input_root}"
        )

    if cli_data_loader_version:
        data_loader_version = cli_data_loader_version.strip()
        if not re.fullmatch(r"\d+\.\d+\.\d+", data_loader_version):
            raise CRDataGenerationError(
                "The Data Loader version override must use three components, for example 1.0.1."
            )
    else:
        data_loader_version = _extract_data_loader_version(manifest)

    return (
        project_dir,
        config_path,
        data_loader_input_root,
        data_loader_version,
        config,
        manifest,
    )


def get_logs_directory(project_dir: Path, config: dict[str, Any]) -> Path:
    name = (
        config.get("project", {})
        .get("subdirectories", {})
        .get("logs", "logs")
    )
    return project_dir / name


def update_project_manifest(
    project_dir: Path,
    config: dict[str, Any],
    data_loader_version: str,
    selected_sources: dict[str, ARDataSource],
) -> None:
    manifest_name = config.get("project", {}).get("manifest_name", "project_manifest.json")
    manifest_path = project_dir / manifest_name
    manifest = read_json(manifest_path)

    source = manifest.setdefault("source", {})
    source["data_loader_version"] = data_loader_version
    source["selected_ar_data_categories"] = list(selected_sources.keys())
    source["selected_ar_data_sources"] = {
        category: {
            "path": str(item.path.resolve()),
            "format": item.format,
            "discovery_source": item.discovery_source,
            "metadata_path": str(item.metadata_path.resolve()) if item.metadata_path else None,
        }
        for category, item in selected_sources.items()
    }

    # Backward compatible path-only view used by earlier development builds.
    source["selected_ar_data_files"] = {
        category: str(item.path.resolve())
        for category, item in selected_sources.items()
    }

    manifest["status"] = "cr_data_source_selected"
    manifest["updated_at"] = utc_now_iso()
    write_json_atomic(manifest_path, manifest)


def write_selection_log(
    project_dir: Path,
    config: dict[str, Any],
    data_loader_input_root: Path,
    data_loader_version: str,
    discovered_sources: dict[str, list[ARDataSource]],
    selected_sources: dict[str, ARDataSource],
) -> Path:
    log_path = get_logs_directory(project_dir, config) / SELECTION_FILE_NAME

    metadata_files = sorted(
        {
            str(source.metadata_path.resolve())
            for candidates in discovered_sources.values()
            for source in candidates
            if source.metadata_path is not None
        }
    )

    payload = {
        "schema_version": SELECTION_SCHEMA_VERSION,
        "module": MODULE_NAME,
        "stage": "clustering_ready_source_selection",
        "saved_at": utc_now_iso(),
        "data_loader_input_root": str(data_loader_input_root.resolve()),
        "data_loader_version": data_loader_version,
        "metadata_files_used": metadata_files,
        "available_categories": {
            category: [
                {
                    "path": str(source.path.resolve()),
                    "format": source.format,
                    "discovery_source": source.discovery_source,
                    "metadata_path": (
                        str(source.metadata_path.resolve())
                        if source.metadata_path is not None
                        else None
                    ),
                }
                for source in candidates
            ]
            for category, candidates in discovered_sources.items()
        },
        "selected_categories": list(selected_sources.keys()),
        "selected_sources": {
            category: {
                "path": str(source.path.resolve()),
                "format": source.format,
                "discovery_source": source.discovery_source,
                "metadata_path": (
                    str(source.metadata_path.resolve())
                    if source.metadata_path is not None
                    else None
                ),
            }
            for category, source in selected_sources.items()
        },
        # Kept for compatibility with GroupsSetup and prior logs.
        "selected_files": {
            category: str(source.path.resolve())
            for category, source in selected_sources.items()
        },
    }
    write_json_atomic(log_path, payload)
    return log_path


def launch_groups_setup(
    code_root: Path,
    project_dir: Path,
    config_path: Path,
    config: dict[str, Any],
) -> None:
    script_path = code_root / GROUPS_SETUP_SCRIPT
    if not script_path.is_file():
        raise CRDataGenerationError(
            f"Group setup script not found: {script_path}"
        )

    interpreter = str(
        config.get("runtime", {}).get("python_interpreter", "") or sys.executable
    ).strip()

    command = [
        interpreter,
        str(script_path),
        "--project-dir",
        str(project_dir.resolve()),
        "--config",
        str(config_path.resolve()),
    ]

    try:
        subprocess.Popen(command, cwd=code_root)
    except OSError as exc:
        raise CRDataGenerationError(
            f"Could not launch {GROUPS_SETUP_SCRIPT} with interpreter {interpreter}: {exc}"
        ) from exc


class CRDataGenerationApp(tk.Tk):
    """Stage 1 GUI, select which logical ARData temporal products will be used."""

    def __init__(
        self,
        project_dir: Path,
        config_path: Path,
        data_loader_input_root: Path,
        data_loader_version: str,
        config: dict[str, Any],
    ) -> None:
        super().__init__()

        self.project_dir = project_dir.resolve()
        self.config_path = config_path.resolve()
        self.data_loader_input_root = data_loader_input_root.resolve()
        self.data_loader_version = data_loader_version
        self.config = config
        self.code_root = Path(__file__).resolve().parent

        self.discovered_sources = discover_ar_data_sources(self.data_loader_input_root)

        self.selection_vars: dict[str, tk.BooleanVar] = {}
        self.source_vars: dict[str, tk.StringVar] = {}
        self.combo_boxes: dict[str, ttk.Combobox] = {}
        self.status_labels: dict[str, ttk.Label] = {}
        self.check_buttons: dict[str, ttk.Checkbutton] = {}
        self.status_var = tk.StringVar(value="Select the ARData products to use")

        self.title("CLIMA CARE WP2 | Clustering Ready Data Generation")
        self.geometry("1040x590")
        self.minsize(900, 520)

        self._build_gui()
        self._initialize_selection_state()

    def _build_gui(self) -> None:
        container = ttk.Frame(self, padding=18)
        container.pack(fill="both", expand=True)
        container.columnconfigure(2, weight=1)

        ttk.Label(
            container,
            text="Clustering ready data generation",
            font=("TkDefaultFont", 14, "bold"),
        ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 6))

        ttk.Label(
            container,
            text=(
                "Step 1, select which Analysis Ready Data products will be used. "
                "Daily and monthly products are excluded by default because expanding them by date can create a very large number of clustering features. "
                "The inventory is read from ARData metadata when available, with filesystem discovery used only as a fallback."
            ),
            wraplength=960,
            justify="left",
        ).grid(row=1, column=0, columnspan=4, sticky="w", pady=(0, 14))

        ttk.Label(container, text="Data Loader input root").grid(
            row=2, column=0, sticky="nw", padx=(0, 10), pady=3
        )
        root_entry = ttk.Entry(container)
        root_entry.insert(0, str(self.data_loader_input_root))
        root_entry.configure(state="readonly")
        root_entry.grid(row=2, column=1, columnspan=3, sticky="ew", pady=3)

        ttk.Label(container, text="Data Loader version").grid(
            row=3, column=0, sticky="w", padx=(0, 10), pady=3
        )
        ttk.Label(container, text=self.data_loader_version).grid(
            row=3, column=1, columnspan=3, sticky="w", pady=3
        )

        ttk.Separator(container, orient="horizontal").grid(
            row=4, column=0, columnspan=4, sticky="ew", pady=14
        )

        ttk.Label(container, text="Use", font=("TkDefaultFont", 10, "bold")).grid(
            row=5, column=0, sticky="w", padx=(0, 10)
        )
        ttk.Label(container, text="ARData type", font=("TkDefaultFont", 10, "bold")).grid(
            row=5, column=1, sticky="w", padx=(0, 10)
        )
        ttk.Label(container, text="Resolved source", font=("TkDefaultFont", 10, "bold")).grid(
            row=5, column=2, sticky="w", padx=(0, 10)
        )
        ttk.Label(container, text="Status", font=("TkDefaultFont", 10, "bold")).grid(
            row=5, column=3, sticky="w"
        )

        for offset, category in enumerate(AR_DATA_CATEGORIES, start=6):
            selection_var = tk.BooleanVar(value=False)
            source_var = tk.StringVar(value="")
            self.selection_vars[category] = selection_var
            self.source_vars[category] = source_var

            check = ttk.Checkbutton(
                container,
                variable=selection_var,
                command=lambda c=category: self._on_category_toggle(c),
            )
            check.grid(row=offset, column=0, sticky="w", padx=(0, 10), pady=6)
            self.check_buttons[category] = check

            ttk.Label(container, text=CATEGORY_LABELS[category]).grid(
                row=offset, column=1, sticky="w", padx=(0, 10), pady=6
            )

            combo = ttk.Combobox(
                container,
                textvariable=source_var,
                state="readonly",
                width=76,
            )
            combo.grid(row=offset, column=2, sticky="ew", padx=(0, 10), pady=6)
            self.combo_boxes[category] = combo

            status_label = ttk.Label(container, text="")
            status_label.grid(row=offset, column=3, sticky="w", pady=6)
            self.status_labels[category] = status_label

        actions = ttk.Frame(container)
        actions.grid(row=11, column=0, columnspan=4, sticky="ew", pady=(16, 8))
        actions.columnconfigure(3, weight=1)

        ttk.Button(
            actions,
            text="Select all available",
            command=self._select_all_available,
        ).grid(row=0, column=0, sticky="w", padx=(0, 8))

        ttk.Button(
            actions,
            text="Clear all",
            command=self._clear_all,
        ).grid(row=0, column=1, sticky="w", padx=(0, 8))

        ttk.Button(
            actions,
            text="Refresh detection",
            command=self._refresh_detection,
        ).grid(row=0, column=2, sticky="w")

        ttk.Separator(container, orient="horizontal").grid(
            row=12, column=0, columnspan=4, sticky="ew", pady=12
        )

        ttk.Label(container, textvariable=self.status_var).grid(
            row=13, column=0, columnspan=3, sticky="w"
        )

        ttk.Button(
            container,
            text="Continue to group setup",
            command=self._continue,
        ).grid(row=13, column=3, sticky="e", ipadx=14, ipady=5)

    def _source_display(self, source: ARDataSource) -> str:
        path_text = relative_display(source.path, self.data_loader_input_root)
        if source.path.is_dir():
            return f"{path_text}  [dataset directory]"
        return path_text

    def _initialize_selection_state(self) -> None:
        any_available = False

        for category in AR_DATA_CATEGORIES:
            candidates = self.discovered_sources[category]
            combo = self.combo_boxes[category]
            check = self.check_buttons[category]
            status_label = self.status_labels[category]

            display_values = [self._source_display(source) for source in candidates]
            combo["values"] = display_values

            if not candidates:
                self.selection_vars[category].set(False)
                self.source_vars[category].set("")
                check.configure(state="disabled")
                combo.configure(state="disabled")
                status_label.configure(text="Not found")
                continue

            any_available = True
            check.configure(state="normal")
            combo.configure(state="readonly")
            self.source_vars[category].set(display_values[0])
            self.selection_vars[category].set(category not in {"daily", "monthly"})

            primary = candidates[0]
            source_status = "Metadata" if primary.discovery_source == "data_files.json" else "Fallback"
            if category in {"daily", "monthly"}:
                status_label.configure(text=f"{source_status}, opt in")
            elif len(candidates) == 1:
                status_label.configure(text=source_status)
            else:
                status_label.configure(text=f"{len(candidates)} candidates")

        if any_available:
            self.status_var.set(
                "Yearly, versioned, and long term products are selected by default. Daily and monthly are opt in because temporal expansion can create very large feature sets."
            )
        else:
            self.status_var.set(
                "No daily, monthly, yearly, versioned, or long term ARData products were detected."
            )

    def _selected_source_for_category(self, category: str) -> ARDataSource:
        selected_display = self.source_vars[category].get().strip()
        if not selected_display:
            raise CRDataGenerationError(
                f"No source is selected for {CATEGORY_LABELS[category]}."
            )

        for source in self.discovered_sources[category]:
            if self._source_display(source) == selected_display:
                return source

        raise CRDataGenerationError(
            f"The selected source for {CATEGORY_LABELS[category]} is no longer available."
        )

    def _collect_selected_sources(self) -> dict[str, ARDataSource]:
        selected: dict[str, ARDataSource] = {}
        for category in AR_DATA_CATEGORIES:
            if not self.selection_vars[category].get():
                continue

            source = self._selected_source_for_category(category)
            if not source.path.exists():
                raise CRDataGenerationError(f"Selected source not found: {source.path}")
            if not source_contains_parquet(source.path):
                raise CRDataGenerationError(
                    f"Selected source contains no Parquet data: {source.path}"
                )
            selected[category] = source

        if not selected:
            raise CRDataGenerationError(
                "Select at least one Analysis Ready Data product before continuing."
            )

        return selected

    def _on_category_toggle(self, category: str) -> None:
        if category not in {"daily", "monthly"}:
            return
        if not self.selection_vars[category].get():
            return

        label = CATEGORY_LABELS[category]
        proceed = messagebox.askyesno(
            f"{label} product warning",
            (
                f"Selecting {label.lower()} data will expand each source variable into a separate time stamped feature for every available period. "
                "This can generate a very large number of clustering features, substantially increasing memory use, computation time, and model complexity. "
                "This choice is discouraged unless the high temporal resolution is specifically required.\n\n"
                f"Keep {label.lower()} selected?"
            ),
            parent=self,
        )
        if not proceed:
            self.selection_vars[category].set(False)

    def _select_all_available(self) -> None:
        for category in ("yearly", "versioned", "longterm"):
            if self.discovered_sources[category]:
                self.selection_vars[category].set(True)

        discouraged = [
            category for category in ("daily", "monthly")
            if self.discovered_sources[category]
        ]
        if discouraged:
            labels = ", ".join(CATEGORY_LABELS[value] for value in discouraged)
            proceed = messagebox.askyesno(
                "High dimensional temporal products",
                (
                    f"{labels} are available but are excluded by default. Selecting them will create time stamped features for every available period and can produce a very large feature set. "
                    "Their use is discouraged unless specifically needed.\n\nSelect them as well?"
                ),
                parent=self,
            )
            if proceed:
                for category in discouraged:
                    self.selection_vars[category].set(True)

    def _clear_all(self) -> None:
        for category in AR_DATA_CATEGORIES:
            self.selection_vars[category].set(False)

    def _refresh_detection(self) -> None:
        self.discovered_sources = discover_ar_data_sources(self.data_loader_input_root)
        self._initialize_selection_state()

    def _continue(self) -> None:
        try:
            selected_sources = self._collect_selected_sources()

            discouraged_selected = [
                category for category in ("daily", "monthly")
                if category in selected_sources
            ]
            if discouraged_selected:
                labels = ", ".join(CATEGORY_LABELS[value] for value in discouraged_selected)
                proceed = messagebox.askyesno(
                    "Confirm high dimensional temporal products",
                    (
                        f"{labels} will be expanded into individual time stamped features in the variable setup stage. "
                        "This can generate a very large number of features and is discouraged unless required by the analysis.\n\nContinue with this selection?"
                    ),
                    parent=self,
                )
                if not proceed:
                    return

            log_path = write_selection_log(
                project_dir=self.project_dir,
                config=self.config,
                data_loader_input_root=self.data_loader_input_root,
                data_loader_version=self.data_loader_version,
                discovered_sources=self.discovered_sources,
                selected_sources=selected_sources,
            )
            update_project_manifest(
                project_dir=self.project_dir,
                config=self.config,
                data_loader_version=self.data_loader_version,
                selected_sources=selected_sources,
            )

            launch_groups_setup(
                code_root=self.code_root,
                project_dir=self.project_dir,
                config_path=self.config_path,
                config=self.config,
            )

            self.status_var.set(
                f"Saved {len(selected_sources)} ARData product(s), group setup launched"
            )

            messagebox.showinfo(
                "ARData selection saved",
                (
                    f"The selected ARData products were saved to:\n{log_path}\n\n"
                    f"{GROUPS_SETUP_SCRIPT} has been launched."
                ),
                parent=self,
            )
            self.destroy()

        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Cannot continue", str(exc), parent=self)
            self.status_var.set("Source selection failed")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select the Analysis Ready Data products used to generate a clustering ready dataset."
        )
    )
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--data-loader-input-root", required=False, default=None)
    parser.add_argument("--data-loader-version", required=False, default=None)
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
            _manifest,
        ) = resolve_runtime_context(
            project_dir=Path(args.project_dir),
            config_path=Path(args.config),
            cli_data_loader_input_root=args.data_loader_input_root,
            cli_data_loader_version=args.data_loader_version,
        )

        app = CRDataGenerationApp(
            project_dir=project_dir,
            config_path=config_path,
            data_loader_input_root=data_loader_input_root,
            data_loader_version=data_loader_version,
            config=config,
        )
    except Exception as exc:  # noqa: BLE001
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Cannot start clustering ready generation",
            str(exc),
            parent=root,
        )
        root.destroy()
        return 1

    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())