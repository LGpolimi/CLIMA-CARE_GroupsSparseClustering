from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from typing import Any


MODULE_NAME = "ClusteringModule"
CONFIG_FILE_NAME = "ClusteringConfig.json"
VERSIONING_FILE_NAME = "ClusteringVersioning.json"

DEFAULT_CONFIG: dict[str, Any] = {
    "schema_version": "1.4",
    "module": MODULE_NAME,
    "paths": {
        "data_loader_input_root": "",
        "output_root": "",
    },
    "scripts": {
        "compute_clustering_ready": "CRDataGenerationGUI.py",
        "run_clustering": "ClusteringRunGUI.py",
    },
    "project": {
        "manifest_name": "project_manifest.json",
        "subdirectories": {
            "source_snapshot": "source_snapshot",
            "clustering_ready": "clustering_ready",
            "results": "results",
            "logs": "logs",
        },
    },
    "source_snapshot": {
        "top_level_patterns": ["*.json", "*.yaml", "*.yml"],
        "directories": ["logs", "metadata"],
    },
    "clustering_ready": {
        "uid_field": "LMB0A_IDcu",
        "parquet_extension": ".parquet",
        "lookup_extension": ".json",
    },
    "runtime": {
        "python_interpreter": "",
        "strict_project_under_output_root": True,
    },
}

DEFAULT_VERSIONING: dict[str, Any] = {
    "schema_version": "2.0",
    "module": MODULE_NAME,
    "versioning_scheme": "data_major.data_minor.data_loader.clustering",
    "last_updated": None,
    "projects": {},
}


class ClusteringMainError(RuntimeError):
    pass


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise ClusteringMainError(f"JSON file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ClusteringMainError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ClusteringMainError(f"Expected a JSON object in {path}.")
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


def deep_merge(defaults: dict[str, Any], supplied: dict[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for key, default_value in defaults.items():
        if key not in supplied:
            merged[key] = default_value
        elif isinstance(default_value, dict) and isinstance(supplied[key], dict):
            merged[key] = deep_merge(default_value, supplied[key])
        else:
            merged[key] = supplied[key]
    for key, value in supplied.items():
        if key not in merged:
            merged[key] = value
    return merged


def migrate_config(config: dict[str, Any]) -> dict[str, Any]:
    paths = config.setdefault("paths", {})

    # Preserve an existing configured path from older configurations.
    if not paths.get("data_loader_input_root"):
        legacy_value = paths.get("data_loader_output_root") or paths.get("data_root")
        if legacy_value:
            paths["data_loader_input_root"] = legacy_value

    paths.pop("data_loader_output_root", None)
    paths.pop("data_root", None)

    scripts = config.setdefault("scripts", {})
    scripts["compute_clustering_ready"] = "CRDataGenerationGUI.py"
    scripts["run_clustering"] = "ClusteringRunGUI.py"
    scripts.pop("load_clustering_ready", None)

    project = config.setdefault("project", {})
    project.pop("folder_pattern", None)

    config["schema_version"] = "1.4"
    config["module"] = MODULE_NAME
    return deep_merge(DEFAULT_CONFIG, config)


def migrate_versioning(versioning: dict[str, Any]) -> dict[str, Any]:
    if versioning.get("schema_version") == "2.0" and "projects" in versioning:
        return deep_merge(DEFAULT_VERSIONING, versioning)

    # Old entries cannot be safely mapped to data lineage, preserve them separately.
    migrated = dict(DEFAULT_VERSIONING)
    old_projects = versioning.get("projects", {})
    if old_projects:
        migrated["legacy_projects"] = old_projects
    migrated["last_updated"] = utc_now_iso()
    return migrated


def ensure_control_files(code_root: Path) -> tuple[Path, Path]:
    config_path = code_root / CONFIG_FILE_NAME
    versioning_path = code_root / VERSIONING_FILE_NAME

    if config_path.exists():
        config = migrate_config(read_json(config_path))
    else:
        config = dict(DEFAULT_CONFIG)
    write_json_atomic(config_path, config)

    if versioning_path.exists():
        versioning = migrate_versioning(read_json(versioning_path))
    else:
        versioning = dict(DEFAULT_VERSIONING)
    write_json_atomic(versioning_path, versioning)

    return config_path, versioning_path


def sanitize_project_name(name: str) -> str:
    cleaned = name.strip()
    cleaned = re.sub(r"\s+", "_", cleaned)
    cleaned = re.sub(r"[^A-Za-z0-9_.]", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_.")
    if not cleaned:
        raise ClusteringMainError("Enter a valid project name.")
    return cleaned


def is_within(candidate: Path, root: Path) -> bool:
    try:
        candidate.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def validate_directory(path_text: str, label: str) -> Path:
    if not path_text.strip():
        raise ClusteringMainError(f"Select the {label}.")
    path = Path(path_text).expanduser().resolve()
    if not path.is_dir():
        raise ClusteringMainError(f"The selected {label} is not a valid directory: {path}")
    return path


def _version_from_text(text: str) -> str | None:
    matches = re.findall(r"(?<!\d)(\d+\.\d+\.\d+)(?!\.\d)", text)
    return matches[-1] if matches else None


def _version_from_mapping(data: Any) -> str | None:
    if isinstance(data, dict):
        for key in (
            "data_loader_version",
            "dataloader_version",
            "ar_data_version",
            "ardata_version",
            "version",
        ):
            value = data.get(key)
            if isinstance(value, str):
                found = _version_from_text(value)
                if found:
                    return found

        data_version = data.get("data_version")
        loader_revision = data.get("data_loader_revision", data.get("data_loader_version"))
        if isinstance(data_version, str) and re.fullmatch(r"\d+\.\d+", data_version.strip()):
            if isinstance(loader_revision, int) or (
                isinstance(loader_revision, str) and loader_revision.strip().isdigit()
            ):
                return f"{data_version.strip()}.{int(loader_revision)}"

        for value in data.values():
            found = _version_from_mapping(value)
            if found:
                return found

    elif isinstance(data, list):
        for item in data:
            found = _version_from_mapping(item)
            if found:
                return found
    return None


def detect_data_loader_version(data_loader_input_root: Path) -> str:
    # First use the root folder name or one of its closest parent names.
    for candidate in (data_loader_input_root, *list(data_loader_input_root.parents)[:2]):
        found = _version_from_text(candidate.name)
        if found:
            return found

    # Then inspect JSON metadata under the root, preferring shallow files.
    json_files = sorted(
        (path for path in data_loader_input_root.rglob("*.json") if path.is_file()),
        key=lambda path: (len(path.relative_to(data_loader_input_root).parts), str(path).lower()),
    )
    for path in json_files[:100]:
        try:
            found = _version_from_mapping(read_json(path))
        except ClusteringMainError:
            continue
        if found:
            return found

    raise ClusteringMainError(
        "Could not determine the three component Data Loader version from the configured "
        "Data Loader input root. Expected a version such as 1.0.1 in the folder name or "
        "in JSON metadata below that root."
    )


def split_data_loader_version(version: str) -> tuple[int, int, int]:
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version.strip())
    if not match:
        raise ClusteringMainError(
            f"Invalid Data Loader version '{version}'. Expected three components, for example 1.0.1."
        )
    return tuple(int(part) for part in match.groups())


def next_clustering_revision(
    project_name: str,
    data_loader_version: str,
    versioning: dict[str, Any],
) -> int:
    project_entry = versioning.get("projects", {}).get(project_name, {})
    source_entry = project_entry.get("source_versions", {}).get(data_loader_version, {})
    return int(source_entry.get("latest_clustering_revision", 0)) + 1


def copy_source_snapshot(
    source_root: Path,
    snapshot_root: Path,
    config: dict[str, Any],
) -> list[str]:
    snapshot_root.mkdir(parents=True, exist_ok=True)
    snapshot_config = config["source_snapshot"]
    copied_relative_paths: list[str] = []

    for pattern in snapshot_config.get("top_level_patterns", []):
        for source_path in sorted(source_root.glob(pattern)):
            if source_path.is_file():
                destination = snapshot_root / source_path.name
                shutil.copy2(source_path, destination)
                copied_relative_paths.append(destination.relative_to(snapshot_root).as_posix())

    for directory_name in snapshot_config.get("directories", []):
        source_directory = source_root / directory_name
        if not source_directory.is_dir():
            continue
        destination_directory = snapshot_root / directory_name
        shutil.copytree(
            source_directory,
            destination_directory,
            dirs_exist_ok=True,
            copy_function=shutil.copy2,
        )
        for copied_file in destination_directory.rglob("*"):
            if copied_file.is_file():
                copied_relative_paths.append(
                    copied_file.relative_to(snapshot_root).as_posix()
                )

    return sorted(set(copied_relative_paths))


def create_compute_project(
    project_name: str,
    data_loader_input_root: Path,
    output_root: Path,
    config: dict[str, Any],
    versioning_path: Path,
) -> tuple[Path, str]:
    safe_name = sanitize_project_name(project_name)
    project_dir = output_root / safe_name
    if project_dir.exists():
        raise ClusteringMainError(
            f"A clustering project named '{safe_name}' already exists in the output root. "
            "Choose a different project name."
        )

    data_loader_version = detect_data_loader_version(data_loader_input_root)
    major, minor, loader_revision = split_data_loader_version(data_loader_version)

    versioning = migrate_versioning(read_json(versioning_path))
    clustering_revision = next_clustering_revision(safe_name, data_loader_version, versioning)
    clustering_version = f"{major}.{minor}.{loader_revision}.{clustering_revision}"
    created_at = utc_now_iso()
    subdirectories = config["project"]["subdirectories"]

    try:
        project_dir.mkdir(parents=True, exist_ok=False)
        project_paths: dict[str, Path] = {}
        for key, relative_name in subdirectories.items():
            path = project_dir / relative_name
            path.mkdir(parents=True, exist_ok=False)
            project_paths[key] = path

        copied_snapshot_files = copy_source_snapshot(
            source_root=data_loader_input_root,
            snapshot_root=project_paths["source_snapshot"],
            config=config,
        )

        manifest = {
            "schema_version": "1.2",
            "module": MODULE_NAME,
            "project_name": safe_name,
            "project_folder": safe_name,
            "created_at": created_at,
            "updated_at": created_at,
            "status": "initialized",
            "version": clustering_version,
            "version_lineage": {
                "original_data_version": f"{major}.{minor}",
                "data_loader_revision": loader_revision,
                "data_loader_version": data_loader_version,
                "clustering_revision": clustering_revision,
                "clustering_version": clustering_version,
            },
            "source": {
                "path": str(data_loader_input_root.resolve()),
                "data_loader_input_root": str(data_loader_input_root.resolve()),
                "data_loader_version": data_loader_version,
                "source_snapshot_directory": subdirectories["source_snapshot"],
                "snapshot_files": copied_snapshot_files,
                "full_source_data_duplicated": False,
            },
            "paths": {
                "clustering_ready": subdirectories["clustering_ready"],
                "results": subdirectories["results"],
                "logs": subdirectories["logs"],
            },
        }
        write_json_atomic(project_dir / config["project"]["manifest_name"], manifest)

        projects = versioning.setdefault("projects", {})
        project_entry = projects.setdefault(safe_name, {"source_versions": {}})
        source_versions = project_entry.setdefault("source_versions", {})
        source_entry = source_versions.setdefault(
            data_loader_version,
            {"latest_clustering_revision": 0, "runs": []},
        )
        source_entry["latest_clustering_revision"] = clustering_revision
        source_entry.setdefault("runs", []).append(
            {
                "clustering_revision": clustering_revision,
                "clustering_version": clustering_version,
                "project_folder": safe_name,
                "created_at": created_at,
                "data_loader_input_root": str(data_loader_input_root.resolve()),
                "status": "initialized",
            }
        )
        project_entry["latest_version"] = clustering_version
        versioning["last_updated"] = created_at
        write_json_atomic(versioning_path, versioning)

    except Exception:
        shutil.rmtree(project_dir, ignore_errors=True)
        raise

    return project_dir, clustering_version


def launch_generation_gui(
    code_root: Path,
    config_path: Path,
    project_dir: Path,
    config: dict[str, Any],
) -> None:
    script_name = config["scripts"]["compute_clustering_ready"]
    script_path = code_root / script_name
    if not script_path.is_file():
        raise ClusteringMainError(f"Target script not found: {script_path}")

    interpreter = config["runtime"].get("python_interpreter", "").strip() or sys.executable
    command = [
        interpreter,
        str(script_path),
        "--project-dir",
        str(project_dir),
        "--config",
        str(config_path),
    ]
    try:
        subprocess.Popen(command, cwd=code_root)
    except OSError as exc:
        raise ClusteringMainError(
            f"Could not launch {script_name} with interpreter {interpreter}: {exc}"
        ) from exc


def validate_clustering_ready_structure(
    folder: Path,
    uid_field_expected: str,
) -> dict[str, Any]:
    parquet_files = sorted(path for path in folder.glob("*.parquet") if path.is_file())
    json_files = sorted(path for path in folder.glob("*.json") if path.is_file())

    if len(parquet_files) != 1:
        raise ClusteringMainError(
            f"Expected exactly one Parquet file in the selected folder, found {len(parquet_files)}."
        )
    if len(json_files) != 1:
        raise ClusteringMainError(
            f"Expected exactly one JSON variable group lookup in the selected folder, found {len(json_files)}."
        )

    lookup_path = json_files[0]
    lookup = read_json(lookup_path)
    groups = lookup.get("groups")
    uid_field = lookup.get("uid_field")
    if uid_field != uid_field_expected:
        raise ClusteringMainError(
            f"The lookup UID field is '{uid_field}', expected '{uid_field_expected}'."
        )
    if not isinstance(groups, dict) or not groups:
        raise ClusteringMainError("The variable group lookup must contain a nonempty 'groups' object.")

    flat_variables: list[str] = []
    for group_name, variables in groups.items():
        if not isinstance(group_name, str) or not group_name.strip():
            raise ClusteringMainError("Every variable group must have a nonempty name.")
        if not isinstance(variables, list) or not variables:
            raise ClusteringMainError(f"Group '{group_name}' must contain at least one variable.")
        if not all(isinstance(variable, str) and variable.strip() for variable in variables):
            raise ClusteringMainError(f"Group '{group_name}' contains an invalid variable name.")
        flat_variables.extend(variables)

    duplicates = sorted({value for value in flat_variables if flat_variables.count(value) > 1})
    if duplicates:
        raise ClusteringMainError(
            "Variables occur in more than one group: " + ", ".join(duplicates)
        )

    try:
        import pandas as pd
    except ImportError as exc:
        raise ClusteringMainError(
            "pandas is required to validate the clustering ready Parquet file."
        ) from exc

    parquet_path = parquet_files[0]
    try:
        dataframe = pd.read_parquet(parquet_path)
    except Exception as exc:
        raise ClusteringMainError(f"Could not read Parquet file {parquet_path}: {exc}") from exc

    if uid_field not in dataframe.columns:
        raise ClusteringMainError(f"UID field '{uid_field}' is missing from the Parquet file.")
    if dataframe[uid_field].isna().any():
        raise ClusteringMainError(f"UID field '{uid_field}' contains null values.")
    if dataframe[uid_field].duplicated().any():
        raise ClusteringMainError(f"UID field '{uid_field}' must be unique.")

    clustering_columns = [column for column in dataframe.columns if column != uid_field]
    if not clustering_columns:
        raise ClusteringMainError("The Parquet file contains no clustering variables.")

    if set(clustering_columns) != set(flat_variables):
        missing_in_lookup = sorted(set(clustering_columns) - set(flat_variables))
        missing_in_parquet = sorted(set(flat_variables) - set(clustering_columns))
        details: list[str] = []
        if missing_in_lookup:
            details.append("not grouped: " + ", ".join(missing_in_lookup))
        if missing_in_parquet:
            details.append("not in Parquet: " + ", ".join(missing_in_parquet))
        raise ClusteringMainError("Variable lookup mismatch, " + "; ".join(details))

    non_numeric = [
        column for column in clustering_columns
        if not pd.api.types.is_numeric_dtype(dataframe[column])
    ]
    if non_numeric:
        raise ClusteringMainError(
            "Clustering variables must be numeric: " + ", ".join(non_numeric)
        )
    if dataframe[clustering_columns].isna().any().any():
        bad = dataframe[clustering_columns].columns[
            dataframe[clustering_columns].isna().any()
        ].tolist()
        raise ClusteringMainError(
            "Missing values are present in clustering variables: " + ", ".join(bad)
        )

    import numpy as np
    values = dataframe[clustering_columns].to_numpy(dtype=float, copy=False)
    if not np.isfinite(values).all():
        raise ClusteringMainError("One or more clustering variables contain infinite values.")

    data_loader_version = lookup.get("data_loader_version")
    if not isinstance(data_loader_version, str) or not re.fullmatch(r"\d+\.\d+\.\d+", data_loader_version):
        raise ClusteringMainError(
            "The variable group lookup must contain a three component 'data_loader_version', for example 1.0.1."
        )

    return {
        "parquet_path": parquet_path,
        "lookup_path": lookup_path,
        "lookup": lookup,
        "data_loader_version": data_loader_version,
        "n_observations": len(dataframe),
        "n_variables": len(clustering_columns),
        "n_groups": len(groups),
    }


class ClusteringMainApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.code_root = Path(__file__).resolve().parent
        self.config_path, self.versioning_path = ensure_control_files(self.code_root)
        self.config = migrate_config(read_json(self.config_path))
        write_json_atomic(self.config_path, self.config)

        self.title("CLIMA CARE WP2 | Clustering Module")
        self.geometry("900x510")
        self.minsize(820, 460)

        self.data_loader_input_root_var = tk.StringVar(
            value=self.config["paths"].get("data_loader_input_root", "")
        )
        self.output_root_var = tk.StringVar(value=self.config["paths"].get("output_root", ""))
        self.project_name_var = tk.StringVar()
        self.status_var = tk.StringVar(value="Ready")
        self._build_gui()

    def _build_gui(self) -> None:
        container = ttk.Frame(self, padding=18)
        container.pack(fill="both", expand=True)
        container.columnconfigure(1, weight=1)

        ttk.Label(container, text="Clustering Module", font=("TkDefaultFont", 14, "bold")).grid(
            row=0, column=0, columnspan=3, sticky="w", pady=(0, 14)
        )

        ttk.Label(container, text="Code root").grid(row=1, column=0, sticky="w", padx=(0, 10), pady=5)
        code_entry = ttk.Entry(container)
        code_entry.insert(0, str(self.code_root))
        code_entry.configure(state="readonly")
        code_entry.grid(row=1, column=1, columnspan=2, sticky="ew", pady=5)

        self._add_directory_row(
            container,
            row=2,
            label="Data Loader input root",
            variable=self.data_loader_input_root_var,
            command=self._browse_data_loader_input_root,
        )
        self._add_directory_row(
            container,
            row=3,
            label="Clustering output root",
            variable=self.output_root_var,
            command=self._browse_output_root,
        )

        ttk.Separator(container, orient="horizontal").grid(
            row=4, column=0, columnspan=3, sticky="ew", pady=16
        )

        ttk.Label(container, text="Project name").grid(row=5, column=0, sticky="w", padx=(0, 10), pady=5)
        ttk.Entry(container, textvariable=self.project_name_var).grid(
            row=5, column=1, columnspan=2, sticky="ew", pady=5
        )

        ttk.Label(
            container,
            text=(
                "Compute uses the configured Data Loader input root directly. The project folder "
                "uses exactly the project name, while data lineage is stored in the manifest and versioning log."
            ),
            wraplength=790,
            justify="left",
        ).grid(row=6, column=0, columnspan=3, sticky="w", pady=(4, 16))

        button_frame = ttk.Frame(container)
        button_frame.grid(row=7, column=0, columnspan=3, sticky="ew")
        button_frame.columnconfigure(0, weight=1)
        button_frame.columnconfigure(1, weight=1)

        ttk.Button(
            button_frame,
            text="Compute clustering ready data structure",
            command=self._compute_clustering_ready,
        ).grid(row=0, column=0, sticky="ew", padx=(0, 6), ipady=8)

        ttk.Button(
            button_frame,
            text="Load clustering ready data structure",
            command=self._load_clustering_ready,
        ).grid(row=0, column=1, sticky="ew", padx=(6, 0), ipady=8)

        ttk.Button(
            button_frame,
            text="Run clustering from an existing clustering ready project",
            command=self._run_clustering,
        ).grid(row=1, column=0, columnspan=2, sticky="ew", pady=(10, 0), ipady=8)

        ttk.Label(container, textvariable=self.status_var).grid(
            row=8, column=0, columnspan=3, sticky="w", pady=(18, 0)
        )

    def _add_directory_row(self, parent, row, label, variable, command) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=5)
        ttk.Entry(parent, textvariable=variable).grid(row=row, column=1, sticky="ew", pady=5)
        ttk.Button(parent, text="Browse", command=command).grid(row=row, column=2, padx=(8, 0), pady=5)

    def _browse_data_loader_input_root(self) -> None:
        selected = filedialog.askdirectory(
            parent=self,
            title="Select the Data Loader input root",
            initialdir=self.data_loader_input_root_var.get() or None,
        )
        if selected:
            self.data_loader_input_root_var.set(selected)
            self._save_root_paths()

    def _browse_output_root(self) -> None:
        selected = filedialog.askdirectory(
            parent=self,
            title="Select the clustering output root",
            initialdir=self.output_root_var.get() or None,
        )
        if selected:
            self.output_root_var.set(selected)
            self._save_root_paths()

    def _save_root_paths(self) -> None:
        self.config["paths"]["data_loader_input_root"] = self.data_loader_input_root_var.get().strip()
        self.config["paths"]["output_root"] = self.output_root_var.get().strip()
        write_json_atomic(self.config_path, self.config)

    def _validated_output_root(self) -> Path:
        output_root = validate_directory(self.output_root_var.get(), "clustering output root")
        self._save_root_paths()
        return output_root

    def _compute_clustering_ready(self) -> None:
        try:
            data_loader_input_root = validate_directory(
                self.data_loader_input_root_var.get(),
                "Data Loader input root",
            )
            output_root = self._validated_output_root()
            project_name = sanitize_project_name(self.project_name_var.get())

            # Important: no second browse dialog. This configured root is the source.
            script_path = self.code_root / self.config["scripts"]["compute_clustering_ready"]
            if not script_path.is_file():
                raise ClusteringMainError(f"Target script not found: {script_path}")

            project_dir, clustering_version = create_compute_project(
                project_name=project_name,
                data_loader_input_root=data_loader_input_root,
                output_root=output_root,
                config=self.config,
                versioning_path=self.versioning_path,
            )

            launch_generation_gui(
                code_root=self.code_root,
                config_path=self.config_path,
                project_dir=project_dir,
                config=self.config,
            )
            self.status_var.set(
                f"Created project {project_dir.name}, clustering version {clustering_version}"
            )

        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Cannot initialize project", str(exc), parent=self)
            self.status_var.set("Initialization failed")

    def _run_clustering(self) -> None:
        try:
            output_root = self._validated_output_root()
            initial = output_root
            project_name = self.project_name_var.get().strip()
            if project_name and (output_root / sanitize_project_name(project_name)).is_dir():
                initial = output_root / sanitize_project_name(project_name)

            selected = filedialog.askdirectory(
                parent=self,
                title="Select a clustering project containing a clustering ready structure",
                initialdir=str(initial),
            )
            if not selected:
                return
            project_dir = Path(selected).resolve()
            if self.config["runtime"].get("strict_project_under_output_root", True):
                if not is_within(project_dir, output_root):
                    raise ClusteringMainError(
                        "The selected clustering project must be inside the configured output root."
                    )
            manifest_path = project_dir / self.config["project"].get(
                "manifest_name", "project_manifest.json"
            )
            manifest = read_json(manifest_path)
            if manifest.get("module") != MODULE_NAME:
                raise ClusteringMainError(
                    f"The selected folder is not a {MODULE_NAME} project: {project_dir}"
                )

            script_name = self.config["scripts"].get(
                "run_clustering", "ClusteringRunGUI.py"
            )
            script_path = self.code_root / script_name
            if not script_path.is_file():
                raise ClusteringMainError(f"Target script not found: {script_path}")
            interpreter = (
                self.config.get("runtime", {}).get("python_interpreter", "").strip()
                or sys.executable
            )
            command = [
                interpreter,
                str(script_path),
                "--project-dir",
                str(project_dir),
                "--config",
                str(self.config_path),
            ]
            subprocess.Popen(command, cwd=self.code_root)
            self.status_var.set(f"Opened clustering configuration for {project_dir.name}")
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Cannot start clustering", str(exc), parent=self)
            self.status_var.set("Clustering launch failed")

    def _load_clustering_ready(self) -> None:
        try:
            output_root = self._validated_output_root()
            project_name = sanitize_project_name(self.project_name_var.get())

            selected = filedialog.askdirectory(
                parent=self,
                title="Select clustering ready data structure folder",
            )
            if not selected:
                return
            source_folder = Path(selected).resolve()
            validation = validate_clustering_ready_structure(
                source_folder,
                self.config["clustering_ready"].get("uid_field", "LMB0A_IDcu"),
            )

            project_dir = output_root / project_name
            if project_dir.exists():
                raise ClusteringMainError(
                    f"A clustering project named '{project_name}' already exists in the output root. "
                    "Choose a different project name."
                )

            data_loader_version = validation["data_loader_version"]
            major, minor, loader_revision = split_data_loader_version(data_loader_version)
            versioning = migrate_versioning(read_json(self.versioning_path))
            clustering_revision = next_clustering_revision(project_name, data_loader_version, versioning)
            clustering_version = f"{major}.{minor}.{loader_revision}.{clustering_revision}"
            created_at = utc_now_iso()
            subdirs = self.config["project"]["subdirectories"]

            try:
                project_dir.mkdir(parents=True, exist_ok=False)
                for relative_name in subdirs.values():
                    (project_dir / relative_name).mkdir(parents=True, exist_ok=False)

                snapshot_lookup = project_dir / subdirs["source_snapshot"] / validation["lookup_path"].name
                shutil.copy2(validation["lookup_path"], snapshot_lookup)

                manifest = {
                    "schema_version": "1.2",
                    "module": MODULE_NAME,
                    "project_name": project_name,
                    "project_folder": project_name,
                    "created_at": created_at,
                    "updated_at": created_at,
                    "status": "clustering_ready_loaded",
                    "version": clustering_version,
                    "version_lineage": {
                        "original_data_version": f"{major}.{minor}",
                        "data_loader_revision": loader_revision,
                        "data_loader_version": data_loader_version,
                        "clustering_revision": clustering_revision,
                        "clustering_version": clustering_version,
                    },
                    "source": {
                        "type": "external_clustering_ready_structure",
                        "path": str(source_folder),
                        "data_loader_version": data_loader_version,
                        "full_source_data_duplicated": False,
                    },
                    "clustering_ready_structure": {
                        "parquet_path": str(validation["parquet_path"]),
                        "lookup_path": str(validation["lookup_path"]),
                        "uid_field": self.config["clustering_ready"].get("uid_field", "LMB0A_IDcu"),
                        "n_observations": validation["n_observations"],
                        "n_variables": validation["n_variables"],
                        "n_groups": validation["n_groups"],
                    },
                    "paths": {
                        "clustering_ready": subdirs["clustering_ready"],
                        "results": subdirs["results"],
                        "logs": subdirs["logs"],
                    },
                }
                write_json_atomic(project_dir / self.config["project"]["manifest_name"], manifest)

                projects = versioning.setdefault("projects", {})
                project_entry = projects.setdefault(project_name, {"source_versions": {}})
                source_versions = project_entry.setdefault("source_versions", {})
                source_entry = source_versions.setdefault(
                    data_loader_version,
                    {"latest_clustering_revision": 0, "runs": []},
                )
                source_entry["latest_clustering_revision"] = clustering_revision
                source_entry.setdefault("runs", []).append(
                    {
                        "clustering_revision": clustering_revision,
                        "clustering_version": clustering_version,
                        "project_folder": project_name,
                        "created_at": created_at,
                        "source_clustering_ready_path": str(source_folder),
                        "status": "clustering_ready_loaded",
                    }
                )
                project_entry["latest_version"] = clustering_version
                versioning["last_updated"] = created_at
                write_json_atomic(self.versioning_path, versioning)
            except Exception:
                shutil.rmtree(project_dir, ignore_errors=True)
                raise

            self.status_var.set(
                f"Loaded clustering ready structure into {project_name}, version {clustering_version}"
            )
            messagebox.showinfo(
                "Clustering ready structure loaded",
                (
                    f"Project: {project_dir}\n"
                    f"Version: {clustering_version}\n"
                    f"Observations: {validation['n_observations']}\n"
                    f"Variables: {validation['n_variables']}\n"
                    f"Groups: {validation['n_groups']}"
                ),
                parent=self,
            )

        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Cannot load clustering ready structure", str(exc), parent=self)
            self.status_var.set("Load failed")


def main() -> int:
    app = ClusteringMainApp()
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())