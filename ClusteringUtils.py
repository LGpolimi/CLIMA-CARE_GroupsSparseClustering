from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


MODULE_NAME = "ClusteringModule"


class ClusteringWorkflowError(RuntimeError):
    """Base exception for the clustering workflow."""


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_json(path: Path) -> dict[str, Any]:
    try:
        with path.open("r", encoding="utf-8") as handle:
            data = json.load(handle)
    except FileNotFoundError as exc:
        raise ClusteringWorkflowError(f"JSON file not found: {path}") from exc
    except json.JSONDecodeError as exc:
        raise ClusteringWorkflowError(f"Invalid JSON in {path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ClusteringWorkflowError(f"Expected a JSON object in {path}.")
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
            json.dump(to_jsonable(data), handle, indent=2, ensure_ascii=False, allow_nan=False)
            handle.write("\n")
            temporary_path = Path(handle.name)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def write_text_atomic(path: Path, text: str) -> None:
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
            handle.write(text)
            temporary_path = Path(handle.name)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def write_dataframe_csv_atomic(path: Path, dataframe: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            dataframe.to_csv(handle, index=False)
            temporary_path = Path(handle.name)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink(missing_ok=True)


def write_dataframe_parquet_or_csv(
    parquet_path: Path,
    dataframe: pd.DataFrame,
) -> Path:
    """Write Parquet when an engine is available, otherwise use a CSV fallback."""
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        dataframe.to_parquet(parquet_path, index=False)
        return parquet_path
    except (ImportError, ModuleNotFoundError, ValueError):
        csv_path = parquet_path.with_suffix(".csv")
        write_dataframe_csv_atomic(csv_path, dataframe)
        return csv_path


def to_jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        item = value.item()
        if isinstance(item, float) and not np.isfinite(item):
            return None
        return item
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def sanitize_identifier(value: str, fallback: str = "run") -> str:
    cleaned = re.sub(r"\s+", "_", value.strip())
    cleaned = re.sub(r"[^A-Za-z0-9_.]", "_", cleaned)
    cleaned = re.sub(r"_+", "_", cleaned).strip("_.")
    return cleaned or fallback


def next_run_id(results_root: Path) -> str:
    results_root.mkdir(parents=True, exist_ok=True)
    highest = 0
    for child in results_root.iterdir():
        if not child.is_dir():
            continue
        match = re.fullmatch(r"RUN(\d{3,})", child.name, flags=re.IGNORECASE)
        if match:
            highest = max(highest, int(match.group(1)))
    return f"RUN{highest + 1:03d}"


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_directory(path: Path) -> str:
    digest = hashlib.sha256()
    for file_path in sorted(item for item in path.rglob("*") if item.is_file()):
        relative = file_path.relative_to(path).as_posix().encode("utf-8")
        digest.update(relative)
        digest.update(b"\0")
        digest.update(sha256_file(file_path).encode("ascii"))
        digest.update(b"\0")
    return digest.hexdigest()


def file_fingerprint(path: Path, calculate_hash: bool = True) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.exists():
        raise ClusteringWorkflowError(f"Input path does not exist: {resolved}")
    stat = resolved.stat()
    payload: dict[str, Any] = {
        "path": str(resolved),
        "is_directory": resolved.is_dir(),
        "size_bytes": None if resolved.is_dir() else int(stat.st_size),
        "modified_at": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(
            timespec="seconds"
        ),
    }
    if calculate_hash:
        payload["sha256"] = (
            sha256_directory(resolved) if resolved.is_dir() else sha256_file(resolved)
        )
    return payload


def dependency_versions() -> dict[str, str | None]:
    versions: dict[str, str | None] = {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
    }
    try:
        import sklearn

        versions["scikit_learn"] = sklearn.__version__
    except Exception:  # noqa: BLE001
        versions["scikit_learn"] = None
    try:
        import matplotlib

        versions["matplotlib"] = matplotlib.__version__
    except Exception:  # noqa: BLE001
        versions["matplotlib"] = None
    try:
        import pyarrow

        versions["pyarrow"] = pyarrow.__version__
    except Exception:  # noqa: BLE001
        versions["pyarrow"] = None
    return versions


def resolve_manifest_path(project_dir: Path, config: dict[str, Any]) -> Path:
    name = config.get("project", {}).get("manifest_name", "project_manifest.json")
    return project_dir / str(name)


def resolve_results_root(project_dir: Path, config: dict[str, Any]) -> Path:
    relative = (
        config.get("project", {})
        .get("subdirectories", {})
        .get("results", "results")
    )
    return project_dir / str(relative)


def resolve_logs_root(project_dir: Path, config: dict[str, Any]) -> Path:
    relative = (
        config.get("project", {})
        .get("subdirectories", {})
        .get("logs", "logs")
    )
    return project_dir / str(relative)


def resolve_clustering_ready_paths(
    project_dir: Path,
    config: dict[str, Any],
) -> tuple[Path, Path, dict[str, Any]]:
    """Resolve final Parquet and group lookup paths from a project or external structure."""
    manifest_path = resolve_manifest_path(project_dir, config)
    manifest = read_json(manifest_path)

    structure = manifest.get("clustering_ready_structure")
    if isinstance(structure, dict):
        parquet_text = structure.get("parquet_path")
        lookup_text = structure.get("lookup_path")
        if parquet_text and lookup_text:
            parquet_path = Path(str(parquet_text)).expanduser()
            lookup_path = Path(str(lookup_text)).expanduser()
            if not parquet_path.is_absolute():
                parquet_path = project_dir / parquet_path
            if not lookup_path.is_absolute():
                lookup_path = project_dir / lookup_path
            if parquet_path.is_file() and lookup_path.is_file():
                return parquet_path.resolve(), lookup_path.resolve(), manifest

    paths = manifest.get("paths", {})
    relative = paths.get("clustering_ready") if isinstance(paths, dict) else None
    ready_root = project_dir / str(relative or "clustering_ready")

    expected_parquet = ready_root / "clustering_data.parquet"
    expected_lookup = ready_root / "variable_groups.json"
    if expected_parquet.is_file() and expected_lookup.is_file():
        return expected_parquet.resolve(), expected_lookup.resolve(), manifest

    parquet_candidates = sorted(path for path in ready_root.glob("*.parquet") if path.is_file())
    lookup_candidates = sorted(path for path in ready_root.glob("*.json") if path.is_file())
    if len(parquet_candidates) != 1 or len(lookup_candidates) != 1:
        raise ClusteringWorkflowError(
            "The clustering ready directory must contain exactly one Parquet file and one JSON "
            f"group lookup. Found {len(parquet_candidates)} Parquet and "
            f"{len(lookup_candidates)} JSON files in {ready_root}."
        )
    return parquet_candidates[0].resolve(), lookup_candidates[0].resolve(), manifest


def ensure_run_layout(run_dir: Path) -> dict[str, Path]:
    layout = {
        "root": run_dir,
        "config": run_dir / "config",
        "search": run_dir / "search",
        "candidates": run_dir / "search" / "candidates",
        "start_labels": run_dir / "search" / "start_labels",
        "selected_model": run_dir / "selected_model",
        "visualizations": run_dir / "visualizations",
        "report": run_dir / "report",
        "logs": run_dir / "logs",
    }
    for path in layout.values():
        path.mkdir(parents=True, exist_ok=True)
    return layout


def launch_python_script(
    script_path: Path,
    arguments: Iterable[str],
    python_interpreter: str | None = None,
    cwd: Path | None = None,
) -> subprocess.Popen[Any]:
    interpreter = (python_interpreter or "").strip() or sys.executable
    command = [interpreter, str(script_path), *[str(item) for item in arguments]]
    try:
        return subprocess.Popen(command, cwd=str(cwd or script_path.parent))
    except OSError as exc:
        raise ClusteringWorkflowError(
            f"Could not launch {script_path.name} with interpreter {interpreter}: {exc}"
        ) from exc


def semicolon_list(value: str) -> list[str]:
    return [item.strip() for item in value.split(";") if item.strip()]


def semicolon_int_list(value: str) -> list[int]:
    items = semicolon_list(value)
    try:
        return [int(item) for item in items]
    except ValueError as exc:
        raise ClusteringWorkflowError(
            "Expected a semicolon separated list of integers."
        ) from exc


def semicolon_float_list(value: str) -> list[float]:
    items = semicolon_list(value)
    try:
        return [float(item) for item in items]
    except ValueError as exc:
        raise ClusteringWorkflowError(
            "Expected a semicolon separated list of numbers."
        ) from exc