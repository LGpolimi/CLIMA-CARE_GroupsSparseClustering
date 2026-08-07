from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ClusteringModels import ClusteringDataset, GroupDefinition
from ClusteringUtils import (
    ClusteringWorkflowError,
    file_fingerprint,
    read_json,
    resolve_clustering_ready_paths,
    resolve_logs_root,
    write_json_atomic,
)


class ClusteringInputError(ClusteringWorkflowError):
    """Raised when a clustering ready structure is invalid."""


def _read_parquet(path: Path) -> pd.DataFrame:
    try:
        return pd.read_parquet(path)
    except ImportError as exc:
        raise ClusteringInputError(
            "Reading clustering_data.parquet requires a Parquet engine. Install pyarrow in "
            "the Python environment used by the clustering module."
        ) from exc
    except Exception as exc:  # noqa: BLE001
        raise ClusteringInputError(f"Could not read Parquet file {path}: {exc}") from exc


def _groups_from_lookup(
    lookup: dict[str, Any],
    feature_names: list[str],
) -> tuple[list[GroupDefinition], np.ndarray]:
    groups_payload = lookup.get("groups")
    if not isinstance(groups_payload, dict) or not groups_payload:
        raise ClusteringInputError("variable_groups.json must contain a nonempty 'groups' object.")

    detailed_by_name: dict[str, dict[str, Any]] = {}
    detailed_payload = lookup.get("groups_detailed")
    if isinstance(detailed_payload, list):
        for item in detailed_payload:
            if isinstance(item, dict) and str(item.get("name", "")).strip():
                detailed_by_name[str(item["name"]).strip()] = item

    feature_index = {name: index for index, name in enumerate(feature_names)}
    feature_to_group = np.full(len(feature_names), fill_value=-1, dtype=np.int64)
    groups: list[GroupDefinition] = []
    covered: set[str] = set()

    for group_position, (group_name_raw, variables_raw) in enumerate(groups_payload.items()):
        group_name = str(group_name_raw).strip()
        if not group_name:
            raise ClusteringInputError("Group names cannot be empty.")
        if not isinstance(variables_raw, list) or not variables_raw:
            raise ClusteringInputError(f"Group '{group_name}' contains no variables.")

        variables = [str(item).strip() for item in variables_raw if str(item).strip()]
        if len(variables) != len(set(variables)):
            raise ClusteringInputError(f"Group '{group_name}' contains duplicate variables.")

        absent = [name for name in variables if name not in feature_index]
        if absent:
            preview = ", ".join(absent[:10])
            raise ClusteringInputError(
                f"Group '{group_name}' references variables absent from the Parquet file: {preview}"
            )

        overlap = covered.intersection(variables)
        if overlap:
            preview = ", ".join(sorted(overlap)[:10])
            raise ClusteringInputError(
                f"Variables occur in more than one group: {preview}"
            )
        covered.update(variables)

        indices = np.array([feature_index[name] for name in variables], dtype=np.int64)
        feature_to_group[indices] = group_position
        detailed = detailed_by_name.get(group_name, {})
        group_id = str(detailed.get("group_id") or f"G{group_position + 1:03d}")
        key_code_raw = detailed.get("key_code")
        key_code = None if key_code_raw is None else str(key_code_raw)
        groups.append(
            GroupDefinition(
                group_id=group_id,
                name=group_name,
                feature_indices=indices,
                feature_names=tuple(variables),
                key_code=key_code,
            )
        )

    missing = [name for name in feature_names if name not in covered]
    if missing:
        preview = ", ".join(missing[:10])
        suffix = "" if len(missing) <= 10 else f" and {len(missing) - 10} more"
        raise ClusteringInputError(
            "Every Parquet feature must belong to exactly one group. Unassigned features: "
            f"{preview}{suffix}."
        )
    if np.any(feature_to_group < 0):
        raise ClusteringInputError("Internal group indexing failed for one or more features.")
    return groups, feature_to_group


def _load_preprocessing_log(
    project_dir: Path,
    config: dict[str, Any],
    lookup: dict[str, Any],
) -> tuple[dict[str, Any] | None, Path | None]:
    candidates: list[Path] = []
    log_text = lookup.get("preprocessing_log")
    if log_text:
        candidate = Path(str(log_text)).expanduser()
        if not candidate.is_absolute():
            candidate = project_dir / candidate
        candidates.append(candidate)
    candidates.append(resolve_logs_root(project_dir, config) / "cr_data_preprocessing.json")
    for candidate in candidates:
        if candidate.is_file():
            try:
                return read_json(candidate), candidate.resolve()
            except ClusteringWorkflowError:
                continue
    return None, None


def load_clustering_dataset(
    project_dir: Path,
    config: dict[str, Any],
    run_config: dict[str, Any] | None = None,
    input_snapshot_path: Path | None = None,
) -> ClusteringDataset:
    project_dir = project_dir.resolve()
    parquet_path, lookup_path, manifest = resolve_clustering_ready_paths(project_dir, config)
    lookup = read_json(lookup_path)

    uid_field = str(lookup.get("uid_field") or "LMB0A_IDcu").strip()
    dataframe = _read_parquet(parquet_path)
    if uid_field not in dataframe.columns:
        raise ClusteringInputError(f"UID field '{uid_field}' is absent from {parquet_path}.")
    if dataframe[uid_field].isna().any():
        raise ClusteringInputError(f"UID field '{uid_field}' contains missing values.")
    if dataframe[uid_field].duplicated().any():
        duplicate_count = int(dataframe[uid_field].duplicated(keep=False).sum())
        raise ClusteringInputError(
            f"UID field '{uid_field}' is not unique, {duplicate_count} rows belong to duplicate UIDs."
        )

    feature_names = [str(column) for column in dataframe.columns if column != uid_field]
    if not feature_names:
        raise ClusteringInputError("The clustering Parquet file contains no feature columns.")

    non_numeric = [
        name for name in feature_names if not pd.api.types.is_numeric_dtype(dataframe[name])
    ]
    if non_numeric:
        preview = ", ".join(non_numeric[:10])
        raise ClusteringInputError(
            f"All clustering features must be numerical. Non numerical features: {preview}."
        )

    X = dataframe[feature_names].to_numpy(dtype=np.float64, copy=True)
    finite_mask = np.isfinite(X)
    if not finite_mask.all():
        invalid_count = int(np.size(finite_mask) - finite_mask.sum())
        raise ClusteringInputError(
            f"The clustering matrix contains {invalid_count} missing or infinite cells."
        )

    groups, feature_to_group = _groups_from_lookup(lookup, feature_names)

    input_options = (run_config or {}).get("input", {})
    verify_scaling = bool(input_options.get("verify_scaling", True))
    mean_tolerance = float(input_options.get("scaling_mean_tolerance", 1e-7))
    std_tolerance = float(input_options.get("scaling_std_tolerance", 1e-6))

    means = X.mean(axis=0)
    stds = X.std(axis=0, ddof=1)
    max_abs_mean = float(np.max(np.abs(means)))
    max_abs_std_deviation = float(np.max(np.abs(stds - 1.0)))
    scaling_passed = max_abs_mean <= mean_tolerance and max_abs_std_deviation <= std_tolerance
    if verify_scaling and not scaling_passed:
        raise ClusteringInputError(
            "The clustering matrix does not satisfy zero mean and unit sample variance within "
            f"the configured tolerances. Maximum absolute mean: {max_abs_mean:.6g}; maximum "
            f"absolute deviation from unit standard deviation: {max_abs_std_deviation:.6g}."
        )

    preprocessing_log, preprocessing_log_path = _load_preprocessing_log(
        project_dir, config, lookup
    )

    calculate_hashes = bool(input_options.get("calculate_input_hashes", True))
    summary: dict[str, Any] = {
        "uid_field": uid_field,
        "n_observations": int(X.shape[0]),
        "n_features": int(X.shape[1]),
        "n_groups": len(groups),
        "feature_names": feature_names,
        "groups": [
            {
                "group_id": group.group_id,
                "name": group.name,
                "n_features": group.size,
                "feature_names": list(group.feature_names),
                "key_code": group.key_code,
            }
            for group in groups
        ],
        "validation": {
            "uid_complete": True,
            "uid_unique": True,
            "all_features_numerical": True,
            "all_values_finite": True,
            "exact_group_coverage": True,
            "groups_non_overlapping": True,
            "scaling_checked": verify_scaling,
            "scaling_passed": scaling_passed,
            "maximum_absolute_feature_mean": max_abs_mean,
            "maximum_absolute_unit_std_deviation": max_abs_std_deviation,
            "mean_tolerance": mean_tolerance,
            "std_tolerance": std_tolerance,
        },
        "files": {
            "clustering_data": file_fingerprint(parquet_path, calculate_hashes),
            "variable_groups": file_fingerprint(lookup_path, calculate_hashes),
            "preprocessing_log": (
                file_fingerprint(preprocessing_log_path, calculate_hashes)
                if preprocessing_log_path is not None
                else None
            ),
        },
        "data_loader_version": lookup.get("data_loader_version"),
        "clustering_version": lookup.get("clustering_version") or manifest.get("version"),
    }

    if input_snapshot_path is not None:
        write_json_atomic(input_snapshot_path, summary)

    return ClusteringDataset(
        uid_field=uid_field,
        uids=dataframe[uid_field].to_numpy(copy=True),
        X=X,
        feature_names=feature_names,
        groups=groups,
        feature_to_group=feature_to_group,
        parquet_path=parquet_path,
        lookup_path=lookup_path,
        project_manifest=manifest,
        lookup_payload=lookup,
        input_summary=summary,
        preprocessing_log=preprocessing_log,
    )


def inspect_clustering_ready_structure(
    project_dir: Path,
    config: dict[str, Any],
    run_config: dict[str, Any] | None = None,
) -> dict[str, Any]:
    dataset = load_clustering_dataset(project_dir, config, run_config)
    return dataset.input_summary