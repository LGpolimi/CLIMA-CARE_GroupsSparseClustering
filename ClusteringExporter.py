from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ClusteringModels import (
    CandidateDiagnostics,
    ClusteringDataset,
    ExportedModel,
    ProfileResult,
    SamplingStabilityResult,
    SingleFitResult,
)
from ClusteringUtils import write_dataframe_csv_atomic, write_json_atomic


def deterministic_relabel(
    fit: SingleFitResult,
) -> tuple[np.ndarray, dict[int, int], list[int]]:
    sizes = np.bincount(fit.labels, minlength=fit.n_clusters)

    def sort_key(cluster: int):
        centroid_key = tuple(np.round(fit.transformed_centroids[cluster], 12).tolist())
        return (-int(sizes[cluster]), centroid_key)

    ordered_raw = sorted(range(fit.n_clusters), key=sort_key)
    mapping = {raw: exported for exported, raw in enumerate(ordered_raw, start=1)}
    labels_one_based = np.array([mapping[int(label)] for label in fit.labels], dtype=np.int64)
    return labels_one_based, mapping, ordered_raw


def build_weight_tables(
    dataset: ClusteringDataset,
    fit: SingleFitResult,
    stability: SamplingStabilityResult | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    group_selection_lookup: dict[str, float] = {}
    group_weight_std_lookup: dict[str, float] = {}
    variable_weight_std_lookup: dict[str, float] = {}
    if stability is not None:
        for _, row in stability.group_selection.iterrows():
            group_selection_lookup[str(row["group_id"])] = float(row["selection_frequency"])
        for _, row in stability.group_weight_summary.iterrows():
            group_weight_std_lookup[str(row["group_id"])] = float(row["std_group_weight"])
        for _, row in stability.variable_weight_summary.iterrows():
            variable_weight_std_lookup[str(row["variable_name"])] = float(
                row["std_variable_weight"]
            )

    group_sum = float(fit.group_weights.sum())
    group_rows: list[dict[str, Any]] = []
    for index, group in enumerate(dataset.groups):
        weight = float(fit.group_weights[index])
        group_rows.append(
            {
                "group_id": group.group_id,
                "group_name": group.name,
                "key_code": group.key_code,
                "n_variables": group.size,
                "group_weight": weight,
                "group_weight_display_share": weight / group_sum if group_sum > 0 else 0.0,
                "selected": bool(weight > 1e-12),
                "selection_frequency": group_selection_lookup.get(group.group_id),
                "group_weight_sampling_std": group_weight_std_lookup.get(group.group_id),
            }
        )
    group_table = pd.DataFrame(group_rows).sort_values(
        "group_weight", ascending=False, kind="stable"
    )
    group_table["group_weight_rank"] = np.arange(1, len(group_table) + 1)

    variable_rows: list[dict[str, Any]] = []
    for feature_index, feature_name in enumerate(dataset.feature_names):
        group = dataset.groups[int(dataset.feature_to_group[feature_index])]
        variable_rows.append(
            {
                "variable_name": feature_name,
                "group_id": group.group_id,
                "group_name": group.name,
                "variable_weight": float(fit.weights[feature_index]),
                "between_cluster_variance": float(
                    fit.between_cluster_variance[feature_index]
                ),
                "selected_group": bool(
                    fit.group_weights[int(dataset.feature_to_group[feature_index])] > 1e-12
                ),
                "variable_weight_sampling_std": variable_weight_std_lookup.get(feature_name),
            }
        )
    variable_table = pd.DataFrame(variable_rows).sort_values(
        "variable_weight", ascending=False, kind="stable"
    )
    variable_table["weight_rank_overall"] = np.arange(1, len(variable_table) + 1)
    variable_table["weight_rank_within_group"] = (
        variable_table.groupby("group_id")["variable_weight"]
        .rank(method="first", ascending=False)
        .astype(int)
    )
    return group_table, variable_table


def export_selected_model(
    output_dir: Path,
    dataset: ClusteringDataset,
    fit: SingleFitResult,
    diagnostics: CandidateDiagnostics,
    selection_payload: dict[str, Any],
    profiles: ProfileResult,
    run_config: dict[str, Any],
    stability: SamplingStabilityResult | None = None,
) -> ExportedModel:
    output_dir.mkdir(parents=True, exist_ok=True)
    labels_one_based, mapping, ordered_raw = deterministic_relabel(fit)
    group_table, variable_table = build_weight_tables(dataset, fit, stability)

    representative_lookup: dict[Any, int] = {}
    if not profiles.representative_cells.empty:
        for _, row in profiles.representative_cells.iterrows():
            representative_lookup[row[dataset.uid_field]] = int(row["rank"])

    assignments = pd.DataFrame(
        {
            dataset.uid_field: dataset.uids,
            "cluster_id": labels_one_based,
            "profile_id": [f"C{int(value):03d}" for value in labels_one_based],
            "distance_to_assigned_centroid": diagnostics.assigned_distance,
            "distance_to_second_centroid": diagnostics.second_distance,
            "assignment_margin": diagnostics.assignment_margin,
        }
    )
    assignments["representative_rank"] = assignments[dataset.uid_field].map(
        representative_lookup
    )
    assignments["is_cluster_representative"] = assignments["representative_rank"].eq(1)

    write_dataframe_csv_atomic(output_dir / "cell_cluster_assignments.csv", assignments)
    write_dataframe_csv_atomic(output_dir / "group_weights.csv", group_table)
    write_dataframe_csv_atomic(output_dir / "variable_weights.csv", variable_table)
    write_dataframe_csv_atomic(output_dir / "cluster_summary.csv", profiles.cluster_summary)
    write_dataframe_csv_atomic(
        output_dir / "cluster_profiles_standardized.csv",
        profiles.standardized_profiles,
    )
    if profiles.analysis_unit_profiles is not None:
        write_dataframe_csv_atomic(
            output_dir / "cluster_profiles_analysis_units.csv",
            profiles.analysis_unit_profiles,
        )
    write_dataframe_csv_atomic(
        output_dir / "representative_cells.csv", profiles.representative_cells
    )
    write_dataframe_csv_atomic(output_dir / "atypical_cells.csv", profiles.atypical_cells)

    np.savez_compressed(
        output_dir / "selected_model_arrays.npz",
        labels_raw=fit.labels.astype(np.int32),
        labels_exported=labels_one_based.astype(np.int32),
        weights=fit.weights,
        group_weights=fit.group_weights,
        between_cluster_variance=fit.between_cluster_variance,
        centroids_raw_order=fit.centroids,
        transformed_centroids_raw_order=fit.transformed_centroids,
        assigned_distance=diagnostics.assigned_distance,
        second_distance=diagnostics.second_distance,
        assignment_margin=diagnostics.assignment_margin,
    )

    metadata = {
        "schema_version": "1.0",
        "method": "non_overlapping_group_sparse_weighted_kmeans",
        "candidate_id": selection_payload.get("candidate_id"),
        "K": fit.n_clusters,
        "lambda": fit.lambda_value,
        "objective": fit.objective,
        "converged": fit.converged,
        "status": fit.status,
        "unweighted_explained_variance": diagnostics.unweighted_explained_variance,
        "weighted_explained_variance": diagnostics.weighted_explained_variance,
        "raw_to_exported_cluster_label": {str(key): value for key, value in mapping.items()},
        "exported_cluster_raw_order": ordered_raw,
        "n_observations": dataset.n_observations,
        "n_features": dataset.n_features,
        "n_groups": dataset.n_groups,
        "n_active_groups": int(np.sum(fit.group_weights > 1e-12)),
        "n_positive_variable_weights": int(np.sum(fit.weights > 1e-12)),
        "inverse_scaling_available": profiles.inverse_scaling_available,
        "selection": selection_payload,
        "run_configuration": run_config,
        "files": {
            "cell_cluster_assignments": "cell_cluster_assignments.csv",
            "group_weights": "group_weights.csv",
            "variable_weights": "variable_weights.csv",
            "cluster_summary": "cluster_summary.csv",
            "cluster_profiles_standardized": "cluster_profiles_standardized.csv",
            "cluster_profiles_analysis_units": (
                "cluster_profiles_analysis_units.csv"
                if profiles.analysis_unit_profiles is not None
                else None
            ),
            "representative_cells": "representative_cells.csv",
            "atypical_cells": "atypical_cells.csv",
            "arrays": "selected_model_arrays.npz",
        },
    }
    write_json_atomic(output_dir / "selected_model_summary.json", metadata)

    return ExportedModel(
        labels_one_based=labels_one_based,
        raw_to_exported_label=mapping,
        cell_assignments=assignments,
        group_weights=group_table,
        variable_weights=variable_table,
        selected_model_metadata=metadata,
    )