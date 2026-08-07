from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ClusteringModels import CandidateDiagnostics, ClusteringDataset, ProfileResult, SingleFitResult


def _profile_table(
    values: np.ndarray,
    labels_one_based: np.ndarray,
    dataset: ClusteringDataset,
    weights: np.ndarray,
    value_space: str,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cluster_id in sorted(np.unique(labels_one_based)):
        mask = labels_one_based == cluster_id
        cluster_values = values[mask]
        for feature_index, feature_name in enumerate(dataset.feature_names):
            series = cluster_values[:, feature_index]
            group = dataset.groups[int(dataset.feature_to_group[feature_index])]
            rows.append(
                {
                    "cluster_id": int(cluster_id),
                    "profile_id": f"C{int(cluster_id):03d}",
                    "value_space": value_space,
                    "variable_name": feature_name,
                    "group_id": group.group_id,
                    "group_name": group.name,
                    "variable_weight": float(weights[feature_index]),
                    "n_observations": int(mask.sum()),
                    "mean": float(np.mean(series)),
                    "median": float(np.median(series)),
                    "std": float(np.std(series, ddof=1)) if len(series) > 1 else 0.0,
                    "q05": float(np.quantile(series, 0.05)),
                    "q25": float(np.quantile(series, 0.25)),
                    "q75": float(np.quantile(series, 0.75)),
                    "q95": float(np.quantile(series, 0.95)),
                    "iqr": float(np.quantile(series, 0.75) - np.quantile(series, 0.25)),
                }
            )
    return pd.DataFrame(rows)


def reconstruct_analysis_units(
    dataset: ClusteringDataset,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    log = dataset.preprocessing_log
    if not isinstance(log, dict):
        return None, {"available": False, "reason": "preprocessing_log_unavailable"}
    scaling = log.get("scaling_report")
    if not isinstance(scaling, dict):
        return None, {"available": False, "reason": "scaling_report_unavailable"}
    means = scaling.get("pre_scaling_mean")
    stds = scaling.get("pre_scaling_std")
    if not isinstance(means, dict) or not isinstance(stds, dict):
        return None, {"available": False, "reason": "pre_scaling_parameters_unavailable"}

    missing = [
        name for name in dataset.feature_names if name not in means or name not in stds
    ]
    if missing:
        return None, {
            "available": False,
            "reason": "incomplete_pre_scaling_parameters",
            "missing_features": missing,
        }
    mean_vector = np.array([float(means[name]) for name in dataset.feature_names])
    std_vector = np.array([float(stds[name]) for name in dataset.feature_names])
    reconstructed = dataset.X * std_vector[None, :] + mean_vector[None, :]
    return reconstructed, {
        "available": True,
        "interpretation": "analysis units after missing-value and outlier preprocessing, before scaling",
    }


def _ranked_cells(
    dataset: ClusteringDataset,
    labels_one_based: np.ndarray,
    diagnostics: CandidateDiagnostics,
    number_per_cluster: int,
    atypical: bool,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for cluster_id in sorted(np.unique(labels_one_based)):
        indices = np.flatnonzero(labels_one_based == cluster_id)
        distances = diagnostics.assigned_distance[indices]
        order = np.argsort(-distances if atypical else distances, kind="stable")
        chosen = indices[order[: min(number_per_cluster, len(indices))]]
        for rank, index in enumerate(chosen, start=1):
            rows.append(
                {
                    "cluster_id": int(cluster_id),
                    "profile_id": f"C{int(cluster_id):03d}",
                    "rank": rank,
                    dataset.uid_field: dataset.uids[index],
                    "distance_to_assigned_centroid": float(
                        diagnostics.assigned_distance[index]
                    ),
                    "distance_to_second_centroid": float(
                        diagnostics.second_distance[index]
                    ),
                    "assignment_margin": float(diagnostics.assignment_margin[index]),
                }
            )
    return pd.DataFrame(rows)


def _cluster_summary(
    standardized_profiles: pd.DataFrame,
    labels_one_based: np.ndarray,
    fit: SingleFitResult,
    dataset: ClusteringDataset,
    representative_cells: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    active_groups = [
        dataset.groups[index].name
        for index, weight in enumerate(fit.group_weights)
        if weight > 1e-12
    ]
    for cluster_id in sorted(np.unique(labels_one_based)):
        profiles = standardized_profiles.loc[
            standardized_profiles["cluster_id"] == cluster_id
        ].copy()
        profiles = profiles.sort_values("mean", kind="stable")
        negative = profiles.head(5)["variable_name"].tolist()
        positive = profiles.tail(5).sort_values("mean", ascending=False)[
            "variable_name"
        ].tolist()
        high_weight = profiles.sort_values(
            "variable_weight", ascending=False, kind="stable"
        ).head(5)["variable_name"].tolist()
        representative = representative_cells.loc[
            (representative_cells["cluster_id"] == cluster_id)
            & (representative_cells["rank"] == 1)
        ]
        representative_uid = (
            representative.iloc[0][dataset.uid_field] if not representative.empty else None
        )
        count = int(np.sum(labels_one_based == cluster_id))
        rows.append(
            {
                "cluster_id": int(cluster_id),
                "profile_id": f"C{int(cluster_id):03d}",
                "n_observations": count,
                "proportion": count / float(len(labels_one_based)),
                "representative_uid": representative_uid,
                "highest_standardized_variables": ";".join(positive),
                "lowest_standardized_variables": ";".join(negative),
                "highest_weight_variables": ";".join(high_weight),
                "active_groups": ";".join(active_groups),
                "n_active_groups": len(active_groups),
            }
        )
    return pd.DataFrame(rows)


def profile_selected_model(
    dataset: ClusteringDataset,
    fit: SingleFitResult,
    diagnostics: CandidateDiagnostics,
    labels_one_based: np.ndarray,
    representative_cells_per_cluster: int,
    atypical_cells_per_cluster: int,
    include_analysis_units: bool = True,
) -> ProfileResult:
    standardized_profiles = _profile_table(
        dataset.X,
        labels_one_based,
        dataset,
        fit.weights,
        value_space="standardized",
    )

    analysis_profiles: pd.DataFrame | None = None
    inverse_available = False
    if include_analysis_units:
        reconstructed, reconstruction_info = reconstruct_analysis_units(dataset)
        inverse_available = bool(reconstruction_info.get("available"))
        if reconstructed is not None:
            analysis_profiles = _profile_table(
                reconstructed,
                labels_one_based,
                dataset,
                fit.weights,
                value_space="analysis_units_after_preprocessing",
            )

    representative = _ranked_cells(
        dataset,
        labels_one_based,
        diagnostics,
        representative_cells_per_cluster,
        atypical=False,
    )
    atypical = _ranked_cells(
        dataset,
        labels_one_based,
        diagnostics,
        atypical_cells_per_cluster,
        atypical=True,
    )
    summary = _cluster_summary(
        standardized_profiles,
        labels_one_based,
        fit,
        dataset,
        representative,
    )
    return ProfileResult(
        standardized_profiles=standardized_profiles,
        analysis_unit_profiles=analysis_profiles,
        cluster_summary=summary,
        representative_cells=representative,
        atypical_cells=atypical,
        inverse_scaling_available=inverse_available,
    )