from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class GroupDefinition:
    group_id: str
    name: str
    feature_indices: np.ndarray
    feature_names: tuple[str, ...]
    key_code: str | None = None

    @property
    def size(self) -> int:
        return int(len(self.feature_indices))


@dataclass
class ClusteringDataset:
    uid_field: str
    uids: np.ndarray
    X: np.ndarray
    feature_names: list[str]
    groups: list[GroupDefinition]
    feature_to_group: np.ndarray
    parquet_path: Path
    lookup_path: Path
    project_manifest: dict[str, Any]
    lookup_payload: dict[str, Any]
    input_summary: dict[str, Any]
    preprocessing_log: dict[str, Any] | None = None

    @property
    def n_observations(self) -> int:
        return int(self.X.shape[0])

    @property
    def n_features(self) -> int:
        return int(self.X.shape[1])

    @property
    def n_groups(self) -> int:
        return len(self.groups)


@dataclass(frozen=True)
class SolverConfiguration:
    n_clusters: int
    lambda_value: float
    seed: int
    max_outer_iterations: int = 20
    weight_tolerance: float = 1e-4
    kmeans_max_iterations: int = 300


@dataclass
class IterationRecord:
    iteration: int
    weight_change: float
    objective: float | None
    active_groups: int
    partition_stable: bool


@dataclass
class SingleFitResult:
    n_clusters: int
    lambda_value: float
    seed: int
    labels: np.ndarray
    weights: np.ndarray
    group_weights: np.ndarray
    between_cluster_variance: np.ndarray
    centroids: np.ndarray
    transformed_centroids: np.ndarray
    objective: float | None
    converged: bool
    degenerate: bool
    status: str
    n_outer_iterations: int
    weight_change: float | None
    kmeans_inertia: float | None
    iteration_history: list[IterationRecord] = field(default_factory=list)
    warning_messages: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "n_clusters": self.n_clusters,
            "lambda": self.lambda_value,
            "seed": self.seed,
            "objective": self.objective,
            "converged": self.converged,
            "degenerate": self.degenerate,
            "status": self.status,
            "n_outer_iterations": self.n_outer_iterations,
            "weight_change": self.weight_change,
            "kmeans_inertia": self.kmeans_inertia,
            "n_active_groups": int(np.sum(self.group_weights > 1e-12)),
            "n_positive_variables": int(np.sum(self.weights > 1e-12)),
            "warnings": list(self.warning_messages),
        }


@dataclass
class CandidateDiagnostics:
    unweighted_explained_variance: float
    weighted_explained_variance: float
    total_variance: np.ndarray
    cluster_sizes: np.ndarray
    cluster_proportions: np.ndarray
    weighted_within_inertia: float
    min_centroid_separation: float | None
    mean_centroid_separation: float | None
    assigned_distance: np.ndarray
    second_distance: np.ndarray
    assignment_margin: np.ndarray
    representative_indices: dict[int, np.ndarray]
    atypical_indices: dict[int, np.ndarray]


@dataclass
class CandidateModelResult:
    candidate_id: str
    lambda_index: int
    fit: SingleFitResult
    diagnostics: CandidateDiagnostics
    initialization_ari_mean: float | None
    initialization_ari_min: float | None
    initialization_ari_max: float | None
    n_starts: int
    n_converged_starts: int
    objective_min: float | None
    objective_max: float | None
    start_summaries: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        cluster_sizes = self.diagnostics.cluster_sizes.astype(int).tolist()
        cluster_proportions = self.diagnostics.cluster_proportions.tolist()
        base = self.fit.summary()
        base.update(
            {
                "candidate_id": self.candidate_id,
                "lambda_index": self.lambda_index,
                "unweighted_explained_variance": self.diagnostics.unweighted_explained_variance,
                "weighted_explained_variance": self.diagnostics.weighted_explained_variance,
                "weighted_within_inertia": self.diagnostics.weighted_within_inertia,
                "min_centroid_separation": self.diagnostics.min_centroid_separation,
                "mean_centroid_separation": self.diagnostics.mean_centroid_separation,
                "cluster_sizes": ";".join(str(item) for item in cluster_sizes),
                "cluster_proportions": ";".join(f"{item:.12g}" for item in cluster_proportions),
                "min_cluster_size": int(min(cluster_sizes)),
                "max_cluster_size": int(max(cluster_sizes)),
                "min_cluster_proportion": float(min(cluster_proportions)),
                "max_cluster_proportion": float(max(cluster_proportions)),
                "initialization_ari_mean": self.initialization_ari_mean,
                "initialization_ari_min": self.initialization_ari_min,
                "initialization_ari_max": self.initialization_ari_max,
                "n_starts": self.n_starts,
                "n_converged_starts": self.n_converged_starts,
                "objective_min_across_starts": self.objective_min,
                "objective_max_across_starts": self.objective_max,
            }
        )
        return base


@dataclass
class SamplingStabilityResult:
    replicate_summary: pd.DataFrame
    group_selection: pd.DataFrame
    group_weight_summary: pd.DataFrame
    variable_weight_summary: pd.DataFrame
    overall_summary: dict[str, Any]


@dataclass
class ProfileResult:
    standardized_profiles: pd.DataFrame
    analysis_unit_profiles: pd.DataFrame | None
    cluster_summary: pd.DataFrame
    representative_cells: pd.DataFrame
    atypical_cells: pd.DataFrame
    inverse_scaling_available: bool


@dataclass
class ExportedModel:
    labels_one_based: np.ndarray
    raw_to_exported_label: dict[int, int]
    cell_assignments: pd.DataFrame
    group_weights: pd.DataFrame
    variable_weights: pd.DataFrame
    selected_model_metadata: dict[str, Any]