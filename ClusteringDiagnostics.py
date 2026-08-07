from __future__ import annotations

from itertools import combinations
from typing import Any

import numpy as np
from sklearn.metrics import adjusted_rand_score

from ClusteringModels import CandidateDiagnostics, SingleFitResult
from ClusteringUtils import ClusteringWorkflowError


EPSILON = 1e-14


def total_feature_variance(X: np.ndarray) -> np.ndarray:
    centered = X - X.mean(axis=0)
    return np.sum(np.square(centered), axis=0)


def weighted_distance_matrix(
    X: np.ndarray,
    centroids: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    n_observations = X.shape[0]
    n_clusters = centroids.shape[0]
    distances = np.empty((n_observations, n_clusters), dtype=np.float64)
    for cluster in range(n_clusters):
        difference = X - centroids[cluster]
        squared = np.sum(np.square(difference) * weights[None, :], axis=1)
        distances[:, cluster] = np.sqrt(np.maximum(squared, 0.0))
    return distances


def centroid_separation(
    centroids: np.ndarray,
    weights: np.ndarray,
) -> tuple[float | None, float | None]:
    distances: list[float] = []
    for first, second in combinations(range(centroids.shape[0]), 2):
        difference = centroids[first] - centroids[second]
        distance = float(np.sqrt(np.sum(np.square(difference) * weights)))
        distances.append(distance)
    if not distances:
        return None, None
    return min(distances), float(np.mean(distances))


def calculate_candidate_diagnostics(
    X: np.ndarray,
    fit: SingleFitResult,
    representative_cells_per_cluster: int = 5,
    atypical_cells_per_cluster: int = 20,
) -> CandidateDiagnostics:
    if fit.degenerate:
        raise ClusteringWorkflowError("Diagnostics cannot be calculated for an all-zero solution.")

    total_variance = total_feature_variance(X)
    total_unweighted = float(total_variance.sum())
    unweighted_explained = (
        float(fit.between_cluster_variance.sum() / total_unweighted)
        if total_unweighted > EPSILON
        else 0.0
    )
    weighted_total = float(np.dot(fit.weights, total_variance))
    weighted_explained = (
        float(np.dot(fit.weights, fit.between_cluster_variance) / weighted_total)
        if weighted_total > EPSILON
        else 0.0
    )

    cluster_sizes = np.bincount(fit.labels, minlength=fit.n_clusters).astype(np.int64)
    cluster_proportions = cluster_sizes / float(X.shape[0])
    distances = weighted_distance_matrix(X, fit.centroids, fit.weights)
    assigned_distance = distances[np.arange(X.shape[0]), fit.labels]

    if fit.n_clusters > 1:
        ordered = np.partition(distances, kth=1, axis=1)
        second_distance = ordered[:, 1]
    else:
        second_distance = np.full(X.shape[0], fill_value=np.nan, dtype=np.float64)
    assignment_margin = second_distance - assigned_distance

    weighted_within_inertia = float(np.sum(np.square(assigned_distance)))
    min_separation, mean_separation = centroid_separation(fit.centroids, fit.weights)

    representative_indices: dict[int, np.ndarray] = {}
    atypical_indices: dict[int, np.ndarray] = {}
    for cluster in range(fit.n_clusters):
        indices = np.flatnonzero(fit.labels == cluster)
        cluster_distances = assigned_distance[indices]
        representative_order = np.argsort(cluster_distances, kind="stable")
        atypical_order = np.argsort(-cluster_distances, kind="stable")
        representative_indices[cluster] = indices[
            representative_order[: min(representative_cells_per_cluster, len(indices))]
        ]
        atypical_indices[cluster] = indices[
            atypical_order[: min(atypical_cells_per_cluster, len(indices))]
        ]

    return CandidateDiagnostics(
        unweighted_explained_variance=unweighted_explained,
        weighted_explained_variance=weighted_explained,
        total_variance=total_variance,
        cluster_sizes=cluster_sizes,
        cluster_proportions=cluster_proportions,
        weighted_within_inertia=weighted_within_inertia,
        min_centroid_separation=min_separation,
        mean_centroid_separation=mean_separation,
        assigned_distance=assigned_distance,
        second_distance=second_distance,
        assignment_margin=assignment_margin,
        representative_indices=representative_indices,
        atypical_indices=atypical_indices,
    )


def initialization_stability(
    labels_by_start: list[np.ndarray],
) -> dict[str, float | int | None]:
    if len(labels_by_start) < 2:
        return {
            "n_partitions": len(labels_by_start),
            "n_pairs": 0,
            "ari_mean": None,
            "ari_min": None,
            "ari_max": None,
        }
    values = [
        float(adjusted_rand_score(labels_by_start[first], labels_by_start[second]))
        for first, second in combinations(range(len(labels_by_start)), 2)
    ]
    return {
        "n_partitions": len(labels_by_start),
        "n_pairs": len(values),
        "ari_mean": float(np.mean(values)),
        "ari_min": float(np.min(values)),
        "ari_max": float(np.max(values)),
    }


def solution_arrays_payload(
    fit: SingleFitResult,
    diagnostics: CandidateDiagnostics,
) -> dict[str, np.ndarray]:
    return {
        "labels": fit.labels.astype(np.int32),
        "weights": fit.weights.astype(np.float64),
        "group_weights": fit.group_weights.astype(np.float64),
        "between_cluster_variance": fit.between_cluster_variance.astype(np.float64),
        "centroids": fit.centroids.astype(np.float64),
        "transformed_centroids": fit.transformed_centroids.astype(np.float64),
        "total_variance": diagnostics.total_variance.astype(np.float64),
        "cluster_sizes": diagnostics.cluster_sizes.astype(np.int64),
        "cluster_proportions": diagnostics.cluster_proportions.astype(np.float64),
        "assigned_distance": diagnostics.assigned_distance.astype(np.float64),
        "second_distance": diagnostics.second_distance.astype(np.float64),
        "assignment_margin": diagnostics.assignment_margin.astype(np.float64),
    }