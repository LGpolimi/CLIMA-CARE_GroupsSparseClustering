from __future__ import annotations

from dataclasses import asdict
from typing import Iterable

import numpy as np
from sklearn.cluster import KMeans

from ClusteringModels import (
    GroupDefinition,
    IterationRecord,
    SingleFitResult,
    SolverConfiguration,
)
from ClusteringUtils import ClusteringWorkflowError


NUMERICAL_EPSILON = 1e-14


def initialize_equal_group_norm_weights(
    n_features: int,
    groups: list[GroupDefinition],
) -> np.ndarray:
    """Initialize every group with the same L2 norm and the full vector with norm one."""
    if not groups:
        raise ClusteringWorkflowError("At least one group is required.")
    weights = np.zeros(n_features, dtype=np.float64)
    n_groups = len(groups)
    for group in groups:
        if group.size < 1:
            raise ClusteringWorkflowError(f"Group '{group.name}' contains no features.")
        weights[group.feature_indices] = 1.0 / np.sqrt(n_groups * group.size)
    norm = float(np.linalg.norm(weights))
    if norm <= NUMERICAL_EPSILON:
        raise ClusteringWorkflowError("Could not initialize a valid variable weight vector.")
    return weights / norm


def calculate_centroids(X: np.ndarray, labels: np.ndarray, n_clusters: int) -> np.ndarray:
    centroids = np.empty((n_clusters, X.shape[1]), dtype=np.float64)
    for cluster in range(n_clusters):
        mask = labels == cluster
        if not np.any(mask):
            raise ClusteringWorkflowError(
                f"Cluster {cluster} contains no observations while calculating centroids."
            )
        centroids[cluster] = X[mask].mean(axis=0)
    return centroids


def between_cluster_variance(
    X: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
) -> np.ndarray:
    """Calculate feature-specific between-cluster sum of squares."""
    overall_mean = X.mean(axis=0)
    bcss = np.zeros(X.shape[1], dtype=np.float64)
    for cluster in range(n_clusters):
        mask = labels == cluster
        n_cluster = int(mask.sum())
        if n_cluster == 0:
            raise ClusteringWorkflowError(
                f"Cluster {cluster} is empty while calculating between-cluster variance."
            )
        difference = X[mask].mean(axis=0) - overall_mean
        bcss += n_cluster * np.square(difference)
    # Numerical noise can create tiny negative values only through future modifications.
    return np.maximum(bcss, 0.0)


def group_soft_threshold(
    between_variance: np.ndarray,
    groups: list[GroupDefinition],
    lambda_value: float,
) -> np.ndarray:
    """Apply the Chavent group soft-thresholding operator group by group."""
    if lambda_value < 0:
        raise ClusteringWorkflowError("Lambda cannot be negative.")
    thresholded = np.zeros_like(between_variance, dtype=np.float64)
    for group in groups:
        indices = group.feature_indices
        group_vector = between_variance[indices]
        group_norm = float(np.linalg.norm(group_vector))
        threshold = float(np.sqrt(group.size) * lambda_value)
        if group_norm > threshold and group_norm > NUMERICAL_EPSILON:
            shrinkage = (group_norm - threshold) / group_norm
            thresholded[indices] = group_vector * shrinkage
    return thresholded


def normalized_weights_from_partition(
    between_variance: np.ndarray,
    groups: list[GroupDefinition],
    lambda_value: float,
) -> tuple[np.ndarray, bool]:
    thresholded = group_soft_threshold(between_variance, groups, lambda_value)
    norm = float(np.linalg.norm(thresholded))
    if norm <= NUMERICAL_EPSILON:
        return np.zeros_like(thresholded), True
    return thresholded / norm, False


def calculate_group_weights(
    weights: np.ndarray,
    groups: list[GroupDefinition],
) -> np.ndarray:
    return np.array(
        [float(np.linalg.norm(weights[group.feature_indices])) for group in groups],
        dtype=np.float64,
    )


def penalized_objective(
    weights: np.ndarray,
    between_variance: np.ndarray,
    groups: list[GroupDefinition],
    lambda_value: float,
) -> float:
    reward = float(np.dot(weights, between_variance))
    penalty = 0.0
    for group in groups:
        penalty += np.sqrt(group.size) * np.linalg.norm(weights[group.feature_indices])
    return reward - float(lambda_value) * float(penalty)


def _initial_centroids_from_labels(
    transformed: np.ndarray,
    labels: np.ndarray,
    n_clusters: int,
) -> np.ndarray | None:
    if labels.shape[0] != transformed.shape[0]:
        return None
    centers = np.empty((n_clusters, transformed.shape[1]), dtype=np.float64)
    for cluster in range(n_clusters):
        mask = labels == cluster
        if not np.any(mask):
            return None
        centers[cluster] = transformed[mask].mean(axis=0)
    return centers


def _run_weighted_kmeans(
    X: np.ndarray,
    weights: np.ndarray,
    n_clusters: int,
    seed: int,
    max_iterations: int,
    previous_labels: np.ndarray | None,
) -> tuple[np.ndarray, float, np.ndarray]:
    transformed = X * np.sqrt(np.maximum(weights, 0.0))[None, :]
    if previous_labels is None:
        init: str | np.ndarray = "k-means++"
    else:
        prior_centers = _initial_centroids_from_labels(
            transformed, previous_labels, n_clusters
        )
        init = "k-means++" if prior_centers is None else prior_centers

    model = KMeans(
        n_clusters=n_clusters,
        init=init,
        n_init=1,
        max_iter=max_iterations,
        random_state=seed,
        algorithm="lloyd",
    )
    labels = model.fit_predict(transformed).astype(np.int64, copy=False)
    counts = np.bincount(labels, minlength=n_clusters)
    if np.any(counts == 0):
        raise ClusteringWorkflowError(
            "K-means produced an empty cluster in the transformed feature space."
        )
    return labels, float(model.inertia_), transformed


class GroupSparseWeightedKMeans:
    """Exact non-overlapping group-sparse weighted K-means solver for fixed K and lambda."""

    def __init__(
        self,
        groups: list[GroupDefinition],
        configuration: SolverConfiguration,
    ) -> None:
        self.groups = groups
        self.configuration = configuration

    def fit(self, X: np.ndarray) -> SingleFitResult:
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2:
            raise ClusteringWorkflowError("The clustering matrix must be two-dimensional.")
        if not np.isfinite(X).all():
            raise ClusteringWorkflowError("The clustering matrix contains non-finite values.")
        n_observations, n_features = X.shape
        cfg = self.configuration
        if cfg.n_clusters < 2 or cfg.n_clusters >= n_observations:
            raise ClusteringWorkflowError(
                f"Invalid number of clusters {cfg.n_clusters} for {n_observations} observations."
            )

        weights = initialize_equal_group_norm_weights(n_features, self.groups)
        previous_labels: np.ndarray | None = None
        labels = np.zeros(n_observations, dtype=np.int64)
        inertia: float | None = None
        history: list[IterationRecord] = []
        converged = False
        status = "maximum_iterations_reached"
        warning_messages: list[str] = []
        last_delta: float | None = None

        for outer_iteration in range(1, cfg.max_outer_iterations + 1):
            labels, inertia, _ = _run_weighted_kmeans(
                X=X,
                weights=weights,
                n_clusters=cfg.n_clusters,
                seed=cfg.seed + outer_iteration - 1,
                max_iterations=cfg.kmeans_max_iterations,
                previous_labels=previous_labels,
            )
            bcss = between_cluster_variance(X, labels, cfg.n_clusters)
            updated_weights, degenerate = normalized_weights_from_partition(
                bcss, self.groups, cfg.lambda_value
            )
            partition_stable = (
                previous_labels is not None and np.array_equal(labels, previous_labels)
            )

            if degenerate:
                group_weights = calculate_group_weights(updated_weights, self.groups)
                centroids = calculate_centroids(X, labels, cfg.n_clusters)
                transformed_centroids = centroids * np.sqrt(updated_weights)[None, :]
                history.append(
                    IterationRecord(
                        iteration=outer_iteration,
                        weight_change=float(np.linalg.norm(updated_weights - weights)),
                        objective=None,
                        active_groups=0,
                        partition_stable=partition_stable,
                    )
                )
                return SingleFitResult(
                    n_clusters=cfg.n_clusters,
                    lambda_value=cfg.lambda_value,
                    seed=cfg.seed,
                    labels=labels,
                    weights=updated_weights,
                    group_weights=group_weights,
                    between_cluster_variance=bcss,
                    centroids=centroids,
                    transformed_centroids=transformed_centroids,
                    objective=None,
                    converged=False,
                    degenerate=True,
                    status="degenerate_all_groups_zero",
                    n_outer_iterations=outer_iteration,
                    weight_change=history[-1].weight_change,
                    kmeans_inertia=inertia,
                    iteration_history=history,
                    warning_messages=[
                        "Every group was removed by group soft-thresholding for this lambda."
                    ],
                )

            delta = float(np.linalg.norm(updated_weights - weights))
            objective = penalized_objective(
                updated_weights, bcss, self.groups, cfg.lambda_value
            )
            group_weights = calculate_group_weights(updated_weights, self.groups)
            history.append(
                IterationRecord(
                    iteration=outer_iteration,
                    weight_change=delta,
                    objective=objective,
                    active_groups=int(np.sum(group_weights > NUMERICAL_EPSILON)),
                    partition_stable=partition_stable,
                )
            )
            last_delta = delta
            previous_labels = labels.copy()
            weights = updated_weights

            if delta < cfg.weight_tolerance and partition_stable:
                converged = True
                status = "converged"
                break

        # Synchronize the final partition with the final weight vector.
        labels, inertia, _ = _run_weighted_kmeans(
            X=X,
            weights=weights,
            n_clusters=cfg.n_clusters,
            seed=cfg.seed + cfg.max_outer_iterations + 1,
            max_iterations=cfg.kmeans_max_iterations,
            previous_labels=previous_labels,
        )
        bcss = between_cluster_variance(X, labels, cfg.n_clusters)
        synchronized_weights, degenerate = normalized_weights_from_partition(
            bcss, self.groups, cfg.lambda_value
        )
        if degenerate:
            synchronized_weights = weights
            warning_messages.append(
                "Final synchronization would remove all groups, the last nondegenerate weights were retained."
            )
            converged = False
            status = "nonconverged_final_synchronization_degenerate"
        else:
            synchronization_delta = float(np.linalg.norm(synchronized_weights - weights))
            last_delta = synchronization_delta
            weights = synchronized_weights
            if converged and synchronization_delta >= cfg.weight_tolerance:
                converged = False
                status = "nonconverged_after_final_synchronization"
                warning_messages.append(
                    "The final partition synchronization changed weights beyond the configured tolerance."
                )

        group_weights = calculate_group_weights(weights, self.groups)
        objective = penalized_objective(weights, bcss, self.groups, cfg.lambda_value)
        centroids = calculate_centroids(X, labels, cfg.n_clusters)
        transformed_centroids = centroids * np.sqrt(np.maximum(weights, 0.0))[None, :]
        if not converged and status == "maximum_iterations_reached":
            warning_messages.append(
                "The outer alternating optimization reached its maximum number of iterations."
            )

        return SingleFitResult(
            n_clusters=cfg.n_clusters,
            lambda_value=cfg.lambda_value,
            seed=cfg.seed,
            labels=labels,
            weights=weights,
            group_weights=group_weights,
            between_cluster_variance=bcss,
            centroids=centroids,
            transformed_centroids=transformed_centroids,
            objective=objective,
            converged=converged,
            degenerate=False,
            status=status,
            n_outer_iterations=len(history),
            weight_change=last_delta,
            kmeans_inertia=inertia,
            iteration_history=history,
            warning_messages=warning_messages,
        )


__all__ = [
    "GroupSparseWeightedKMeans",
    "initialize_equal_group_norm_weights",
    "between_cluster_variance",
    "group_soft_threshold",
    "normalized_weights_from_partition",
    "calculate_group_weights",
    "penalized_objective",
]