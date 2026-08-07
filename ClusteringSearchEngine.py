from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from ClusteringDiagnostics import (
    calculate_candidate_diagnostics,
    initialization_stability,
    solution_arrays_payload,
)
from ClusteringModels import (
    CandidateDiagnostics,
    CandidateModelResult,
    ClusteringDataset,
    GroupDefinition,
    IterationRecord,
    SingleFitResult,
    SolverConfiguration,
)
from ClusteringRunLogger import ClusteringRunLogger
from ClusteringUtils import (
    ClusteringWorkflowError,
    read_json,
    write_dataframe_csv_atomic,
    write_json_atomic,
)
from GroupSparseKMeans import GroupSparseWeightedKMeans


SEARCH_SCHEMA_VERSION = "1.0"


def _fit_one_start(
    X: np.ndarray,
    groups: list[GroupDefinition],
    n_clusters: int,
    lambda_value: float,
    seed: int,
    optimization: dict[str, Any],
) -> SingleFitResult:
    configuration = SolverConfiguration(
        n_clusters=n_clusters,
        lambda_value=lambda_value,
        seed=seed,
        max_outer_iterations=int(optimization["max_outer_iterations"]),
        weight_tolerance=float(optimization["weight_tolerance"]),
        kmeans_max_iterations=int(optimization["kmeans_max_iterations"]),
    )
    return GroupSparseWeightedKMeans(groups, configuration).fit(X)


def _run_starts(
    X: np.ndarray,
    groups: list[GroupDefinition],
    n_clusters: int,
    lambda_value: float,
    seeds: list[int],
    optimization: dict[str, Any],
) -> list[SingleFitResult]:
    workers = int(optimization.get("parallel_workers", 1))
    if workers <= 1 or len(seeds) == 1:
        return [
            _fit_one_start(X, groups, n_clusters, lambda_value, seed, optimization)
            for seed in seeds
        ]

    try:
        from joblib import Parallel, delayed

        return Parallel(n_jobs=workers, prefer="processes", max_nbytes="10M")(
            delayed(_fit_one_start)(
                X,
                groups,
                n_clusters,
                lambda_value,
                seed,
                optimization,
            )
            for seed in seeds
        )
    except Exception:  # noqa: BLE001
        # Parallel execution is a performance option, not a methodological requirement.
        return [
            _fit_one_start(X, groups, n_clusters, lambda_value, seed, optimization)
            for seed in seeds
        ]


def deterministic_start_seeds(
    base_seed: int,
    n_clusters: int,
    lambda_index: int,
    n_starts: int,
) -> list[int]:
    anchor = int(base_seed) + int(n_clusters) * 1_000_000 + int(lambda_index) * 10_000
    return [anchor + index for index in range(n_starts)]


def automatic_lambda_grid(
    fit_at_zero: SingleFitResult,
    groups: list[GroupDefinition],
    search_config: dict[str, Any],
) -> tuple[list[float], dict[str, Any]]:
    thresholds: list[float] = []
    for group in groups:
        norm = float(np.linalg.norm(fit_at_zero.between_cluster_variance[group.feature_indices]))
        thresholds.append(norm / np.sqrt(group.size))
    lambda_max = max(thresholds) if thresholds else 0.0
    lower = float(search_config.get("lambda_min", 0.0))
    upper = float(search_config.get("lambda_upper_fraction", 0.95)) * lambda_max
    count = int(search_config.get("lambda_count", 20))
    spacing = str(search_config.get("lambda_spacing", "linear")).lower()

    if lambda_max <= 1e-14 or upper <= lower:
        values = [0.0]
    elif spacing == "quadratic":
        parameter = np.linspace(0.0, 1.0, count)
        values = (lower + (upper - lower) * np.square(parameter)).tolist()
    else:
        values = np.linspace(lower, upper, count).tolist()

    if lower == 0.0 and values and abs(values[0]) > 1e-15:
        values[0] = 0.0
    values = sorted(set(float(value) for value in values))
    metadata = {
        "lambda_max_all_groups_zero_boundary": lambda_max,
        "lambda_upper_fraction": float(search_config.get("lambda_upper_fraction", 0.95)),
        "lambda_upper_used": upper,
        "lambda_lower_used": lower,
        "lambda_count_requested": count,
        "lambda_count_generated": len(values),
        "lambda_spacing": spacing,
        "group_zero_boundaries": thresholds,
        "lambda_values": values,
    }
    return values, metadata


def _choose_best_start(results: list[SingleFitResult]) -> SingleFitResult:
    nondegenerate = [item for item in results if not item.degenerate and item.objective is not None]
    if not nondegenerate:
        return results[0]
    # The methodology retains the complete start with the highest penalized objective.
    # Convergence is reported separately and can be used to reject a candidate later.
    return max(nondegenerate, key=lambda item: float(item.objective or -np.inf))


def fit_candidate(
    dataset: ClusteringDataset,
    n_clusters: int,
    lambda_value: float,
    lambda_index: int,
    run_config: dict[str, Any],
    candidate_id: str,
    logger: ClusteringRunLogger | None = None,
) -> tuple[CandidateModelResult, list[SingleFitResult]]:
    optimization = run_config["optimization"]
    diagnostics_config = run_config["diagnostics"]
    n_starts = int(optimization["random_starts"])
    seeds = deterministic_start_seeds(
        int(optimization["random_seed"]), n_clusters, lambda_index, n_starts
    )
    if logger:
        logger.event(
            "search",
            "candidate_started",
            candidate_id=candidate_id,
            K=n_clusters,
            lambda_value=lambda_value,
            n_starts=n_starts,
            seeds=seeds,
        )

    start_results = _run_starts(
        dataset.X,
        dataset.groups,
        n_clusters,
        lambda_value,
        seeds,
        optimization,
    )
    if logger:
        for start_index, start_result in enumerate(start_results):
            for iteration in start_result.iteration_history:
                logger.event(
                    "solver",
                    "outer_iteration_complete",
                    candidate_id=candidate_id,
                    K=n_clusters,
                    lambda_value=lambda_value,
                    start_index=start_index,
                    seed=start_result.seed,
                    iteration=iteration.iteration,
                    objective=iteration.objective,
                    weight_change=iteration.weight_change,
                    active_groups=iteration.active_groups,
                    partition_stable=iteration.partition_stable,
                )
            logger.event(
                "solver",
                "random_start_complete",
                candidate_id=candidate_id,
                K=n_clusters,
                lambda_value=lambda_value,
                start_index=start_index,
                **start_result.summary(),
            )
    best = _choose_best_start(start_results)
    if best.degenerate:
        raise ClusteringWorkflowError(
            f"Candidate {candidate_id} is degenerate for every random start."
        )

    diagnostics = calculate_candidate_diagnostics(
        dataset.X,
        best,
        representative_cells_per_cluster=int(
            diagnostics_config["representative_cells_per_cluster"]
        ),
        atypical_cells_per_cluster=int(diagnostics_config["atypical_cells_per_cluster"]),
    )
    valid_labels = [item.labels for item in start_results if not item.degenerate]
    if bool(run_config.get("stability", {}).get("initialization_stability", True)):
        stability = initialization_stability(valid_labels)
    else:
        stability = {
            "ari_mean": None,
            "ari_min": None,
            "ari_max": None,
        }
    objectives = [
        float(item.objective)
        for item in start_results
        if item.objective is not None and not item.degenerate
    ]
    result = CandidateModelResult(
        candidate_id=candidate_id,
        lambda_index=lambda_index,
        fit=best,
        diagnostics=diagnostics,
        initialization_ari_mean=stability["ari_mean"],
        initialization_ari_min=stability["ari_min"],
        initialization_ari_max=stability["ari_max"],
        n_starts=n_starts,
        n_converged_starts=sum(item.converged for item in start_results),
        objective_min=min(objectives) if objectives else None,
        objective_max=max(objectives) if objectives else None,
        start_summaries=[item.summary() for item in start_results],
    )
    if logger:
        logger.event(
            "search",
            "candidate_complete",
            **result.summary(),
        )
    return result, start_results


def save_candidate(
    candidate: CandidateModelResult,
    start_results: list[SingleFitResult],
    dataset: ClusteringDataset,
    candidates_dir: Path,
    start_labels_dir: Path,
    keep_start_labels: bool,
) -> tuple[Path, Path]:
    candidates_dir.mkdir(parents=True, exist_ok=True)
    start_labels_dir.mkdir(parents=True, exist_ok=True)
    npz_path = candidates_dir / f"{candidate.candidate_id}.npz"
    metadata_path = candidates_dir / f"{candidate.candidate_id}.json"
    np.savez_compressed(
        npz_path,
        **solution_arrays_payload(candidate.fit, candidate.diagnostics),
    )
    metadata = {
        "schema_version": SEARCH_SCHEMA_VERSION,
        "candidate": candidate.summary(),
        "feature_names": dataset.feature_names,
        "group_names": [group.name for group in dataset.groups],
        "group_ids": [group.group_id for group in dataset.groups],
        "iteration_history": [
            {
                "iteration": item.iteration,
                "weight_change": item.weight_change,
                "objective": item.objective,
                "active_groups": item.active_groups,
                "partition_stable": item.partition_stable,
            }
            for item in candidate.fit.iteration_history
        ],
        "warnings": candidate.fit.warning_messages,
        "array_file": npz_path.name,
    }
    write_json_atomic(metadata_path, metadata)

    if keep_start_labels:
        payload: dict[str, np.ndarray] = {
            "seeds": np.array([item.seed for item in start_results], dtype=np.int64),
            "objectives": np.array(
                [np.nan if item.objective is None else item.objective for item in start_results],
                dtype=np.float64,
            ),
            "converged": np.array([item.converged for item in start_results], dtype=np.bool_),
            "degenerate": np.array([item.degenerate for item in start_results], dtype=np.bool_),
        }
        for index, item in enumerate(start_results):
            payload[f"labels_{index:03d}"] = item.labels.astype(np.int32)
            payload[f"weights_{index:03d}"] = item.weights.astype(np.float64)
            payload[f"group_weights_{index:03d}"] = item.group_weights.astype(np.float64)
        np.savez_compressed(start_labels_dir / f"{candidate.candidate_id}.npz", **payload)
    return npz_path, metadata_path


def load_candidate(
    candidate_id: str,
    candidates_dir: Path,
) -> CandidateModelResult:
    metadata = read_json(candidates_dir / f"{candidate_id}.json")
    summary = metadata["candidate"]
    arrays = np.load(candidates_dir / f"{candidate_id}.npz")
    fit = SingleFitResult(
        n_clusters=int(summary["n_clusters"]),
        lambda_value=float(summary["lambda"]),
        seed=int(summary["seed"]),
        labels=arrays["labels"].astype(np.int64),
        weights=arrays["weights"],
        group_weights=arrays["group_weights"],
        between_cluster_variance=arrays["between_cluster_variance"],
        centroids=arrays["centroids"],
        transformed_centroids=arrays["transformed_centroids"],
        objective=summary.get("objective"),
        converged=bool(summary.get("converged")),
        degenerate=bool(summary.get("degenerate")),
        status=str(summary.get("status")),
        n_outer_iterations=int(summary.get("n_outer_iterations", 0)),
        weight_change=summary.get("weight_change"),
        kmeans_inertia=summary.get("kmeans_inertia"),
        iteration_history=[IterationRecord(**item) for item in metadata.get("iteration_history", [])],
        warning_messages=list(metadata.get("warnings", [])),
    )
    diagnostics = CandidateDiagnostics(
        unweighted_explained_variance=float(summary["unweighted_explained_variance"]),
        weighted_explained_variance=float(summary["weighted_explained_variance"]),
        total_variance=arrays["total_variance"],
        cluster_sizes=arrays["cluster_sizes"].astype(np.int64),
        cluster_proportions=arrays["cluster_proportions"],
        weighted_within_inertia=float(summary["weighted_within_inertia"]),
        min_centroid_separation=summary.get("min_centroid_separation"),
        mean_centroid_separation=summary.get("mean_centroid_separation"),
        assigned_distance=arrays["assigned_distance"],
        second_distance=arrays["second_distance"],
        assignment_margin=arrays["assignment_margin"],
        representative_indices={},
        atypical_indices={},
    )
    return CandidateModelResult(
        candidate_id=candidate_id,
        lambda_index=int(summary["lambda_index"]),
        fit=fit,
        diagnostics=diagnostics,
        initialization_ari_mean=summary.get("initialization_ari_mean"),
        initialization_ari_min=summary.get("initialization_ari_min"),
        initialization_ari_max=summary.get("initialization_ari_max"),
        n_starts=int(summary.get("n_starts", 0)),
        n_converged_starts=int(summary.get("n_converged_starts", 0)),
        objective_min=summary.get("objective_min_across_starts"),
        objective_max=summary.get("objective_max_across_starts"),
        start_summaries=[],
    )


def _candidate_tables(
    candidates: list[CandidateModelResult],
    dataset: ClusteringDataset,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    model_rows = [candidate.summary() for candidate in candidates]
    start_rows: list[dict[str, Any]] = []
    group_rows: list[dict[str, Any]] = []
    variable_rows: list[dict[str, Any]] = []

    for candidate in candidates:
        for start_index, row in enumerate(candidate.start_summaries):
            start_rows.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "start_index": start_index,
                    **row,
                }
            )
        for group_index, group in enumerate(dataset.groups):
            group_rows.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "K": candidate.fit.n_clusters,
                    "lambda": candidate.fit.lambda_value,
                    "group_id": group.group_id,
                    "group_name": group.name,
                    "n_variables": group.size,
                    "group_weight": float(candidate.fit.group_weights[group_index]),
                    "selected": bool(candidate.fit.group_weights[group_index] > 1e-12),
                }
            )
        for feature_index, feature_name in enumerate(dataset.feature_names):
            group = dataset.groups[int(dataset.feature_to_group[feature_index])]
            variable_rows.append(
                {
                    "candidate_id": candidate.candidate_id,
                    "K": candidate.fit.n_clusters,
                    "lambda": candidate.fit.lambda_value,
                    "variable_name": feature_name,
                    "group_id": group.group_id,
                    "group_name": group.name,
                    "variable_weight": float(candidate.fit.weights[feature_index]),
                    "between_cluster_variance": float(
                        candidate.fit.between_cluster_variance[feature_index]
                    ),
                }
            )

    return (
        pd.DataFrame(model_rows),
        pd.DataFrame(start_rows),
        pd.DataFrame(group_rows),
        pd.DataFrame(variable_rows),
    )


def _knee_candidate_for_k(frame: pd.DataFrame, explained_metric: str) -> pd.Series:
    ordered = frame.sort_values("lambda", kind="stable").copy()
    if len(ordered) == 1:
        return ordered.iloc[0]
    x = ordered["n_active_groups"].astype(float).to_numpy()
    y = ordered[explained_metric].astype(float).to_numpy()
    removed = x.max() - x
    if np.ptp(removed) <= 1e-14 or np.ptp(y) <= 1e-14:
        return ordered.iloc[int(np.argmax(y))]
    xn = (removed - removed.min()) / np.ptp(removed)
    yn = (y - y.min()) / np.ptp(y)
    first = np.array([xn[0], yn[0]])
    last = np.array([xn[-1], yn[-1]])
    line = last - first
    norm = float(np.linalg.norm(line))
    if norm <= 1e-14:
        return ordered.iloc[int(np.argmax(y))]
    points = np.column_stack([xn, yn])
    distances = np.abs(
        line[0] * (points[:, 1] - first[1])
        - line[1] * (points[:, 0] - first[0])
    ) / norm
    return ordered.iloc[int(np.argmax(distances))]


def recommend_candidate(
    candidate_models: pd.DataFrame,
    run_config: dict[str, Any],
) -> dict[str, Any]:
    if candidate_models.empty:
        raise ClusteringWorkflowError("No candidate models are available for recommendation.")
    frame = candidate_models.copy()
    selection = run_config["selection"]
    diagnostics = run_config["diagnostics"]
    valid = ~frame["degenerate"].astype(bool)
    if selection.get("automatically_reject_nonconverged", True):
        valid &= frame["converged"].astype(bool)
    if diagnostics.get("reject_models_below_minimum_cluster_proportion", False):
        valid &= frame["min_cluster_proportion"].astype(float) >= float(
            diagnostics["minimum_cluster_proportion_warning"]
        )
    eligible = frame.loc[valid].copy()
    if eligible.empty:
        eligible = frame.loc[~frame["degenerate"].astype(bool)].copy()
    if eligible.empty:
        raise ClusteringWorkflowError("Every candidate model is degenerate.")

    knee_metric = (
        "unweighted_explained_variance"
        if selection.get("use_unweighted_explained_variance", True)
        else "weighted_explained_variance"
    )
    knee_rows = [
        _knee_candidate_for_k(group, knee_metric)
        for _, group in eligible.groupby("n_clusters", sort=True)
    ]
    knees = pd.DataFrame(knee_rows)

    def normalize(series: pd.Series, neutral: float = 0.5) -> np.ndarray:
        values = series.astype(float).to_numpy()
        span = np.ptp(values)
        if span <= 1e-14:
            return np.full(len(values), neutral)
        return (values - values.min()) / span

    components: list[tuple[str, np.ndarray, float]] = []
    if selection.get("use_unweighted_explained_variance", True):
        components.append((
            "unweighted_explained_variance",
            normalize(knees["unweighted_explained_variance"]),
            0.45,
        ))
    if selection.get("use_weighted_explained_variance", True):
        components.append((
            "weighted_explained_variance",
            normalize(knees["weighted_explained_variance"]),
            0.20,
        ))
    if selection.get("use_initialization_stability", True):
        components.append((
            "initialization_stability",
            normalize(knees["initialization_ari_mean"].fillna(0.0)),
            0.25,
        ))
    if selection.get("use_cluster_size_adequacy", True):
        components.append((
            "minimum_cluster_proportion",
            normalize(knees["min_cluster_proportion"]),
            0.10,
        ))
    if not components:
        components.append((
            "unweighted_explained_variance",
            normalize(knees["unweighted_explained_variance"]),
            1.0,
        ))
    total_weight = sum(item[2] for item in components)
    score = sum(values * (weight / total_weight) for _, values, weight in components)
    selected_position = int(np.argmax(score))
    selected = knees.iloc[selected_position]

    return {
        "schema_version": "1.0",
        "recommendation_method": "per_K_regularization_knee_then_cross_K_composite",
        "candidate_id": str(selected["candidate_id"]),
        "K": int(selected["n_clusters"]),
        "lambda": float(selected["lambda"]),
        "recommendation_score": float(score[selected_position]),
        "knee_candidates": knees["candidate_id"].astype(str).tolist(),
        "score_components": {
            name: weight / total_weight for name, _values, weight in components
        },
        "regularization_knee_metric": knee_metric,
        "note": (
            "This is a transparent model-selection recommendation surrounding the exact "
            "Chavent optimization. It is not part of the core clustering objective."
        ),
    }


class ClusteringSearchEngine:
    def __init__(
        self,
        dataset: ClusteringDataset,
        run_config: dict[str, Any],
        search_dir: Path,
        candidates_dir: Path,
        start_labels_dir: Path,
        logger: ClusteringRunLogger,
    ) -> None:
        self.dataset = dataset
        self.run_config = run_config
        self.search_dir = search_dir
        self.candidates_dir = candidates_dir
        self.start_labels_dir = start_labels_dir
        self.logger = logger

    def run(self) -> dict[str, Any]:
        self.search_dir.mkdir(parents=True, exist_ok=True)
        search_cfg = self.run_config["model_search"]
        optimization = self.run_config["optimization"]
        resume = bool(optimization.get("resume_interrupted_run", True))
        candidates: list[CandidateModelResult] = []
        failed_candidates: list[dict[str, Any]] = []
        lambda_metadata: dict[str, Any] = {}

        existing_start_table = pd.DataFrame()
        convergence_path = self.search_dir / "candidate_convergence.csv"
        if resume and convergence_path.is_file():
            try:
                existing_start_table = pd.read_csv(convergence_path)
            except Exception:  # noqa: BLE001
                existing_start_table = pd.DataFrame()

        existing_lambda_metadata: dict[str, Any] = {}
        lambda_metadata_path = self.search_dir / "lambda_grid_metadata.json"
        if resume and lambda_metadata_path.is_file():
            try:
                existing_lambda_metadata = read_json(lambda_metadata_path)
            except Exception:  # noqa: BLE001
                existing_lambda_metadata = {}

        def candidate_available(candidate_id: str) -> bool:
            return (
                resume
                and (self.candidates_dir / f"{candidate_id}.json").is_file()
                and (self.candidates_dir / f"{candidate_id}.npz").is_file()
            )

        for n_clusters in search_cfg["k_values"]:
            provisional_id = f"K{n_clusters:02d}_L000"
            provisional: CandidateModelResult | None = None
            provisional_starts: list[SingleFitResult] = []

            if search_cfg["lambda_mode"] == "automatic":
                previous_metadata = existing_lambda_metadata.get(str(n_clusters))
                if isinstance(previous_metadata, dict) and previous_metadata.get("lambda_values"):
                    lambda_values = [float(value) for value in previous_metadata["lambda_values"]]
                    metadata = previous_metadata
                    if candidate_available(provisional_id):
                        provisional = load_candidate(provisional_id, self.candidates_dir)
                else:
                    if candidate_available(provisional_id):
                        provisional = load_candidate(provisional_id, self.candidates_dir)
                        self.logger.event(
                            "search",
                            "candidate_resumed",
                            candidate_id=provisional_id,
                            K=n_clusters,
                            lambda_value=0.0,
                        )
                    else:
                        provisional, provisional_starts = fit_candidate(
                            self.dataset,
                            n_clusters=n_clusters,
                            lambda_value=0.0,
                            lambda_index=0,
                            run_config=self.run_config,
                            candidate_id=provisional_id,
                            logger=self.logger,
                        )
                    lambda_values, metadata = automatic_lambda_grid(
                        provisional.fit, self.dataset.groups, search_cfg
                    )
                lambda_metadata[str(n_clusters)] = metadata
            else:
                lambda_values = [float(value) for value in search_cfg["lambda_values"]]
                lambda_metadata[str(n_clusters)] = {
                    "mode": "manual",
                    "lambda_values": lambda_values,
                }

            for lambda_index, lambda_value in enumerate(lambda_values):
                candidate_id = f"K{n_clusters:02d}_L{lambda_index:03d}"
                if candidate_available(candidate_id):
                    candidate = load_candidate(candidate_id, self.candidates_dir)
                    candidates.append(candidate)
                    self.logger.event(
                        "search",
                        "candidate_resumed",
                        candidate_id=candidate_id,
                        K=n_clusters,
                        lambda_value=lambda_value,
                    )
                    self.logger.increment_candidate(
                        "converged" if candidate.fit.converged else "nonconverged"
                    )
                    continue

                if (
                    provisional is not None
                    and abs(lambda_value) <= 1e-15
                    and lambda_index == 0
                ):
                    candidate = provisional
                    candidate.candidate_id = candidate_id
                    candidate.lambda_index = lambda_index
                    start_results = provisional_starts
                else:
                    try:
                        candidate, start_results = fit_candidate(
                            self.dataset,
                            n_clusters=n_clusters,
                            lambda_value=lambda_value,
                            lambda_index=lambda_index,
                            run_config=self.run_config,
                            candidate_id=candidate_id,
                            logger=self.logger,
                        )
                    except Exception as exc:  # noqa: BLE001
                        failure_status = (
                            "degenerate_all_groups_zero"
                            if "degenerate" in str(exc).lower()
                            else "failed"
                        )
                        failed_candidates.append(
                            {
                                "candidate_id": candidate_id,
                                "K": n_clusters,
                                "lambda": lambda_value,
                                "status": failure_status,
                                "error": str(exc),
                            }
                        )
                        self.logger.warning(
                            "search",
                            f"Candidate {candidate_id} failed and was skipped: {exc}",
                            candidate_id=candidate_id,
                            K=n_clusters,
                            lambda_value=lambda_value,
                            failure_status=failure_status,
                        )
                        self.logger.increment_candidate(
                            "degenerate" if failure_status == "degenerate_all_groups_zero" else "failed"
                        )
                        continue

                save_candidate(
                    candidate,
                    start_results,
                    self.dataset,
                    self.candidates_dir,
                    self.start_labels_dir,
                    bool(optimization.get("keep_all_start_labels", True)),
                )
                candidates.append(candidate)
                self.logger.increment_candidate(
                    "converged" if candidate.fit.converged else "nonconverged"
                )

                if bool(optimization.get("checkpoint_after_each_candidate", True)):
                    model_table, start_table, group_table, variable_table = _candidate_tables(
                        candidates, self.dataset
                    )
                    if not existing_start_table.empty:
                        start_table = pd.concat([existing_start_table, start_table], ignore_index=True)
                        start_table = start_table.drop_duplicates(
                            subset=["candidate_id", "start_index"], keep="last"
                        )
                    write_dataframe_csv_atomic(
                        self.search_dir / "candidate_models.csv", model_table
                    )
                    write_dataframe_csv_atomic(
                        self.search_dir / "candidate_convergence.csv", start_table
                    )
                    write_dataframe_csv_atomic(
                        self.search_dir / "candidate_group_weights.csv", group_table
                    )
                    write_dataframe_csv_atomic(
                        self.search_dir / "candidate_variable_weights.csv", variable_table
                    )
                    write_json_atomic(lambda_metadata_path, lambda_metadata)

        if not candidates:
            raise ClusteringWorkflowError("The model search did not produce any valid candidate.")

        # Remove any duplicate in-memory candidates produced by a partial resume.
        unique_candidates = {candidate.candidate_id: candidate for candidate in candidates}
        candidates = [unique_candidates[key] for key in sorted(unique_candidates)]
        model_table, start_table, group_table, variable_table = _candidate_tables(
            candidates, self.dataset
        )
        if not existing_start_table.empty:
            start_table = pd.concat([existing_start_table, start_table], ignore_index=True)
            start_table = start_table.drop_duplicates(
                subset=["candidate_id", "start_index"], keep="last"
            )
        write_dataframe_csv_atomic(self.search_dir / "candidate_models.csv", model_table)
        write_dataframe_csv_atomic(self.search_dir / "candidate_convergence.csv", start_table)
        write_dataframe_csv_atomic(self.search_dir / "candidate_group_weights.csv", group_table)
        write_dataframe_csv_atomic(self.search_dir / "candidate_variable_weights.csv", variable_table)

        failed_table = pd.DataFrame(failed_candidates)
        if not failed_table.empty:
            write_dataframe_csv_atomic(
                self.search_dir / "failed_candidates.csv", failed_table
            )
        recommendation = recommend_candidate(model_table, self.run_config)
        write_json_atomic(lambda_metadata_path, lambda_metadata)
        write_json_atomic(self.search_dir / "recommended_model.json", recommendation)
        self.logger.add_output("candidate_models", self.search_dir / "candidate_models.csv")
        self.logger.add_output("recommended_model", self.search_dir / "recommended_model.json")
        self.logger.event(
            "search",
            "search_complete",
            n_candidates=len(candidates),
            recommendation=recommendation,
        )
        return {
            "n_candidates": len(candidates),
            "candidate_models_path": str(self.search_dir / "candidate_models.csv"),
            "recommendation": recommendation,
            "lambda_grid_metadata": lambda_metadata,
        }