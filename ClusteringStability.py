from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score

from ClusteringModels import ClusteringDataset, SamplingStabilityResult, SolverConfiguration
from ClusteringRunLogger import ClusteringRunLogger
from ClusteringUtils import ClusteringWorkflowError, write_dataframe_csv_atomic, write_json_atomic
from GroupSparseKMeans import GroupSparseWeightedKMeans


def initialization_stability_from_search(
    candidate_id: str,
    search_dir: Path,
) -> dict[str, Any]:
    table_path = search_dir / "candidate_models.csv"
    if not table_path.is_file():
        raise ClusteringWorkflowError(f"Candidate model table not found: {table_path}")
    table = pd.read_csv(table_path)
    match = table.loc[table["candidate_id"].astype(str) == str(candidate_id)]
    if match.empty:
        raise ClusteringWorkflowError(f"Candidate {candidate_id} is absent from {table_path}.")
    row = match.iloc[0]
    return {
        "candidate_id": candidate_id,
        "n_starts": int(row.get("n_starts", 0)),
        "n_converged_starts": int(row.get("n_converged_starts", 0)),
        "ari_mean": None if pd.isna(row.get("initialization_ari_mean")) else float(row["initialization_ari_mean"]),
        "ari_min": None if pd.isna(row.get("initialization_ari_min")) else float(row["initialization_ari_min"]),
        "ari_max": None if pd.isna(row.get("initialization_ari_max")) else float(row["initialization_ari_max"]),
        "objective_min": None if pd.isna(row.get("objective_min_across_starts")) else float(row["objective_min_across_starts"]),
        "objective_max": None if pd.isna(row.get("objective_max_across_starts")) else float(row["objective_max_across_starts"]),
    }


def _fit_best_subset(
    X: np.ndarray,
    groups,
    n_clusters: int,
    lambda_value: float,
    seeds: list[int],
    optimization: dict[str, Any],
):
    results = []
    for seed in seeds:
        configuration = SolverConfiguration(
            n_clusters=n_clusters,
            lambda_value=lambda_value,
            seed=seed,
            max_outer_iterations=int(optimization["max_outer_iterations"]),
            weight_tolerance=float(optimization["weight_tolerance"]),
            kmeans_max_iterations=int(optimization["kmeans_max_iterations"]),
        )
        results.append(GroupSparseWeightedKMeans(groups, configuration).fit(X))
    nondegenerate = [item for item in results if not item.degenerate and item.objective is not None]
    if not nondegenerate:
        return None
    return max(nondegenerate, key=lambda item: float(item.objective))


def run_sampling_stability(
    dataset: ClusteringDataset,
    reference_labels: np.ndarray,
    n_clusters: int,
    lambda_value: float,
    run_config: dict[str, Any],
    output_dir: Path,
    logger: ClusteringRunLogger,
) -> SamplingStabilityResult | None:
    stability_cfg = run_config["stability"]
    if not bool(stability_cfg.get("sampling_stability", False)):
        return None

    n_replicates = int(stability_cfg["sampling_replicates"])
    fraction = float(stability_cfg["sampling_fraction"])
    n_starts = int(stability_cfg["sampling_random_starts"])
    base_seed = int(run_config["optimization"]["random_seed"]) + 90_000_000
    n_sample = max(n_clusters + 1, int(round(dataset.n_observations * fraction)))
    if n_sample >= dataset.n_observations:
        raise ClusteringWorkflowError(
            "Sampling stability requires a sampling fraction below one."
        )

    rows: list[dict[str, Any]] = []
    group_weights: list[np.ndarray] = []
    variable_weights: list[np.ndarray] = []
    group_selected: list[np.ndarray] = []

    for replicate in range(n_replicates):
        rng = np.random.default_rng(base_seed + replicate)
        indices = np.sort(
            rng.choice(dataset.n_observations, size=n_sample, replace=False)
        )
        seeds = [base_seed + replicate * 10_000 + index for index in range(n_starts)]
        logger.event(
            "stability",
            "sampling_replicate_started",
            replicate=replicate + 1,
            n_sample=n_sample,
            seeds=seeds,
        )
        fit = _fit_best_subset(
            dataset.X[indices],
            dataset.groups,
            n_clusters,
            lambda_value,
            seeds,
            run_config["optimization"],
        )
        if fit is None:
            rows.append(
                {
                    "replicate": replicate + 1,
                    "status": "failed_degenerate",
                    "n_sample": n_sample,
                    "adjusted_rand_index": np.nan,
                    "objective": np.nan,
                    "n_active_groups": 0,
                }
            )
            logger.warning(
                "stability",
                f"Sampling stability replicate {replicate + 1} was degenerate.",
            )
            continue

        ari = float(adjusted_rand_score(reference_labels[indices], fit.labels))
        active = fit.group_weights > 1e-12
        rows.append(
            {
                "replicate": replicate + 1,
                "status": "converged" if fit.converged else "nonconverged",
                "n_sample": n_sample,
                "adjusted_rand_index": ari,
                "objective": fit.objective,
                "n_active_groups": int(active.sum()),
            }
        )
        group_weights.append(fit.group_weights)
        variable_weights.append(fit.weights)
        group_selected.append(active.astype(float))
        logger.event(
            "stability",
            "sampling_replicate_complete",
            replicate=replicate + 1,
            adjusted_rand_index=ari,
            n_active_groups=int(active.sum()),
        )

    replicate_table = pd.DataFrame(rows)
    successful = replicate_table["adjusted_rand_index"].dropna()
    if group_weights:
        group_matrix = np.vstack(group_weights)
        selected_matrix = np.vstack(group_selected)
        variable_matrix = np.vstack(variable_weights)
    else:
        group_matrix = np.empty((0, dataset.n_groups))
        selected_matrix = np.empty((0, dataset.n_groups))
        variable_matrix = np.empty((0, dataset.n_features))

    group_selection_rows: list[dict[str, Any]] = []
    group_weight_rows: list[dict[str, Any]] = []
    for index, group in enumerate(dataset.groups):
        selection_frequency = (
            float(selected_matrix[:, index].mean()) if selected_matrix.size else np.nan
        )
        group_selection_rows.append(
            {
                "group_id": group.group_id,
                "group_name": group.name,
                "selection_frequency": selection_frequency,
            }
        )
        group_weight_rows.append(
            {
                "group_id": group.group_id,
                "group_name": group.name,
                "mean_group_weight": float(group_matrix[:, index].mean()) if group_matrix.size else np.nan,
                "std_group_weight": float(group_matrix[:, index].std(ddof=1)) if group_matrix.shape[0] > 1 else np.nan,
            }
        )

    variable_rows: list[dict[str, Any]] = []
    for index, name in enumerate(dataset.feature_names):
        group = dataset.groups[int(dataset.feature_to_group[index])]
        variable_rows.append(
            {
                "variable_name": name,
                "group_id": group.group_id,
                "group_name": group.name,
                "mean_variable_weight": float(variable_matrix[:, index].mean()) if variable_matrix.size else np.nan,
                "std_variable_weight": float(variable_matrix[:, index].std(ddof=1)) if variable_matrix.shape[0] > 1 else np.nan,
            }
        )

    group_selection_table = pd.DataFrame(group_selection_rows)
    group_weight_table = pd.DataFrame(group_weight_rows)
    variable_weight_table = pd.DataFrame(variable_rows)
    overall = {
        "enabled": True,
        "n_replicates_requested": n_replicates,
        "n_replicates_successful": int(successful.shape[0]),
        "sampling_fraction": fraction,
        "n_sample": n_sample,
        "adjusted_rand_index_mean": float(successful.mean()) if not successful.empty else None,
        "adjusted_rand_index_std": float(successful.std(ddof=1)) if successful.shape[0] > 1 else None,
        "adjusted_rand_index_min": float(successful.min()) if not successful.empty else None,
        "adjusted_rand_index_max": float(successful.max()) if not successful.empty else None,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_dataframe_csv_atomic(output_dir / "sampling_stability.csv", replicate_table)
    write_dataframe_csv_atomic(
        output_dir / "group_selection_frequency.csv", group_selection_table
    )
    write_dataframe_csv_atomic(output_dir / "group_weight_stability.csv", group_weight_table)
    write_dataframe_csv_atomic(
        output_dir / "variable_weight_stability.csv", variable_weight_table
    )
    write_json_atomic(output_dir / "sampling_stability_summary.json", overall)
    return SamplingStabilityResult(
        replicate_summary=replicate_table,
        group_selection=group_selection_table,
        group_weight_summary=group_weight_table,
        variable_weight_summary=variable_weight_table,
        overall_summary=overall,
    )