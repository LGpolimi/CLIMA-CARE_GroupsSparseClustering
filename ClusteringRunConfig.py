from __future__ import annotations

from copy import deepcopy
from typing import Any

from ClusteringUtils import ClusteringWorkflowError, semicolon_float_list, semicolon_int_list


RUN_CONFIG_SCHEMA_VERSION = "1.0"

DEFAULT_RUN_CONFIG: dict[str, Any] = {
    "schema_version": RUN_CONFIG_SCHEMA_VERSION,
    "method": "non_overlapping_group_sparse_weighted_kmeans",
    "input": {
        "verify_scaling": True,
        "scaling_mean_tolerance": 1e-7,
        "scaling_std_tolerance": 1e-6,
        "calculate_input_hashes": True,
    },
    "model_search": {
        "k_values": [2, 3, 4, 5, 6, 7, 8],
        "lambda_mode": "automatic",
        "lambda_values": [],
        "lambda_count": 20,
        "lambda_min": 0.0,
        "lambda_upper_fraction": 0.95,
        "lambda_spacing": "linear",
    },
    "optimization": {
        "random_starts": 10,
        "max_outer_iterations": 20,
        "weight_tolerance": 1e-4,
        "kmeans_max_iterations": 300,
        "random_seed": 42,
        "parallel_workers": 1,
        "checkpoint_after_each_candidate": True,
        "resume_interrupted_run": True,
        "keep_all_start_labels": True,
    },
    "diagnostics": {
        "minimum_cluster_proportion_warning": 0.01,
        "reject_models_below_minimum_cluster_proportion": False,
        "representative_cells_per_cluster": 5,
        "atypical_cells_per_cluster": 20,
    },
    "stability": {
        "initialization_stability": True,
        "sampling_stability": False,
        "sampling_replicates": 20,
        "sampling_fraction": 0.80,
        "sampling_random_starts": 3,
        "sampling_method": "random_subsample_without_replacement",
    },
    "selection": {
        "require_user_confirmation": True,
        "recommendation_method": "pareto_knee",
        "automatically_reject_nonconverged": True,
        "automatically_reject_degenerate": True,
        "use_unweighted_explained_variance": True,
        "use_weighted_explained_variance": True,
        "use_initialization_stability": True,
        "use_cluster_size_adequacy": True,
    },
    "output": {
        "write_png": True,
        "write_svg": True,
        "write_standardized_profiles": True,
        "write_analysis_unit_profiles": True,
        "maximum_variables_per_figure": 25,
        "open_report_when_complete": False,
    },
    "fixed_method": {
        "equal_group_norm_initialization": True,
        "group_size_penalty": "sqrt_group_size",
        "matrix_transformation": "X_times_sqrt_variable_weight",
        "weight_constraint": "nonnegative_unit_l2_norm",
        "group_soft_thresholding": True,
        "between_cluster_variance_on_original_standardized_features": True,
    },
}


def deep_merge(defaults: dict[str, Any], supplied: dict[str, Any]) -> dict[str, Any]:
    merged = deepcopy(defaults)
    for key, value in supplied.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def normalized_run_config(config: dict[str, Any] | None = None) -> dict[str, Any]:
    supplied = config or {}
    merged = deep_merge(DEFAULT_RUN_CONFIG, supplied)
    merged["schema_version"] = RUN_CONFIG_SCHEMA_VERSION
    merged["method"] = DEFAULT_RUN_CONFIG["method"]
    merged["fixed_method"] = deepcopy(DEFAULT_RUN_CONFIG["fixed_method"])
    return merged


def parse_k_values(text: str) -> list[int]:
    values = semicolon_int_list(text)
    if not values:
        raise ClusteringWorkflowError("Enter at least one candidate K value.")
    return sorted(set(values))


def parse_lambda_values(text: str) -> list[float]:
    values = semicolon_float_list(text)
    if not values:
        raise ClusteringWorkflowError("Enter at least one lambda value in manual mode.")
    return sorted(set(values))


def validate_run_config(
    config: dict[str, Any],
    n_observations: int,
    n_features: int,
    n_groups: int,
) -> dict[str, Any]:
    cfg = normalized_run_config(config)
    errors: list[str] = []

    input_cfg = cfg["input"]
    if float(input_cfg["scaling_mean_tolerance"]) <= 0:
        errors.append("Scaling mean tolerance must be positive.")
    if float(input_cfg["scaling_std_tolerance"]) <= 0:
        errors.append("Scaling standard deviation tolerance must be positive.")

    search = cfg["model_search"]
    try:
        k_values = sorted(set(int(value) for value in search["k_values"]))
    except (TypeError, ValueError):
        k_values = []
        errors.append("Candidate K values must be integers.")
    if not k_values:
        errors.append("At least one candidate K value is required.")
    for k_value in k_values:
        if k_value < 2:
            errors.append(f"Candidate K={k_value} is invalid, K must be at least 2.")
        if k_value >= n_observations:
            errors.append(
                f"Candidate K={k_value} is invalid for {n_observations} observations."
            )
    search["k_values"] = k_values

    lambda_mode = str(search.get("lambda_mode", "automatic")).strip().lower()
    if lambda_mode not in {"automatic", "manual"}:
        errors.append("Lambda mode must be automatic or manual.")
    search["lambda_mode"] = lambda_mode

    if lambda_mode == "automatic":
        if int(search["lambda_count"]) < 2:
            errors.append("Automatic lambda count must be at least 2.")
        if float(search["lambda_min"]) < 0:
            errors.append("Lambda minimum cannot be negative.")
        upper_fraction = float(search["lambda_upper_fraction"])
        if not 0 < upper_fraction <= 1:
            errors.append("Lambda upper fraction must be in the interval (0, 1].")
        if str(search["lambda_spacing"]).lower() not in {"linear", "quadratic"}:
            errors.append("Lambda spacing must be linear or quadratic.")
    else:
        try:
            lambda_values = sorted(set(float(value) for value in search["lambda_values"]))
        except (TypeError, ValueError):
            lambda_values = []
            errors.append("Manual lambda values must be numerical.")
        if not lambda_values:
            errors.append("Manual lambda mode requires at least one lambda value.")
        if any(value < 0 for value in lambda_values):
            errors.append("Lambda values cannot be negative.")
        search["lambda_values"] = lambda_values

    optimization = cfg["optimization"]
    integer_positive_fields = {
        "random_starts": "Random starts",
        "max_outer_iterations": "Maximum outer iterations",
        "kmeans_max_iterations": "K-means maximum iterations",
        "parallel_workers": "Parallel workers",
    }
    for field_name, label in integer_positive_fields.items():
        try:
            value = int(optimization[field_name])
        except (TypeError, ValueError):
            value = 0
        if value < 1:
            errors.append(f"{label} must be at least 1.")
        optimization[field_name] = value
    try:
        optimization["random_seed"] = int(optimization["random_seed"])
    except (TypeError, ValueError):
        errors.append("Random seed must be an integer.")
    if float(optimization["weight_tolerance"]) <= 0:
        errors.append("Weight convergence tolerance must be positive.")

    diagnostics = cfg["diagnostics"]
    minimum_proportion = float(diagnostics["minimum_cluster_proportion_warning"])
    if not 0 <= minimum_proportion < 1:
        errors.append("Minimum cluster proportion warning must be in [0, 1).")
    diagnostics["minimum_cluster_proportion_warning"] = minimum_proportion
    for field_name in ("representative_cells_per_cluster", "atypical_cells_per_cluster"):
        value = int(diagnostics[field_name])
        if value < 1:
            errors.append(f"{field_name} must be at least 1.")
        diagnostics[field_name] = value

    stability = cfg["stability"]
    if bool(stability["sampling_stability"]):
        if int(stability["sampling_replicates"]) < 2:
            errors.append("Sampling stability requires at least 2 replicates.")
        fraction = float(stability["sampling_fraction"])
        if not 0 < fraction < 1:
            errors.append("Sampling fraction must be in the interval (0, 1).")
        if int(stability["sampling_random_starts"]) < 1:
            errors.append("Sampling random starts must be at least 1.")
        if stability.get("sampling_method") != "random_subsample_without_replacement":
            errors.append(
                "Only random subsampling without replacement is implemented in this version."
            )

    output = cfg["output"]
    if int(output["maximum_variables_per_figure"]) < 5:
        errors.append("Maximum variables per figure must be at least 5.")

    if n_features < 1:
        errors.append("The clustering dataset contains no feature variables.")
    if n_groups < 1:
        errors.append("The clustering dataset contains no variable groups.")

    if errors:
        raise ClusteringWorkflowError("Invalid clustering configuration:\n\n" + "\n".join(errors))
    return cfg


def estimated_complete_fits(config: dict[str, Any]) -> int:
    cfg = normalized_run_config(config)
    n_k = len(cfg["model_search"]["k_values"])
    if cfg["model_search"]["lambda_mode"] == "automatic":
        n_lambda = int(cfg["model_search"]["lambda_count"])
    else:
        n_lambda = len(cfg["model_search"]["lambda_values"])
    return n_k * n_lambda * int(cfg["optimization"]["random_starts"])