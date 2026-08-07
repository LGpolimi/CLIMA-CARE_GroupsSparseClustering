from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ClusteringModels import ExportedModel, ProfileResult, SamplingStabilityResult


def _save_figure(
    figure: plt.Figure,
    output_base: Path,
    write_png: bool,
    write_svg: bool,
) -> list[Path]:
    output_base.parent.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    if write_png:
        path = output_base.with_suffix(".png")
        figure.savefig(path, dpi=180, bbox_inches="tight")
        paths.append(path)
    if write_svg:
        path = output_base.with_suffix(".svg")
        figure.savefig(path, bbox_inches="tight")
        paths.append(path)
    plt.close(figure)
    return paths


def _group_weights_figure(group_weights: pd.DataFrame) -> plt.Figure:
    data = group_weights.sort_values("group_weight", ascending=True)
    height = max(4.5, 0.34 * len(data) + 1.8)
    figure, axis = plt.subplots(figsize=(10, height))
    axis.barh(data["group_name"], data["group_weight"])
    axis.set_xlabel("Group weight, L2 norm")
    axis.set_ylabel("Variable group")
    axis.set_title("Selected model group weights")
    axis.grid(axis="x", alpha=0.25)
    return figure


def _variable_weights_figures(
    variable_weights: pd.DataFrame,
    maximum_per_page: int,
) -> list[tuple[str, plt.Figure]]:
    data = variable_weights.sort_values(
        ["group_name", "variable_weight"],
        ascending=[True, False],
        kind="stable",
    ).copy()
    data["display_name"] = data["group_name"] + " | " + data["variable_name"]
    results: list[tuple[str, plt.Figure]] = []
    n_pages = max(1, math.ceil(len(data) / maximum_per_page))
    for page in range(n_pages):
        chunk = data.iloc[page * maximum_per_page : (page + 1) * maximum_per_page]
        chunk = chunk.sort_values("variable_weight", ascending=True)
        height = max(5.0, 0.30 * len(chunk) + 2.0)
        figure, axis = plt.subplots(figsize=(12, height))
        axis.barh(chunk["display_name"], chunk["variable_weight"])
        axis.set_xlabel("Variable weight")
        axis.set_ylabel("Group and variable")
        axis.set_title(f"Selected model variable weights, page {page + 1} of {n_pages}")
        axis.grid(axis="x", alpha=0.25)
        results.append((f"variable_weights_by_group_page_{page + 1:02d}", figure))
    return results


def _regularization_figures(candidate_models: pd.DataFrame) -> list[tuple[str, plt.Figure]]:
    outputs: list[tuple[str, plt.Figure]] = []
    metrics = [
        ("unweighted_explained_variance", "Unweighted explained variance", "explained_variance_path"),
        ("n_active_groups", "Number of active groups", "active_groups_path"),
        ("objective", "Penalized objective", "penalized_objective_path"),
        ("initialization_ari_mean", "Mean initialization ARI", "initialization_stability_path"),
    ]
    for column, ylabel, filename in metrics:
        if column not in candidate_models.columns:
            continue
        figure, axis = plt.subplots(figsize=(9, 5.5))
        for k_value, group in candidate_models.groupby("n_clusters", sort=True):
            ordered = group.sort_values("lambda", kind="stable")
            axis.plot(
                ordered["lambda"],
                ordered[column],
                marker="o",
                label=f"K={int(k_value)}",
            )
        axis.set_xlabel("Lambda")
        axis.set_ylabel(ylabel)
        axis.set_title(ylabel + " along the regularization path")
        axis.grid(alpha=0.25)
        axis.legend()
        outputs.append((filename, figure))
    return outputs


def _cluster_sizes_figure(cluster_summary: pd.DataFrame) -> plt.Figure:
    data = cluster_summary.sort_values("cluster_id")
    figure, axis = plt.subplots(figsize=(8, 5))
    axis.bar(data["profile_id"], data["n_observations"])
    axis.set_xlabel("Cluster")
    axis.set_ylabel("Number of observations")
    axis.set_title("Final cluster sizes")
    axis.grid(axis="y", alpha=0.25)
    return figure


def _profile_heatmap_figure(
    profiles: ProfileResult,
    variable_weights: pd.DataFrame,
    maximum_variables: int = 50,
) -> plt.Figure:
    top_variables = variable_weights.sort_values(
        "variable_weight", ascending=False, kind="stable"
    ).head(maximum_variables)["variable_name"].tolist()
    data = profiles.standardized_profiles.loc[
        profiles.standardized_profiles["variable_name"].isin(top_variables)
    ].copy()
    pivot = data.pivot(index="cluster_id", columns="variable_name", values="mean")
    ordered_columns = [name for name in top_variables if name in pivot.columns]
    pivot = pivot[ordered_columns]
    figure_width = max(10.0, 0.28 * len(ordered_columns) + 3.0)
    figure_height = max(4.5, 0.55 * len(pivot.index) + 2.5)
    figure, axis = plt.subplots(figsize=(figure_width, figure_height))
    image = axis.imshow(pivot.to_numpy(), aspect="auto")
    axis.set_xticks(np.arange(len(pivot.columns)))
    axis.set_xticklabels(pivot.columns, rotation=90, fontsize=8)
    axis.set_yticks(np.arange(len(pivot.index)))
    axis.set_yticklabels([f"C{int(value):03d}" for value in pivot.index])
    axis.set_xlabel("Feature, ordered by global variable weight")
    axis.set_ylabel("Cluster")
    axis.set_title("Standardized cluster profiles for highest-weight variables")
    figure.colorbar(image, ax=axis, label="Mean standardized value")
    return figure


def _sampling_stability_figure(stability: SamplingStabilityResult) -> plt.Figure:
    data = stability.group_selection.sort_values("selection_frequency", ascending=True)
    height = max(4.5, 0.34 * len(data) + 1.8)
    figure, axis = plt.subplots(figsize=(10, height))
    axis.barh(data["group_name"], data["selection_frequency"])
    axis.set_xlim(0, 1)
    axis.set_xlabel("Selection frequency")
    axis.set_ylabel("Variable group")
    axis.set_title("Group selection frequency under sampling stability analysis")
    axis.grid(axis="x", alpha=0.25)
    return figure


def generate_visualizations(
    output_dir: Path,
    exported_model: ExportedModel,
    profiles: ProfileResult,
    candidate_models: pd.DataFrame,
    run_config: dict[str, Any],
    stability: SamplingStabilityResult | None = None,
) -> dict[str, list[str]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    output_cfg = run_config["output"]
    write_png = bool(output_cfg.get("write_png", True))
    write_svg = bool(output_cfg.get("write_svg", True))
    maximum_per_page = int(output_cfg.get("maximum_variables_per_figure", 25))
    generated: dict[str, list[str]] = {}

    paths = _save_figure(
        _group_weights_figure(exported_model.group_weights),
        output_dir / "group_weights",
        write_png,
        write_svg,
    )
    generated["group_weights"] = [str(path) for path in paths]

    for name, figure in _variable_weights_figures(
        exported_model.variable_weights, maximum_per_page
    ):
        paths = _save_figure(figure, output_dir / name, write_png, write_svg)
        generated[name] = [str(path) for path in paths]

    for name, figure in _regularization_figures(candidate_models):
        paths = _save_figure(figure, output_dir / name, write_png, write_svg)
        generated[name] = [str(path) for path in paths]

    paths = _save_figure(
        _cluster_sizes_figure(profiles.cluster_summary),
        output_dir / "cluster_sizes",
        write_png,
        write_svg,
    )
    generated["cluster_sizes"] = [str(path) for path in paths]

    paths = _save_figure(
        _profile_heatmap_figure(profiles, exported_model.variable_weights),
        output_dir / "cluster_profile_heatmap",
        write_png,
        write_svg,
    )
    generated["cluster_profile_heatmap"] = [str(path) for path in paths]

    if stability is not None:
        paths = _save_figure(
            _sampling_stability_figure(stability),
            output_dir / "sampling_stability_group_selection",
            write_png,
            write_svg,
        )
        generated["sampling_stability_group_selection"] = [str(path) for path in paths]

    return generated