from __future__ import annotations

import argparse
import sys
import traceback
import webbrowser
from pathlib import Path
from typing import Any

import pandas as pd

from ClusterProfiler import profile_selected_model
from ClusteringExporter import deterministic_relabel, export_selected_model
from ClusteringInputLoader import load_clustering_dataset
from ClusteringReport import generate_html_report
from ClusteringRunConfig import estimated_complete_fits, validate_run_config
from ClusteringRunLogger import ClusteringRunLogger
from ClusteringSearchEngine import ClusteringSearchEngine, load_candidate
from ClusteringStability import initialization_stability_from_search, run_sampling_stability
from ClusteringUtils import (
    ClusteringWorkflowError,
    ensure_run_layout,
    launch_python_script,
    next_run_id,
    read_json,
    resolve_manifest_path,
    resolve_results_root,
    utc_now_iso,
    write_json_atomic,
)
from ClusteringVisualization import generate_visualizations


MODULE_VERSION = "1.0.0"


def update_project_manifest(
    project_dir: Path,
    config: dict[str, Any],
    run_id: str,
    status: str,
    run_dir: Path,
    selected_model: dict[str, Any] | None = None,
    outputs: dict[str, Any] | None = None,
) -> None:
    manifest_path = resolve_manifest_path(project_dir, config)
    manifest = read_json(manifest_path)
    runs = manifest.setdefault("clustering_runs", {})
    entry = runs.setdefault(run_id, {})
    entry.update(
        {
            "run_id": run_id,
            "run_directory": str(run_dir.resolve()),
            "status": status,
            "updated_at": utc_now_iso(),
        }
    )
    if "created_at" not in entry:
        entry["created_at"] = utc_now_iso()
    if selected_model is not None:
        entry["selected_model"] = selected_model
    if outputs is not None:
        entry["outputs"] = outputs
    manifest["latest_clustering_run"] = run_id
    manifest["status"] = status
    manifest["updated_at"] = utc_now_iso()
    write_json_atomic(manifest_path, manifest)


def _create_auto_selection(run_dir: Path) -> dict[str, Any]:
    recommendation = read_json(run_dir / "search" / "recommended_model.json")
    candidates = pd.read_csv(run_dir / "search" / "candidate_models.csv")
    candidate_id = str(recommendation["candidate_id"])
    row = candidates.loc[candidates["candidate_id"].astype(str) == candidate_id].iloc[0]
    payload = {
        "schema_version": "1.0",
        "selected_at": utc_now_iso(),
        "selection_mode": "automatic_recommendation",
        "candidate_id": candidate_id,
        "K": int(row["n_clusters"]),
        "lambda": float(row["lambda"]),
        "recommended_candidate_id": candidate_id,
        "selected_recommendation": True,
        "user_notes": "",
        "candidate_metrics": {
            key: (None if pd.isna(value) else value.item() if hasattr(value, "item") else value)
            for key, value in row.to_dict().items()
        },
        "recommendation": recommendation,
    }
    write_json_atomic(run_dir / "selected_model" / "selected_model.json", payload)
    return payload


def search_run(
    project_dir: Path,
    config_path: Path,
    run_dir: Path,
    launch_selection: bool = True,
) -> dict[str, Any]:
    config = read_json(config_path)
    layout = ensure_run_layout(run_dir)
    run_id = run_dir.name
    logger = ClusteringRunLogger(layout["logs"], run_id, MODULE_VERSION)
    try:
        run_config_path = layout["config"] / "clustering_run_config.json"
        run_config = read_json(run_config_path)
        dataset = load_clustering_dataset(
            project_dir,
            config,
            run_config,
            input_snapshot_path=layout["config"] / "input_snapshot.json",
        )
        run_config = validate_run_config(
            run_config,
            dataset.n_observations,
            dataset.n_features,
            dataset.n_groups,
        )
        write_json_atomic(run_config_path, run_config)
        planned = estimated_complete_fits(run_config)
        logger.update_summary(
            status="search_running",
            candidate_counts={
                "planned_complete_solver_fits": planned,
                "completed": 0,
                "converged": 0,
                "failed": 0,
                "nonconverged": 0,
                "degenerate": 0,
            },
            input_snapshot=dataset.input_summary,
        )
        logger.event(
            "run",
            "search_started",
            n_observations=dataset.n_observations,
            n_features=dataset.n_features,
            n_groups=dataset.n_groups,
            planned_complete_solver_fits=planned,
        )
        update_project_manifest(
            project_dir, config, run_id, "clustering_search_running", run_dir
        )

        result = ClusteringSearchEngine(
            dataset,
            run_config,
            layout["search"],
            layout["candidates"],
            layout["start_labels"],
            logger,
        ).run()
        logger.update_summary(status="selection_pending", search=result)
        update_project_manifest(
            project_dir, config, run_id, "clustering_selection_pending", run_dir
        )

        require_confirmation = bool(
            run_config["selection"].get("require_user_confirmation", True)
        )
        if require_confirmation and launch_selection:
            launch_python_script(
                Path(__file__).resolve().parent / "ClusteringSelectionGUI.py",
                [
                    "--project-dir",
                    str(project_dir),
                    "--config",
                    str(config_path),
                    "--run-dir",
                    str(run_dir),
                ],
                python_interpreter=config.get("runtime", {}).get("python_interpreter", ""),
                cwd=Path(__file__).resolve().parent,
            )
            logger.event("selection", "selection_gui_launched")
        elif not require_confirmation:
            _create_auto_selection(run_dir)
            finalize_run(project_dir, config_path, run_dir)
        return result
    except Exception as exc:  # noqa: BLE001
        logger.exception("search", exc)
        update_project_manifest(
            project_dir, config, run_id, "clustering_failed", run_dir
        )
        raise


def finalize_run(
    project_dir: Path,
    config_path: Path,
    run_dir: Path,
) -> dict[str, Any]:
    config = read_json(config_path)
    layout = ensure_run_layout(run_dir)
    run_id = run_dir.name
    logger = ClusteringRunLogger(layout["logs"], run_id, MODULE_VERSION)
    try:
        run_config = read_json(layout["config"] / "clustering_run_config.json")
        dataset = load_clustering_dataset(project_dir, config, run_config)
        selection_path = layout["selected_model"] / "selected_model.json"
        selection = read_json(selection_path)
        candidate_id = str(selection["candidate_id"])
        candidate = load_candidate(candidate_id, layout["candidates"])
        fit = candidate.fit
        diagnostics = candidate.diagnostics
        labels_one_based, _, _ = deterministic_relabel(fit)

        logger.update_summary(status="finalizing", selected_model=selection)
        logger.event(
            "finalization",
            "finalization_started",
            candidate_id=candidate_id,
            K=fit.n_clusters,
            lambda_value=fit.lambda_value,
        )
        update_project_manifest(
            project_dir,
            config,
            run_id,
            "clustering_finalizing",
            run_dir,
            selected_model=selection,
        )

        initialization = initialization_stability_from_search(
            candidate_id, layout["search"]
        )
        stability = run_sampling_stability(
            dataset,
            reference_labels=fit.labels,
            n_clusters=fit.n_clusters,
            lambda_value=fit.lambda_value,
            run_config=run_config,
            output_dir=layout["selected_model"],
            logger=logger,
        )

        profiles = profile_selected_model(
            dataset,
            fit,
            diagnostics,
            labels_one_based,
            representative_cells_per_cluster=int(
                run_config["diagnostics"]["representative_cells_per_cluster"]
            ),
            atypical_cells_per_cluster=int(
                run_config["diagnostics"]["atypical_cells_per_cluster"]
            ),
            include_analysis_units=bool(
                run_config["output"].get("write_analysis_unit_profiles", True)
            ),
        )
        exported = export_selected_model(
            layout["selected_model"],
            dataset,
            fit,
            diagnostics,
            selection,
            profiles,
            run_config,
            stability,
        )
        candidate_models = pd.read_csv(layout["search"] / "candidate_models.csv")
        visualizations = generate_visualizations(
            layout["visualizations"],
            exported,
            profiles,
            candidate_models,
            run_config,
            stability,
        )
        write_json_atomic(
            layout["visualizations"] / "visualization_inventory.json",
            visualizations,
        )

        output_inventory = {
            "cell_cluster_assignments": str(
                layout["selected_model"] / "cell_cluster_assignments.csv"
            ),
            "group_weights": str(layout["selected_model"] / "group_weights.csv"),
            "variable_weights": str(layout["selected_model"] / "variable_weights.csv"),
            "cluster_summary": str(layout["selected_model"] / "cluster_summary.csv"),
            "cluster_profiles_standardized": str(
                layout["selected_model"] / "cluster_profiles_standardized.csv"
            ),
            "cluster_profiles_analysis_units": (
                str(layout["selected_model"] / "cluster_profiles_analysis_units.csv")
                if profiles.analysis_unit_profiles is not None
                else None
            ),
            "representative_cells": str(
                layout["selected_model"] / "representative_cells.csv"
            ),
            "atypical_cells": str(layout["selected_model"] / "atypical_cells.csv"),
            "visualizations": visualizations,
            "functional_log": str(layout["logs"] / "clustering_run.jsonl"),
            "functional_log_summary": str(
                layout["logs"] / "clustering_run_summary.json"
            ),
        }
        selected_summary = exported.selected_model_metadata
        report_path = generate_html_report(
            layout["report"] / "clustering_report.html",
            run_id,
            dataset.input_summary,
            run_config,
            selection,
            selected_summary,
            exported,
            profiles,
            candidate_models,
            initialization,
            visualizations,
            stability,
            logger.summary.get("warnings", []),
            output_inventory,
        )
        output_inventory["html_report"] = str(report_path)
        write_json_atomic(layout["root"] / "run_output_inventory.json", output_inventory)
        for key, path in output_inventory.items():
            if isinstance(path, str):
                logger.add_output(key, path)

        logger.mark_complete(
            selected_model={
                "candidate_id": candidate_id,
                "K": fit.n_clusters,
                "lambda": fit.lambda_value,
                "objective": fit.objective,
                "unweighted_explained_variance": diagnostics.unweighted_explained_variance,
                "weighted_explained_variance": diagnostics.weighted_explained_variance,
            }
        )
        update_project_manifest(
            project_dir,
            config,
            run_id,
            "clustering_complete",
            run_dir,
            selected_model=selection,
            outputs=output_inventory,
        )
        if bool(run_config["output"].get("open_report_when_complete", False)):
            webbrowser.open(report_path.as_uri())
        return output_inventory
    except Exception as exc:  # noqa: BLE001
        logger.exception("finalization", exc)
        update_project_manifest(
            project_dir, config, run_id, "clustering_failed", run_dir
        )
        raise


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run or finalize non-overlapping group-sparse weighted K-means clustering."
    )
    parser.add_argument("--mode", choices=["search", "finalize", "all"], required=True)
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=False)
    parser.add_argument("--run-config", required=False)
    parser.add_argument("--no-selection-gui", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    project_dir = Path(args.project_dir).expanduser().resolve()
    config_path = Path(args.config).expanduser().resolve()
    config = read_json(config_path)

    if args.run_dir:
        run_dir = Path(args.run_dir).expanduser().resolve()
    else:
        results_root = resolve_results_root(project_dir, config)
        run_dir = results_root / next_run_id(results_root)
    layout = ensure_run_layout(run_dir)

    if args.run_config:
        source = Path(args.run_config).expanduser().resolve()
        write_json_atomic(
            layout["config"] / "clustering_run_config.json", read_json(source)
        )

    try:
        if args.mode == "search":
            search_run(
                project_dir,
                config_path,
                run_dir,
                launch_selection=not args.no_selection_gui,
            )
        elif args.mode == "finalize":
            finalize_run(project_dir, config_path, run_dir)
        else:
            # Complete noninteractive mode, useful for reproducibility and tests.
            run_config_path = layout["config"] / "clustering_run_config.json"
            run_config = read_json(run_config_path)
            run_config.setdefault("selection", {})["require_user_confirmation"] = False
            write_json_atomic(run_config_path, run_config)
            search_run(project_dir, config_path, run_dir, launch_selection=False)
        return 0
    except Exception as exc:  # noqa: BLE001
        print(f"Clustering workflow failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())