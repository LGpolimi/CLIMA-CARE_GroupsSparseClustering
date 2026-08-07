from __future__ import annotations

import argparse
from copy import deepcopy
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from ClusteringInputLoader import load_clustering_dataset
from ClusteringRunConfig import (
    DEFAULT_RUN_CONFIG,
    estimated_complete_fits,
    normalized_run_config,
    parse_k_values,
    parse_lambda_values,
    validate_run_config,
)
from ClusteringUtils import (
    ClusteringWorkflowError,
    ensure_run_layout,
    launch_python_script,
    next_run_id,
    read_json,
    resolve_results_root,
    sanitize_identifier,
    write_json_atomic,
)


class ScrollableFrame(ttk.Frame):
    def __init__(self, master) -> None:
        super().__init__(master)
        self.canvas = tk.Canvas(self, highlightthickness=0)
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self.canvas.yview)
        self.inner = ttk.Frame(self.canvas)
        self.window = self.canvas.create_window((0, 0), window=self.inner, anchor="nw")
        self.canvas.configure(yscrollcommand=scrollbar.set)
        self.canvas.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")
        self.inner.bind(
            "<Configure>",
            lambda _event: self.canvas.configure(scrollregion=self.canvas.bbox("all")),
        )
        self.canvas.bind(
            "<Configure>",
            lambda event: self.canvas.itemconfigure(self.window, width=event.width),
        )


class ClusteringRunApp(tk.Tk):
    def __init__(self, project_dir: Path, config_path: Path) -> None:
        super().__init__()
        self.project_dir = project_dir.resolve()
        self.config_path = config_path.resolve()
        self.code_root = Path(__file__).resolve().parent
        self.module_config = read_json(self.config_path)
        self.results_root = resolve_results_root(self.project_dir, self.module_config)
        self.results_root.mkdir(parents=True, exist_ok=True)
        self.defaults = self._load_previous_or_default()
        self.dataset = load_clustering_dataset(
            self.project_dir, self.module_config, self.defaults
        )

        self.title("CLIMA CARE WP2 | Configure group-sparse clustering")
        self.geometry("1040x900")
        self.minsize(900, 720)
        self.status_var = tk.StringVar(value="Ready")
        self.estimate_var = tk.StringVar()
        self._create_variables()
        self._build_gui()
        self._update_dynamic_controls()
        self._update_estimate()

    def _load_previous_or_default(self) -> dict[str, Any]:
        candidates = sorted(
            self.results_root.glob("RUN*/config/clustering_run_config.json"),
            key=lambda path: path.parent.parent.name,
        )
        if candidates:
            try:
                return normalized_run_config(read_json(candidates[-1]))
            except Exception:  # noqa: BLE001
                pass
        return normalized_run_config(deepcopy(DEFAULT_RUN_CONFIG))

    def _create_variables(self) -> None:
        cfg = self.defaults
        self.run_id_var = tk.StringVar(value=next_run_id(self.results_root))
        self.k_values_var = tk.StringVar(
            value=";".join(str(value) for value in cfg["model_search"]["k_values"])
        )
        self.lambda_mode_var = tk.StringVar(value=cfg["model_search"]["lambda_mode"])
        self.lambda_count_var = tk.IntVar(value=int(cfg["model_search"]["lambda_count"]))
        self.lambda_min_var = tk.DoubleVar(value=float(cfg["model_search"]["lambda_min"]))
        self.lambda_upper_fraction_var = tk.DoubleVar(
            value=float(cfg["model_search"]["lambda_upper_fraction"])
        )
        self.lambda_spacing_var = tk.StringVar(value=cfg["model_search"]["lambda_spacing"])
        self.manual_lambda_var = tk.StringVar(
            value=";".join(str(value) for value in cfg["model_search"]["lambda_values"])
        )

        optimization = cfg["optimization"]
        self.random_starts_var = tk.IntVar(value=int(optimization["random_starts"]))
        self.max_outer_var = tk.IntVar(value=int(optimization["max_outer_iterations"]))
        self.weight_tol_var = tk.DoubleVar(value=float(optimization["weight_tolerance"]))
        self.kmeans_max_var = tk.IntVar(value=int(optimization["kmeans_max_iterations"]))
        self.seed_var = tk.IntVar(value=int(optimization["random_seed"]))
        self.workers_var = tk.IntVar(value=int(optimization["parallel_workers"]))
        self.checkpoint_var = tk.BooleanVar(
            value=bool(optimization["checkpoint_after_each_candidate"])
        )
        self.resume_var = tk.BooleanVar(value=bool(optimization["resume_interrupted_run"]))
        self.keep_starts_var = tk.BooleanVar(value=bool(optimization["keep_all_start_labels"]))

        input_cfg = cfg["input"]
        self.verify_scaling_var = tk.BooleanVar(value=bool(input_cfg["verify_scaling"]))
        self.hash_var = tk.BooleanVar(value=bool(input_cfg["calculate_input_hashes"]))
        self.mean_tol_var = tk.DoubleVar(value=float(input_cfg["scaling_mean_tolerance"]))
        self.std_tol_var = tk.DoubleVar(value=float(input_cfg["scaling_std_tolerance"]))

        diagnostics = cfg["diagnostics"]
        self.min_cluster_var = tk.DoubleVar(
            value=float(diagnostics["minimum_cluster_proportion_warning"])
        )
        self.reject_small_var = tk.BooleanVar(
            value=bool(diagnostics["reject_models_below_minimum_cluster_proportion"])
        )
        self.representative_var = tk.IntVar(
            value=int(diagnostics["representative_cells_per_cluster"])
        )
        self.atypical_var = tk.IntVar(value=int(diagnostics["atypical_cells_per_cluster"]))

        stability = cfg["stability"]
        self.init_stability_var = tk.BooleanVar(
            value=bool(stability["initialization_stability"])
        )
        self.sampling_stability_var = tk.BooleanVar(
            value=bool(stability["sampling_stability"])
        )
        self.sampling_reps_var = tk.IntVar(value=int(stability["sampling_replicates"]))
        self.sampling_fraction_var = tk.DoubleVar(value=float(stability["sampling_fraction"]))
        self.sampling_starts_var = tk.IntVar(value=int(stability["sampling_random_starts"]))

        selection = cfg["selection"]
        self.user_confirmation_var = tk.BooleanVar(
            value=bool(selection["require_user_confirmation"])
        )
        self.reject_nonconverged_var = tk.BooleanVar(
            value=bool(selection["automatically_reject_nonconverged"])
        )
        self.use_unweighted_ev_var = tk.BooleanVar(
            value=bool(selection["use_unweighted_explained_variance"])
        )
        self.use_weighted_ev_var = tk.BooleanVar(
            value=bool(selection["use_weighted_explained_variance"])
        )
        self.use_initialization_stability_var = tk.BooleanVar(
            value=bool(selection["use_initialization_stability"])
        )
        self.use_cluster_size_var = tk.BooleanVar(
            value=bool(selection["use_cluster_size_adequacy"])
        )

        output = cfg["output"]
        self.write_png_var = tk.BooleanVar(value=bool(output["write_png"]))
        self.write_svg_var = tk.BooleanVar(value=bool(output["write_svg"]))
        self.write_analysis_units_var = tk.BooleanVar(
            value=bool(output["write_analysis_unit_profiles"])
        )
        self.max_variables_figure_var = tk.IntVar(
            value=int(output["maximum_variables_per_figure"])
        )
        self.open_report_var = tk.BooleanVar(
            value=bool(output["open_report_when_complete"])
        )

        tracked = [
            self.k_values_var,
            self.lambda_mode_var,
            self.lambda_count_var,
            self.manual_lambda_var,
            self.random_starts_var,
        ]
        for variable in tracked:
            variable.trace_add("write", lambda *_args: self._update_estimate())

    def _build_gui(self) -> None:
        scroll = ScrollableFrame(self)
        scroll.pack(fill="both", expand=True)
        container = scroll.inner
        container.columnconfigure(0, weight=1)

        ttk.Label(
            container,
            text="Group-sparse weighted K-means configuration",
            font=("TkDefaultFont", 15, "bold"),
        ).grid(row=0, column=0, sticky="w", padx=18, pady=(18, 4))
        ttk.Label(
            container,
            text=(
                f"Input: {self.dataset.n_observations:,} observations, {self.dataset.n_features} "
                f"features, {self.dataset.n_groups} non-overlapping groups, UID {self.dataset.uid_field}."
            ),
        ).grid(row=1, column=0, sticky="w", padx=18, pady=(0, 12))

        self._input_panel(container, 2)
        self._search_panel(container, 3)
        self._optimization_panel(container, 4)
        self._stability_panel(container, 5)
        self._selection_panel(container, 6)
        self._output_panel(container, 7)
        self._fixed_method_panel(container, 8)

        footer = ttk.Frame(container, padding=(18, 12, 18, 18))
        footer.grid(row=9, column=0, sticky="ew")
        footer.columnconfigure(1, weight=1)
        ttk.Label(footer, text="Run identifier").grid(row=0, column=0, sticky="w")
        ttk.Entry(footer, textvariable=self.run_id_var, width=16).grid(
            row=0, column=1, sticky="w", padx=(8, 20)
        )
        ttk.Label(footer, textvariable=self.estimate_var).grid(
            row=1, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )
        ttk.Button(footer, text="Start model search", command=self._start).grid(
            row=0, column=2, rowspan=2, sticky="e", ipadx=18, ipady=6
        )
        ttk.Label(container, textvariable=self.status_var).grid(
            row=10, column=0, sticky="w", padx=18, pady=(0, 18)
        )

    def _panel(self, parent, title: str, row: int) -> ttk.LabelFrame:
        frame = ttk.LabelFrame(parent, text=title, padding=12)
        frame.grid(row=row, column=0, sticky="ew", padx=18, pady=7)
        frame.columnconfigure(1, weight=1)
        return frame

    def _entry_row(self, frame, row: int, label: str, variable, width: int = 18) -> ttk.Entry:
        ttk.Label(frame, text=label).grid(row=row, column=0, sticky="w", padx=(0, 10), pady=3)
        entry = ttk.Entry(frame, textvariable=variable, width=width)
        entry.grid(row=row, column=1, sticky="w", pady=3)
        return entry

    def _input_panel(self, parent, row: int) -> None:
        frame = self._panel(parent, "Input validation", row)
        ttk.Checkbutton(frame, text="Verify zero mean and unit sample variance", variable=self.verify_scaling_var).grid(row=0, column=0, columnspan=2, sticky="w")
        self._entry_row(frame, 1, "Maximum absolute mean tolerance", self.mean_tol_var)
        self._entry_row(frame, 2, "Maximum unit standard deviation deviation", self.std_tol_var)
        ttk.Checkbutton(frame, text="Calculate SHA-256 input fingerprints", variable=self.hash_var).grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))

    def _search_panel(self, parent, row: int) -> None:
        frame = self._panel(parent, "Candidate K and lambda regularization path", row)
        self._entry_row(frame, 0, "Candidate K values, use ; as separator", self.k_values_var, width=34)
        ttk.Label(frame, text="Lambda mode").grid(row=1, column=0, sticky="w", pady=3)
        mode_frame = ttk.Frame(frame)
        mode_frame.grid(row=1, column=1, sticky="w")
        ttk.Radiobutton(mode_frame, text="Automatic", variable=self.lambda_mode_var, value="automatic", command=self._update_dynamic_controls).pack(side="left")
        ttk.Radiobutton(mode_frame, text="Manual", variable=self.lambda_mode_var, value="manual", command=self._update_dynamic_controls).pack(side="left", padx=(12, 0))

        self.automatic_lambda_frame = ttk.Frame(frame)
        self.automatic_lambda_frame.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.automatic_lambda_frame.columnconfigure(1, weight=1)
        self._entry_row(self.automatic_lambda_frame, 0, "Number of lambda values", self.lambda_count_var)
        self._entry_row(self.automatic_lambda_frame, 1, "Lambda minimum", self.lambda_min_var)
        self._entry_row(self.automatic_lambda_frame, 2, "Upper boundary fraction", self.lambda_upper_fraction_var)
        ttk.Label(self.automatic_lambda_frame, text="Grid spacing").grid(row=3, column=0, sticky="w", pady=3)
        ttk.Combobox(self.automatic_lambda_frame, textvariable=self.lambda_spacing_var, values=["linear", "quadratic"], state="readonly", width=16).grid(row=3, column=1, sticky="w")

        self.manual_lambda_frame = ttk.Frame(frame)
        self.manual_lambda_frame.grid(row=3, column=0, columnspan=2, sticky="ew")
        self.manual_lambda_frame.columnconfigure(1, weight=1)
        self._entry_row(self.manual_lambda_frame, 0, "Lambda values, use ; as separator", self.manual_lambda_var, width=60)

    def _optimization_panel(self, parent, row: int) -> None:
        frame = self._panel(parent, "Alternating optimization", row)
        self._entry_row(frame, 0, "Complete random starts per K and lambda", self.random_starts_var)
        self._entry_row(frame, 1, "Maximum outer weight iterations", self.max_outer_var)
        self._entry_row(frame, 2, "Weight convergence tolerance", self.weight_tol_var)
        self._entry_row(frame, 3, "K-means maximum iterations", self.kmeans_max_var)
        self._entry_row(frame, 4, "Base random seed", self.seed_var)
        self._entry_row(frame, 5, "Parallel workers", self.workers_var)
        ttk.Checkbutton(frame, text="Checkpoint after every candidate", variable=self.checkpoint_var).grid(row=6, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(frame, text="Resume interrupted run when possible", variable=self.resume_var).grid(row=7, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(frame, text="Retain labels and weights from every random start", variable=self.keep_starts_var).grid(row=8, column=0, columnspan=2, sticky="w")

    def _stability_panel(self, parent, row: int) -> None:
        frame = self._panel(parent, "Stability analysis", row)
        ttk.Checkbutton(frame, text="Initialization stability across random starts", variable=self.init_stability_var).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(frame, text="Sampling stability after final model selection", variable=self.sampling_stability_var, command=self._update_dynamic_controls).grid(row=1, column=0, columnspan=2, sticky="w")
        self.sampling_frame = ttk.Frame(frame)
        self.sampling_frame.grid(row=2, column=0, columnspan=2, sticky="ew")
        self.sampling_frame.columnconfigure(1, weight=1)
        self._entry_row(self.sampling_frame, 0, "Sampling replicates", self.sampling_reps_var)
        self._entry_row(self.sampling_frame, 1, "Sampling fraction", self.sampling_fraction_var)
        self._entry_row(self.sampling_frame, 2, "Random starts per replicate", self.sampling_starts_var)
        ttk.Label(self.sampling_frame, text="Random subsampling without replacement is implemented. Spatial block resampling requires a separate geometry-aware extension.", wraplength=820).grid(row=3, column=0, columnspan=2, sticky="w", pady=(4, 0))

    def _selection_panel(self, parent, row: int) -> None:
        frame = self._panel(parent, "Model selection and cluster diagnostics", row)
        ttk.Checkbutton(frame, text="Require user confirmation after model search", variable=self.user_confirmation_var).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(frame, text="Reject nonconverged candidates from recommendation", variable=self.reject_nonconverged_var).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(frame, text="Use unweighted explained variance in recommendation", variable=self.use_unweighted_ev_var).grid(row=2, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(frame, text="Use weighted explained variance in recommendation", variable=self.use_weighted_ev_var).grid(row=3, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(frame, text="Use initialization stability in recommendation", variable=self.use_initialization_stability_var).grid(row=4, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(frame, text="Use cluster-size adequacy in recommendation", variable=self.use_cluster_size_var).grid(row=5, column=0, columnspan=2, sticky="w")
        self._entry_row(frame, 6, "Minimum cluster proportion warning", self.min_cluster_var)
        ttk.Checkbutton(frame, text="Reject candidates below the minimum cluster proportion", variable=self.reject_small_var).grid(row=7, column=0, columnspan=2, sticky="w")
        self._entry_row(frame, 8, "Representative cells per cluster", self.representative_var)
        self._entry_row(frame, 9, "Atypical cells per cluster", self.atypical_var)

    def _output_panel(self, parent, row: int) -> None:
        frame = self._panel(parent, "Outputs", row)
        ttk.Checkbutton(frame, text="Write PNG visualizations", variable=self.write_png_var).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(frame, text="Write SVG visualizations", variable=self.write_svg_var).grid(row=1, column=0, columnspan=2, sticky="w")
        ttk.Checkbutton(frame, text="Reconstruct profiles in analysis units when scaling metadata are available", variable=self.write_analysis_units_var).grid(row=2, column=0, columnspan=2, sticky="w")
        self._entry_row(frame, 3, "Maximum variables per weight figure page", self.max_variables_figure_var)
        ttk.Checkbutton(frame, text="Open HTML report when complete", variable=self.open_report_var).grid(row=4, column=0, columnspan=2, sticky="w")

    def _fixed_method_panel(self, parent, row: int) -> None:
        frame = self._panel(parent, "Fixed methodological settings", row)
        text = (
            "Equal group-norm initialization; nonnegative unit-L2 variable weights; group-size penalty sqrt(p_l); "
            "K-means on X multiplied by sqrt(w); between-cluster variance on the original standardized matrix; "
            "group soft-thresholding; best random start selected by penalized objective."
        )
        ttk.Label(frame, text=text, wraplength=900, justify="left").grid(row=0, column=0, columnspan=2, sticky="w")

    def _update_dynamic_controls(self) -> None:
        if self.lambda_mode_var.get() == "manual":
            self.automatic_lambda_frame.grid_remove()
            self.manual_lambda_frame.grid()
        else:
            self.manual_lambda_frame.grid_remove()
            self.automatic_lambda_frame.grid()
        state = "normal" if self.sampling_stability_var.get() else "disabled"
        for child in self.sampling_frame.winfo_children():
            try:
                child.configure(state=state)
            except tk.TclError:
                pass
        self._update_estimate()

    def _collect_config(self) -> dict[str, Any]:
        cfg = normalized_run_config()
        cfg["input"].update({
            "verify_scaling": self.verify_scaling_var.get(),
            "scaling_mean_tolerance": self.mean_tol_var.get(),
            "scaling_std_tolerance": self.std_tol_var.get(),
            "calculate_input_hashes": self.hash_var.get(),
        })
        cfg["model_search"].update({
            "k_values": parse_k_values(self.k_values_var.get()),
            "lambda_mode": self.lambda_mode_var.get(),
            "lambda_count": self.lambda_count_var.get(),
            "lambda_min": self.lambda_min_var.get(),
            "lambda_upper_fraction": self.lambda_upper_fraction_var.get(),
            "lambda_spacing": self.lambda_spacing_var.get(),
            "lambda_values": parse_lambda_values(self.manual_lambda_var.get()) if self.lambda_mode_var.get() == "manual" else [],
        })
        cfg["optimization"].update({
            "random_starts": self.random_starts_var.get(),
            "max_outer_iterations": self.max_outer_var.get(),
            "weight_tolerance": self.weight_tol_var.get(),
            "kmeans_max_iterations": self.kmeans_max_var.get(),
            "random_seed": self.seed_var.get(),
            "parallel_workers": self.workers_var.get(),
            "checkpoint_after_each_candidate": self.checkpoint_var.get(),
            "resume_interrupted_run": self.resume_var.get(),
            "keep_all_start_labels": self.keep_starts_var.get(),
        })
        cfg["diagnostics"].update({
            "minimum_cluster_proportion_warning": self.min_cluster_var.get(),
            "reject_models_below_minimum_cluster_proportion": self.reject_small_var.get(),
            "representative_cells_per_cluster": self.representative_var.get(),
            "atypical_cells_per_cluster": self.atypical_var.get(),
        })
        cfg["stability"].update({
            "initialization_stability": self.init_stability_var.get(),
            "sampling_stability": self.sampling_stability_var.get(),
            "sampling_replicates": self.sampling_reps_var.get(),
            "sampling_fraction": self.sampling_fraction_var.get(),
            "sampling_random_starts": self.sampling_starts_var.get(),
        })
        cfg["selection"].update({
            "require_user_confirmation": self.user_confirmation_var.get(),
            "automatically_reject_nonconverged": self.reject_nonconverged_var.get(),
            "use_unweighted_explained_variance": self.use_unweighted_ev_var.get(),
            "use_weighted_explained_variance": self.use_weighted_ev_var.get(),
            "use_initialization_stability": self.use_initialization_stability_var.get(),
            "use_cluster_size_adequacy": self.use_cluster_size_var.get(),
        })
        cfg["output"].update({
            "write_png": self.write_png_var.get(),
            "write_svg": self.write_svg_var.get(),
            "write_analysis_unit_profiles": self.write_analysis_units_var.get(),
            "maximum_variables_per_figure": self.max_variables_figure_var.get(),
            "open_report_when_complete": self.open_report_var.get(),
        })
        return validate_run_config(cfg, self.dataset.n_observations, self.dataset.n_features, self.dataset.n_groups)

    def _update_estimate(self) -> None:
        try:
            cfg = self._collect_config()
            fits = estimated_complete_fits(cfg)
            self.estimate_var.set(f"Estimated complete solver fits: {fits:,}. Runtime depends on K, lambda, starts, and available workers.")
        except Exception:
            self.estimate_var.set("Estimated complete solver fits: configuration incomplete.")

    def _start(self) -> None:
        try:
            run_id = sanitize_identifier(self.run_id_var.get().strip().upper(), "RUN")
            if not run_id:
                raise ClusteringWorkflowError("Enter a run identifier.")
            run_dir = self.results_root / run_id
            if run_dir.exists():
                raise ClusteringWorkflowError(f"Run directory already exists: {run_dir}")
            cfg = self._collect_config()
            fits = estimated_complete_fits(cfg)
            if fits > 500:
                proceed = messagebox.askyesno(
                    "Large model search",
                    f"The configuration requests approximately {fits:,} complete solver fits. This may take substantial time. Proceed?",
                    parent=self,
                )
                if not proceed:
                    return
            layout = ensure_run_layout(run_dir)
            write_json_atomic(layout["config"] / "clustering_run_config.json", cfg)
            launch_python_script(
                self.code_root / "ClusteringEngine.py",
                [
                    "--mode", "search",
                    "--project-dir", str(self.project_dir),
                    "--config", str(self.config_path),
                    "--run-dir", str(run_dir),
                ],
                python_interpreter=self.module_config.get("runtime", {}).get("python_interpreter", ""),
                cwd=self.code_root,
            )
            self.status_var.set(f"Model search launched in {run_dir}")
            messagebox.showinfo(
                "Clustering launched",
                f"Run {run_id} has started. The functional log is written to:\n{layout['logs'] / 'clustering_run.jsonl'}\n\nThe model-selection window will open after the search is complete.",
                parent=self,
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror("Cannot start clustering", str(exc), parent=self)
            self.status_var.set("Launch failed")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Configure a group-sparse clustering run.")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--config", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    try:
        app = ClusteringRunApp(Path(args.project_dir).expanduser(), Path(args.config).expanduser())
    except Exception as exc:  # noqa: BLE001
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Cannot configure clustering", str(exc), parent=root)
        root.destroy()
        return 1
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())