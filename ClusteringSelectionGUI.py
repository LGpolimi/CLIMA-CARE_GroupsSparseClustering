from __future__ import annotations

import argparse
import sys
from pathlib import Path
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any

from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import pandas as pd

from ClusteringUtils import (
    ClusteringWorkflowError,
    launch_python_script,
    read_json,
    utc_now_iso,
    write_json_atomic,
)


class ClusteringSelectionApp(tk.Tk):
    def __init__(self, project_dir: Path, config_path: Path, run_dir: Path) -> None:
        super().__init__()
        self.project_dir = project_dir.resolve()
        self.config_path = config_path.resolve()
        self.run_dir = run_dir.resolve()
        self.code_root = Path(__file__).resolve().parent
        self.run_config = read_json(self.run_dir / "config" / "clustering_run_config.json")
        self.candidates = pd.read_csv(self.run_dir / "search" / "candidate_models.csv")
        self.group_weights = pd.read_csv(
            self.run_dir / "search" / "candidate_group_weights.csv"
        )
        self.recommendation = read_json(
            self.run_dir / "search" / "recommended_model.json"
        )
        self.recommended_id = str(self.recommendation["candidate_id"])

        self.title("CLIMA CARE WP2 | Select clustering model")
        self.geometry("1260x820")
        self.minsize(1080, 700)
        self.k_filter_var = tk.StringVar(value="All")
        self.metric_var = tk.StringVar(value="unweighted_explained_variance")
        self.selected_candidate_var = tk.StringVar(value=self.recommended_id)
        self.status_var = tk.StringVar(
            value=f"Recommended candidate: {self.recommended_id}"
        )
        self.notes_var = tk.StringVar()
        self._build_gui()
        self._populate_table()
        self._select_recommended()
        self._refresh_plot()

    def _build_gui(self) -> None:
        container = ttk.Frame(self, padding=16)
        container.pack(fill="both", expand=True)
        container.rowconfigure(3, weight=1)
        container.columnconfigure(0, weight=3)
        container.columnconfigure(1, weight=2)

        ttk.Label(
            container,
            text="Final K and lambda selection",
            font=("TkDefaultFont", 14, "bold"),
        ).grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 6))
        ttk.Label(
            container,
            text=(
                "Review the regularization path and confirm one candidate. The recommendation is "
                "an external model-selection aid and does not modify the exact fixed-K, fixed-lambda solver."
            ),
            wraplength=1180,
            justify="left",
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(0, 12))

        controls = ttk.Frame(container)
        controls.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(0, 8))
        ttk.Label(controls, text="K filter").pack(side="left")
        k_values = ["All"] + [str(int(value)) for value in sorted(self.candidates["n_clusters"].unique())]
        k_combo = ttk.Combobox(
            controls,
            textvariable=self.k_filter_var,
            values=k_values,
            state="readonly",
            width=8,
        )
        k_combo.pack(side="left", padx=(6, 16))
        k_combo.bind("<<ComboboxSelected>>", lambda _event: self._filter_changed())

        ttk.Label(controls, text="Plot metric").pack(side="left")
        metric_combo = ttk.Combobox(
            controls,
            textvariable=self.metric_var,
            values=[
                "unweighted_explained_variance",
                "weighted_explained_variance",
                "n_active_groups",
                "objective",
                "initialization_ari_mean",
                "min_cluster_proportion",
            ],
            state="readonly",
            width=34,
        )
        metric_combo.pack(side="left", padx=(6, 8))
        metric_combo.bind("<<ComboboxSelected>>", lambda _event: self._refresh_plot())
        ttk.Button(controls, text="Select recommendation", command=self._select_recommended).pack(
            side="right"
        )

        table_frame = ttk.Frame(container)
        table_frame.grid(row=3, column=0, sticky="nsew", padx=(0, 10))
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        columns = (
            "candidate_id",
            "K",
            "lambda",
            "active_groups",
            "EV",
            "weighted_EV",
            "ARI",
            "min_cluster",
            "objective",
            "converged",
        )
        self.tree = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="browse")
        headings = {
            "candidate_id": "Candidate",
            "K": "K",
            "lambda": "Lambda",
            "active_groups": "Active groups",
            "EV": "Unweighted EV",
            "weighted_EV": "Weighted EV",
            "ARI": "Mean ARI",
            "min_cluster": "Min cluster proportion",
            "objective": "Objective",
            "converged": "Converged",
        }
        widths = {
            "candidate_id": 110,
            "K": 45,
            "lambda": 90,
            "active_groups": 90,
            "EV": 100,
            "weighted_EV": 100,
            "ARI": 80,
            "min_cluster": 120,
            "objective": 100,
            "converged": 75,
        }
        for column in columns:
            self.tree.heading(column, text=headings[column])
            self.tree.column(column, width=widths[column], anchor="center")
        vertical = ttk.Scrollbar(table_frame, orient="vertical", command=self.tree.yview)
        horizontal = ttk.Scrollbar(table_frame, orient="horizontal", command=self.tree.xview)
        self.tree.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.tree.grid(row=0, column=0, sticky="nsew")
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal.grid(row=1, column=0, sticky="ew")
        self.tree.tag_configure("recommended", background="#e9f2ff")
        self.tree.bind("<<TreeviewSelect>>", lambda _event: self._candidate_selected())

        right = ttk.Frame(container)
        right.grid(row=3, column=1, sticky="nsew")
        right.rowconfigure(1, weight=2)
        right.rowconfigure(3, weight=1)
        right.columnconfigure(0, weight=1)

        self.figure = Figure(figsize=(5.2, 3.7), dpi=100)
        self.axis = self.figure.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.figure, master=right)
        self.canvas.get_tk_widget().grid(row=0, column=0, rowspan=2, sticky="nsew")

        ttk.Label(right, text="Candidate details", font=("TkDefaultFont", 10, "bold")).grid(
            row=2, column=0, sticky="w", pady=(10, 4)
        )
        self.details_text = tk.Text(right, height=12, wrap="word", state="disabled")
        self.details_text.grid(row=3, column=0, sticky="nsew")

        footer = ttk.Frame(container)
        footer.grid(row=4, column=0, columnspan=2, sticky="ew", pady=(12, 0))
        footer.columnconfigure(1, weight=1)
        ttk.Label(footer, text="Selection notes").grid(row=0, column=0, sticky="w")
        ttk.Entry(footer, textvariable=self.notes_var).grid(
            row=0, column=1, sticky="ew", padx=(8, 12)
        )
        ttk.Button(footer, text="Confirm selected model", command=self._confirm).grid(
            row=0, column=2, sticky="e", ipadx=14, ipady=4
        )
        ttk.Label(container, textvariable=self.status_var).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=(8, 0)
        )

    def _filtered_candidates(self) -> pd.DataFrame:
        if self.k_filter_var.get() == "All":
            return self.candidates
        return self.candidates.loc[
            self.candidates["n_clusters"].astype(int) == int(self.k_filter_var.get())
        ]

    def _populate_table(self) -> None:
        self.tree.delete(*self.tree.get_children())
        for _, row in self._filtered_candidates().sort_values(
            ["n_clusters", "lambda"], kind="stable"
        ).iterrows():
            candidate_id = str(row["candidate_id"])
            values = (
                candidate_id,
                int(row["n_clusters"]),
                f"{float(row['lambda']):.6g}",
                int(row["n_active_groups"]),
                f"{float(row['unweighted_explained_variance']):.5f}",
                f"{float(row['weighted_explained_variance']):.5f}",
                "" if pd.isna(row["initialization_ari_mean"]) else f"{float(row['initialization_ari_mean']):.4f}",
                f"{float(row['min_cluster_proportion']):.4f}",
                "" if pd.isna(row["objective"]) else f"{float(row['objective']):.6g}",
                str(bool(row["converged"])),
            )
            tags = ("recommended",) if candidate_id == self.recommended_id else ()
            self.tree.insert("", "end", iid=candidate_id, values=values, tags=tags)

    def _filter_changed(self) -> None:
        self._populate_table()
        self._refresh_plot()

    def _select_recommended(self) -> None:
        if self.recommended_id not in self.tree.get_children():
            self.k_filter_var.set("All")
            self._populate_table()
        if self.recommended_id in self.tree.get_children():
            self.tree.selection_set(self.recommended_id)
            self.tree.focus(self.recommended_id)
            self.tree.see(self.recommended_id)
            self.selected_candidate_var.set(self.recommended_id)
            self._candidate_selected()

    def _candidate_selected(self) -> None:
        selection = self.tree.selection()
        if not selection:
            return
        candidate_id = str(selection[0])
        self.selected_candidate_var.set(candidate_id)
        row = self.candidates.loc[
            self.candidates["candidate_id"].astype(str) == candidate_id
        ].iloc[0]
        groups = self.group_weights.loc[
            (self.group_weights["candidate_id"].astype(str) == candidate_id)
            & (self.group_weights["selected"] == True)  # noqa: E712
        ].sort_values("group_weight", ascending=False)
        details = [
            f"Candidate: {candidate_id}",
            f"K: {int(row['n_clusters'])}",
            f"Lambda: {float(row['lambda']):.12g}",
            f"Converged: {bool(row['converged'])}",
            f"Objective: {row['objective']}",
            f"Unweighted explained variance: {float(row['unweighted_explained_variance']):.6f}",
            f"Weighted explained variance: {float(row['weighted_explained_variance']):.6f}",
            f"Mean initialization ARI: {row['initialization_ari_mean']}",
            f"Cluster sizes: {row['cluster_sizes']}",
            "",
            "Active groups:",
        ]
        details.extend(
            f"  {item['group_name']}: {float(item['group_weight']):.6g}"
            for _, item in groups.iterrows()
        )
        self.details_text.configure(state="normal")
        self.details_text.delete("1.0", "end")
        self.details_text.insert("1.0", "\n".join(details))
        self.details_text.configure(state="disabled")
        self.status_var.set(
            f"Selected {candidate_id}"
            + (" (recommended)" if candidate_id == self.recommended_id else "")
        )

    def _refresh_plot(self) -> None:
        self.axis.clear()
        metric = self.metric_var.get()
        data = self._filtered_candidates()
        for k_value, group in data.groupby("n_clusters", sort=True):
            ordered = group.sort_values("lambda", kind="stable")
            self.axis.plot(
                ordered["lambda"],
                ordered[metric],
                marker="o",
                label=f"K={int(k_value)}",
            )
        self.axis.set_xlabel("Lambda")
        self.axis.set_ylabel(metric.replace("_", " "))
        self.axis.grid(alpha=0.25)
        self.axis.legend()
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _confirm(self) -> None:
        candidate_id = self.selected_candidate_var.get().strip()
        if not candidate_id:
            messagebox.showerror("No model selected", "Select one candidate model.", parent=self)
            return
        row = self.candidates.loc[
            self.candidates["candidate_id"].astype(str) == candidate_id
        ]
        if row.empty:
            messagebox.showerror("Invalid selection", "The selected candidate is unavailable.", parent=self)
            return
        row = row.iloc[0]
        if bool(row.get("degenerate", False)):
            messagebox.showerror("Invalid selection", "A degenerate candidate cannot be finalized.", parent=self)
            return
        if not bool(row.get("converged", False)):
            proceed = messagebox.askyesno(
                "Nonconverged candidate",
                "The selected candidate did not satisfy the configured convergence criterion. Proceed anyway?",
                parent=self,
            )
            if not proceed:
                return

        payload = {
            "schema_version": "1.0",
            "selected_at": utc_now_iso(),
            "selection_mode": "user_confirmed",
            "candidate_id": candidate_id,
            "K": int(row["n_clusters"]),
            "lambda": float(row["lambda"]),
            "recommended_candidate_id": self.recommended_id,
            "selected_recommendation": candidate_id == self.recommended_id,
            "user_notes": self.notes_var.get().strip(),
            "candidate_metrics": {
                key: (None if pd.isna(value) else value.item() if hasattr(value, "item") else value)
                for key, value in row.to_dict().items()
            },
            "recommendation": self.recommendation,
        }
        selected_path = self.run_dir / "selected_model" / "selected_model.json"
        write_json_atomic(selected_path, payload)
        try:
            launch_python_script(
                self.code_root / "ClusteringEngine.py",
                [
                    "--mode",
                    "finalize",
                    "--project-dir",
                    str(self.project_dir),
                    "--config",
                    str(self.config_path),
                    "--run-dir",
                    str(self.run_dir),
                ],
                cwd=self.code_root,
            )
        except Exception as exc:  # noqa: BLE001
            messagebox.showerror(
                "Cannot finalize clustering",
                f"The selection was saved, but finalization could not be launched:\n\n{exc}",
                parent=self,
            )
            return
        messagebox.showinfo(
            "Model selected",
            f"Selected {candidate_id}. Final outputs are now being generated.",
            parent=self,
        )
        self.destroy()


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Select a final clustering candidate.")
    parser.add_argument("--project-dir", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-dir", required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    try:
        app = ClusteringSelectionApp(
            Path(args.project_dir).expanduser(),
            Path(args.config).expanduser(),
            Path(args.run_dir).expanduser(),
        )
    except Exception as exc:  # noqa: BLE001
        root = tk.Tk()
        root.withdraw()
        messagebox.showerror("Cannot open model selection", str(exc), parent=root)
        root.destroy()
        return 1
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())