from __future__ import annotations

import base64
import html
import json
from pathlib import Path
from typing import Any

import pandas as pd

from ClusteringModels import ExportedModel, ProfileResult, SamplingStabilityResult
from ClusteringUtils import utc_now_iso, write_text_atomic


def _json_pre(value: Any) -> str:
    return "<pre>" + html.escape(json.dumps(value, indent=2, ensure_ascii=False, default=str)) + "</pre>"


def _table(dataframe: pd.DataFrame, maximum_rows: int = 50) -> str:
    if dataframe.empty:
        return "<p>No records.</p>"
    display = dataframe.head(maximum_rows).copy()
    rendered = display.to_html(index=False, border=0, classes="data-table", float_format=lambda x: f"{x:.6g}")
    if len(dataframe) > maximum_rows:
        rendered += f"<p class='note'>Showing the first {maximum_rows} of {len(dataframe)} rows.</p>"
    return rendered


def _embedded_image(path: Path, caption: str) -> str:
    if not path.is_file():
        return ""
    mime = "image/png" if path.suffix.lower() == ".png" else "image/svg+xml"
    data = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        "<figure>"
        f"<img src='data:{mime};base64,{data}' alt='{html.escape(caption)}'>"
        f"<figcaption>{html.escape(caption)}</figcaption>"
        "</figure>"
    )


def _select_png_paths(visualizations: dict[str, list[str]]) -> list[tuple[str, Path]]:
    preferred_order = [
        "group_weights",
        "variable_weights_by_group_page_01",
        "explained_variance_path",
        "active_groups_path",
        "initialization_stability_path",
        "cluster_sizes",
        "cluster_profile_heatmap",
        "sampling_stability_group_selection",
    ]
    results: list[tuple[str, Path]] = []
    for key in preferred_order:
        for path_text in visualizations.get(key, []):
            path = Path(path_text)
            if path.suffix.lower() == ".png" and path.is_file():
                results.append((key.replace("_", " ").title(), path))
                break
    return results


def generate_html_report(
    output_path: Path,
    run_id: str,
    input_snapshot: dict[str, Any],
    run_config: dict[str, Any],
    selection_payload: dict[str, Any],
    selected_summary: dict[str, Any],
    exported_model: ExportedModel,
    profiles: ProfileResult,
    candidate_models: pd.DataFrame,
    initialization_stability: dict[str, Any],
    visualizations: dict[str, list[str]],
    stability: SamplingStabilityResult | None,
    warnings: list[dict[str, Any]],
    output_inventory: dict[str, Any],
) -> Path:
    figures_html = "".join(
        _embedded_image(path, caption)
        for caption, path in _select_png_paths(visualizations)
    )

    active_groups = exported_model.group_weights.loc[
        exported_model.group_weights["selected"] == True  # noqa: E712
    ]
    excluded_groups = exported_model.group_weights.loc[
        exported_model.group_weights["selected"] == False  # noqa: E712
    ]
    top_variables = exported_model.variable_weights.sort_values(
        "variable_weight", ascending=False
    ).head(30)

    stability_html = "<p>Sampling stability was not enabled for this run.</p>"
    if stability is not None:
        stability_html = (
            _json_pre(stability.overall_summary)
            + "<h3>Group selection frequency</h3>"
            + _table(stability.group_selection, maximum_rows=100)
        )

    analysis_units_html = (
        "<p>Profiles in analysis units were reconstructed from the pre-scaling mean and "
        "standard deviation. They represent values after missing-value and outlier preprocessing, "
        "before standardization.</p>"
        if profiles.inverse_scaling_available
        else "<p>Analysis-unit profiles were not generated because complete inverse-scaling metadata were unavailable.</p>"
    )

    warning_html = "<p>No workflow warnings were recorded.</p>"
    if warnings:
        warning_html = "<ul>" + "".join(
            f"<li><strong>{html.escape(str(item.get('stage', 'workflow')))}</strong>: "
            f"{html.escape(str(item.get('message', '')))}</li>"
            for item in warnings
        ) + "</ul>"

    css = """
    body { font-family: Arial, sans-serif; margin: 36px; color: #202020; line-height: 1.45; }
    h1, h2, h3 { color: #1c3557; }
    h1 { border-bottom: 3px solid #1c3557; padding-bottom: 8px; }
    h2 { margin-top: 34px; border-bottom: 1px solid #b8c2cf; padding-bottom: 4px; }
    .summary-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px; }
    .summary-card { border: 1px solid #ccd3dc; border-radius: 5px; padding: 12px; background: #f7f9fb; }
    .summary-card .value { font-size: 1.35em; font-weight: bold; }
    .data-table { border-collapse: collapse; width: 100%; font-size: 0.86em; margin: 12px 0 20px; }
    .data-table th, .data-table td { border: 1px solid #d7dce2; padding: 5px 7px; text-align: left; }
    .data-table th { background: #edf1f5; position: sticky; top: 0; }
    pre { white-space: pre-wrap; background: #f4f5f7; border: 1px solid #d7dce2; padding: 12px; overflow-wrap: anywhere; }
    figure { margin: 24px 0; }
    figure img { max-width: 100%; height: auto; border: 1px solid #d7dce2; }
    figcaption { font-size: 0.9em; color: #555; margin-top: 5px; }
    .note { color: #555; font-style: italic; }
    .method-box { border-left: 4px solid #1c3557; padding: 10px 16px; background: #f7f9fb; }
    """

    summary_cards = f"""
    <div class="summary-grid">
      <div class="summary-card"><div>Run</div><div class="value">{html.escape(run_id)}</div></div>
      <div class="summary-card"><div>Selected K</div><div class="value">{selected_summary.get('K')}</div></div>
      <div class="summary-card"><div>Selected lambda</div><div class="value">{selected_summary.get('lambda')}</div></div>
      <div class="summary-card"><div>Observations</div><div class="value">{selected_summary.get('n_observations')}</div></div>
      <div class="summary-card"><div>Features</div><div class="value">{selected_summary.get('n_features')}</div></div>
      <div class="summary-card"><div>Active groups</div><div class="value">{selected_summary.get('n_active_groups')}</div></div>
      <div class="summary-card"><div>Unweighted explained variance</div><div class="value">{selected_summary.get('unweighted_explained_variance', 0):.4f}</div></div>
      <div class="summary-card"><div>Initialization ARI</div><div class="value">{initialization_stability.get('ari_mean')}</div></div>
    </div>
    """

    document = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Clustering report, {html.escape(run_id)}</title>
<style>{css}</style>
</head>
<body>
<h1>Non-overlapping group-sparse weighted K-means clustering report</h1>
<p>Generated at {html.escape(utc_now_iso())}.</p>
{summary_cards}

<h2>1. Input and provenance</h2>
<p>The analysis uses the clustering-ready matrix and the exact non-overlapping variable-group lookup. The UID is retained outside the numerical optimization and rejoined to the final classification.</p>
{_json_pre(input_snapshot)}

<h2>2. Method and configuration</h2>
<div class="method-box">
<p>The solver alternates between conventional K-means on variables transformed by the square root of their current nonnegative weights and a group soft-thresholding update based on feature-specific between-cluster variance. The group penalty is scaled by the square root of group size. The complete variable-weight vector is normalized to unit Euclidean norm.</p>
<p>The selected weights describe the contribution of variables and thematic groups to this clustering solution. They are not causal effects, epidemiological coefficients, or general measures of scientific importance.</p>
</div>
<h3>Run configuration</h3>
{_json_pre(run_config)}

<h2>3. Candidate model search and selection</h2>
<p>K and lambda were evaluated outside the core fixed-parameter optimization. The final selection considered explained variance, group sparsity, initialization stability, cluster-size adequacy, and user confirmation.</p>
<h3>Selection record</h3>
{_json_pre(selection_payload)}
<h3>Candidate models</h3>
{_table(candidate_models.sort_values(['n_clusters', 'lambda']), maximum_rows=250)}

<h2>4. Group weights and selection</h2>
<h3>Active groups</h3>
{_table(active_groups, maximum_rows=100)}
<h3>Excluded groups</h3>
{_table(excluded_groups, maximum_rows=100)}

<h2>5. Variable weights</h2>
<p>The following table reports the highest-weight variables. Complete values are available in variable_weights.csv.</p>
{_table(top_variables, maximum_rows=30)}

<h2>6. Cluster structure</h2>
{_table(profiles.cluster_summary, maximum_rows=100)}
<h3>Representative cells</h3>
{_table(profiles.representative_cells, maximum_rows=100)}
<h3>Atypical cells</h3>
{_table(profiles.atypical_cells, maximum_rows=100)}

<h2>7. Cluster profiles</h2>
<p>Standardized cluster profiles are means and distribution summaries calculated on the matrix used by the solver. Positive standardized means indicate values above the territorial average, while negative means indicate values below it.</p>
{_table(profiles.standardized_profiles, maximum_rows=100)}
<h3>Profiles in analysis units</h3>
{analysis_units_html}

<h2>8. Stability</h2>
<h3>Initialization stability</h3>
{_json_pre(initialization_stability)}
<h3>Sampling stability</h3>
{stability_html}

<h2>9. Visualizations</h2>
{figures_html}

<h2>10. Workflow warnings</h2>
{warning_html}

<h2>11. Output inventory</h2>
{_json_pre(output_inventory)}

<h2>12. Interpretation limitations</h2>
<p>The partition is based on multivariate similarity and does not impose geographical contiguity. Geographically distant cells may therefore belong to the same cluster. Distances and assignment margins are descriptive diagnostics, not posterior membership probabilities. Model-selection recommendations surround the Chavent optimization and do not modify its mathematical formulation.</p>
</body>
</html>
"""
    write_text_atomic(output_path, document)
    return output_path