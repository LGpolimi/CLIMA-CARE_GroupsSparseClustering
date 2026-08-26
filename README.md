# CLIMA CARE WP2 native group-sparse clustering workflow

Native Python workflow for preparing clustering-ready territorial data and applying **non-overlapping group-sparse weighted K-means**. The implementation is designed for the CLIMA CARE WP2 territorial-analysis pipeline, but the clustering stage can also be used with an externally prepared clustering-ready matrix that satisfies the required data contract.

The numerical solver is implemented in Python and does **not** require R or the `vimpclust` package.

## Table of contents

- [Overview](#overview)
- [Methodological basis](#methodological-basis)
- [Requirements](#requirements)
- [Repository structure](#repository-structure)
- [Project and versioning model](#project-and-versioning-model)
- [Quick start](#quick-start)
- [Workflow A, generate clustering-ready data](#workflow-a-generate-clustering-ready-data)
- [Workflow B, load an existing clustering-ready structure](#workflow-b-load-an-existing-clustering-ready-structure)
- [Clustering-ready input contract](#clustering-ready-input-contract)
- [Preprocessing logic](#preprocessing-logic)
- [Clustering configuration and search](#clustering-configuration-and-search)
- [Model selection](#model-selection)
- [Outputs](#outputs)
- [Interpretation notes](#interpretation-notes)
- [Noninteractive execution](#noninteractive-execution)
- [Logging and reproducibility](#logging-and-reproducibility)
- [Screenshot checklist](#screenshot-checklist)
- [References](#references)
- [License](#license)

## Overview

The workflow has two connected stages:

1. **Clustering-ready data generation**, where Analysis Ready Data are selected, variables are organized into predefined non-overlapping thematic groups, preprocessing is configured, and a standardized clustering matrix is generated.
2. **Group-sparse clustering**, where candidate values of the number of clusters `K` and sparsity parameter `lambda` are explored, candidate models are diagnosed, a final model is selected, and cluster assignments, profiles, weights, figures, reports, and functional logs are produced.

The complete interactive sequence is:

```text
ClusteringMain.py
    -> CRDataGenerationGUI.py
    -> GroupsSetup.py
    -> GroupsVariablesSetup.py
    -> CRDataPreproc.py
    -> clustering_ready/
    -> ClusteringRunGUI.py
    -> ClusteringEngine.py, search mode
    -> ClusteringSearchEngine.py
    -> GroupSparseKMeans.py
    -> ClusteringSelectionGUI.py
    -> ClusteringEngine.py, finalize mode
    -> ClusteringStability.py
    -> ClusterProfiler.py
    -> ClusteringExporter.py
    -> ClusteringVisualization.py
    -> ClusteringReport.py
```

The clustering stage can also start directly from an existing valid `clustering_ready` structure.

> **Screenshot placeholder — main module GUI**  
> Add `docs/images/01_main_module.png` here.  
> Suggested caption: *Main CLIMA CARE WP2 clustering module window showing the Data Loader input root, clustering output root, project name, and the three available actions.*

## Methodological basis

The clustering implementation follows the non-overlapping group-sparse weighted K-means framework proposed by Chavent and collaborators. The method extends sparse K-means by organizing features into predefined, mutually exclusive groups and applying a group-level sparsity penalty. Entire thematic groups can therefore receive zero weight and be excluded from the fitted partition while the original variables remain directly interpretable.

For fixed `K` and `lambda`, the implemented objective is:

```text
maximize  sum_j w_j b_j - lambda * sum_l sqrt(p_l) * ||w_l||_2
```

subject to nonnegative feature weights and a unit L2 norm for the complete weight vector.

The solver alternates between:

1. K-means on the transformed matrix `X * sqrt(w)`.
2. Calculation of feature-specific between-cluster variance.
3. Group soft-thresholding using the `sqrt(group_size)` penalty.
4. Weight normalization.
5. Convergence testing.

Multiple complete random starts are performed for each `(K, lambda)` combination, and the best start is retained according to the penalized objective for that fixed parameter combination.

The implementation is based principally on:

- Chavent, M., Lacaille, J., Mourer, A., and Olteanu, M. (2020), *Sparse K-means for mixed data via group-sparse clustering*, ESANN 2020, pp. 235–240. [Official proceedings paper](https://www.esann.org/sites/default/files/proceedings/2020/ES2020-103.pdf).
- Chavent, M., Cottrell, M., Lacaille, J., Mourer, A., and Olteanu, M. (2022), *Sparse Weighted K-Means for Groups of Mixed-Type Variables*, Lecture Notes in Networks and Systems, vol. 533. [DOI: 10.1007/978-3-031-15444-7_1](https://doi.org/10.1007/978-3-031-15444-7_1).
- Witten, D. M., and Tibshirani, R. (2010), *A Framework for Feature Selection in Clustering*, Journal of the American Statistical Association, 105(490), 713–726. [DOI: 10.1198/jasa.2010.tm09415](https://doi.org/10.1198/jasa.2010.tm09415).
- Yuan, M., and Lin, Y. (2006), *Model Selection and Estimation in Regression with Grouped Variables*, Journal of the Royal Statistical Society, Series B, 68(1), 49–67. [DOI: 10.1111/j.1467-9868.2005.00532.x](https://doi.org/10.1111/j.1467-9868.2005.00532.x).

The Python implementation is independent of the R reference package, although the methodological design and several diagnostics are consistent with the `vimpclust` workflow.

## Requirements

### Python

A recent Python 3 installation is required. The workflow uses Tkinter GUIs, NumPy/Pandas data processing, scikit-learn K-means and ARI metrics, Matplotlib figures, and Parquet files.

Recommended runtime packages:

```bash
python -m pip install numpy pandas scikit-learn matplotlib pyarrow joblib openpyxl
```

`pyarrow` is required for Parquet input/output. `openpyxl` is required when the Data Loader data dictionary is read from Excel. `joblib` is used when more than one parallel worker is requested during clustering search.

Tkinter is normally included in standard Windows Python installations. On Linux, the corresponding Tk package may need to be installed separately through the operating-system package manager.

### Expected upstream data

For the complete workflow, `ClusteringMain.py` must be configured with a Data Loader input root such as:

```text
{your_input_folder_path}
```

The Data Loader structure should contain the ARData products and supporting metadata used by the clustering-ready generation workflow, including `data_files.json` when available.

## Repository structure

The operational code root should contain the following scripts:

```text
{your_repository_path}/
    ClusteringMain.py
    CRDataGenerationGUI.py
    GroupsSetup.py
    GroupsVariablesSetup.py
    CRDataPreproc.py

    ClusteringRunGUI.py
    ClusteringRunConfig.py
    ClusteringEngine.py
    ClusteringSearchEngine.py
    GroupSparseKMeans.py
    ClusteringDiagnostics.py
    ClusteringSelectionGUI.py
    ClusteringStability.py
    ClusterProfiler.py
    ClusteringExporter.py
    ClusteringVisualization.py
    ClusteringReport.py
    ClusteringRunLogger.py
    ClusteringInputLoader.py
    ClusteringModels.py
    ClusteringUtils.py

    ClusteringConfig.json
    ClusteringVersioning.json
```

`ClusteringConfig.json` and `ClusteringVersioning.json` are created or migrated by the main launcher when necessary.

### Main script responsibilities

| Script | Role |
|---|---|
| `ClusteringMain.py` | Main application launcher, project creation, external clustering-ready loading, versioning, and launch of clustering-ready generation or clustering. |
| `CRDataGenerationGUI.py` | Selects ARData temporal products to include in the clustering-ready generation workflow. |
| `GroupsSetup.py` | Defines the non-overlapping thematic groups, initialized from the Data Loader data dictionary when available. |
| `GroupsVariablesSetup.py` | Discovers candidate variables, expands temporal variables, assigns variables to groups, and supports manual reassignment. |
| `CRDataPreproc.py` | Materializes selected variables, applies configurable preprocessing, filters redundant variables, standardizes the matrix, and writes the final clustering-ready structure. |
| `ClusteringRunGUI.py` | GUI for the complete clustering-search configuration. |
| `ClusteringRunConfig.py` | Defines defaults and validates run configurations. |
| `GroupSparseKMeans.py` | Core fixed-`K`, fixed-`lambda` numerical solver. |
| `ClusteringSearchEngine.py` | Runs the `K`, `lambda`, and random-start search; checkpoints candidates and generates the automatic recommendation. |
| `ClusteringDiagnostics.py` | Computes explained variance, cluster sizes, centroid distances, margins, separation, and representative/atypical observations. |
| `ClusteringSelectionGUI.py` | Interactive review and confirmation of the final candidate model. |
| `ClusteringStability.py` | Initialization stability and optional random-subsampling stability. |
| `ClusterProfiler.py` | Standardized and, when possible, inverse-scaled cluster profiles. |
| `ClusteringExporter.py` | Final CSV/NPZ/JSON exports and deterministic one-based cluster labels. |
| `ClusteringVisualization.py` | PNG/SVG visualizations. |
| `ClusteringReport.py` | Self-contained HTML analytical report. |
| `ClusteringRunLogger.py` | Append-only functional JSONL log plus summary and warning registry. |
| `ClusteringInputLoader.py` | Strict validation and loading of the clustering-ready matrix and group lookup. |
| `ClusteringModels.py` | Shared dataclasses and internal data contracts. |
| `ClusteringUtils.py` | Shared atomic I/O, hashing, path, process, dependency, and run-layout utilities. |
| `ClusteringEngine.py` | Orchestrates search and finalization and updates the project manifest. |

## Project and versioning model

The main launcher uses two different identifiers:

- **Clustering version**, which records data lineage.
- **Run identifier**, which records repeated clustering experiments on the same project.

If the upstream Data Loader version is:

```text
1.0.1
```

the first clustering project revision derived from it is:

```text
1.0.1.1
```

The versioning scheme is therefore:

```text
data_major.data_minor.data_loader_revision.clustering_revision
```

The project folder is **not** suffixed with the version. Its folder name is the sanitized project name entered by the user:

```text
{your_clustering_output_folder_path}/{your_project_name}/
```

Individual clustering experiments are stored under:

```text
{your_clustering_output_folder_path}/{your_project_name}/results/RUN001/
{your_clustering_output_folder_path}/{your_project_name}/results/RUN002/
...
```

The source snapshot copies configured metadata/log material only. The complete source ARData are not duplicated.

## Quick start

### 1. Start the module

From the code root:

```bash
python ClusteringMain.py
```

Configure:

```text
Data Loader input root: {your_input_folder_path}
Clustering output root: {your_clustering_output_folder_path}
Project name: {your_project_name}
```

### 2. Choose one entry path

The main GUI provides three actions:

- **Compute clustering ready data structure**, starts from the configured Data Loader input root and runs the complete selection/grouping/preprocessing workflow.
- **Load clustering ready data structure**, registers a pre-existing valid Parquet plus group-lookup structure as a new clustering project.
- **Run clustering from an existing clustering ready project**, opens the clustering configuration GUI for a project whose clustering-ready structure is already available.

The configured Data Loader input root is used directly by the compute workflow; there is no second source-root browsing step.

## Workflow A, generate clustering-ready data

### Step A1, select ARData temporal products

`CRDataGenerationGUI.py` discovers available ARData from `data_files.json` when possible and falls back to filesystem discovery when necessary.

Supported products are:

- daily
- monthly
- yearly
- versioned
- long term

Daily and monthly products can create very large wide matrices and are therefore not selected by default. The user explicitly selects which products will proceed to the next stage.

> **Screenshot placeholder — ARData source selection GUI**  
> Add `docs/images/02_ardata_source_selection.png` here.  
> Suggested caption: *Selection of the Analysis Ready Data temporal products used to generate clustering-ready features.*

The selection is logged in the project and propagated to the following steps.

### Step A2, define variable groups

`GroupsSetup.py` initializes candidate groups using the Data Loader data dictionary where available. A default group is created from complete dictionary entries, typically using:

```text
{Family}_{Code}
```

The user can edit the group name and one or more `KEY_CODE` values, add groups, delete groups, and reset the proposed configuration.

Groups must be non-overlapping at the variable-assignment stage.

> **Screenshot placeholder — group setup GUI**  
> Add `docs/images/03_group_setup.png` here.  
> Suggested caption: *Definition and editing of thematic variable groups and KEY_CODE values.*

### Step A3, assign variables to groups

`GroupsVariablesSetup.py` discovers variables from the selected temporal products and assigns them to the confirmed groups using `KEY_CODE` matching. Manual reassignment is supported and overrides the automatic assignment.

Temporal features are named as follows:

```text
long term   -> {base_variable}
versioned   -> {base_variable}_{yyyy}
yearly      -> {base_variable}_{yyyy}
monthly     -> {base_variable}_{yyyymm}
daily       -> {base_variable}_{yyyymmdd}
```

Only variables assigned to a group are passed to preprocessing.

> **Screenshot placeholder — variable assignment GUI**  
> Add `docs/images/04_group_variable_assignment.png` here.  
> Suggested caption: *Assignment of selected temporal variables to the confirmed non-overlapping groups, including unassigned variables and manual reassignment controls.*

### Step A4, configure preprocessing

`CRDataPreproc.py` materializes the selected variables into one observation-by-feature matrix and applies the configured preprocessing steps.

The latest preprocessing sequence is:

```text
materialization
    -> non-numerical variable handling
    -> missing-value handling
    -> mandatory insufficient-distribution filtering
    -> outlier handling
    -> mandatory insufficient-distribution recheck
    -> within-group cross-correlation filtering
    -> scaling
    -> final validation and export
```

> **Screenshot placeholder — preprocessing GUI**  
> Add `docs/images/05_preprocessing.png` here.  
> Suggested caption: *Clustering-ready preprocessing configuration, including non-numerical values, missing values, outliers, within-group cross-correlation filtering, and scaling.*

> **Screenshot placeholder — cross-correlation panel detail**  
> Add `docs/images/06_preprocessing_cross_correlation.png` here.  
> Suggested caption: *Within-group cross-correlation filtering panel showing the selection-method dropdown and the default correlation threshold of 0.80.*

The resulting files are:

```text
{your_clustering_output_folder_path}/{your_project_name}/clustering_ready/
    clustering_data.parquet
    variable_groups.json
```

The complete preprocessing execution is recorded in:

```text
{your_clustering_output_folder_path}/{your_project_name}/logs/cr_data_preprocessing.json
```

## Workflow B, load an existing clustering-ready structure

The **Load clustering ready data structure** action allows the clustering stage to be used without repeating Data Loader integration and preprocessing.

The selected folder must contain exactly:

```text
{your_existing_clustering_ready_folder_path}/
    {one_parquet_file}.parquet
    {one_group_lookup}.json
```

The main launcher validates:

- exactly one Parquet file and one JSON lookup
- expected UID field
- non-null and unique UID values
- at least one clustering feature
- numeric clustering features
- no missing or infinite clustering values
- complete feature coverage by the group lookup
- no feature assigned to more than one group
- a valid three-component Data Loader version in the lookup

A new project is then created under the configured clustering output root. The external Parquet and lookup are referenced through the project manifest; the complete source structure is not duplicated.

## Clustering-ready input contract

The normal generated structure is:

```text
clustering_ready/
    clustering_data.parquet
    variable_groups.json
```

### `clustering_data.parquet`

The table must contain:

1. One UID field, normally `LMB0A_IDcu`.
2. One row per observation/territorial cell.
3. One column per clustering feature after preprocessing.
4. Only numerical, finite clustering values.
5. No duplicated or missing UIDs.
6. Standardized clustering variables when the standardization step is enabled.

For the standard pipeline, features are standardized to zero mean and unit **sample** variance using `ddof = 1`.

### `variable_groups.json`

Every clustering feature must belong to exactly one nonempty group. A simplified conceptual structure is:

```json
{
  "uid_field": "LMB0A_IDcu",
  "data_loader_version": "{data_loader_version}",
  "clustering_version": "{clustering_version}",
  "groups": {
    "{group_name_1}": [
      "{feature_1}",
      "{feature_2}"
    ],
    "{group_name_2}": [
      "{feature_3}",
      "{feature_4}"
    ]
  }
}
```

Group membership is predefined and not estimated by the clustering algorithm.

## Preprocessing logic

### Non-numerical variables

The non-numerical-variable panel is enabled by default. The currently implemented action is deletion. A dummy-transform option may be displayed as unavailable depending on the interface version.

If non-numerical handling is disabled while non-numerical features remain, preprocessing stops rather than silently coercing them.

### Missing values

Missing-value handling is configurable. Available behavior includes feature deletion or inference. Implemented inference modes include zero inflation and median imputation.

### Mandatory insufficient-distribution filter

The workflow automatically excludes a feature when its most frequent finite value represents **strictly more than 90%** of its finite observations. Exactly 90% is retained.

The check is performed twice:

1. before outlier handling
2. after outlier handling

This prevents near-constant or effectively collapsed features from entering the clustering matrix.

### Outliers

The outlier panel is enabled by default and supports deletion or flattening of affected features/values depending on the configured outcome.

The current `Z-index` GUI option is implemented through non-parametric IQR fences with a configurable multiplier. A percentile-based alternative is also available.

### Within-group cross-correlation filtering

This optional step is **enabled by default** and is applied independently inside each confirmed thematic group, after outlier handling and before standardization.

Default settings:

| Setting | Default |
|---|---:|
| Enabled | yes |
| Selection method | Range-normalized variance |
| Absolute correlation threshold | 0.80 |

The selection method is presented in a dropdown. `Range-normalized variance` is currently the only implemented option.

For every variable, approximate normality is classified from distribution shape:

```text
|skewness| < 1
and
|Fisher excess kurtosis| < 1
```

For every pair of variables within the same group:

- Pearson's `r` is used when **both** variables are approximately normal.
- Spearman's `rho` is used when either variable is non-normal.
- the filtering rule is based on the absolute coefficient
- a pair is eligible only when `|R| > threshold`

Eligible pairs are sorted from the highest to the lowest absolute correlation. The algorithm then applies deterministic greedy removal:

1. For the strongest remaining eligible pair, compare the two variables' range-normalized sample variances.
2. Remove the variable with the lower value.
3. Continue to the next pair.
4. If either member of a later pair has already been removed, skip that pair.
5. If normalized variances are tied within numerical tolerance, retain the earlier feature in the existing feature order and remove the later one.

The removal quantity is:

```text
range-normalized sample variance = sample variance / (observed range)^2
```

This criterion is invariant to affine changes of measurement units and is calculated before standardization.

The preprocessing log stores, for every group and pair, distribution diagnostics, raw and normalized variances, correlation method, signed and absolute correlation coefficients, threshold status, processing order, removal/skip decisions, and final retained/removed variables.

### Scaling

The final clustering features are standardized to zero mean and unit sample variance. The preprocessing log retains the pre-scaling means and standard deviations, which can later be used to reconstruct cluster profiles in analysis units after preprocessing.

## Clustering configuration and search

Once a valid clustering-ready structure exists, use the main GUI action:

```text
Run clustering from an existing clustering ready project
```

`ClusteringRunGUI.py` validates the clustering-ready structure and exposes the model-search settings.

> **Screenshot placeholder — clustering configuration GUI, upper section**  
> Add `docs/images/07_clustering_configuration_top.png` here.  
> Suggested caption: *Clustering setup showing input validation, candidate K values, lambda path, and optimization parameters.*

> **Screenshot placeholder — clustering configuration GUI, lower section**  
> Add `docs/images/08_clustering_configuration_bottom.png` here.  
> Suggested caption: *Clustering setup showing stability, model-selection diagnostics, outputs, and fixed methodological settings.*

### Default search settings

| Setting | Default |
|---|---:|
| Candidate `K` values | `2;3;4;5;6;7;8` |
| Lambda mode | automatic |
| Lambda values per `K` | 20 |
| Lambda minimum | 0.0 |
| Lambda upper fraction | 0.95 |
| Lambda spacing | linear |
| Complete random starts per `(K, lambda)` | 10 |
| Maximum outer weight iterations | 20 |
| Weight convergence tolerance | 0.0001 |
| K-means maximum iterations | 300 |
| Base random seed | 42 |
| Parallel workers | 1 |
| Initialization stability | enabled |
| Sampling stability | disabled |
| Sampling replicates, when enabled | 20 |
| Sampling fraction, when enabled | 0.80 |
| Sampling random starts, when enabled | 3 |
| User confirmation of final model | enabled |
| Minimum cluster proportion warning | 0.01 |
| Strict rejection below minimum proportion | disabled |
| Representative cells per cluster | 5 |
| Atypical cells per cluster | 20 |
| PNG figures | enabled |
| SVG figures | enabled |
| Analysis-unit profiles, when metadata are available | enabled |

The GUI reports the estimated number of complete solver fits before execution.

### Automatic lambda path

For each `K`, an initial `lambda = 0` fit is used to calculate group-specific exclusion boundaries:

```text
lambda_l = ||b_l||_2 / sqrt(p_l)
```

The automatic search range extends from the configured lower value to a fraction of the largest boundary, with 0.95 used by default. This upper value is a practical search-bound heuristic based on the provisional zero-penalty partition.

### Candidate diagnostics

For every valid candidate, the search stores at least:

- `K`
- `lambda`
- convergence status
- penalized objective
- number of active groups
- number of positive variable weights
- unweighted explained variance
- weighted explained variance
- weighted within-cluster inertia
- minimum and mean centroid separation
- cluster sizes and proportions
- initialization ARI statistics
- objective range across random starts
- group weights
- variable weights

The penalized objective is used to select the best complete random start for a **fixed** `(K, lambda)`. It should not be interpreted as a universal score for comparing different `K` or different `lambda` values.

## Model selection

After the search, `ClusteringSelectionGUI.py` displays the candidate table and regularization paths and highlights the automatically recommended candidate.

> **Screenshot placeholder — final model selection GUI**  
> Add `docs/images/09_model_selection.png` here.  
> Suggested caption: *Final K and lambda selection window showing candidate diagnostics, the regularization-path plot, active groups, and the automatically recommended solution.*

The current recommendation procedure is a decision-support layer surrounding the exact fixed-parameter clustering solver:

1. Degenerate candidates are excluded.
2. Nonconverged candidates are excluded when automatic rejection is enabled.
3. Candidates below the minimum cluster proportion are excluded only if strict rejection is enabled.
4. A regularization-knee candidate is selected independently for each `K` using unweighted explained variance by default, or weighted explained variance when the former is disabled.
5. The knee candidates are compared through a normalized composite score.

With all default criteria enabled, the current relative score contributions are:

| Criterion | Relative contribution |
|---|---:|
| Unweighted explained variance | 45% |
| Initialization stability | 25% |
| Weighted explained variance | 20% |
| Minimum cluster proportion | 10% |

If one criterion is disabled, the remaining weights are renormalized.

The recommendation is not part of the Chavent optimization and should be treated as a transparent aid rather than an automatically proven optimum. Manual confirmation is enabled by default.

## Outputs

Each clustering run creates:

```text
{your_clustering_output_folder_path}/{your_project_name}/results/RUN001/
    config/
        clustering_run_config.json
        input_snapshot.json

    search/
        candidate_models.csv
        candidate_convergence.csv
        candidate_group_weights.csv
        candidate_variable_weights.csv
        failed_candidates.csv              # only when applicable
        lambda_grid_metadata.json
        recommended_model.json
        candidates/
        start_labels/

    selected_model/
        selected_model.json
        selected_model_summary.json
        selected_model_arrays.npz
        cell_cluster_assignments.csv
        group_weights.csv
        variable_weights.csv
        cluster_summary.csv
        cluster_profiles_standardized.csv
        cluster_profiles_analysis_units.csv    # when available
        representative_cells.csv
        atypical_cells.csv
        sampling_stability.csv                 # when enabled
        group_selection_frequency.csv          # when enabled
        group_weight_stability.csv             # when enabled
        variable_weight_stability.csv          # when enabled
        sampling_stability_summary.json        # when enabled

    visualizations/
        group_weights.png / .svg
        variable_weights_by_group_page_*.png / .svg
        explained_variance_path.png / .svg
        active_groups_path.png / .svg
        penalized_objective_path.png / .svg
        initialization_stability_path.png / .svg
        cluster_sizes.png / .svg
        cluster_profile_heatmap.png / .svg
        sampling_stability_group_selection.png / .svg  # when enabled
        visualization_inventory.json

    report/
        clustering_report.html

    logs/
        clustering_run.jsonl
        clustering_run_summary.json
        warnings.json

    run_output_inventory.json
```

### Cell classification

`cell_cluster_assignments.csv` contains one row per input UID. Main fields include:

- UID, normally `LMB0A_IDcu`
- one-based `cluster_id`
- `profile_id`
- distance to assigned centroid
- distance to second closest centroid
- assignment margin
- representative rank
- representative-cell flag

Cluster numbers are nominal identifiers, not ordered categories.

### Group and variable weights

`group_weights.csv` reports the L2 norm of each thematic group's final feature-weight vector. A zero group weight means the group was excluded by the sparse solution.

`variable_weights.csv` reports each feature's weight, between-cluster variance, group membership, global rank, and within-group rank. When sampling stability is enabled, weight variability is also reported.

### Cluster profiles

`cluster_profiles_standardized.csv` reports mean, median, standard deviation, quantiles, and IQR on the standardized clustering matrix.

When pre-scaling metadata are available, `cluster_profiles_analysis_units.csv` reconstructs values after missing-value/outlier/correlation preprocessing and before standardization. These should not be interpreted as untouched raw source values.

### HTML report

`clustering_report.html` embeds the main diagnostic tables and PNG visualizations in a self-contained report.

> **Screenshot placeholder — final HTML report preview**  
> Add `docs/images/10_html_report.png` here.  
> Suggested caption: *Example of the self-contained clustering report generated for the selected model.*

## Interpretation notes

### Group weights

A group receives greater weight when its variables collectively show stronger between-cluster separation after the group-size-adjusted penalty. Group weights are conditional on the selected data, grouping, `K`, `lambda`, and preprocessing choices.

They are **not** causal effects, epidemiological coefficients, or universal measures of scientific importance.

### Variable weights

Variable weights indicate the relative contribution of individual features to the selected partition. They do not encode direction. Direction should be interpreted from standardized or analysis-unit cluster profiles.

### Explained variance

Unweighted explained variance measures the fraction of the complete feature-set variance represented by the partition. Weighted explained variance emphasizes the dimensions that the model itself gives greater weight.

For model selection, the unweighted metric is particularly useful for evaluating whether stronger sparsity is discarding too much of the original territorial structure.

### Spatial interpretation

The clustering algorithm contains **no spatial-contiguity constraint**. Coordinates, neighborhood graphs, and geographical distance are not part of the optimization.

Spatially compact or contiguous clusters can nevertheless emerge when the influential environmental variables are themselves strongly spatially autocorrelated. Geographically distant cells may legitimately receive the same cluster if their multivariate profiles are similar.

Do not calculate a single Moran's I directly on arbitrary integer cluster IDs. Cluster labels are nominal. If spatial clustering diagnostics are required, use category-aware measures such as join-count statistics, same-cluster adjacency proportions, or separate binary spatial-autocorrelation analyses for individual clusters.

## Noninteractive execution

After a valid run configuration has been created, the engine can execute search and automatic finalization without the model-selection GUI:

```bash
python ClusteringEngine.py \
  --mode all \
  --project-dir "{your_project_folder_path}" \
  --config "{your_config_file_path}" \
  --run-dir "{your_run_folder_path}"
```

In `--mode all`, user confirmation is disabled for that execution and the transparent automatic recommendation is finalized.

Search and finalization can also be run separately:

```bash
python ClusteringEngine.py \
  --mode search \
  --project-dir "{your_project_folder_path}" \
  --config "{your_config_file_path}" \
  --run-dir "{your_run_folder_path}"
```

```bash
python ClusteringEngine.py \
  --mode finalize \
  --project-dir "{your_project_folder_path}" \
  --config "{your_config_file_path}" \
  --run-dir "{your_run_folder_path}"
```

## Logging and reproducibility

The workflow records provenance at both preprocessing and clustering stages.

### Preprocessing log

```text
{your_project_folder_path}/logs/cr_data_preprocessing.json
```

The preprocessing log contains:

- materialized and retained feature counts
- non-numerical handling
- missing-value operations
- both insufficient-distribution checks
- outlier operations
- complete within-group cross-correlation diagnostics and removal decisions
- pre-scaling means and standard deviations
- dropped and retained features
- feature provenance
- final matrix/group validation
- output paths

### Clustering functional log

```text
{your_run_folder_path}/logs/clustering_run.jsonl
```

The append-only JSON Lines log records candidate starts, outer iterations, convergence, objective values, active groups, warnings, failures, selection, stability analysis, and finalization events.

`input_snapshot.json` can include SHA-256 fingerprints of the clustering-ready inputs. `clustering_run_summary.json` records dependency versions and the final run status.

Random-start seeds are generated deterministically from the configured base seed, `K`, lambda index, and start index.

## Screenshot checklist

Before publishing the README, place the following images under `docs/images/` and replace each screenshot placeholder with the corresponding Markdown image syntax.

| # | Suggested filename | GUI/output to capture | Recommended content |
|---:|---|---|---|
| 1 | `01_main_module.png` | `ClusteringMain.py` | Full main window with configured generic roots hidden/anonymized if necessary and the three workflow actions visible. |
| 2 | `02_ardata_source_selection.png` | `CRDataGenerationGUI.py` | Temporal-product source selection and Continue action. |
| 3 | `03_group_setup.png` | `GroupsSetup.py` | Initialized thematic groups, editable names/KEY_CODE values, add/edit/delete/reset controls. |
| 4 | `04_group_variable_assignment.png` | `GroupsVariablesSetup.py` | Group list, assigned variables, unassigned variables, and reassignment controls. |
| 5 | `05_preprocessing.png` | `CRDataPreproc.py` | Full preprocessing window or upper overview showing enabled preprocessing blocks. |
| 6 | `06_preprocessing_cross_correlation.png` | `CRDataPreproc.py` | Close view of the cross-correlation panel, including `Range-normalized variance` dropdown and threshold `0.80`. |
| 7 | `07_clustering_configuration_top.png` | `ClusteringRunGUI.py` | Input validation, candidate K/lambda path, and optimization settings. |
| 8 | `08_clustering_configuration_bottom.png` | `ClusteringRunGUI.py` | Stability, selection criteria, output options, fixed methodological settings, run identifier, estimated fits. |
| 9 | `09_model_selection.png` | `ClusteringSelectionGUI.py` | Candidate table, metric plot, recommendation, active groups, and confirmation button. |
| 10 | `10_html_report.png` | generated `clustering_report.html` | Example final report section with summary cards and one diagnostic visualization. |

Example replacement syntax:

```markdown
![Main clustering module GUI](docs/images/01_main_module.png)
```

Use relative repository paths so the images render correctly on GitHub.

## References

1. Chavent, M., Lacaille, J., Mourer, A., and Olteanu, M. (2020). *Sparse K-means for mixed data via group-sparse clustering*. Proceedings of ESANN 2020, pp. 235–240. [Official proceedings paper](https://www.esann.org/sites/default/files/proceedings/2020/ES2020-103.pdf).
2. Chavent, M., Cottrell, M., Lacaille, J., Mourer, A., and Olteanu, M. (2022). *Sparse Weighted K-Means for Groups of Mixed-Type Variables*. In *Advances in Self-Organizing Maps, Learning Vector Quantization, Clustering and Data Visualization*, LNNS 533, pp. 1–10. [DOI: 10.1007/978-3-031-15444-7_1](https://doi.org/10.1007/978-3-031-15444-7_1).
3. Witten, D. M., and Tibshirani, R. (2010). *A Framework for Feature Selection in Clustering*. Journal of the American Statistical Association, 105(490), 713–726. [DOI: 10.1198/jasa.2010.tm09415](https://doi.org/10.1198/jasa.2010.tm09415).
4. Yuan, M., and Lin, Y. (2006). *Model Selection and Estimation in Regression with Grouped Variables*. Journal of the Royal Statistical Society, Series B, 68(1), 49–67. [DOI: 10.1111/j.1467-9868.2005.00532.x](https://doi.org/10.1111/j.1467-9868.2005.00532.x).

If the repository is later archived in a DOI-issuing service such as Zenodo, add the software DOI and preferred software citation here.

## License

See the repository `LICENSE` file for the terms governing use, modification, and redistribution of this software.
