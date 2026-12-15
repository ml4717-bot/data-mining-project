# Signed distance fields with local experts

Columbia University · Data Mining · Project 2

Philip Henriquez, Martin Lozano and Willard Anderson

A signed distance field measures distance to a surface, with negative values inside and positive values outside. We compared a single neural network with four mixtures of local experts to study how expert placement and attention affect reconstruction error and query time.

We ran 1,020 fits on RunPod across 10 ShapeNet airplanes and 10 Thingi10K objects. For each object and each of three seeds, we trained the baseline once and each mixture at 128, 256, 512 and 1,024 experts. The accompanying report presents the findings.

## Models

K counts experts. The last column gives trainable parameters at K = 1,024 for the mixtures. Anchor positions and normals are fixed. FPS stands for farthest point sampling.

| Model | Weighting | Anchors | K | Parameters |
|---|---|---|---|---:|
| A | Single multilayer perceptron | None | 0 | 413,803 |
| B | Softmax of learned scores | FPS | 128, 256, 512, 1,024 | 414,177 |
| C | Softmax with distance weighting per expert | FPS | 128, 256, 512, 1,024 | 415,201 |
| D | Same as C | Independent area-uniform draws | 128, 256, 512, 1,024 | 415,201 |
| E | Positive random features with a shared distance width and a query cache | FPS | 128, 256, 512, 1,024 | 415,202 |

## Where to start

- **Review the study.** [experiments.ipynb](experiments.ipynb) rebuilds the comparisons on a CPU using the saved measurements. No meshes are needed.
- **Run a smoke test.** [training.ipynb](training.ipynb) shows 12 updates per model on a synthetic torus, with saved example outputs.

## Repository guide

| Path | Purpose |
|---|---|
| [docs/](docs/reproduction.md) | Reproduce the full study, including ShapeNet access and GPU setup. |
| [moe_sdf/](moe_sdf/) | Prepare geometry, sample anchors, fit the [models](moe_sdf/models.py) and score the reconstructions. |
| [results/](results/) | Find the final measurements and comparisons listed below. |
| [tests/](tests/) | Check model equations, geometry, training, metrics and experiment coverage. |
| [run.py](run.py) | Launch experiments, benchmark queries and generate tables. |
| [inspect_meshes.py](inspect_meshes.py) | Inspect cross-sections of prepared meshes before training. |
| [requirements.txt](requirements.txt) | Install dependencies for the notebooks, scripts and tests. |

## Reading the results files

| File | What it records |
|---|---|
| [manifest.csv](results/manifest.csv) | Object IDs, licenses, file hashes and which meshes required repair. |
| [runs.csv](results/runs.csv) | One row per fit, including the model, expert count, seed, errors and training time. |
| [summary.csv](results/summary.csv) | Metrics by dataset, model and expert count after averaging seeds within each object. |
| [paired.csv](results/paired.csv) | Matched comparisons on the same objects, with 1,024 experts for each mixture. |
| [sampler.csv](results/sampler.csv) | Farthest point sampling versus random surface sampling at each expert count. |
| [scaling.png](results/scaling.png) | Near-surface error plotted against the number of experts. |
| [timing.json](results/timing.json) and [timing-bulk.json](results/timing-bulk.json) | Setup and query times for batches of 1,024 and 16,384 points, respectively. |

The [report command](docs/reproduction.md) (`python run.py report --tier full --infer` with the saved exchange directories) collected per-object records from the workers. The [analysis](moe_sdf/analysis.py) averaged seeds within each object, then took dataset medians for `summary.csv`, paired models at K = 1,024 for `paired.csv` and [compared C with D](moe_sdf/findings.py) at each K for `sampler.csv`. We plotted the scaling rows of `summary.csv` in Matplotlib for `scaling.png`, repeating A across K. The [analysis notebook](experiments.ipynb) reconstructs the comparisons from `runs.csv`.

<details>
<summary>CSV column glossary and units</summary>

Lengths use normalized object coordinates (maximum radius 0.9). The CSVs store unscaled distances. Multiply by 10,000 to read them in the report’s units of 10⁻⁴. A blank indicates an unavailable or inapplicable value.

| Identification and setup | Meaning |
|---|---|
| `dataset`, `label`, `license` | Collection, short object label and usage terms. |
| `object_id`, `parent_id`, `slot_for` | Source file or model ID, parent design ID and original sampling slot. |
| `source_hash`, `reference_hash`, `route` | Source and reference checksums and geometry processing route. |
| `key`, `protocol`, `manifest`, `split_hash` | Fingerprints of the fit, configuration, object list and sampled data. |
| `method`, `sampler`, `k`, `m`, `params` | Model, anchor rule, expert count, random feature count and trainable parameter count. |
| `seed`, `seeds`, `stage` | Random seed, included seed IDs and queue stage (1–2 main, 3–4 smaller mixtures). |
| `status`, `surface_status`, `attempts`, `resumed_at` | Fit and extraction outcomes, attempt count and starting update on resume. |
| `device`, `accelerator`, `units` | Compute backend, hardware and measurement units. |

| Measurements | Meaning |
|---|---|
| `band_mae`, `near_mae` | Mean absolute field error on near-surface test points with absolute reference distance ≤ 0.1 and on the entire near set, respectively (length). |
| `surface_distance` | Mean of both directed point-to-triangle distances between surfaces (length). |
| `iou`, `normal_cos` | Inside-set intersection over union on uniform test points (0–1) and mean gradient–normal cosine (−1 to 1). |
| `init_sigma`, `mean_anchor_distance` | Initial kernel width and mean distance to the closest anchor (length). |
| `initial_experts`, `effective_experts`, `utilization_fraction` | Exponential of the entropy of mean attention before and after training (counts), then final count divided by K. |
| `attention_l1`, `output_mae_gap`, `exact_band_mae` | E with its fitted weights held fixed. Mean L1 change in attention (unitless), mean absolute output change and band error after switching to exact attention (both lengths). |
| `prep_s`, `sampling_s`, `calibration_s` | Data preparation, anchor selection and width calibration in seconds. Shared costs can recur across rows. |
| `train_s`, `eval_s`, `elapsed_s` | Training, evaluation and overall per-fit time in seconds. |
| `peak_cuda_allocated_bytes` | Peak PyTorch allocation on the GPU in bytes. |

| Aggregates and comparisons | Meaning |
|---|---|
| `scope`, `designs` | Main comparison or scaling sweep and number of objects. |
| `surface_failures`, `surface_designs` | Failed surface extractions (fits) and objects with complete surface measurements. |
| `joint_surface_designs`, `joint_surface_distance` | Object count and median distance (length) on the common main surface set. |
| `pair`, `n`, `available_pairs`, `missing_pairs`, `excluded_from_main` | Left/right models, objects compared, matched and missing object counts, and count outside the complete main set. The sampler file uses C/D. |
| `median_difference`, `median_ratio` | Median object-wise band error difference (left minus right, length) and ratio (left divided by right, unitless). |
| `wins`, `ties`, `losses` | Counts of objects with lower, equal or higher band error for the left model. |
| `surface_n`, `surface_median_difference` | Paired surface count and median left-minus-right distance difference (length). |
| `inference`, `p_exact`, `p_holm` | Test used, two-sided exact signed-rank p-value on log ratios and Holm-adjusted p-value across five contrasts per dataset. |

</details>

## Local setup

With Python 3.11 or 3.12, run these commands from the project root for a short CPU example.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py run --quick --device cpu --root work/torus
```
