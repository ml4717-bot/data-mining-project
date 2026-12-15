# Signed distance fields with local experts

Columbia University · Data Mining · Project 2

Philip Henriquez, Martin Lozano and Willard Anderson

A signed distance field gives the distance to an object's surface and indicates whether a point is inside or outside. We compared a single neural network with four mixtures of local experts to study how expert placement and attention affect reconstruction error and query time.

We ran 1,020 fits on RunPod across 10 ShapeNet airplanes and 10 Thingi10K objects. For each object and each of three seeds, we trained the baseline once and each mixture at 128, 256, 512 and 1,024 experts. The accompanying report presents the findings.

## Where to start

- **Review the study.** [experiments.ipynb](experiments.ipynb) rebuilds the comparisons on a CPU using the saved measurements. No meshes are needed.
- **Train a model.** [training.ipynb](training.ipynb) demonstrates all five models on a synthetic torus.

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

## Local setup

With Python 3.11 or 3.12, run these commands from the project root for a short CPU example.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py run --quick --device cpu --root work/torus
```
