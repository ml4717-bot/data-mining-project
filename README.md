# Mixture-of-Experts Signed Distance Fields

We fit a signed distance function to each 3D object. At any query point the function predicts distance to the surface, with a negative sign inside. The zero level set gives us a reconstructed mesh.

Can local experts improve on one network of the same size? We give each expert a surface point and its normal, then train it to correct the distance to that point's tangent plane. We test how the choice of points and the attention rule affect accuracy. We also measure how much setup time a cached attention model needs and how quickly it can answer repeated queries.

[Methods and equations](docs/methodology.md) · [GPU instructions](docs/gpu_setup.md) · [Notebook](experiments.ipynb) · [Open in Colab](https://colab.research.google.com/github/ml4717-bot/data-mining-project/blob/sdf-study/experiments.ipynb) · [Development checks](results/public/README.md)

![Torus reference and five development reconstructions](results/public/torus.png)

*Development example with 6,000 updates on a procedural torus. The two benchmark cohorts are evaluated separately.*

## Try it on a torus

Use Python 3.11 or 3.12 on Linux or macOS. On a GPU host start in its CUDA-enabled PyTorch environment and follow the [runbook](docs/gpu_setup.md). For a local example start at the repository root.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py plan
python run.py fixture
python run.py run --quick --root work/example
python run.py timing --quick --out work/timing-quick.json
python run.py report --quick --inputs work/example/quick/exchange --timing work/timing-quick.json --out work/quick-report
python run.py visualize --quick --root work/example --out work/quick-report/figures
```

Look for five completed fits in `work/quick-report/coverage.json`. Open `summary.csv` and the `figures` folder. Repeating the training command should skip all five. The example uses just 12 updates, so some networks may never cross zero. The report preserves field errors and marks missing surfaces. Choose a fresh output directory when regenerating a report.

For the tested Mac environment use Python 3.12 with [the dependency lock](requirements-macos.lock). For a local Jupyter kernel also install [the notebook dependencies](requirements-notebook.txt).

The notebook calls the same package and launcher. For a private checkout you can open `experiments.ipynb` in Colab and upload the matching source ZIP in the first cell. **Run all** runs a demonstration by default. Training on real objects requires enabling the research controls.

## What we compare

| Method | Attention and surface points | Trainable parameters at the main setting |
|---|---|---:|
| A | Ordinary SDF network | 413,803 |
| B | Softmax with farthest point sampling | 414,177 |
| C | Distance-modulated softmax with the same points | 415,201 |
| D | Same model as C with independent area-uniform points | 415,201 |
| E | Spatial linear attention with 256 random features and the points from B | 415,202 |

The main setting uses 1,024 experts for B through E. A has no experts. We train A once per object and seed. E trains through a fixed random projection. We switch to its exact spatial attention formula at the same learned weights to measure how much its predictions depend on those features. We measure warm queries separately from the cost of building the cache.

Our primary outcome is mean absolute error on held-out near-surface queries with true distance within ±0.1. We show surface distance on jointly successful designs beside field error and count missing surfaces. We also measure normal agreement, occupancy, expert utilization and runtime. Each object is one unit of analysis, even when we train it with three seeds.

## Experiment schedule

We use ten [Thingi10K designs](moe_sdf/thingi.csv) and ten [ShapeNetCore airplanes](moe_sdf/airplanes.csv). The numbers below are cumulative targets for complete cohorts. Actual coverage comes from saved run records.

| Tier | Work added | Fits per object | Both datasets |
|---|---|---:|---:|
| `core` | A through E at the main setting, seed 0 | 5 | 100 |
| `main` | Main comparison with seeds 1 and 2 | 15 | 300 |
| `hybrid` | B through E with 128, 256 and 512 experts, seed 0 | 27 | 540 |
| `full` | Smaller expert counts with seeds 1 and 2 | 51 | 1,020 |

Generate the exact per-object schedule with `python run.py plan --json work/schedule.json`. Enroll each dataset once. Lock the input list and review the private slices from `inspect_meshes.py` before starting. For GPU queues use `--by-object` to isolate outputs and keep one shared input cache per dataset. Use the same source and environment to resume. Start with one five-fit block on each machine, measure its time and check the forecast before committing to the full queue.

## Data and outputs

- [Thingi10K](https://huggingface.co/datasets/Thingi10K/Thingi10K) supplies individual public STL files. Check the per-object license. The first ten entries are the primary designs. The remaining entries are ordered reserves.
- [ShapeNet](https://shapenet.org/) requires authorized local access to `02691156.zip`. The operator checks the ten IDs against the archive. No meshes or credentials are included.
- Keep each worker's `work/` directory private. Combine only approved exchange folders from the same protocol. GPU queues use `study/objects/<dataset>/<id>/exchange` and single-folder runs use `study/exchange`. The analysis checks receipts, reports missing jobs and keeps datasets separate. The [report guide](report/README.md) maps the tables to the research questions.
- [Development examples](results/public/README.md) exercise the software on separate objects. They are excluded from the benchmark.

## Code map

| Files under `moe_sdf/` | Responsibility |
|---|---|
| `data.py`, `geometry.py`, `sampling.py` | Select and verify inputs, construct a reference surface, sample labels and anchors |
| `models.py`, `train.py`, `metrics.py` | Define the networks, fit fixed budgets, extract meshes and evaluate |
| `protocol.py`, `worker.py`, `fixture.py` | Schedule, validate devices, checkpoint, resume and merge |
| `benchmark.py`, `forecast.py` | Measure latency and estimate fresh queue costs |
| `analysis.py`, `visuals.py` | Generate coverage, paired comparisons and figures |

See [methodology and references](docs/methodology.md) for the loss, model derivation, controls, limitations and sources.
