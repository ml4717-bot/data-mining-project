# When do local experts improve signed distance fields?

Philip Henriquez, Martin Lozano and Willard Anderson

Columbia University · Data Mining · Project 2

[Report](report/report.pdf) · [Results notebook](experiments.ipynb) · [Measurements](results/study/runs.csv) · [Training example](training.ipynb)

We fitted a signed distance field to each of ten ShapeNet airplanes and ten Thingi10K objects. A local expert starts with a tangent plane and learns a correction. We wanted to know when combining these estimates beats a single neural network.

At 1,024 experts, adding a distance penalty to softmax changed the result on **all 20 objects**. Plain softmax lost to the single network on every object. With the penalty and farthest point sampling, the median paired reduction in near-surface error was **42.9% on ShapeNet and 42.7% on Thingi10K**. Surface distance improved on 19 objects. Section 7 looks at the exception.

![Median near-surface error by number of experts on the two datasets](report/figures/scaling.png)

| Model | What changes | Report |
|---|---|---|
| A | One neural network predicts distance directly | §3 |
| B | Softmax combines local estimates | §2 |
| C | Distant experts receive less weight | §4 |
| D | Random surface points take the place of farthest point sampling | §5 |
| E | A feature map lets us cache the mixture for repeated queries | §6 |

## Reproduce the comparisons

Open [experiments.ipynb](experiments.ipynb) to see the outputs. Run it from the extracted project folder with pandas and Matplotlib, or open it in Colab and upload the accompanying ZIP when prompted. The analysis reads [saved measurements](results/study/) and needs no GPU, model weights or meshes.

Each object has three seeds. For each seed we fit A once and B through E at 128, 256, 512 and 1,024 experts. This gives 1,020 fits. The main comparison uses 300 of them. We average the seeds within each object before comparing models.

## Follow the implementation

- [Sampling](moe_sdf/sampling.py) selects anchors. [Models](moe_sdf/models.py) implements the tangent estimates, attention and cache.
- [Training](moe_sdf/train.py) fits each object. [Metrics](moe_sdf/metrics.py) scores the field and extracts the surface.
- [Analysis](moe_sdf/analysis.py) pairs objects. [Benchmark](moe_sdf/benchmark.py) measures setup and warm queries separately.

To train the small torus example, use Python 3.11 or 3.12 from the project root.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py run --quick --device cpu --root work/torus
```

[Training notebook](training.ipynb) walks through the same example. [Method notes](docs/methodology.md) give the equations and data preparation. [GPU instructions](docs/gpu_setup.md) cover the full run and access to the source datasets.
