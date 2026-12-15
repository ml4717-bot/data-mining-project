# When do local experts improve signed distance fields?

Philip Henriquez, Martin Lozano and Willard Anderson

Columbia University · Data Mining · Project 2

[Results notebook](experiments.ipynb) · [Measurements](results/runs.csv) · [Training example](training.ipynb)

We fitted a signed distance field to each of ten ShapeNet airplanes and ten Thingi10K objects. A local expert starts with a tangent plane and learns a correction. We wanted to know when combining these estimates beats a single neural network.

At 1,024 experts, adding a distance penalty to softmax changed the result on **all 20 objects**. Plain softmax lost to the single network on every object. With the penalty and farthest point sampling, the median paired reduction in near-surface error was **42.9% on ShapeNet and 42.7% on Thingi10K**. Surface distance improved on 19 objects. The [results notebook](experiments.ipynb) examines the exception, Thingi10K object 82326.

![Median near-surface error by number of experts on the two datasets](results/scaling.png)

| Model | What changes |
|---|---|
| A | One neural network predicts distance directly |
| B | Softmax combines local estimates |
| C | Distant experts receive less weight |
| D | Random surface points take the place of farthest point sampling |
| E | A feature map lets us cache the mixture for repeated queries |

## Reproduce the comparisons

Open [experiments.ipynb](experiments.ipynb) to see the outputs. Run it from the extracted project folder with pandas and Matplotlib, or open it in Colab and upload the accompanying ZIP when prompted. The analysis reads [saved measurements](results/) and needs no GPU, model weights or meshes.

Each object has three seeds. For each seed we fit A once and B through E at 128, 256, 512 and 1,024 experts. This gives 1,020 fits. The main comparison uses 300 of them. We average the seeds within each object before comparing models.

## Follow the implementation

- [Sampling](moe_sdf/sampling.py) selects anchors. [Models](moe_sdf/models.py) implements the tangent estimates, attention and cache.
- [Training](moe_sdf/train.py) fits each object. [Metrics](moe_sdf/metrics.py) scores the field and extracts the surface.
- [Analysis](moe_sdf/analysis.py) pairs objects. [Benchmark](moe_sdf/benchmark.py) measures setup and warm queries separately.

## Local setup

Use Python 3.11 or 3.12. The same [requirements file](requirements.txt) covers both notebooks and training. From the project root, install the dependencies, run the tests and fit a small torus on the CPU.

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python run.py run --quick --device cpu --root work/torus
```

The [training notebook](training.ipynb) walks through the torus example. See [Reproducing the experiments](docs/reproduction.md) for the datasets, GPU setup and full run.
