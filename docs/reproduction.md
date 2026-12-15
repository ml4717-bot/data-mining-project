# Reproducing the experiments

To check the results without a GPU, run [experiments.ipynb](../experiments.ipynb). It reads the [1,020 saved fits](../results/runs.csv).

## What we ran

We split 10 ShapeNet airplanes and 10 Thingi10K objects across RTX 4090 GPUs on RunPod. Training took 7.13 GPU-hours in total, or 7.71 including evaluation and other per-fit work. The GPUs ran in parallel.

For each object and seed (0, 1, 2), we fit one baseline and four mixtures at 128, 256, 512 and 1,024 experts. Each fit used 6,000 Adam updates with batches of 16,384 points. We used the same reference surface and test points for all models on each object.

We measured near-surface field error and surface distance. For each metric, we averaged the three seeds per object and reported the median across objects in each dataset. See the [model definitions](../moe_sdf/models.py) and [paired comparisons](../results/paired.csv).

## Run it again

Use Python 3.11 or 3.12 with CUDA-enabled PyTorch.

- **ShapeNetCore v2.** Register on Hugging Face, request access on the [ShapeNetCore page](https://huggingface.co/datasets/ShapeNet/ShapeNetCore) and accept the terms. After approval, download the airplane synset `02691156`. Save it locally as `data/02691156.zip` with entries `02691156/<model_id>/models/model_normalized.obj` for the [ten IDs](../moe_sdf/airplanes.csv). Each user needs authorized access. Do not redistribute the archive or meshes.
- **Thingi10K.** The preparation command downloads the [selected files](../moe_sdf/thingi.csv) from [Thingi10K](https://huggingface.co/datasets/Thingi10K/Thingi10K/tree/main/raw_meshes) as `raw_meshes/<object_id>.stl`. See the [manifest](../results/manifest.csv) for the individual licenses and checksums.

```bash
python -m pip install -r requirements.txt
python run.py fixture --device cuda
python run.py prepare --dataset thingi10k --root work/thingi
python run.py prepare --dataset shapenet --archive data/02691156.zip --root work/planes
python inspect_meshes.py --dataset thingi10k --root work/thingi
python inspect_meshes.py --dataset shapenet --root work/planes
```

Check the IDs against the [manifest](../results/manifest.csv) and inspect the slices in each `qc/` folder. We repaired all ten airplanes and four Thingi10K meshes. Repair can close openings or leave hollow sections.

These commands run on one GPU. To split a dataset across two GPUs, run its command twice, once on each device. Add `--shard 0/2` on the first and `--shard 1/2` on the second.

```bash
python run.py run --by-object --dataset thingi10k --root work/thingi --tier full --device cuda
python run.py run --by-object --dataset shapenet --root work/planes --tier full --device cuda
```

Measure query times on an idle GPU, then combine the results. Check `work/report/coverage.json` for 510 completed fits per dataset.

```bash
python run.py timing --device cuda --large --out work/timing.json
python run.py timing --device cuda --batch 16384 --out work/timing-bulk.json
python run.py report --tier full --infer --timing work/timing.json --out work/report \
  --inputs work/thingi/study/objects/thingi10k/*/exchange work/planes/study/objects/shapenet/*/exchange
```
