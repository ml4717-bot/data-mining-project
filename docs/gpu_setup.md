# Reproducing the GPU experiments

We ran 1,020 fits on seven RunPod RTX 4090 GPUs. The [analysis notebook](../experiments.ipynb) needs only the measured tables. The commands below retrain the models.

## Environment and data

Use Python 3.11 or 3.12 with CUDA-enabled PyTorch. Our [timing record](../results/study/timing.json) includes package versions. Keep the same software, accelerator type and prepared inputs when resuming a run. Allow at least 11 GB for fit outputs plus space for inputs and caches.

```bash
python -m pip install -r requirements.txt
python run.py fixture --device cuda
python run.py prepare --dataset thingi10k --root work/thingi
python inspect_meshes.py --dataset thingi10k --root work/thingi
python run.py prepare --dataset shapenet --archive data/02691156.zip --root work/planes
python inspect_meshes.py --dataset shapenet --root work/planes
```

The first preparation command downloads the selected Thingi10K files. For ShapeNet, supply an authorized archive containing `02691156/<model_id>/models/model_normalized.obj` for each [airplane](../moe_sdf/airplanes.csv). Keep meshes, reconstructions and weights in authorized storage. The submission ZIP contains measurements and IDs only for ShapeNet.

Compare the enrolled IDs and hashes with [our manifest](../results/study/manifest.csv). Inspect the slices in each root's `qc/` folder. The exterior repair can seal openings or leave a hollow fuselage. Resolve discrepancies before fitting.

## Fit the models

Run one pilot per dataset. Each pilot fits A through E for seed 0 on one object. Completed fits carry forward.

```bash
python run.py run --by-object --pilot --dataset thingi10k --root work/thingi --tier core --device cuda
python run.py run --by-object --pilot --dataset shapenet --root work/planes --tier core --device cuda
python run.py run --by-object --dataset thingi10k --root work/thingi --tier full --device cuda
python run.py run --by-object --dataset shapenet --root work/planes --tier full --device cuda
```

These commands work sequentially on a single GPU. To parallelize a dataset, use separate terminals with distinct devices and disjoint partitions, for example `CUDA_VISIBLE_DEVICES=0` with `--shard 0/2` and `CUDA_VISIBLE_DEVICES=1` with `--shard 1/2`. Assign each object to one worker at a time. Preserve its output directory when resuming. Check failed runs and collect all exchange directories before reporting.

## Measure and combine

Use an otherwise idle GPU for timing. The first sweep varies the number of experts up to 16,384. The second varies it up to 1,024 with larger batches.

```bash
python run.py timing --device cuda --large --out work/timing.json
python run.py timing --device cuda --batch 16384 --out work/timing-bulk.json
python run.py report --inputs work/thingi/study/objects/thingi10k/*/exchange work/planes/study/objects/shapenet/*/exchange --tier full --timing work/timing.json --out work/report --infer
```

Check `coverage.json` for 510 fits per dataset and compare `runs.csv` and `paired.csv` with [the saved tables](../results/study/). Appendix A discusses the assumptions behind the optional signed-rank tests requested by `--infer`. Omit that flag for descriptive results alone.
