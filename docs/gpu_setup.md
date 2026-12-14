# GPU runbook

Use one CUDA GPU for the pilot. Keep the source, Python environment and inputs fixed once the first benchmark fit starts. Use an on-demand Linux x86-64 PyTorch image with Python 3.11 or 3.12. Put both the checkout and `work/` on persistent storage. Reserve space for checkpoints, samples and geometry. The full queue can use over 11 GB just for fit outputs.

Use only an authorized environment for ShapeNet. Keep meshes, checkpoints, slices and private reconstructions with the authorized operator. Transfer a reviewed source ZIP without credentials or a Git directory. Before renting, check the hourly quote, configure spending controls and schedule a stop. Ending a Python process leaves the machine running.

## 1. Verify one GPU

From the extracted project root, check that the image has CUDA-enabled PyTorch. Preserve the host's CUDA packages. If installation proposes replacing them, stop and check the image.

```bash
nvidia-smi
python -m pip install --dry-run -r requirements.txt
python -m pip install -r requirements.txt
python -c "import torch, igl.copyleft.cgal; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()"
mkdir -p work
python -m pip freeze > work/environment.txt
python -m unittest discover -s tests
python run.py fixture --device cuda
python run.py run --quick --tier full --device cuda --root work/check
python run.py run --quick --tier full --device cuda --root work/check
```

The fixture checks predictions against CPU tensors. Expect 51 completed fits and then 51 skips. These short checks use a procedural torus. Keep them separate from research results. If benchmark inputs are pending, time five full-length procedural fits instead of waiting on a paid GPU.

```bash
python run.py run --dataset demo --root work/pilot --tier core --device cuda
python run.py forecast --inputs work/pilot/study/exchange --objects 10 --workers 1 --price 1.09
```

Test recovery in a separate demo root. Interrupt after the first `state.pt` appears, repeat the same command and check for a positive `resumed_at` and matching final errors against the uninterrupted demo. Investigate discrepancies before scaling. Use the measured real-object times below to refine the estimate.

On one idle GPU measure cache construction separately from warm inference. Run these commands separately to bound memory use. Each sweep randomizes measurement order within rounds. The first covers up to 16,384 experts and the second measures larger batches through 1,024 experts.

```bash
python run.py timing --device cuda --large --out work/timing.json
python run.py timing --device cuda --batch 16384 --out work/timing-bulk.json
```

## 2. Prepare and inspect inputs on CPU

Prepare each dataset once on its authorized host. This can start before renting a GPU. The public command fetches only the selected objects. For offline use place the STL files in `work/thingi/raw/thingi10k/` by ID before preparing.

```bash
python run.py prepare --dataset thingi10k --root work/thingi
python inspect_meshes.py --dataset thingi10k --root work/thingi
```

Use an authorized ZIP containing the ten paths `02691156/<model_id>/models/model_normalized.obj` in [airplanes.csv](../moe_sdf/airplanes.csv). Textures and materials are unnecessary. If the ZIP contains only the selected ten, document the selection as a fixed list. Only a complete category archive can verify the original sampling stride.

```bash
python run.py prepare --dataset shapenet --archive /path/to/02691156.zip --root work/planes
python inspect_meshes.py --dataset shapenet --root work/planes
```

- Check the ten enrolled IDs, source hashes and exclusions in each root's `qc/` directory. A network error can substitute a reserve on Thingi10K. Resolve any unintended substitution in a fresh root. Airplanes have no substitutes.
- Review **every** PNG and `summary.json` in `qc/<dataset>-inspection/`. Dark regions indicate the interior. Thin walls or outside points hidden in all 14 ray directions are warnings. Intentional cavities and deep concavities can trigger them. Center slices can miss off-center defects.
- Compare suspect slices with the source before any fit. Retain intentional cavities and disclose them. Pause that dataset on an unexplained hollow fuselage or missing component and resolve the reference before training. Never change enrollment based on model scores. Report unfilled slots and keep results descriptive when a requested slot is unfilled or fewer than eight designs remain.
- For hosts without shared storage, copy only authorized prepared inputs (`raw/`, `cache/`, `manifests/`, `qc/`) to fresh roots in the same approved environment. Verify identical manifests and software on all workers for a dataset.

## 3. Pilot one object per dataset

The GPU commands below use **one output folder per object**. Each worker reads the same prepared inputs. Keep `--by-object` on every research command. The notebook's single-worker layout uses its own separate root.

```bash
python run.py run --by-object --pilot --dataset thingi10k --root work/thingi --tier core --device cuda
python run.py run --by-object --pilot --dataset shapenet --root work/planes --tier core --device cuda
```

Each command trains five models on the first enrolled object at 6,000 updates. Rerunning skips completed fits. Look in each object's `exchange/records/*.json` for `peak_cuda_allocated_bytes`, `elapsed_s`, `resumed_at` and `status`. Keep accuracy scores hidden while choosing the tier. Preserve checkpoints for diagnostics and recovery.

## 4. Forecast and release one tier at a time

Run a forecast for each dataset. Replace example worker counts, per-GPU hourly prices, enrolled counts and time windows with your actual values.

```bash
python run.py forecast --inputs work/thingi/study/objects/thingi10k/*/exchange --objects 10 --workers 2 --price 1.09 --minutes 300
python run.py forecast --inputs work/planes/study/objects/shapenet/*/exchange --objects 10 --workers 2 --price 1.09 --minutes 300
```

The forecast uses the slowest uninterrupted pilot by method, substitutes 1,024-expert times for unmeasured K, budgets preparation per stage and divides the longest workload by 0.75 before adding 45 minutes. It estimates a fresh queue. For a shared four-GPU rental running both datasets concurrently, multiply the **longer** forecast in hours by the **whole machine** hourly price. For separate independently stopped rentals add the two costs. Allow for installation, enrollment, storage, transfers and work already billed.

Start with `core` everywhere. After checking coverage and time, advance all workers to `main`, then `hybrid`, then `full`. Each worker finishes the requested tier for an object before visiting the next. Jumping directly to full puts cohort coverage at risk. Completed fits carry forward.

## 5. Parallel example

Use one terminal per GPU, preferably in tmux. On a single authorized four-GPU machine with both datasets prepared, the first two GPUs handle alternating designs and the other two handle alternating airplanes. Use device 0 on each separate single-GPU host. For a single worker omit `--shard`. A pilot remains in its object's folder.

```bash
CUDA_VISIBLE_DEVICES=0 python run.py run --by-object --dataset thingi10k --root work/thingi --tier core --shard 0/2 --device cuda
CUDA_VISIBLE_DEVICES=1 python run.py run --by-object --dataset thingi10k --root work/thingi --tier core --shard 1/2 --device cuda
CUDA_VISIBLE_DEVICES=2 python run.py run --by-object --dataset shapenet --root work/planes --tier core --shard 0/2 --device cuda
CUDA_VISIBLE_DEVICES=3 python run.py run --by-object --dataset shapenet --root work/planes --tier core --shard 1/2 --device cuda
```

Never assign the same object to concurrent workers. Use the same accelerator model and environment to resume. Each object retains its original partition even when the GPU count changes between completed tiers. The worker retries a transient I/O error once. A recorded failed fit stops that object, continues to the next and returns exit 2 at the end. Unexpected exceptions and mismatched inputs still halt the worker. Inspect logs periodically. A soft `--minutes 90` limit stops admitting new fits after 90 minutes and returns exit 3 for unfinished work. An active fit finishes. The provider must stop billing separately.

## 6. Collect and verify

Copy only approved `exchange` directories, keeping each object's manifests and records together. Use the highest attempted tier. Use a fresh report directory each time. The example assumes both datasets are present and the full tier has started.

```bash
python run.py report --inputs work/thingi/study/objects/thingi10k/*/exchange work/planes/study/objects/shapenet/*/exchange --tier full --timing work/timing.json --out work/report
python run.py visualize --dataset thingi10k --root work/thingi --out work/private-figures
```

Check `coverage.json`, `ledger.csv`, `exclusions.csv` and `findings.md`. Verify one value per dataset against `runs.csv`. Inspect joint surface counts, paired differences and the C/D comparison in `sampler.csv`. See the [report guide](../report/README.md) before considering inference. Do not merge contradictory attempts. For a failed object preserve its logs and receipts, correct the issue, rerun in a clean root and disclose any rerun. Keep a private backup before ending the rental and check for remaining storage charges.
