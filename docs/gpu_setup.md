# GPU runbook

We split by object. One process owns all methods and seeds for an object. Each GPU uses its own work directory, and all workers use the same source ZIP, environment and input manifest. Keep the experiment private until the team reviews what can be released.

## 1. Start with one GPU

Use a Linux x86-64 image with Python 3.11 or 3.12, CUDA-enabled PyTorch and a persistent working directory. For a first test we would choose a 24 GB GPU if available. A pilot measures whether the machine has enough memory. GPU memory alone does not establish throughput. Preparing meshes and measuring distances also use the CPU and system RAM.

- **RunPod** · Pick an on-demand Pod with a PyTorch image. Keep the checkout and work directory on storage that will persist if the process restarts.
- **Vast.ai** · Use an on-demand PyTorch instance. Compare the full hourly quote and transfer charges. Verify the storage location before training.
- **Colab** · Open [the notebook](../experiments.ipynb), select a GPU and upload the trusted source ZIP if requested. The demonstration is safe to run before configuring experiment data. Set `MOUNT_DRIVE` for a private Drive location. Run preparation before enabling the launch cell. A runtime reset requires restoring the same source and environment.

Only use an approved environment for ShapeNet. Keep that archive, caches, checkpoints and reconstructed geometry with its authorized operator. Never copy credentials into notebook cells or a command history. When using a third-party host, transfer a reviewed source ZIP without the Git directory. Before starting, set a provider-side stop time and spending limit. Reserve funds for installation, idle time, storage and transfer. A process stopping does not terminate a rented machine.

From the extracted project root in the active PyTorch environment, run

```bash
nvidia-smi
python -m pip install -r requirements.txt
python -c "import torch, igl.copyleft.cgal; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
python run.py fixture --device cuda
python run.py run --quick --device cuda --root work/check
python run.py timing --device cuda --out work/timing.json
```

The last command times 64, 128, 256, 512 and 1,024 experts on an idle GPU with no training. Add `--large` for 4,096 and 16,384 if memory permits. Keep the same query batch for all sizes. Archive the timing file separately. Run the sweep once on a consistent device. Always specify `--device cuda` on a rented GPU so the program stops if CUDA is unavailable.

## 2. Prepare and inspect the objects

Each worker uses the same full list for its assigned dataset. Set a unique private root for each worker. The examples use folders relative to the checkout. Choose a persistent location on the host. If the same root is reused, its manifest stays locked.

**Public Thingi10K**

```bash
python run.py prepare --dataset thingi10k --root work/thingi
```

This retrieves only the selected public objects. To work offline, put the STL files in `work/thingi/raw/thingi10k/` named by ID. Allow space for the cache, 256³ meshes and local checkpoints. Review `work/thingi/qc/thingi10k.json` and confirm exclusions before launching. A network interruption can affect selection. If the list differs between hosts, reconcile inputs and prepare a fresh root before fitting.

**ShapeNetCore airplanes**

```bash
python run.py prepare --dataset shapenet --archive /path/to/02691156.zip --root work/planes
```

The ZIP must contain `02691156/<model_id>/models/model_normalized.obj` for all [ten exact IDs](../moe_sdf/airplanes.csv). Do not pad or truncate an ID. Geometry is read without materials. Look at the enrolled and excluded IDs and the displacement fields in `work/planes/qc/shapenet.json`. Confirm the ten labels against the archive before starting either production queue. If any object is missing, check the distribution and the reported ID. Do not silently switch categories or substitute airplanes.

## 3. Time the first complete object

Run one command per dataset on the designated machine. The following jobs use the actual 6,000-update budget. The pilot is limited to the first assigned object. Repeating it completes outstanding fits on that object only.

```bash
python run.py run --dataset thingi10k --root work/thingi --tier core --pilot --device cuda
python run.py run --dataset shapenet --root work/planes --tier core --pilot --device cuda
```

If testing before the real data is available, choose a separate procedural pilot instead.

```bash
python run.py run --dataset demo --limit 2 --root work/pilot --tier core --device cuda
```

Use only completion status, numerical checks, memory, elapsed times and hardware to size the queue. Keep scores and reconstructed surfaces hidden until scope is fixed. The field `peak_cuda_allocated_bytes` measures peak PyTorch allocation during a fit. Leave room for the CUDA runtime and other processes. After the first object, choose a fixed partition before starting a second object. Time the second object on that partition before starting a long queue. Include completed research jobs only when the protocol is unchanged. Procedural examples never enter the research cohort.

## 4. Estimate cost and select the queue

Use the current hourly price per worker. The example uses a hypothetical $0.50, two identical workers and a five-hour window. Replace these numbers.

```bash
python run.py forecast --inputs work/thingi/study/exchange --objects 10 --workers 2 --price 0.50 --minutes 300
```

Use the exchange folder produced by `run.py run`. The separate development CSV from `verify.py` cannot be used for forecasting. The output models a fresh queue. It uses the slowest uninterrupted pilot per method and K and substitutes the 1,024-expert measurement where a smaller K is unmeasured. It divides the longest worker estimate by 0.75 and adds 45 minutes. The estimate includes one sample preparation or reload per stage and object. Missing reload times use the slowest first-stage preparation. Account separately for prior work, enrollment, mesh repair, restarts, storage and transfer. Do not interpret a projection as a guarantee. Check measured progress after each new configuration.

One worker can continue from its current root. Start at `core`, then change the tier to `main`, `hybrid` or `full`. Previously completed jobs with matching identities are skipped.

```bash
python run.py run --dataset thingi10k --root work/thingi --tier core --device cuda
# After both core queues pass inspection, change --tier core to --tier main.
```

Only advance when the preceding tier is complete for both datasets. Unlike `--pilot`, `--max-jobs` counts new attempts on each invocation. A planned `--max-jobs` stop returns exit code 0 with status `incomplete` if more fits remain. A time cutoff returns exit code 3 when it leaves work pending. Use `--minutes 90` to stop admitting new fits after 90 minutes. A fit already started runs to completion. This option cannot enforce a spending limit.

## 5. Use multiple GPUs

Choose a fixed worker count before the main queue. For example, two workers splitting ten designs own indices 0, 2, 4, 6, 8 and 1, 3, 5, 7, 9 respectively. Each index is an object slot in the locked manifest. The first worker may reuse the five completed pilot jobs on slot 0. If more slots have already been processed on an unsharded root, continue with a single worker for that dataset. Avoid reassigning a partly completed object.

Run these commands in separate terminals, one per GPU. On separate single-GPU hosts use local device 0 on both. Each private root must have the same enrolled list. For ShapeNet, prepare each root with the authorized archive first. Use an identical software image. Check that the manifest files match before launching. For local private roots on the same host, run

```bash
python run.py prepare --dataset thingi10k --root work/thingi-1
cmp work/thingi/manifests/thingi10k.json work/thingi-1/manifests/thingi10k.json
```

If the files differ, stop before training. An authorized operator can copy the original private `raw`, `manifests`, `qc` and `cache` directories to a fresh root within the same approved environment. Leave prior runs and checkpoints in their original roots.

```bash
# Register the partition on worker zero. Its five existing fits are reused.
CUDA_VISIBLE_DEVICES=0 python run.py run --dataset thingi10k --root work/thingi --tier core --shard 0/2 --device cuda --pilot
# Check the first block on the second GPU before releasing either queue.
CUDA_VISIBLE_DEVICES=1 python run.py run --dataset thingi10k --root work/thingi-1 --tier core --shard 1/2 --device cuda --pilot
# After checking both pilots, complete only the core tier.
CUDA_VISIBLE_DEVICES=0 python run.py run --dataset thingi10k --root work/thingi --tier core --shard 0/2 --device cuda
CUDA_VISIBLE_DEVICES=1 python run.py run --dataset thingi10k --root work/thingi-1 --tier core --shard 1/2 --device cuda
```

To divide each dataset over four GPUs, use `0/4` through `3/4` with four private roots and one visible GPU per process. A group of four GPUs across both datasets can use two per dataset. Access restrictions still apply.

## 6. Recover and collect

- A checkpoint includes optimizer, scheduler, random generator, step, model, source configuration and device information. Reissue the same command in the same environment and root. Completed records are skipped. Incomplete fits resume at the most recent saved checkpoint.
- The application retries a transient I/O failure once. An out-of-memory error or persistent failure halts the worker with exit code 2. Inspect local diagnostics. Preserve failed records separately. Resolve the cause and use a clean root for a new attempt. Supply only the rebuilt shard to the report and disclose the failed attempt in the write-up. Conflicting records cannot be merged. Do not silently adjust batch size, precision or source during the study.
- For a verified protocol problem use a new root and regenerate every affected comparison. A job with no zero surface can have a valid field error. Preserve it.
- Copy only approved `study/exchange` directories to the analysis machine. Keep the subdirectories `manifests` and `records` together. Keep inputs from different workers in distinct directories. Separately copy the permitted timing JSON.
- Verify the copies and back up private checkpoints before terminating a rental. Check for billable attached storage after shutdown.

## 7. Generate the study tables

Use the highest scheduled tier for the coverage ledger. Changing the requested report tier never trains a model. Use a new output directory for each snapshot.

```bash
python run.py report --inputs work/thingi/study/exchange work/planes/study/exchange --tier full --timing work/timing.json --out work/report
python run.py visualize --dataset thingi10k --root work/thingi --out work/private-figures
```

Add extra worker exchange paths after `--inputs`. Visualization needs the private files on the worker owning the first enrolled object. Inspect `coverage.json`, `ledger.csv`, `manifest.csv`, `exclusions.csv`, `runs.csv`, `designs.csv`, `summary.csv`, `paired.csv`, `effects.csv`, `provenance.json` and `figures/`. Empty cells indicate unavailable measurements. Open `findings.md` for the measured tables. Check receipts for failed pairs and the count of complete designs. See [analysis details](methodology.md) before enabling `--infer`.
