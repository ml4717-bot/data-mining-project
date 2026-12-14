# Development checks

These measurements check training, evaluation and file handling. We keep them separate from our comparisons on the two benchmark cohorts. All development fits here used seed 0 and the Apple GPU through PyTorch MPS.

## Input quality

[Geometry checks](geometry.csv) cover the ten primary Thingi10K files before fitting. Six retained their source surface and four used a repaired exterior. All ten passed the reference checks without a reserve. We built and reloaded the full sample pools for each object and checked the arrays for finite values. This table contains geometry diagnostics only.

## Short training

[Fit records](smoke.csv) · [Checkpoint curves](smoke-curves.csv)

Each object received the ordinary SDF and all four mixtures at 128, 256, 512 and 1,024 experts. The 51 fits used 100 updates, a batch of 256 and a 40³ grid. Six sheet fits returned no zero surface. We retained their field scores and left mesh distances empty.

The torus and open sheet are procedural. The third object is Thingi10K file 100028, battery door mounts from [Thing 33732](https://www.thingiverse.com/thing:33732) by northshore, licensed under Creative Commons Attribution-ShareAlike. The design is outside the benchmark. We distribute numerical measurements only.

## Full training budget on two examples

[Pilot measurements](pilots.csv) · [Checkpoint curves](pilots-curves.csv)

We trained five models on each example with 6,000 updates, a batch of 16,384 and a 256³ reconstruction grid. All four mixtures used 1,024 experts. The images use the same camera, scale and lighting within each panel. Band MAE is measured in normalized distance units.

![Reference torus and its five learned zero sets](torus.png)

![Reference repaired sheet and its five learned zero sets](sheet.png)

The sheet begins as an open rectangle. Our reference is the thin closed shell obtained from the repair step. C and D both have low band error, yet their reconstructions include small detached fragments below the sheet in this view. Their surface distances are larger than A's. The example illustrates why we record both metrics.

### Sensitivity to the attention formula

We held E's trained weights fixed and switched its random-feature gate to the corresponding exact spatial softmax. This changes the prediction substantially on both examples. The exact gate was never trained separately here.

| Example | E band MAE | Exact gate band MAE | Mean absolute prediction gap | Attention L1 |
|---|---:|---:|---:|---:|
| Torus | 0.000335 | 0.05024 | 0.05033 | 0.651 |
| Sheet | 0.0000390 | 0.01346 | 0.01407 | 1.204 |

## Query timing on the Mac

[Raw measurements](timing.json) include 20 synchronized repetitions after five warmups for every setting. We use synthetic sphere anchors, batches of 1,024 positions and 256 positive features. Error bars mark the first and third quartiles. The warm query and cache construction have different vertical scales. These measurements describe this device only.

![Warm query and cache construction latency](timing.png)

We shuffle the order of the settings in every round. E's median warm latency ranged from 0.81 to 0.87 ms across 64 to 16,384 experts. The fixed-size cache removes the expert dimension from the query calculation. Wall time can still vary with system load and device behavior. A [second sweep](timing-bulk.json) used batches of 16,384 queries up to 1,024 experts.

## Short checks on the selected objects

All ten Thingi10K designs and all ten selected ShapeNet airplanes passed local preparation and cross-section review. All ten airplane references required repair. We exercised the per-object queue on the Mac with 12 updates per fit, a batch of 256 and a 40³ grid. All 100 fits returned records and 11 had no zero surface. We used these runs only to verify execution, merging and missing-surface reporting. The study requires 6,000 updates and a 256³ grid.

## Local verification

On macOS with Python 3.12, the seven code cells in the notebook completed with the default research switches off. The forward check compared identical CPU and MPS tensors. The maximum absolute prediction discrepancy was 2.38 × 10⁻⁷. A separate CPU exercise used ten synthetic objects in the expected archive layout, stopped after two pilot fits, resumed the remaining three and merged two worker folders into 50 unique fits. Another short run exercised all 51 scheduled fits on one torus and skipped all 51 on restart. These tests do not establish real airplane availability or CUDA throughput.

## Reproduction

```bash
python verify.py --device mps --root work/checks
python verify.py --device mps --root work/checks --long --figures
python run.py timing --device mps --large --out work/checks/timing.json
python run.py timing --device mps --batch 16384 --out work/checks/timing-bulk.json
```

Use `--device cpu` or `--device cuda` on other platforms. The first command fetches only the public development STL if missing. The second uses generated objects. The short run and the full-budget examples share no training records. Timings include training and evaluation in `elapsed_s` and exclude object preparation. They should not be used to forecast a CUDA rental. The examples predate final changes to input validation and job handling. Their records stay outside the research exchange format.
