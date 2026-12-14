# Writing the report from the experiment records

The report command produces `findings.md` with measured tables and links to the figures. Keep a dated copy of the input exchange folders, the timing JSON, the exact source revision and the generated report directory together. A report snapshot can be rebuilt without meshes or weights. Rendering a new reconstruction requires the private worker files.

## Study questions

| Question | Comparison | Evidence |
|---|---|---|
| Does a mixture improve representation? | B versus A and C versus A at the matched parameter budget | Main table, paired differences and parameter counts |
| Does a distance penalty help? | C versus B | Same initial keys and surface points, paired band MAE |
| Does spreading anchors over the surface help? | C versus D | Band MAE, nearest-anchor distance and effective expert count at initialization and after training |
| How fast and how faithful is the learned feature gate? | E versus C as complete models, then E versus its own exact attention at fixed weights | Setup and warm latency, prediction gap, attention L1 and both E band errors |
| How does K change the result? | B through E across K, with A as a common reference | Scaling plots on matched designs and seeds, including smaller parameter counts at lower K |

## Evidence checks

1. Start with `coverage.json`. Identify datasets actually present, requested and enrolled objects, reserves, missing fits, failures and absent surfaces. Cross-check `manifest.csv` and `exclusions.csv`. An unavailable dataset needs an explicit explanation.
2. Use `runs.csv` to verify a value in `designs.csv` for each dataset. Average the same seeds within a design. Compare the median across designs with `summary.csv`. Keep the distinction between a median of paired differences and a difference of medians.
3. Show paired band error and paired surface distance together from `paired.csv`, including the two sample sizes and missing surfaces. Use the joint surface column of `summary.csv` in the main table. Use `sampler.csv` for the per-K comparison. Look for a change of sign after dropping each design in `effects.csv`. Avoid claims of significance unless the analysis assumptions hold and the adjusted result supports them.
4. Use `findings.md` for common-surface results. Inspect seed ranges, throughput and exclusions. Preserve a missing surface as a separate outcome. Include the checkpoint plots to show whether the fixed budget appears sufficient.
5. For timing, record hardware, batch, feature count, warmups, repetitions and spread from `figures/timing.json`. If the median warm saving per batch is positive, divide setup time by that saving and round up to estimate the number of batches needed to pay for the cache. Include both the saving and setup cost.
6. Use the first enrolled object's matched views and point selections where distribution is permitted. Identify each object's geometry route. Report sensitivity to repair, including a descriptive comparison with and without Thingi10K design file 1619332. During input checks its internal faces motivated restricting the forward displacement test to visible surfaces before any benchmark fitting. Keep the object in the primary analysis if it passes the shared rule. Label all figures with dataset, units, sample count and seeds.

## Suggested order

Open with the team members, contributions and research question. Derive the tangent correction, distance penalty and precomputed linear attention table. Describe the two cohorts, shared samples, anchor selection, training controls and metrics. Present the comparisons above separately for each dataset. End with failure cases, sensitivity to individual shapes, the effects of repair, the limited range of objects and the fixed training budget.

The [methods](../docs/methodology.md) include equations and sources. The [runbook](../docs/gpu_setup.md) covers reproduction. Keep the development examples separate from study results.
