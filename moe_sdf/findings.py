"""Write a compact, human-readable companion to the complete CSV tables."""

from statistics import median

from .protocol import KS, LABELS, read_json


def _cell(x):
    if x is None:
        return "—"
    return f"{x:.5g}" if isinstance(x, float) else str(x)


def _table(lines, headers, values):
    def row(items):
        return "| " + " | ".join(_cell(x) for x in items) + " |"

    lines.extend([row(headers), row(["---"] * len(headers))])
    lines.extend(row(items) for items in values)
    lines.append("")


def sampler_pairs(details, dataset):
    """Compare C and D on the same designs and seeds at every expert count."""
    grid = [r for r in details if r["dataset"] == dataset and r["scope"] == "scaling"]
    if not grid:
        return []
    values = {(r["object_id"], r["method"], r["k"]): r["band_mae"] for r in grid}
    ids = sorted({r["object_id"] for r in grid})
    rows = []
    for k in KS:
        delta = [values[i, "C", k] - values[i, "D", k] for i in ids]
        rows.append(
            dict(
                dataset=dataset,
                k=k,
                seeds=grid[0]["seeds"],
                n=len(delta),
                median_difference=median(delta),
                wins=sum(d < 0 for d in delta),
                ties=sum(d == 0 for d in delta),
                losses=sum(d > 0 for d in delta),
            )
        )
    return rows


def write_findings(dest, coverage, details, summary, paired, timing):
    lines = ["# Signed distance field measurements", ""]
    if coverage["mode"] == "quick":
        lines.extend(["**Software check only.** Reduced samples, grid and training budget.", ""])
    else:
        for dataset in ("thingi10k", "shapenet"):
            if dataset not in coverage["by_dataset"]:
                lines.extend(
                    [
                        f"**Missing benchmark cohort** · {dataset} has no exchange in this snapshot.",
                        "",
                    ]
                )
    lines.extend(
        [
            f"Requested tier **{coverage['tier']}**. See [job ledger](ledger.csv) and [input exclusions](exclusions.csv).",
            "",
            "Counts of pending and failed fits refer to enrolled designs. Unfilled input slots appear separately.",
            "",
        ]
    )
    for ds, stats in coverage["by_dataset"].items():
        enrollment = coverage["enrollment"][ds]
        lines.extend([f"## {ds}", ""])
        if ds == "demo":
            lines.extend(["Procedural examples are excluded from the benchmark.", ""])
        lines.extend(
            [
                f"{enrollment['enrolled']} of {enrollment['requested_slots']} requested objects enrolled. "
                f"{enrollment['reserves_used']} reserves used. "
                f"{enrollment['unenrolled_fits']} fits unavailable before training.",
                "",
                f"{stats['ok']} completed, {stats['failed']} failed, {stats['missing']} missing.",
                "",
            ]
        )
        rows = [r for r in summary if r["dataset"] == ds and r["scope"] == "main"]
        if coverage["mode"] == "study" and ds != "demo" and (not rows or rows[0]["designs"] < 5):
            lines.extend(
                ["**Exploratory only.** Fewer than five designs have complete matched results.", ""]
            )
        if not rows:
            lines.extend(
                ["No complete five-method comparison yet. See [available pairs](paired.csv).", ""]
            )
            continue
        if coverage["tier"] != "core" and rows[0]["seeds"] == "0":
            lines.extend(
                [
                    "**Incomplete three-seed comparison.** Main and paired results use only seed 0. "
                    "See complete_triplets in summary.csv for designs with all three seeds, if any.",
                    "",
                ]
            )
        lines.extend(
            [
                "### Main comparison",
                "",
                f"Matched designs **{rows[0]['designs']}**. Seeds **{rows[0]['seeds']}**. "
                "We average across seeds per design and report medians across designs. "
                "B through E use 1,024 experts. A has no experts.",
                "",
                f"Surface distance uses {rows[0]['joint_surface_designs']} jointly successful designs "
                "with a surface for every method and matched seed. Missing surfaces still contribute field errors.",
                "",
            ]
        )
        _table(
            lines,
            [
                "Method",
                "Parameters",
                "Band MAE",
                "Near-pool MAE",
                "Joint surface distance",
                "Missing surfaces (fits)",
                "IoU",
                "Normal cosine",
                "Train s",
            ],
            [
                [r["method"] + " · " + LABELS[r["method"]]]
                + [
                    r[k]
                    for k in (
                        "params",
                        "band_mae",
                        "near_mae",
                        "joint_surface_distance",
                        "surface_failures",
                        "iou",
                        "normal_cos",
                        "train_s",
                    )
                ]
                for r in rows
            ],
        )
        lines.extend(
            [
                "Training times can mix devices across designs.",
                "",
                "### Paired band and surface errors",
                "",
                "Differences are first minus second within each design. Negative favors the first method. "
                "Each pair uses every design with both fits for the matched seeds. Surface differences require both surfaces for every matched seed. "
                "Ratios, wins and optional Holm tests refer to band MAE only. We adjust across five comparisons per dataset. A dash means unavailable.",
                "",
            ]
        )
        _table(
            lines,
            [
                "Pair",
                "Band n",
                "Median band difference",
                "Median band ratio",
                "Surface n",
                "Median surface difference",
                "Wins",
                "Ties",
                "Losses",
                "Holm p",
            ],
            [
                [
                    r.get(k)
                    for k in (
                        "pair",
                        "n",
                        "median_difference",
                        "median_ratio",
                        "surface_n",
                        "surface_median_difference",
                        "wins",
                        "ties",
                        "losses",
                        "p_holm",
                    )
                ]
                for r in paired
                if r["dataset"] == ds
            ],
        )
        lines.extend(["### Anchor placement and attention fidelity", ""])
        _table(
            lines,
            [
                "Method",
                "Mean nearest distance",
                "Initial effective experts",
                "Final effective experts",
                "Final fraction",
            ],
            [
                [
                    r.get(k)
                    for k in (
                        "method",
                        "mean_anchor_distance",
                        "initial_experts",
                        "effective_experts",
                        "utilization_fraction",
                    )
                ]
                for r in rows
                if r["method"] in ("C", "D")
            ],
        )
        e = next(r for r in rows if r["method"] == "E")
        lines.extend(
            [
                "E learns with a fixed random projection. We switch to its exact attention formula at the same learned weights to measure sensitivity to that change. "
                "The prediction gap is the mean absolute difference on the near pool.",
                "",
            ]
        )
        _table(
            lines,
            [
                "Trained E band MAE",
                "Exact attention at E weights",
                "Prediction gap",
                "Attention L1",
            ],
            [[e[k] for k in ("band_mae", "exact_band_mae", "output_mae_gap", "attention_l1")]],
        )
        lines.extend(
            [
                f"[Paired errors](figures/{ds}_paired.png) · [Training curves](figures/{ds}_training.png)",
                "",
            ]
        )
        grid = [r for r in summary if r["dataset"] == ds and r["scope"] == "scaling"]
        if grid:
            if coverage["tier"] == "full" and grid[0]["seeds"] == "0":
                lines.extend(
                    [
                        "**Incomplete scaling sweep.** Expert-count and sampler comparisons use only seed 0.",
                        "",
                    ]
                )
            lines.extend(
                [
                    "### Expert counts",
                    "",
                    f"Matched designs **{grid[0]['designs']}**. Seeds **{grid[0]['seeds']}**. Smaller mixtures also have fewer parameters.",
                    "",
                ]
            )
            _table(
                lines,
                ["Method", "Experts", "Parameters", "Band MAE", "Train s"],
                [
                    [r["method"], r["k"] or "—", r["params"], r["band_mae"], r["train_s"]]
                    for r in grid
                ],
            )
            lines.extend([f"[Scaling curves](figures/{ds}_scaling.png)", ""])
            lines.extend(
                [
                    "### Farthest point sampling versus random anchors",
                    "",
                    "We compare C with D on the scaling subset. Negative paired band differences favor C.",
                    "",
                ]
            )
            _table(
                lines,
                ["Experts", "Designs", "Seeds", "Median C minus D", "Wins", "Ties", "Losses"],
                [
                    [
                        r[k]
                        for k in ("k", "n", "seeds", "median_difference", "wins", "ties", "losses")
                    ]
                    for r in sampler_pairs(details, ds)
                ],
            )
    if timing:
        t = read_json(dest / "figures" / "timing.json")
        lines.extend(
            [
                "## Synthetic timing sweep",
                "",
                f"{t['batch']} queries per batch, {t['repeats']} timed repetitions on {t['hardware']['device']} ({t['hardware']['accelerator']}). "
                "Setup measures E's cache construction. Durations are milliseconds.",
                "",
            ]
        )
        _table(
            lines,
            ["Method", "Experts", "Setup median", "Setup IQR", "Query median", "Query IQR"],
            [
                [r["method"], r["k"]]
                + [
                    (r[section] or {}).get(k)
                    for section in ("setup", "query")
                    for k in ("median_ms", "iqr_ms")
                ]
                for r in t["rows"]
            ],
        )
        lines.extend(["[Batch latency and setup](figures/timing.png)", ""])
    lines.extend(
        [
            "[Per-fit records](runs.csv) · [Design means](designs.csv) · [Sensitivity to each design](effects.csv) · [Coverage](coverage.json)",
            "",
        ]
    )
    (dest / "findings.md").write_text("\n".join(lines), encoding="utf-8")
