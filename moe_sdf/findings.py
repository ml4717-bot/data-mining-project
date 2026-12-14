"""Write a compact, human-readable companion to the complete CSV tables."""

from statistics import median

from .protocol import LABELS, read_json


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
            lines.extend(["No complete five-method comparison yet.", ""])
            continue
        lines.extend(
            [
                "### Main comparison",
                "",
                f"Matched designs **{rows[0]['designs']}**. Seeds **{rows[0]['seeds']}**. "
                "We average across seeds per design and report medians across designs. "
                "B through E use 1,024 experts. A has no experts.",
                "",
            ]
        )
        _table(
            lines,
            [
                "Method",
                "Parameters",
                "Band MAE",
                "Near MAE",
                "Surface distance",
                "Surface designs",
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
                        "surface_distance",
                        "surface_designs",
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
                "A missing surface leaves the field metrics available. Compare surface distances on common successful designs only. Training times can mix devices across designs.",
                "",
                "### Paired band errors",
                "",
                "Each difference is first minus second within a design. A negative difference favors the first method. C/A is descriptive. A dash indicates an unavailable value.",
                "",
            ]
        )
        _table(
            lines,
            [
                "Pair",
                "Designs",
                "Median difference",
                "Median ratio",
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
        lines.extend(["### Anchor placement and approximation", ""])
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
                "E uses the same weights for both forward passes. The prediction gap is the mean absolute difference on the near pool.",
                "",
            ]
        )
        _table(
            lines,
            ["Approximate band MAE", "Exact band MAE", "Prediction gap", "Attention L1"],
            [[e[k] for k in ("band_mae", "exact_band_mae", "output_mae_gap", "attention_l1")]],
        )
        # A joint-success subset avoids favoring methods that return fewer surfaces.
        valid = [
            r
            for r in details
            if r["dataset"] == ds and r["scope"] == "main" and r["surface_distance"] is not None
        ]
        common = set.intersection(
            *[{r["object_id"] for r in valid if r["method"] == m} for m in LABELS]
        )
        lines.extend([f"### Surface distance on {len(common)} jointly successful designs", ""])
        if common:
            _table(
                lines,
                list(LABELS),
                [
                    [
                        median(
                            r["surface_distance"]
                            for r in valid
                            if r["method"] == m and r["object_id"] in common
                        )
                        for m in LABELS
                    ]
                ],
            )
        else:
            lines.extend(["No design has surfaces for all five methods and the matched seeds.", ""])
        lines.extend(
            [
                f"[Paired errors](figures/{ds}_paired.png) · [Training curves](figures/{ds}_training.png)",
                "",
            ]
        )
        grid = [r for r in summary if r["dataset"] == ds and r["scope"] == "scaling"]
        if grid:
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
