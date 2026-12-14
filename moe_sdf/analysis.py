"""Rebuild all descriptive results from portable, checked run receipts."""

from __future__ import annotations

import csv
from itertools import product
from pathlib import Path
from statistics import mean, median

import numpy as np
from scipy.stats import rankdata

from .protocol import KS, METHODS, LABELS, jobs, TIERS, write_json, read_json, code_hash
from .worker import collect
from .findings import sampler_pairs, write_findings

PAIRS = ("BA", "CB", "CD", "EC", "CA")
METRICS = (
    "band_mae",
    "near_mae",
    "surface_distance",
    "normal_cos",
    "iou",
    "train_s",
    "eval_s",
    "exact_band_mae",
    "output_mae_gap",
    "attention_l1",
    "initial_experts",
    "effective_experts",
    "mean_anchor_distance",
)


def table(path, rows, fields=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def holm(values):
    order = np.argsort(values)
    out = np.empty(len(values))
    out[order] = np.minimum(
        1, np.maximum.accumulate(np.asarray(values)[order] * np.arange(len(values), 0, -1))
    )
    return out.tolist()


def exact_test(d):
    """Two-sided signed-rank permutation test including average ranks for ties."""
    vals = np.asarray(d)
    vals = vals[vals != 0]
    if not 8 <= len(vals) <= 10:
        raise ValueError("Require 8–10 nonzero differences")
    ranks = rankdata(np.abs(vals))
    observed = abs(np.sign(vals) @ ranks)
    null = np.array(list(product([-1, 1], repeat=len(vals)))) @ ranks
    return float(np.mean(np.abs(null) >= observed))


def enrollment(dataset, manifests, tier):
    """Count primary slots once, even when several workers receive the list."""
    cohort = [m for m in manifests if m["entries"][0]["dataset"] == dataset]
    entries = cohort[0]["entries"]
    excluded = cohort[0]["exclusions"]
    if any(m["exclusions"] != excluded for m in cohort):
        raise ValueError("Inconsistent worker exclusions")
    accepted = {e["object_id"] for e in entries}
    rejected = {e["object_id"] for e in excluded}
    if accepted & rejected or len(rejected) != len(excluded):
        raise ValueError("Contradictory or duplicate exclusion")
    reserves = {}
    rejected_reserves = set()
    if dataset == "thingi10k":
        with Path(__file__).with_name("thingi.csv").open() as f:
            candidates = [r["object_id"] for r in csv.DictReader(f)]
        primary = set(candidates[:10])
        rejected_reserves = rejected - primary
        reserves = {e["slot_for"]: e["object_id"] for e in entries if e["object_id"] not in primary}
        if (
            not rejected.issubset(candidates)
            or not set(reserves) <= primary & rejected
            or len(reserves) != len(accepted - primary)
        ):
            raise ValueError("Invalid reserve assignment")
    unfilled = rejected - rejected_reserves - set(reserves)
    requested = len(entries) + len(unfilled)
    count = len(list(jobs(tier)))
    stats = dict(
        requested_slots=requested,
        enrolled=len(entries),
        excluded_inputs=len(excluded),
        reserves_used=len(reserves),
        unfilled_slots=len(unfilled),
        requested_fits=requested * count,
        unenrolled_fits=len(unfilled) * count,
    )
    exclusions = [
        dict(
            dataset=dataset,
            object_id=e["object_id"],
            reason=e["reason"],
            reserve_input=e["object_id"] in rejected_reserves,
            filled_by=reserves.get(e["object_id"], ""),
        )
        for e in excluded
    ]
    return stats, exclusions


def summarize(
    dataset,
    ids,
    records,
    infer=False,
    infer_reduced=False,
    *,
    requested=None,
    tier=None,
    effects=None,
):
    good = {
        (r["object_id"], r["method"], r["k"], r["seed"]): r for r in records if r["status"] == "ok"
    }

    def get(i, m, k, s):
        return good.get((i, m, k if m != "A" else 0, s))

    def complete(i, ks, seeds):
        return all(get(i, m, k, s) is not None for k in ks for s in seeds for m in METHODS)

    def covered(ks, seeds):
        return [i for i in ids if complete(i, ks, seeds)]

    triple = (0, 1, 2)
    seeds = triple if len(covered([1024], triple)) == len(ids) else (0,)
    main = covered([1024], seeds)
    all_k_seeds = triple if len(covered(KS, triple)) == len(ids) else (0,)
    grid = covered(KS, all_k_seeds)
    details = []

    def describe(scope, group, ks, ss):
        for i, k, m in product(group, ks, METHODS):
            if m == "A" and k != ks[0]:
                continue
            rr = [get(i, m, k, s) for s in ss]
            d = dict(
                dataset=dataset,
                scope=scope,
                object_id=i,
                method=m,
                k=k if m != "A" else 0,
                seeds=",".join(map(str, ss)),
                params=rr[0]["params"],
                surface_failures=sum(r["surface_status"] != "ok" for r in rr),
                band_min=min(r["band_mae"] for r in rr),
                band_max=max(r["band_mae"] for r in rr),
            )
            for metric in METRICS:
                vals = [r.get(metric) for r in rr]
                d[metric] = mean(vals) if None not in vals else None
            if m in "CD":
                d["utilization_fraction"] = d["effective_experts"] / k
            details.append(d)

    describe("main", main, [1024], seeds)
    if seeds != triple:
        describe("complete_triplets", covered([1024], triple), [1024], triple)
    describe("scaling", grid, KS, all_k_seeds)
    # Use one common subset for surface metrics in the five-method table.
    incomplete = {
        d["object_id"] for d in details if d["scope"] == "main" and d["surface_distance"] is None
    }
    summary = []
    for scope, m, k in sorted({(d["scope"], d["method"], d["k"]) for d in details}):
        group = [d for d in details if (d["scope"], d["method"], d["k"]) == (scope, m, k)]
        result = dict(
            dataset=dataset,
            scope=scope,
            method=m,
            k=k,
            params=group[0]["params"],
            designs=len(group),
            seeds=group[0]["seeds"],
            surface_failures=sum(d["surface_failures"] for d in group),
            surface_designs=sum(d["surface_distance"] is not None for d in group),
        )
        for metric in METRICS + ("utilization_fraction",):
            vals = [d[metric] for d in group if d.get(metric) is not None]
            result[metric] = median(vals) if vals else None
        if scope == "main":
            joint = [d for d in group if d["object_id"] not in incomplete]
            result["joint_surface_designs"] = len(joint)
            result["joint_surface_distance"] = (
                median(d["surface_distance"] for d in joint) if joint else None
            )
        summary.append(result)
    contrasts = []
    log_ratios = []
    for a, b in PAIRS:
        matched = [i for i in ids if all(get(i, m, 1024, s) for s in seeds for m in (a, b))]
        surfaces = [
            i
            for i in matched
            if all(
                get(i, m, 1024, s).get("surface_distance") is not None
                for s in seeds
                for m in (a, b)
            )
        ]

        def errors(m, group, metric):
            return np.array([mean(get(i, m, 1024, s)[metric] for s in seeds) for i in group])

        left, right = [errors(m, matched, "band_mae") for m in (a, b)]
        delta = left - right
        surface = errors(a, surfaces, "surface_distance") - errors(b, surfaces, "surface_distance")
        ratios = np.log(left / right) if len(delta) and min(left) > 0 and min(right) > 0 else None
        log_ratios.append(ratios)
        if effects is not None:
            for index, i in enumerate(matched):
                others = np.delete(delta, index)
                effects.append(
                    dict(
                        dataset=dataset,
                        pair=f"{a}/{b}",
                        object_id=i,
                        difference=delta[index],
                        median_without_design=median(others) if len(others) else None,
                    )
                )
        contrasts.append(
            dict(
                dataset=dataset,
                pair=f"{a}/{b}",
                seeds=",".join(map(str, seeds)),
                n=len(delta),
                available_pairs=len(matched),
                missing_pairs=len(ids) - len(matched),
                excluded_from_main=len(ids) - len(main),
                surface_n=len(surfaces),
                surface_median_difference=median(surface) if len(surface) else None,
                wins=int((delta < 0).sum()),
                ties=int((delta == 0).sum()),
                losses=int((delta > 0).sum()),
                median_difference=median(delta) if len(delta) else None,
                median_ratio=median(left / right) if ratios is not None else None,
            )
        )
    # Require a deliberate scientific decision about symmetry and independence.
    if not infer:
        decision = "not_requested"
    elif dataset == "demo":
        decision = "procedural"
    elif requested is not None and requested != len(ids):
        decision = "unfilled_slots"
    elif len(ids) < 8:
        decision = "fewer_than_eight_designs"
    elif len(ids) < 10 and not infer_reduced:
        decision = "reduced_cohort_requires_confirmation"
    elif len(main) != len(ids) or (
        seeds != triple and (tier not in (None, "core") or any(r["stage"] >= 2 for r in records))
    ):
        decision = "incomplete_main_comparison"
    elif any(r is None or not 8 <= np.count_nonzero(r) <= 10 for r in log_ratios):
        decision = "need_positive_errors_and_eight_nonzero_differences"
    else:
        decision = "exact_signed_rank_holm"
        pv = [exact_test(r) for r in log_ratios]
        for row, p, adj in zip(contrasts, pv, holm(pv)):
            row.update(p_exact=p, p_holm=adj)
    for row in contrasts:
        row["inference"] = decision
    return details, summary, contrasts


def _plot():
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    return plt


def save(fig, path, quick):
    if quick:
        fig.suptitle("Pipeline check • reduced training budget", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    _plot().close(fig)


def plots(dest, ds, details, summary, records, quick, effects):
    plt = _plot()
    colors = ["#314269", "#557ab9", "#00806c", "#c58437", "#994a8c"]
    main = [d for d in details if d["scope"] == "main"]
    if main:
        ids = list(dict.fromkeys(d["object_id"] for d in main))
        fig, ax = plt.subplots(figsize=(8, 4))
        for j, (a, b) in enumerate(PAIRS):
            differences = [e["difference"] for e in effects if e["pair"] == f"{a}/{b}"]
            ax.scatter(
                [j] * len(differences),
                differences,
                color=colors[j],
                alpha=0.7,
            )
        ax.axhline(0, c="#555555", lw=1)
        ax.set_xticks(range(5), [f"{a}/{b}" for a, b in PAIRS])
        ax.set(
            ylabel="Band MAE difference (first minus second)",
            title=f"{ds} · pairwise matched designs · seeds {main[0]['seeds']}",
        )
        save(fig, dest / f"{ds}_paired.png", quick)
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for m, c in zip(METHODS, colors):
            curves = [
                r["curve"]
                for r in records
                if r["method"] == m
                and r["k"] in (0, 1024)
                and r["object_id"] in ids
                and r["status"] == "ok"
                and r["seed"] == 0
            ]
            y = np.median([[v["band_mae"] for v in curve] for curve in curves], axis=0)
            for ax, field in zip(axes, ["step", "train_s"]):
                x = np.median([[v[field] for v in curve] for curve in curves], axis=0)
                ax.plot(x, y, "o-", label=LABELS[m], color=c, ms=3)
        for ax, xlab in zip(axes, ["Updates", "Training time (s)"]):
            ax.set(xlabel=xlab, ylabel="Median band MAE", title=f"{ds} · seed 0")
        axes[1].legend(fontsize=8)
        save(fig, dest / f"{ds}_training.png", quick)
    scale = [s for s in summary if s["scope"] == "scaling"]
    if scale:
        fig, axes = plt.subplots(1, 2, figsize=(10, 4))
        for ax, metric, label in zip(
            axes, ("band_mae", "train_s"), ("Median band MAE", "Median training time (s)")
        ):
            for m, c in zip(METHODS, colors):
                ys = [s[metric] for s in scale if s["method"] == m]
                ax.plot(KS, ys * 4 if m == "A" else ys, "o-", label=LABELS[m], color=c)
            ax.set(xlabel="Experts", ylabel=label, title=f"{ds} · seeds {scale[0]['seeds']}")
            ax.set_xticks(KS)
        axes[1].legend(fontsize=8)
        save(fig, dest / f"{ds}_scaling.png", quick)


def timing_figure(dest, path, quick):
    stats = read_json(path)
    if stats["code"] != code_hash() or stats["quick"] != quick:
        raise ValueError("Timing configuration mismatch")
    sizes = sorted({r["k"] for r in stats["rows"]})
    if not sizes or any(
        sorted(r["k"] for r in stats["rows"] if r["method"] == m) != sizes for m in "BCE"
    ):
        raise ValueError("Incomplete or duplicated timing series")
    required = [64, 128] if quick else [64, 128, 256, 512, 1024]
    valid_sizes = [required] if quick else [required, required + [4096, 16384]]
    if (
        sizes not in valid_sizes
        or stats.get("m") != 256
        or stats["repeats"] < (3 if quick else 20)
        or not 1 <= stats["batch"] <= 16384
        or stats["batch"] * max(sizes) > 16384 * 1024
        or len(stats["rows"]) != 3 * len(sizes)
    ):
        raise ValueError("Unexpected timing protocol")
    for row in stats["rows"]:
        if (row["method"] == "E") != (row["setup"] is not None):
            raise ValueError("Unexpected timing setup")
        for item in (row["query"], row["setup"]):
            if item is None:
                continue
            samples = np.asarray(item["samples_ms"])
            if (
                samples.shape != (stats["repeats"],)
                or not np.isfinite(samples).all()
                or np.any(samples < 0)
            ):
                raise ValueError("Invalid timing samples")
            q1, med, q3 = np.percentile(samples, [25, 50, 75])
            if not np.allclose(
                [item["median_ms"], item["iqr_ms"]], [med, q3 - q1], rtol=1e-10, atol=1e-12
            ):
                raise ValueError("Inconsistent timing summary")
    fig, axes = _plot().subplots(1, 2, figsize=(10, 4))
    labels = {"B": "B · Softmax", "C": "C · Spatial softmax", "E": "E · Spatial linear"}
    for m, color in zip(labels, ["#557ab9", "#00806c", "#994a8c"]):
        rr = sorted((r for r in stats["rows"] if r["method"] == m), key=lambda r: r["k"])
        for ax, metric in zip(axes, ["query", "setup"]):
            if metric == "query" or m == "E":
                times = np.asarray([r[metric]["samples_ms"] for r in rr])
                if (
                    times.shape != (len(rr), stats["repeats"])
                    or not np.isfinite(times).all()
                    or np.any(times < 0)
                ):
                    raise ValueError("Invalid timing samples")
                q1, med, q3 = np.percentile(times, [25, 50, 75], axis=1)
                ax.errorbar(
                    [r["k"] for r in rr],
                    med,
                    yerr=[med - q1, q3 - med],
                    fmt="o-",
                    color=color,
                    capsize=3,
                    label=labels[m],
                )
    for ax, title in zip(
        axes, [f"Warm batch of {stats['batch']} queries", "Linear cache construction"]
    ):
        ax.set(
            xscale="log",
            xlabel="Experts on a synthetic sphere",
            ylabel="Latency (ms) · median and IQR",
            title=title,
        )
        ax.set_xticks(sizes, [f"{k:,}" for k in sizes], fontsize=8)
        ax.minorticks_off()
        ax.legend(fontsize=8)
    save(fig, dest / "timing.png", quick)
    write_json(dest / "timing.json", stats)


def report(paths, dest, tier, quick=False, timing=None, infer=False, infer_reduced=False):
    if infer_reduced and not infer:
        raise ValueError("--infer-reduced requires --infer")
    if quick and infer:
        raise ValueError("Statistical tests require study mode")
    objects, records, manifests = collect(paths, quick)
    if dest.exists() and any(dest.iterdir()):
        raise ValueError("Use a fresh output directory to avoid stale tables")
    if any(r["stage"] > TIERS[tier] for r in records):
        raise ValueError("Results exceed selected tier. Specify the highest executed tier.")
    dest.mkdir(exist_ok=True, parents=True)
    figures = dest / "figures"
    figures.mkdir(exist_ok=True)
    details, summary, paired, ledger, effects = [], [], [], [], []
    enrollment_stats, exclusions = {}, []
    for ds in sorted({e["dataset"] for e in objects}):
        ids = [e["object_id"] for e in objects if e["dataset"] == ds]
        rr = [r for r in records if r["dataset"] == ds]
        stats, rejected = enrollment(ds, manifests, tier)
        ds_effects = []
        detail, medians, contrasts = summarize(
            ds,
            ids,
            rr,
            infer,
            infer_reduced,
            requested=stats["requested_slots"],
            tier=tier,
            effects=ds_effects,
        )
        enrollment_stats[ds] = dict(**stats, inference=contrasts[0]["inference"])
        exclusions.extend(rejected)
        details += detail
        summary += medians
        paired += contrasts
        effects += ds_effects
        plots(figures, ds, detail, medians, rr, quick, ds_effects)
        found = {(r["object_id"], r["method"], r["k"], r["seed"]): r for r in rr}
        for i, j in product(ids, jobs(tier)):
            r = found.get((i, j["method"], j["k"], j["seed"]), {})
            ledger.append(
                dict(
                    dataset=ds,
                    object_id=i,
                    **j,
                    status=r.get("status", "missing"),
                    reason=r.get("reason", ""),
                    key=r.get("key", ""),
                )
            )
    table(dest / "ledger.csv", ledger)
    table(
        dest / "exclusions.csv",
        exclusions,
        fields=["dataset", "object_id", "reason", "reserve_input", "filled_by"],
    )
    table(
        dest / "manifest.csv",
        [
            {k: v for k, v in e.items() if k != "geometry"} | {"route": e["geometry"]["route"]}
            for e in objects
        ],
    )
    table(
        dest / "runs.csv",
        [
            {k: v for k, v in r.items() if k not in ("config", "hardware", "curve")}
            | dict(device=r["hardware"]["device"], accelerator=r["hardware"]["accelerator"])
            for r in records
        ],
    )
    table(dest / "designs.csv", details)
    table(dest / "summary.csv", summary)
    table(dest / "paired.csv", paired)
    table(
        dest / "sampler.csv",
        [row for ds in enrollment_stats for row in sampler_pairs(details, ds)],
        fields=["dataset", "k", "seeds", "n", "median_difference", "wins", "ties", "losses"],
    )
    table(dest / "effects.csv", effects)
    write_json(dest / "provenance.json", manifests)
    if timing:
        timing_figure(figures, timing, quick)
    counts = {s: sum(r["status"] == s for r in ledger) for s in ("ok", "failed", "missing")}
    by_dataset = {
        ds: {s: sum(r["dataset"] == ds and r["status"] == s for r in ledger) for s in counts}
        for ds in sorted({r["dataset"] for r in ledger})
    }
    coverage = dict(
        tier=tier,
        by_dataset=by_dataset,
        enrollment=enrollment_stats,
        mode="quick" if quick else "study",
        counts=counts,
        objects=len(objects),
        no_surface=sum(r.get("surface_status") == "no_surface" for r in records),
    )
    write_findings(dest, coverage, details, summary, paired, timing)
    write_json(dest / "coverage.json", coverage)
    return coverage
