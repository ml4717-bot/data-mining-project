"""Estimate one continuous queue from completed fits on one accelerator."""

from collections import defaultdict
from math import ceil
from .protocol import TIERS, jobs
from .worker import collect


def estimate(rows, count, workers, price, minutes=0):
    if not 1 <= workers <= count <= 10 or not (0 <= price < float("inf")):
        raise ValueError(
            "Require 1..10 objects, at most one worker per object, and nonnegative price"
        )
    machines = {str(r["hardware"]) for r in rows}
    if len(machines) != 1 or len({r["dataset"] for r in rows}) != 1:
        raise ValueError("Provide one pilot dataset and one hardware configuration")
    seen = defaultdict(dict)
    seconds = defaultdict(list)
    prep = defaultdict(list)
    for r in rows:
        if r["status"] != "ok" or r["resumed_at"] or r["attempts"] != 1:
            continue
        if r["stage"] == 1:
            seen[r["object_id"]][r["method"]] = r["prep_s"]
        prep[r["stage"]].append(r["prep_s"])
        seconds[r["method"], r["k"]].append(r["elapsed_s"])
    complete = [s for s in seen.values() if len(s) == 5]
    if not complete:
        raise ValueError("Need five uninterrupted, successful stage-one fits on one object")
    forecasts = []
    for tier, last_stage in TIERS.items():
        missing = set()
        costs = []
        for j in jobs(tier):
            m, k = j["method"], j["k"]
            if (m, k) not in seconds:
                missing.add(k)
                k = 1024
            costs.append(max(seconds[m, k]))
        # The worker revisits each object once per stage. Its prep_s repeats
        # across fit receipts for that visit. Budget it once per visit, even
        # when a single-object shard could reuse its in-memory samples.
        stage_prep = {str(i): max(prep.get(i, prep[1])) for i in range(1, last_stage + 1)}
        per_object = sum(stage_prep.values()) + sum(costs)
        longest = ceil(count / workers) * per_object / 60
        # Cost assumes all workers remain live until the longest finishes.
        total = longest / 0.75 + 45
        forecasts.append(
            dict(
                tier=tier,
                fits=len(costs) * count,
                workers=workers,
                prep_s_per_object_by_stage=stage_prep,
                prep_stages_using_first=[i for i in range(2, last_stage + 1) if i not in prep],
                minutes_with_reserve=round(total, 2),
                compute_usd_with_reserve=round(price * workers * total / 60, 2),
                within_window=(total <= minutes if minutes else None),
                unmeasured_k_using_1024=sorted(missing),
            )
        )
    return dict(
        complete_pilots=len(complete),
        dataset=rows[0]["dataset"],
        note=(
            "Fresh continuous queue. Allow one preparation per object per stage. "
            "Unmeasured reloads use the slowest first-stage preparation. "
            "Budget separately for acquisition, enrollment and repairs, restarts, storage "
            "and transfer. Verify unmeasured expert counts."
        ),
        scenarios=forecasts,
    )


def forecast(paths, count, workers, price, minutes):
    _, rows, _ = collect(paths, False)
    return estimate(rows, count, workers, price, minutes)
