"""Command line for preparing data, fitting, timing and rebuilding the tables."""

import argparse
import json
from pathlib import Path
import sys
import time

from moe_sdf import protocol


def positive(value):
    num = int(value)
    if num <= 0:
        raise argparse.ArgumentTypeError("Use a positive number")
    return num


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    commands = p.add_subparsers(dest="command", required=True)
    plan = commands.add_parser("plan", help="Inspect all four queues without starting a run")
    plan.add_argument("--json", type=Path, help="Write the full per-object schedule")
    scenario = commands.add_parser(
        "forecast", help="Estimate fresh queue cost from actual study-size pilots"
    )
    scenario.add_argument("--inputs", nargs="+", type=Path, required=True)
    scenario.add_argument("--objects", type=positive, default=10)
    scenario.add_argument("--workers", type=positive, default=1)
    scenario.add_argument("--price", type=float, required=True, help="USD per worker-hour")
    scenario.add_argument("--minutes", type=positive, default=0)
    for name in ["prepare", "run", "fixture", "timing", "report", "visualize"]:
        a = commands.add_parser(name)
        if name in ["run", "timing", "fixture"]:
            a.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
            a.add_argument("--threads", type=positive, default=4)
        if name in ["run", "prepare", "visualize"]:
            a.add_argument("--dataset", choices=protocol.DATASETS, default="demo")
            a.add_argument("--root", type=Path, default=Path("work"))
            a.add_argument(
                "--limit", type=positive, help="Lock this many input slots before fitting"
            )
            a.add_argument("--archive", type=Path, help="Path to the authorized 02691156.zip")
        if name in ["run", "report"]:
            a.add_argument("--tier", choices=protocol.TIERS, default="core")
        if name in ["run", "timing", "report", "visualize"]:
            a.add_argument(
                "--quick", action="store_true", help="Small validation only, excluded from study"
            )
        if name == "run":
            a.add_argument(
                "--by-object",
                action="store_true",
                help="Separate output folders. Continue with the next object after a recorded failure.",
            )
            a.add_argument(
                "--pilot",
                action="store_true",
                help="Only the first core object on this worker, including on restart",
            )
            a.add_argument("--shard", default="0/1", help="Zero based worker/count, e.g. 1/4")
            a.add_argument(
                "--max-jobs",
                type=positive,
                help="Intentional job cap. Remaining work is reported as incomplete, exit 0",
            )
            a.add_argument(
                "--minutes",
                type=positive,
                help="Stop admitting fits at this soft limit. Unfinished work exits 3",
            )
            a.add_argument("--preview", action="store_true", help="Only seed 0, requires --quick")
        if name in ["timing", "report", "visualize"]:
            a.add_argument("--out", required=True, type=Path)
        if name == "timing":
            a.add_argument("--large", action="store_true")
            a.add_argument("--batch", default=1024, type=positive)
        if name == "report":
            a.add_argument("--inputs", nargs="+", type=Path, required=True, help="Exchange folders")
            a.add_argument("--timing", type=Path)
            a.add_argument(
                "--infer",
                action="store_true",
                help="Only after confirming independence and symmetry",
            )
            a.add_argument(
                "--infer-reduced",
                action="store_true",
                help="Allow inference on a predeclared cohort of 8 or 9 designs with --infer",
            )
    return p


def run_objects(a, entries, device, start):
    """Assign slots to GPUs independently of the permanent per-object partitions."""
    from moe_sdf.worker import run

    if a.max_jobs or a.preview:
        raise ValueError(
            "Use --pilot or --minutes with --by-object, without --max-jobs or --preview"
        )
    if a.pilot and a.tier != "core":
        raise ValueError("Use --pilot with core only")
    index, workers = protocol.shard_spec(a.shard)
    count = len(entries)
    if workers > count:
        raise ValueError("Need at least one object per worker")
    results = {}
    status = "complete"
    for slot in range(index, count, workers):
        remaining = None
        if a.minutes:
            remaining = a.minutes - (time.perf_counter() - start) / 60
            if remaining <= 0:
                return dict(
                    status="failed" if status == "failed" else "incomplete",
                    stop_reason="minutes",
                    objects=results,
                )
        obj = entries[slot]["object_id"]
        result = run(
            a.root,
            entries,
            a.tier,
            device,
            quick=a.quick,
            shard=f"{slot}/{count}",
            minutes=remaining,
            isolated=True,
        )
        results[obj] = result
        if result["status"] == "failed":
            status = "failed"
            print(f"Failed object {obj}: {result['stop_reason']}", file=sys.stderr, flush=True)
        elif result["status"] == "incomplete":
            return dict(
                status="failed" if status == "failed" else "incomplete",
                stop_reason=result["stop_reason"],
                objects=results,
            )
        if a.pilot:
            break
    return dict(status=status, objects=results)


def main(args):
    a = parser().parse_args(args)
    if a.command == "plan":
        if a.json:
            protocol.write_json(a.json, list(protocol.jobs()))
        return protocol.plan()
    if a.command == "forecast":
        from moe_sdf.forecast import forecast

        return forecast(a.inputs, a.objects, a.workers, a.price, a.minutes)
    if a.command == "report":
        from moe_sdf.analysis import report

        return report(a.inputs, a.out, a.tier, a.quick, a.timing, a.infer, a.infer_reduced)
    if a.command in ("timing", "fixture", "run"):
        import torch
        from moe_sdf.train import resolve

        torch.set_num_threads(a.threads)
        device = resolve(a.device)
        if a.command == "fixture":
            from moe_sdf.fixture import check

            return check(device)
        if a.command == "timing":
            from moe_sdf.benchmark import sweep

            results = sweep(device, a.quick, a.large, a.batch)
            protocol.write_json(a.out, results)
            return dict(saved=str(a.out), device=device, rows=len(results["rows"]))
    from moe_sdf.worker import enroll, run

    limit = a.limit or (1 if a.dataset == "demo" else 10)
    if a.dataset == "demo" and limit > 2:
        raise ValueError("Demo offers torus and sheet only")
    start = time.perf_counter()
    if a.command == "run" and a.by_object:
        if not (a.root / "manifests" / (a.dataset + ".json")).is_file():
            raise ValueError("Run prepare and review the manifest before using --by-object")
    entries = enroll(a.root, a.dataset, limit, a.archive)
    if a.command == "prepare":
        return dict(
            dataset=a.dataset,
            enrolled=[e["object_id"] for e in entries],
            exclusions=[(e["object_id"], e["reason"]) for e in entries[0].get("excluded", [])],
            elapsed_s=time.perf_counter() - start,
        )
    if a.command == "visualize":
        from moe_sdf.visuals import render

        return render(a.root, entries[0], a.quick, a.out)
    if a.by_object:
        return run_objects(a, entries, device, start)
    remaining = None
    if a.minutes:
        remaining = a.minutes - (time.perf_counter() - start) / 60
    return run(
        a.root,
        entries,
        a.tier,
        device,
        a.quick,
        a.shard,
        a.max_jobs,
        remaining,
        a.preview,
        pilot=a.pilot,
    )


def exit_code(summary):
    """A deliberate notebook job cap succeeds. A time cutoff requires operator attention."""
    if isinstance(summary, dict):
        if summary.get("status") == "failed":
            return 2
        if summary.get("status") == "incomplete" and summary.get("stop_reason") != "max_jobs":
            return 3
    return 0


if __name__ == "__main__":
    summary = main(sys.argv[1:])
    print(json.dumps(summary, indent=2, allow_nan=False))
    raise SystemExit(exit_code(summary))
