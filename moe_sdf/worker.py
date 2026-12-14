"""Run complete object blocks. Only sanitized JSON receipts travel between workers."""

from __future__ import annotations

import math
import csv
import fcntl
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import torch

from . import data, fixture, metrics, models, train
from .protocol import digest, encode, jobs, queue, read_json, settings, shard_spec, write_json


def seal(row):
    return dict(row, checksum=digest(row))


def unseal(record):
    row = dict(record)
    if row.pop("checksum", None) != digest(row):
        raise ValueError("Record checksum mismatch")
    return row


def check_manifest(entries):
    list(queue(entries))
    ds = entries[0]["dataset"]
    if any(e["dataset"] != ds for e in entries):
        raise ValueError("Mixed manifest")
    if len(set(e["parent_id"] for e in entries)) != len(entries):
        raise ValueError("Duplicate design")
    if ds == "demo":
        if any(e["object_id"] not in ("torus", "sheet") for e in entries):
            raise ValueError("Unknown procedural example")
        return
    filename = "thingi.csv" if ds == "thingi10k" else "airplanes.csv"
    with Path(__file__).with_name(filename).open() as f:
        rows = {r["object_id"]: r for r in csv.DictReader(f)}
    for e in entries:
        ref = rows.get(e["object_id"])
        if not ref or (ds == "shapenet" and e["label"] != ref["label"]):
            raise ValueError("Unexpected object")
        if ds == "thingi10k" and (
            e["parent_id"] != ref["parent_id"]
            or ref["sha256"]
            and e["source_hash"] != ref["sha256"]
        ):
            raise ValueError("Unexpected design or source hash")


def enroll(root, dataset, limit, archive=None):
    manifest = root / "manifests" / (dataset + ".json")
    if manifest.exists():
        body = unseal(read_json(manifest))
        if body["limit"] != limit or body["dataset"] != dataset:
            raise ValueError("Manifest locked. Use the original count or another root.")
        entries = body["entries"]
    else:
        entries = data.prepare(dataset, root, limit, archive)
        if not entries:
            raise ValueError("No usable input. Inspect the local qc directory.")
        check_manifest(entries)
        write_json(manifest, seal(dict(entries=entries, limit=limit, dataset=dataset)))
    check_manifest(entries)
    return entries


@contextmanager
def exclusive(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("Another process owns this object. Check worker shards.") from exc
        yield


def identity(entry, split, job, cfg):
    return dict(
        dataset=entry["dataset"],
        object_id=entry["object_id"],
        source_hash=entry["source_hash"],
        reference_hash=entry["reference_hash"],
        split_hash=split,
        protocol=digest(cfg),
        **job,
    )


def validate(row, cfg):
    if row["config"] != cfg or row["protocol"] != digest(cfg):
        raise ValueError("Incompatible source or settings")
    job = {k: row[k] for k in next(jobs())}
    if job not in list(jobs()):
        raise ValueError("Invalid job")
    base = identity(row, row["split_hash"], job, cfg)
    if digest(base) != row["key"]:
        raise ValueError("Invalid job key")
    if row["units"] != "normalized distance, seconds":
        raise ValueError("Wrong units")
    if row["status"] == "failed":
        if not row.get("reason"):
            raise ValueError("Missing failure reason")
        return
    if row["status"] != "ok" or row["curve"][-1]["step"] != cfg["steps"]:
        raise ValueError("Incomplete result")
    expected = (
        413803
        if job["method"] == "A"
        else 249313
        + 161 * job["k"]
        + (0 if job["method"] == "B" else job["k"] + int(job["method"] == "E"))
    )
    if row["params"] != expected:
        raise ValueError("Parameter count mismatch")
    if [c["step"] for c in row["curve"]] != list(
        range(cfg["checkpoint"], cfg["steps"], cfg["checkpoint"])
    ) + [cfg["steps"]]:
        raise ValueError("Invalid checkpoint sequence")
    if not math.isclose(row["curve"][-1]["band_mae"], row["band_mae"], rel_tol=1e-5, abs_tol=1e-7):
        raise ValueError("Final checkpoint does not match measured error")
    for point in row["curve"]:
        if not all(0 <= point[x] < float("inf") for x in ("loss", "band_mae", "train_s")):
            raise ValueError("Bad checkpoint metric")
    for k in (
        "near_mae",
        "band_mae",
        "train_s",
        "elapsed_s",
        "prep_s",
        "eval_s",
        "sampling_s",
        "calibration_s",
    ):
        if not 0 <= row[k] < float("inf"):
            raise ValueError("Invalid metric: " + k)
    if row["hardware"]["device"] == "cuda":
        peak = row.get("peak_cuda_allocated_bytes")
        if type(peak) is not int or peak < 0:
            raise ValueError("Invalid CUDA memory measurement")
    if row["surface_status"] == "ok":
        if not 0 <= row["surface_distance"] < float("inf"):
            raise ValueError("Invalid distance")
    elif row["surface_status"] != "no_surface" or row["surface_distance"] is not None:
        raise ValueError("Invalid reconstruction status")
    if row["iou"] is not None and not 0 <= row["iou"] <= 1:
        raise ValueError("Invalid IoU")
    if not -1.00001 <= row["normal_cos"] <= 1.00001:
        raise ValueError("Invalid normal cosine")
    if row["method"] in "CD":
        if row["mean_anchor_distance"] < 0 or row["init_sigma"] <= 0:
            raise ValueError("Invalid anchor diagnostics")
        for name in ("initial_experts", "effective_experts"):
            if not 0.999 <= row[name] <= row["k"] + 0.01:
                raise ValueError("Invalid effective expert count")
    if row["method"] == "E" and not (
        0 <= row["attention_l1"] <= 2.00001
        and row["exact_band_mae"] >= 0
        and row["output_mae_gap"] >= 0
    ):
        raise ValueError("Invalid approximation diagnostic")
    encode(row)


def fit_one(job, dataset, device, cfg, folder, key):
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model = models.make_model(job["method"], job["k"], job["seed"], dataset, m=cfg["m"])
    result = dict(
        params=models.n_params(model),
        sampling_s=model.sampling_s,
        calibration_s=model.calibration_s,
    )
    if job["method"] in "CD":
        result["initial_experts"] = metrics.utilization(model, dataset, device)
    state = train.fit(model, dataset, device, cfg, job["seed"], folder / "state.pt", key)
    t = time.perf_counter()
    measured = metrics.evaluate(model, dataset, device, cfg["res"], folder / "surface.ply")
    train.sync(device)
    elapsed = time.perf_counter() - t
    if device == "cuda":
        result["peak_cuda_allocated_bytes"] = torch.cuda.max_memory_allocated()
    return dict(**state, **measured, **result, eval_s=elapsed)


def _check_shards(infos, rows):
    """Keep one partition per dataset. Permit a first-object pilot on worker zero."""
    counts = {}
    for info in infos:
        ds = info["entries"][0]["dataset"]
        _, n = shard_spec(info["shard"])
        counts.setdefault(ds, set()).add(n)
    for ds, sizes in counts.items():
        if len(sizes) <= 1:
            continue
        if len(sizes) != 2 or 1 not in sizes:
            raise ValueError("Inconsistent shard counts for " + ds)
        n = max(sizes)
        group = [info for info in infos if info["entries"][0]["dataset"] == ds]
        if not any(shard_spec(info["shard"]) == (0, n) for info in group):
            raise ValueError("An unsharded pilot must stay with shard zero")
        pilots = {digest(info) for info in group if shard_spec(info["shard"])[1] == 1}
        first = group[0]["entries"][0]["object_id"]
        if any(
            row["manifest"] in pilots and (row["object_id"] != first or row["stage"] != 1)
            for row in rows
        ):
            raise ValueError("Only a first-object core pilot can transition to multiple shards")


def object_folder(folder, entry):
    return folder / "objects" / entry["dataset"] / entry["object_id"]


def run(
    root,
    entries,
    tier,
    device,
    quick=False,
    shard="0/1",
    max_jobs=None,
    minutes=None,
    preview=False,
    pilot=False,
    isolated=False,
):
    cfg = settings(quick)
    check_manifest(entries)
    todo = list(queue(entries, tier, shard))
    selected = list(dict.fromkeys(e["object_id"] for e, _ in todo))
    if pilot:
        if tier != "core":
            raise ValueError("Use --pilot with core only")
        todo = [(e, j) for e, j in todo if e["object_id"] == selected[0]]
    if preview:
        if not quick:
            raise ValueError("A preview requires quick mode")
        todo = [(e, j) for e, j in todo if j["seed"] == 0]
    start = time.perf_counter()
    totals = dict(scheduled=len(todo), completed=0, skipped=0, failed=0, prior_failures=0)

    def expired():
        return minutes is not None and time.perf_counter() - start >= minutes * 60

    def finish(reason=None):
        remaining = len(todo) - totals["completed"] - totals["skipped"] - totals["failed"]
        if totals["failed"] or totals["prior_failures"]:
            status = "failed"
        else:
            status = "incomplete" if remaining else "complete"
        return dict(
            **totals,
            status=status,
            remaining=remaining,
            stop_reason=reason if status != "complete" else None,
            wall_s=time.perf_counter() - start,
        )

    if expired():
        return finish("minutes")
    platform = train.hardware(device)
    parity = fixture.check(device)
    out = root / cfg["mode"]
    if isolated:
        if shard_spec(shard)[1] != len(entries) or (out / "exchange").exists():
            raise ValueError("Use one shard per object and a separate root for shared results")
        out = object_folder(out, todo[0][0])
    elif (out / "objects").exists():
        raise ValueError("This root uses --by-object. Keep the original layout.")
    result_dir = out / "exchange"
    dataset = entries[0]["dataset"]
    public = [
        {
            k: v
            for k, v in e.items()
            if k
            in (
                "dataset",
                "object_id",
                "parent_id",
                "license",
                "label",
                "source_hash",
                "reference_hash",
                "slot_for",
                "geometry",
            )
        }
        for e in entries
    ]
    manifest = dict(
        config=cfg,
        entries=public,
        fixture=parity,
        hardware=platform,
        selected=selected,
        shard=shard,
        exclusions=[
            dict(object_id=e.get("object_id"), reason=e.get("reason"))
            for e in entries[0].get("excluded", [])
        ],
    )
    token = digest(manifest)
    previous = {}
    if result_dir.exists():
        _, records, infos = collect([result_dir], quick)
        for info in infos:
            if info["entries"][0]["dataset"] != dataset:
                continue
            if info["entries"] != public:
                raise ValueError("Run manifest differs from existing cohort")
            old_shard = shard_spec(info["shard"])
            if old_shard != shard_spec(shard) and old_shard != (0, 1):
                raise ValueError("Use the original worker shard and root")
            if old_shard == (0, 1) and shard_spec(shard)[0] != 0:
                raise ValueError("An unsharded pilot must stay with shard zero")
            for field in ("input_hash", "weight_hashes"):
                if info["fixture"][field] != parity[field]:
                    raise ValueError("Numerical parity fixture differs from previous run")
        _check_shards(infos + [manifest], records)
        scheduled = {(e["object_id"], j["method"], j["k"], j["seed"]) for e, j in todo}
        for row in records:
            item = (row["object_id"], row["method"], row["k"], row["seed"])
            if row["dataset"] != dataset or item not in scheduled:
                continue
            if row["hardware"] != platform:
                raise ValueError(
                    "Same object requires matching hardware. Use a separate clean root for a rerun."
                )
            previous[item] = row
        totals["skipped"] = len(previous)
        totals["prior_failures"] = sum(r["status"] == "failed" for r in previous.values())
        if totals["prior_failures"]:
            return finish("prior_failure")
    write_json(result_dir / "manifests" / (token + ".json"), seal(manifest))
    current, samples = None, None
    for entry, job in todo:
        if expired():
            return finish("minutes")
        if max_jobs and totals["completed"] + totals["failed"] >= max_jobs:
            return finish("max_jobs")
        oid = entry["object_id"]
        if oid != current:
            samples = None
            t = time.perf_counter()
            samples = data.build(entry, root, quick=quick)
            prep = time.perf_counter() - t
            current = oid
        if expired():
            return finish("minutes")
        meta = identity(entry, samples["split_hash"], job, cfg)
        key = digest(meta)
        item = (oid, job["method"], job["k"], job["seed"])
        if item in previous and previous[item]["key"] != key:
            raise ValueError("Current data differs from a completed result")
        file = result_dir / "records" / (key + ".json")
        folder = out / "private" / key
        with exclusive(out / "locks" / (dataset + "-" + oid)):
            if file.exists():
                old = unseal(read_json(file))
                validate(old, cfg)
                if old["key"] != key:
                    raise ValueError("Result filename mismatch")
                if item not in previous:
                    totals["skipped"] += 1
                if old["status"] == "failed":
                    totals["prior_failures"] += 1
                    return finish("prior_failure")
                continue
            if item in previous:
                raise ValueError("A verified receipt disappeared during execution")
            print(f"{dataset}/{oid} {job['method']} K={job['k']} seed={job['seed']}", flush=True)
            row = dict(
                **meta,
                key=key,
                manifest=token,
                config=cfg,
                hardware=platform,
                units="normalized distance, seconds",
                prep_s=prep,
            )
            t = time.perf_counter()
            for attempt in (1, 2):
                try:
                    result = fit_one(job, samples, device, cfg, folder, key)
                    row.update(**result, status="ok")
                    break
                except Exception as exc:
                    folder.mkdir(exist_ok=True, parents=True)
                    (folder / f"failure-{attempt}.txt").write_text(traceback.format_exc())
                    oom = isinstance(exc, MemoryError) or (
                        isinstance(exc, RuntimeError) and "out of memory" in str(exc).lower()
                    )
                    if not (isinstance(exc, (OSError, FloatingPointError)) or oom):
                        raise
                    if isinstance(exc, OSError) and not oom and attempt == 1 and not expired():
                        continue
                    row.update(
                        status="failed", reason="out_of_memory" if oom else type(exc).__name__
                    )
                    break
            row.update(attempts=attempt, elapsed_s=time.perf_counter() - t)
            validate(row, cfg)
            write_json(file, seal(row))
            totals["completed" if row["status"] == "ok" else "failed"] += 1
            print(f"  {row['status']} {row['elapsed_s']:.2f} s", flush=True)
            if row["status"] == "failed":
                return finish(row["reason"])
    return finish()


def collect(paths, quick=False):
    """Verify all receipts before aggregation. Never ingest a checkpoint here."""
    cfg = settings(quick)
    manifests, rows, objects, splits, device_map = {}, {}, {}, {}, {}
    cohorts = {}
    paths = list(paths)
    by_path = {}
    fixture_id = None
    for path in paths:
        if not any((path / "manifests").glob("*.json")):
            raise ValueError(f"No manifests in {path}")
        by_path[path] = set()
        for p in sorted((path / "manifests").glob("*.json")):
            info = unseal(read_json(p))
            if digest(info) != p.stem or info["config"] != cfg:
                raise ValueError("Manifest or protocol mismatch")
            check_manifest(info["entries"])
            expected = list(
                dict.fromkeys(
                    e["object_id"] for e, j in queue(info["entries"], shard=info["shard"])
                )
            )
            if info["selected"] != expected:
                raise ValueError("Invalid shard membership")
            fixture_hash = digest([info["fixture"]["weight_hashes"], info["fixture"]["input_hash"]])
            if fixture_id is not None and fixture_id != fixture_hash:
                raise ValueError(
                    "Numerical parity fixtures differ. Align package versions and verify the fixture."
                )
            fixture_id = fixture_hash
            manifests[p.stem] = info
            by_path[path].add(p.stem)
            ds = info["entries"][0]["dataset"]
            if cohorts.setdefault(ds, info["entries"]) != info["entries"]:
                raise ValueError("Inconsistent worker manifests")
            for e in info["entries"]:
                objects[e["dataset"], e["object_id"]] = e
    if not manifests:
        raise ValueError("No manifests. Pass the exchange directory.")
    for path in paths:
        for p in sorted((path / "records").glob("*.json")):
            row = unseal(read_json(p))
            validate(row, cfg)
            if row["manifest"] not in by_path[path]:
                raise ValueError("Record has no matching local exchange manifest")
            ref = manifests[row["manifest"]]
            obj = row["dataset"], row["object_id"]
            if (
                row["key"] != p.stem
                or obj[1] not in ref["selected"]
                or row["hardware"] != ref["hardware"]
                or objects[obj] not in ref["entries"]
                or any(row[k] != objects[obj][k] for k in ("reference_hash", "source_hash"))
            ):
                raise ValueError("Result provenance mismatch")
            if splits.setdefault(obj, row["split_hash"]) != row["split_hash"]:
                raise ValueError("Incompatible pools for object")
            if device_map.setdefault(obj, row["hardware"]) != row["hardware"]:
                raise ValueError("Different devices for same object")
            if rows.setdefault(p.stem, row) != row:
                raise ValueError("Conflicting duplicates")
    _check_shards(list(manifests.values()), list(rows.values()))
    return list(objects.values()), list(rows.values()), list(manifests.values())
