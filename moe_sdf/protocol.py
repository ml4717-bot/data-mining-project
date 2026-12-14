"""Schedule identities are independent of the selected tier and worker."""

from __future__ import annotations

import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

KS = (128, 256, 512, 1024)
METHODS = "ABCDE"
LABELS = dict(
    A="Ordinary SDF", B="Softmax FPS", C="Spatial FPS", D="Spatial random", E="Linear FPS"
)
TIERS = dict(core=1, main=2, hybrid=3, full=4)
DATASETS = ("thingi10k", "shapenet", "demo")


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def digest(obj):
    return hashlib.sha256(encode(obj)).hexdigest()


def code_hash():
    root = Path(__file__).parent
    files = [
        root / f"{name}.py"
        for name in (
            "protocol",
            "data",
            "geometry",
            "models",
            "sampling",
            "metrics",
            "train",
            "worker",
            "benchmark",
            "fixture",
        )
    ]
    files += sorted(root.rglob("*.csv"))
    return digest(
        {str(f.relative_to(root)): hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    )


def settings(quick=False):
    return dict(
        mode="quick" if quick else "study",
        steps=12 if quick else 6000,
        batch=256 if quick else 16384,
        res=40 if quick else 256,
        checkpoint=3 if quick else 1500,
        m=256,
        lr=0.001,
        final_lr=0.00001,
        delta=0.1,
        code=code_hash(),
    )


def jobs(tier="full"):
    """Canonical one-object schedule. A has no K and occurs once per seed."""
    last = TIERS[tier]
    for stage, ks, seeds in [
        (1, (1024,), (0,)),
        (2, (1024,), (1, 2)),
        (3, KS[:-1], (0,)),
        (4, KS[:-1], (1, 2)),
    ]:
        if stage > last:
            break
        for k in ks:
            for seed in seeds:
                for method in METHODS if stage <= 2 else METHODS[1:]:
                    yield dict(
                        stage=stage,
                        method=method,
                        k=0 if method == "A" else k,
                        m=256 if method == "E" else 0,
                        seed=seed,
                        sampler={"A": "none", "D": "random"}.get(method, "fps"),
                    )


def shard_spec(spec):
    try:
        i, n = map(int, spec.split("/"))
        if 0 <= i < n <= 10:
            return i, n
    except ValueError:
        pass
    raise ValueError("Use zero-based shard i/n, for example 0/2 or 1/2, at most ten workers")


def queue(entries, tier="core", shard="0/1"):
    i, n = shard_spec(shard)
    if not entries or n > len(entries):
        raise ValueError("Need at least one object per worker")
    for e in entries:
        if (
            e.get("dataset") not in DATASETS
            or type(e.get("object_id")) is not str
            or re.fullmatch(r"[A-Za-z0-9_-]+", e["object_id"]) is None
        ):
            raise ValueError("Invalid dataset or object identity")
    if len({(e["dataset"], e["object_id"]) for e in entries}) != len(entries):
        raise ValueError("Duplicate object in manifest")
    for stage in range(1, TIERS[tier] + 1):
        for index, entry in enumerate(entries):
            if index % n == i:
                for job in jobs(tier):
                    if job["stage"] == stage:
                        yield entry, job


def atomic(path, writer):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as buf:
        tmp = Path(buf.name)
        try:
            writer(buf)
            buf.flush()
            os.fsync(buf.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def write_json(path, obj):
    atomic(path, lambda f: f.write(encode(obj) + b"\n"))


def read_json(path):
    return json.loads(Path(path).read_text())


def plan():
    rows = []
    for tier in TIERS:
        jobs_for_one = list(jobs(tier))
        rows.append(
            dict(
                tier=tier,
                per_object=len(jobs_for_one),
                per_dataset=10 * len(jobs_for_one),
                total=20 * len(jobs_for_one),
            )
        )
    return rows
