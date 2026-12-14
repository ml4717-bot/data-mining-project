"""Synchronized inference timing. No trained accuracy data in this experiment."""

from functools import partial
import random
import time
import numpy as np
import torch
from .train import sync, hardware
from .protocol import code_hash


def summarize(samples):
    q1, median, q3 = np.percentile(samples, [25, 50, 75])
    return dict(median_ms=float(median), iqr_ms=float(q3 - q1), samples_ms=samples)


def measure(cases, device, repeats):
    """Visit every case once per round so no method always follows another."""
    order = list(cases)
    rng = random.Random(842)
    times = {key: [] for key in order}
    for step in range(-5, repeats):
        rng.shuffle(order)
        for key in order:
            fn = cases[key]
            if step < 0:
                fn()
                continue
            sync(device)
            t = time.perf_counter()
            fn()
            sync(device)
            times[key].append((time.perf_counter() - t) * 1000)
    return {key: summarize(values) for key, values in times.items()}


@torch.no_grad()
def sweep(device, quick=False, large=False, batch=1024):
    sizes = [64, 128] if quick else [64, 128, 256, 512, 1024]
    if large and not quick:
        sizes.extend([4096, 16384])
    if not 1 <= batch <= 16384:
        raise ValueError("Timing batch must be 1..16384")
    # Bound each dense float32 attention matrix to 64 MiB for B and C.
    if batch * max(sizes) > 16384 * 1024:
        raise ValueError("Use --batch 1024 or smaller with --large")
    n = 3 if quick else 20
    g = np.random.default_rng(842)
    x = torch.from_numpy(g.uniform(-1, 1, (batch, 3)).astype("f")).to(device)
    cases = {}
    # Each timing pool contains exactly K anchors. Select all in identity
    # order so that measuring a large K never requires quadratic FPS setup.
    from .models import MoESDF

    for k in sizes:
        normals = g.normal(size=(k, 3)).astype("f")
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        pos = normals * 0.8
        for method in "BCE":
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(10000)
                model = MoESDF(method, pos, normals, seed=0, m=256, sigma=0.1).to(device).eval()
            if method == "E":
                model.freeze()
                cases[method, k, "setup"] = model.preprocess
            cases[method, k, "query"] = partial(model, x)

    stats = measure(cases, device, n)
    rows = []
    for k in sizes:
        for method in "BCE":
            if not torch.isfinite(cases[method, k, "query"]()).all():
                raise FloatingPointError("Nonfinite timing fixture")
            rows.append(
                dict(
                    method=method,
                    k=k,
                    setup=stats.get((method, k, "setup")),
                    query=stats[method, k, "query"],
                )
            )
    return dict(
        quick=quick,
        code=code_hash(),
        hardware=hardware(device),
        m=256,
        batch=batch,
        repeats=n,
        rows=rows,
    )
