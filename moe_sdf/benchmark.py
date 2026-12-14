"""Synchronized inference timing. No trained accuracy data in this experiment."""

import time
import numpy as np
import torch
from .train import sync, hardware
from .protocol import code_hash


def summarize(samples):
    q1, median, q3 = np.percentile(samples, [25, 50, 75])
    return dict(median_ms=float(median), iqr_ms=float(q3 - q1), samples_ms=samples)


def measure(fn, device, repeats):
    for _ in range(5):
        fn()
    times = []
    for _ in range(repeats):
        sync(device)
        t = time.perf_counter()
        fn()
        sync(device)
        times.append((time.perf_counter() - t) * 1000)
    return summarize(times)


@torch.no_grad()
def sweep(device, quick=False, large=False, batch=1024):
    sizes = [64, 128] if quick else [64, 128, 256, 512, 1024]
    if large and not quick:
        sizes.extend([4096, 16384])
    if not 1 <= batch <= 1024:
        raise ValueError("Timing batch must be 1..1024")
    n = 3 if quick else 20
    g = np.random.default_rng(842)
    x = torch.from_numpy(g.uniform(-1, 1, (batch, 3)).astype("f")).to(device)
    rows = []
    # Each timing pool contains exactly K anchors. Select all in identity
    # order so that measuring a large K never requires quadratic FPS setup.
    from .models import MoESDF

    for k in sizes:
        normals = g.normal(size=(k, 3)).astype("f")
        normals /= np.linalg.norm(normals, axis=1, keepdims=True)
        pos = normals * 0.8
        for method in "BCE":
            torch.random.default_generator.manual_seed(10000)
            model = MoESDF(method, pos, normals, seed=0, m=256, sigma=0.1).to(device).eval()
            setup = None
            if method == "E":
                setup = measure(model.preprocess, device, n)
                model.freeze()
            stats = measure(lambda: model(x), device, n)
            if not torch.isfinite(model(x)).all():
                raise FloatingPointError("Nonfinite timing fixture")
            rows.append(dict(method=method, k=k, setup=setup, query=stats))
    return dict(
        quick=quick,
        code=code_hash(),
        hardware=hardware(device),
        m=256,
        batch=batch,
        repeats=n,
        rows=rows,
    )
