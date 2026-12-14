"""Fixed-budget fitting. Checkpoints contain only tensors and plain state."""

from __future__ import annotations

import math
import platform
import time
from pathlib import Path

import torch

from .protocol import atomic


def resolve(device):
    if device == "auto":
        device = (
            "cuda"
            if torch.cuda.is_available()
            else "mps"
            if torch.backends.mps.is_available()
            else "cpu"
        )
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Check your runtime.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS requested but unavailable.")
    if device not in ("cpu", "cuda", "mps"):
        raise ValueError("Use cpu, mps, cuda or auto")
    if device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    return device


def hardware(device):
    import importlib.metadata as packages

    return dict(
        device=device,
        accelerator=(torch.cuda.get_device_name() if device == "cuda" else platform.machine()),
        torch=str(torch.__version__),
        cuda=torch.version.cuda,
        threads=torch.get_num_threads(),
        python=platform.python_version(),
        packages={
            p: packages.version(p) for p in ("trimesh", "libigl", "scikit-image", "numpy", "scipy")
        },
    )


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    if device == "mps":
        torch.mps.synchronize()


def objective(pred, y, delta=0.1):
    t = y.clamp(-delta, delta)
    same = ((t >= delta) & (pred >= delta)) | ((t <= -delta) & (pred <= -delta))
    return ((pred - t).abs() * (~same)).mean()


def save(path, state):
    atomic(path, lambda f: torch.save(state, f))


def fit(model, data, device, cfg, seed, path, key, scorer=None, interrupt_at=None):
    """Resume only from a matching local checkpoint. Sample indices on CPU
    from a private stream so constructors and device RNGs cannot change batches.
    """
    if scorer is None:
        from .metrics import band_mae as scorer
    path = Path(path)
    model.to(device)
    x = torch.as_tensor(data["train_x"], device=device)
    y = torch.as_tensor(data["train_y"], device=device)
    rng = torch.Generator().manual_seed(100_000 + seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg["steps"], eta_min=cfg["final_lr"])
    start, curve, elapsed = 0, [], 0.0
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (
            state["key"] != key
            or state["device"] != device
            or state["config"] != cfg
            or state["seed"] != seed
            or state.get("hardware") != hardware(device)
        ):
            raise ValueError("Checkpoint identity or device mismatch")
        start = state["step"]
        if not 0 < start <= cfg["steps"] or state["curve"][-1]["step"] != start:
            raise ValueError("Invalid checkpoint step")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        rng.set_state(state["rng"])
        elapsed, curve = state["elapsed"], state["curve"]
    model.train()
    sync(device)
    begin = time.perf_counter()
    for step in range(start + 1, cfg["steps"] + 1):
        idx = torch.randint(len(x), (cfg["batch"],), generator=rng).to(device)
        opt.zero_grad(set_to_none=True)
        loss = objective(model(x[idx]), y[idx], cfg["delta"])
        loss.backward()
        opt.step()
        sched.step()
        if step % cfg["checkpoint"] == 0 or step == cfg["steps"]:
            sync(device)
            elapsed += time.perf_counter() - begin
            if not math.isfinite(loss.item()) or not all(
                bool(torch.isfinite(p).all()) for p in model.parameters()
            ):
                raise FloatingPointError(f"Nonfinite training state at {step}")
            with torch.no_grad():
                score = float(scorer(model.eval(), data, device))
            if not math.isfinite(score):
                raise FloatingPointError(f"Nonfinite band error at {step}")
            model.train()
            curve.append(dict(step=step, train_s=elapsed, loss=loss.item(), band_mae=score))
            save(
                path,
                dict(
                    key=key,
                    config=cfg,
                    hardware=hardware(device),
                    seed=seed,
                    device=device,
                    step=step,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    scheduler=sched.state_dict(),
                    rng=rng.get_state(),
                    elapsed=elapsed,
                    curve=curve,
                ),
            )
            if step == interrupt_at:
                raise InterruptedError("Intentional recovery test")
            sync(device)
            begin = time.perf_counter()
    return dict(train_s=elapsed, resumed_at=start, curve=curve)
