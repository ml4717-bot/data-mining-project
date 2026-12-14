"""Held-out field, geometry and attention measurements in normalized units."""

from __future__ import annotations

from contextlib import contextmanager
import math
from pathlib import Path

import igl
import numpy as np
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes
import torch
import trimesh


@contextmanager
def _evaluation(model, device):
    training = model.training
    model.to(device).eval()
    try:
        if getattr(model, "method", None) == "E":
            model.freeze()
        yield
    finally:
        model.train(training)


def _finite(x):
    if not np.isfinite(x).all():
        raise FloatingPointError("Nonfinite field or metric")
    return x


@torch.no_grad()
def predict(model, x, device="cpu", chunk=16384, exact=False):
    """Evaluate a prepared model. Only E's reference requires exact=True."""
    preds = []
    for i in range(0, len(x), chunk):
        batch = torch.as_tensor(x[i : i + chunk], dtype=torch.float32, device=device)
        preds.append(model(batch, exact=True) if exact else model(batch))
    return _finite(torch.cat(preds).cpu().numpy())


def _band(pred, y):
    y = _finite(np.asarray(y))
    if pred.shape != y.shape:
        raise ValueError("Expected one distance per query")
    mask = np.abs(y) <= 0.1
    if not mask.any():
        raise ValueError("Empty held-out band")
    return float(np.abs(pred[mask] - y[mask]).mean(dtype=np.float64))


def band_mae(model, data, device="cpu"):
    """Raw prediction error, conditioned only on true near-pool distance."""
    with _evaluation(model, device):
        return _band(predict(model, data["test_near_x"], device), data["test_near_y"])


def _subset(data, device):
    # Pool order is fixed across all models, seeds and initialization checks.
    return torch.as_tensor(data["test_near_x"][:4096], dtype=torch.float32, device=device)


@torch.no_grad()
def utilization(model, data, device="cpu"):
    if model.method not in ("C", "D"):
        raise ValueError("Expert utilization is defined here for C and D")
    with _evaluation(model, device):
        mass = _finite(model.attention(_subset(data, device)).cpu().numpy()).mean(
            0, dtype=np.float64
        )
        mass = mass[mass > 0]
        return math.exp(-float(mass @ np.log(mass)))


@torch.no_grad()
def _attention_l1(model, data, device):
    chunks = _subset(data, device).split(1024)
    rows = [(model.feature_attention(x) - model.attention(x)).abs().sum(-1) for x in chunks]
    return float(torch.cat(rows).mean().item())


@torch.no_grad()
def extract_mesh(model, device="cpu", res=256, chunk=16384):
    """Stream x-major slices, keeping only the scalar volume on the device."""
    if res < 2:
        raise ValueError("Grid requires at least two points per dimension")
    axis = torch.linspace(-1, 1, res, device=device, dtype=torch.float32)
    yy, zz = torch.meshgrid(axis, axis, indexing="ij")
    yz = torch.stack([yy, zz], dim=-1).reshape(-1, 2)
    values = torch.empty(res**3, dtype=torch.float32, device=device)
    planes = max(1, chunk // (res * res))
    for i in range(0, res, planes):
        xs = axis[i : i + planes]
        grid = torch.cat(
            [xs[:, None, None].expand(-1, len(yz), 1), yz[None].expand(len(xs), -1, -1)], -1
        ).reshape(-1, 3)
        start = i * res * res
        for batch in grid.split(chunk):
            values[start : start + len(batch)] = model(batch)
            start += len(batch)
    vol = _finite(values.cpu().numpy().reshape((res,) * 3))
    if not vol.min() < 0 < vol.max():
        return None
    v, f, _, _ = marching_cubes(vol, 0, spacing=(2 / (res - 1),) * 3, allow_degenerate=False)
    mesh = trimesh.Trimesh(v - 1, f, process=False)
    if not len(mesh.faces) or mesh.area <= 0:
        return None
    if mesh.volume < 0:
        mesh.invert()
    return mesh


def _point_mesh_dist(points, mesh):
    d2 = igl.point_mesh_squared_distance(
        np.ascontiguousarray(points, dtype=np.float64),
        np.ascontiguousarray(mesh.vertices, dtype=np.float64),
        np.ascontiguousarray(mesh.faces, dtype=np.int64),
    )[0]
    return np.sqrt(np.maximum(_finite(d2), 0))


def surface_distance(rec, data):
    """Half-sum of directed mean point-to-triangle distances, without squaring."""
    gt = data["test_surf_x"]
    samples = trimesh.sample.sample_surface(rec, len(gt), seed=48021)[0]
    return float(
        0.5 * (_point_mesh_dist(gt, rec).mean() + _point_mesh_dist(samples, data["mesh"]).mean())
    )


@torch.enable_grad()
def _normal_cos(model, data, device):
    """Mean signed cosine of SDF gradient and outward reference face normal."""
    gradients = []
    for points in torch.as_tensor(data["test_surf_x"], dtype=torch.float32, device=device).split(
        4096
    ):
        x = points.detach().requires_grad_(True)
        y = model(x)
        grad = torch.autograd.grad(y.sum(), x, allow_unused=True)[0] if y.requires_grad else None
        gradients.append(grad if grad is not None else torch.zeros_like(x))
    g = _finite(torch.cat(gradients).cpu().numpy())
    unit = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-8)
    return float(np.sum(unit * data["test_surf_n"], axis=-1).mean(dtype=np.float64))


def evaluate(model, data, device="cpu", res=256, mesh_path=None):
    """Score the fixed final iterate. A missing zero level leaves field scores valid."""
    with _evaluation(model, device):
        near = predict(model, data["test_near_x"], device)
        unif = predict(model, data["test_unif_x"], device)
        y = data["test_near_y"]
        inside = _finite(data["test_unif_y"]) < 0
        union = (inside | (unif < 0)).sum()
        out = dict(
            band_mae=_band(near, y),
            near_mae=float(np.abs(near - y).mean(dtype=np.float64)),
            iou=float((inside & (unif < 0)).sum() / union) if union else None,
            normal_cos=_normal_cos(model, data, device),
        )
        method = getattr(model, "method", "A")
        if method in ("C", "D"):
            d = cKDTree(model.P.detach().cpu().numpy()).query(data["test_surf_x"])[0]
            out.update(
                effective_experts=utilization(model, data, device),
                mean_anchor_distance=float(d.mean()),
                init_sigma=model.init_sigma,
            )
        if method == "E":
            ref = predict(model, data["test_near_x"], device, exact=True)
            out.update(
                exact_band_mae=_band(ref, y),
                output_mae_gap=float(np.abs(near - ref).mean(dtype=np.float64)),
                attention_l1=_attention_l1(model, data, device),
            )
        rec = extract_mesh(model, device, res)
        if rec is None:
            out.update(surface_status="no_surface", surface_distance=None)
        else:
            out.update(surface_status="ok", surface_distance=surface_distance(rec, data))
            if mesh_path is not None:
                path = Path(mesh_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                rec.export(path)
        for value in out.values():
            if isinstance(value, float):
                _finite(value)
        return out
