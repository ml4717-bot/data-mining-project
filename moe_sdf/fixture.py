"""Offline float32 forward-pass parity check using identical serialized tensors."""

from __future__ import annotations

import hashlib
import io

import numpy as np
import torch

from .models import MLPSDF, MoESDF


def _hash(tensors):
    digest = hashlib.sha256()
    for name, value in sorted(tensors.items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def _values(name, shape, scale=1.0):
    """Signed 16-bit integers times a power of two, exact in float32.

    SHAKE gives one stable stream per tensor, independent of RNG, BLAS and
    constructor order. Keep this numerical probe separate from initialization.
    """
    n = int(np.prod(shape))
    raw = hashlib.shake_256(("9283/" + name).encode()).digest(2 * n)
    values = np.frombuffer(raw, dtype="<i2").astype(np.float32).reshape(shape)
    return torch.from_numpy(values) * (scale / 32768)


@torch.no_grad()
def _fixture_model(method):
    # Positions on six faces of a cube with exactly representable unit normals.
    with torch.random.fork_rng(devices=[]):
        if method == "A":
            model = MLPSDF()
        else:
            i = np.arange(32)
            sides = i % 3
            normals = np.zeros((32, 3), np.float32)
            normals[i, sides] = np.where(i % 2, 1, -1)
            positions = _values(
                "anchors-" + ("D" if method == "D" else "FPS"), (32, 3), 0.5
            ).numpy()
            positions[i, sides] = normals[i, sides] * 0.5
            model = MoESDF(method, positions, normals, seed=2, m=256, sigma=0.25)

    # Replace every trainable tensor and all computed buffers, including the
    # QR-generated projection whose rounding depends on the host's libraries.
    fixed = {"log_tau": -0.25, "log_sigma": -1.5, "log_alpha": 1.0}
    for name, tensor in model.named_parameters():
        if name in fixed:
            tensor.fill_(fixed[name])
        else:
            scale = {"keys": 0.25, "b": 0.25, "c": 0.03125}.get(name, 0.0625)
            tensor.copy_(_values(name, tensor.shape, scale))
    model.pe.freqs.copy_(torch.tensor([13176795 * 2.0 ** (i - 22) for i in range(6)]))
    if method == "E":
        model.W.copy_(_values("W", model.W.shape, 2.0))
    return model.eval()


@torch.no_grad()
def check(device):
    """Use CPU as the numerical reference. Raise on nonfinite or out-of-tolerance outputs."""
    x = _values("queries", (37, 3))
    atol, rtol = 1e-5, 1e-4
    errors, hashes = {}, {}

    def compare(name, actual, expected):
        actual = actual.cpu()
        if not torch.isfinite(actual).all() or not torch.isfinite(expected).all():
            raise FloatingPointError(f"{name} parity check: nonfinite values")
        torch.testing.assert_close(
            actual,
            expected,
            atol=atol,
            rtol=rtol,
            msg=lambda reason: f"{name} on {device}: {reason}",
        )
        errors[name] = float((actual - expected).abs().max())

    for method in "ABCDE":
        model = _fixture_model(method)
        state = model.state_dict()
        hashes[method] = _hash(state)
        buf = io.BytesIO()
        torch.save((x, state), buf)
        buf.seek(0)
        queries, weights = torch.load(buf, map_location="cpu", weights_only=True)
        reference = model(x)
        model.load_state_dict(weights)
        model.to(device)
        queries = queries.to(device)
        if method == "E":
            compare("E_uncached", model(queries), reference)
            model.freeze()
        compare(method, model(queries), reference)

    return dict(
        device=str(device),
        queries=len(x),
        input_hash=_hash({"x": x}),
        weight_hashes=hashes,
        atol=atol,
        rtol=rtol,
        errors=errors,
        max_abs_error=max(errors.values()),
    )
