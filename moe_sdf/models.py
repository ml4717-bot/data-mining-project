"""Per-object signed distance networks with tangent-plane experts.

Expert j predicts n_j·(x - p_j) + u_j·h(x) + c_j. Pool rows
v_j = [u_j, n_j, c_j - n_j·p_j] before taking the dot with [h(x), x, 1].
B uses softmax(q·k_j / tau). C and D subtract ||x-p_j||²/(2 sigma_j²)
from these logits. E trains through fixed positive features and a normalized
table of pooled rows. Its exact reference uses q·k_j/tau - alpha²||x-p_j||²/2 + b_j.
"""

from __future__ import annotations

import math
import torch
from torch import nn

from .sampling import anchors, calibration


class Fourier(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("freqs", math.pi * 2.0 ** torch.arange(6))

    def forward(self, x):
        angles = x[..., None] * self.freqs
        return torch.cat([x, angles.sin().flatten(-2), angles.cos().flatten(-2)], -1)


def _mlp(width, depth, out):
    layers = []
    for i in range(depth):
        layers.extend([nn.Linear(width if i else 39, width), nn.Softplus(beta=100)])
    return nn.Sequential(*layers, nn.Linear(width, out))


class MLPSDF(nn.Module):
    method, K, m = "A", 0, 0
    calibration_s = sampling_s = 0.0

    def __init__(self):
        super().__init__()
        self.pe = Fourier()
        self.layers = nn.ModuleList(
            nn.Linear(d, 237) for d in [39, 237, 237, 237, 276, 237, 237, 237]
        )
        self.out = nn.Linear(237, 1)
        self.act = nn.Softplus(beta=100)

    def forward(self, x):
        h = z = self.pe(x)
        for i, layer in enumerate(self.layers):
            if i == 4:
                h = torch.cat([h, z], -1)
            h = self.act(layer(h))
        return self.out(h).squeeze(-1)


def _orthogonal_gaussian(m, d, gen):
    """Gaussian marginals from sign-corrected Haar frames and independent radii."""
    blocks = []
    for _ in range(math.ceil(m / d)):
        q, r = torch.linalg.qr(torch.randn(d, d, generator=gen))
        signs = torch.where(r.diagonal() < 0, -1.0, 1.0)
        blocks.append((q * signs).T)
    radii = torch.randn(m, d, generator=gen).norm(dim=1, keepdim=True)
    return torch.cat(blocks)[:m] * radii


class MoESDF(nn.Module):
    def __init__(self, method, p, n, seed, m, sigma):
        super().__init__()
        self.method, self.K, self.m = method, len(p), m if method == "E" else 0
        self.register_buffer("P", torch.tensor(p, dtype=torch.float32))
        self.register_buffer("N", torch.tensor(n, dtype=torch.float32))
        self.pe = Fourier()
        self.trunk = _mlp(256, 4, 128)
        self.qnet = _mlp(64, 2, 32)
        keys = torch.randn(self.K, 32, generator=torch.Generator().manual_seed(20000 + seed))
        self.keys = nn.Parameter(keys * 0.1)
        self.U = nn.Parameter(torch.zeros(self.K, 128))
        self.c = nn.Parameter(torch.zeros(self.K))
        self.log_tau = nn.Parameter(torch.zeros(()))
        self.init_sigma = sigma
        if method in ("C", "D"):
            self.log_sigma = nn.Parameter(torch.full((self.K,), math.log(sigma)))
        elif method == "E":
            gen = torch.Generator().manual_seed(30000 + seed)
            self.register_buffer("W", _orthogonal_gaussian(m, 35, gen))
            self.log_alpha = nn.Parameter(torch.tensor(math.log(3.0)))
            self.b = nn.Parameter(torch.zeros(self.K))
        self._frozen = None

    def expert_values(self):
        off = self.c - (self.N * self.P).sum(-1)
        return torch.cat([self.U, self.N, off[:, None]], -1)

    def attention(self, x, q=None):
        """Exact distribution, including E's own same-weight reference."""
        if q is None:
            q = self.qnet(self.pe(x))
        logits = (q @ self.keys.T) * torch.exp(-self.log_tau)
        if self.method != "B":
            sq = (x * x).sum(-1, keepdim=True) - 2 * (x @ self.P.T) + (self.P * self.P).sum(-1)
            if self.method == "E":
                logits = logits + self.b - sq * (0.5 * torch.exp(2 * self.log_alpha))
            else:
                logits = logits - sq * (0.5 * torch.exp(-2 * self.log_sigma))
        return torch.softmax(logits, dim=-1)

    def _key_log_features(self):
        # psi_j includes the spatial key bias in addition to the Gaussian norm.
        k = self.keys * torch.exp(-0.5 * self.log_tau)
        p = torch.exp(self.log_alpha) * self.P
        w = torch.cat([k, p], dim=-1)
        bias = self.b - 0.5 * ((w * w).sum(-1) + (p * p).sum(-1))
        return w @ self.W.T + bias[:, None]

    def _query_log_features(self, x, q):
        # All query-only scalar factors cancel in normalized attention.
        z = torch.cat([q * torch.exp(-0.5 * self.log_tau), self.log_alpha.exp() * x], -1)
        return z @ self.W.T

    def preprocess(self):
        """Build the O(m d) table (T/s, log s) in O(K m d) time."""
        g = self._key_log_features()
        return torch.softmax(g, 0).T @ self.expert_values(), torch.logsumexp(g, 0)

    @torch.no_grad()
    def freeze(self):
        """Build E's inference cache. Call train() before updating weights."""
        self.eval()
        if self.method == "E":
            self._frozen = self.preprocess()
        return self

    def train(self, mode=True):
        if mode:
            self._frozen = None
        return super().train(mode)

    def _apply(self, *args, **kwargs):
        self._frozen = None
        return super()._apply(*args, **kwargs)

    def _load_from_state_dict(self, *args, **kwargs):
        self._frozen = None
        return super()._load_from_state_dict(*args, **kwargs)

    def feature_attention(self, x):
        """Explicit K weights for diagnostics only, computed in stable log space."""
        g = self._key_log_features()
        f = self._query_log_features(x, self.qnet(self.pe(x)))
        return torch.softmax(f + torch.logsumexp(g, 0), -1) @ torch.softmax(g, 0).T

    def forward(self, x, *, exact=False):
        z = self.pe(x)
        phi = torch.cat([self.trunk(z), x, torch.ones_like(x[:, :1])], -1)
        q = self.qnet(z)
        if self.method != "E" or exact:
            pooled = self.attention(x, q) @ self.expert_values()
        else:
            vbar, log_s = self._frozen if self._frozen is not None else self.preprocess()
            pooled = torch.softmax(self._query_log_features(x, q) + log_s, -1) @ vbar
        return (pooled * phi).sum(-1)


def make_model(method: str, k: int, seed: int, data: dict, m: int = 256):
    if method not in ("A", "B", "C", "D", "E") or (method == "A") != (k == 0):
        raise ValueError("Expected A with K=0 or a mixture B-E with positive K")
    if method == "E" and m < 1:
        raise ValueError("Positive feature count required")
    # Construct on CPU without changing the training loop's RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(10000 + seed)
        if method == "A":
            return MLPSDF()
        p, n, sampling_s = anchors(data, k, seed, random=method == "D")
        sigma, seconds = calibration(data, k) if method in ("C", "D") else (None, 0.0)
        model = MoESDF(method, p, n, seed, m, sigma)
        model.sampling_s, model.calibration_s = sampling_s, seconds
        return model


def n_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
