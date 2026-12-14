"""Small, deterministic CPU controls. No external data or fitting required."""

import math
import unittest

import numpy as np
import torch
import trimesh

from moe_sdf.models import make_model, n_params, _orthogonal_gaussian
from moe_sdf.sampling import anchors, _fps


def fixture():
    mesh = trimesh.creation.icosphere(subdivisions=2, radius=0.73)
    p, i = trimesh.sample.sample_surface(mesh, 1152, seed=713)
    return dict(mesh=mesh, surf_x=p.astype("f"), surf_n=mesh.face_normals[i].astype("f"))


def direct(model, x, features=False):
    """Independent expression in double precision for a small reference batch."""
    z = model.pe(x)
    q = model.qnet(z).double() / model.log_tau.double().exp().sqrt()
    k = model.keys.double() / model.log_tau.double().exp().sqrt()
    p = model.P.double()
    delta = x.double()[:, None] - p[None]
    scores = q @ k.T
    if model.method in ("C", "D"):
        scores -= delta.square().sum(-1) / (2 * model.log_sigma.double().exp().square())
    if model.method == "E":
        a = model.log_alpha.double().exp()
        scores = scores + model.b - a.square() * delta.square().sum(-1) / 2
        if features:

            def phi(t):
                return (t @ model.W.double().T - 0.5 * t.square().sum(-1, keepdim=True)).exp()

            f = phi(torch.cat([q, a * x.double()], -1))
            g = phi(torch.cat([k, a * p], -1))
            key_bias = (model.b - 0.5 * a.square() * p.square().sum(-1)).exp()
            scores = ((f @ g.T) * key_bias).log()
    weights = scores.softmax(-1)
    experts = (
        (delta * model.N.double()).sum(-1) + model.trunk(z).double() @ model.U.double().T + model.c
    )
    return (weights * experts).sum(-1).float(), weights.float()


class Controls(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = fixture()

    def test_parameter_counts_and_initialization(self):
        before = torch.random.get_rng_state()
        self.assertEqual(n_params(make_model("A", 0, 1, self.data)), 413803)
        for count, sizes in [
            (128, [269921, 270049, 270049, 270050]),
            (256, [290529, 290785, 290785, 290786]),
            (512, [331745, 332257, 332257, 332258]),
            (1024, [414177, 415201, 415201, 415202]),
        ]:
            b, c, d, e = models = [make_model(m, count, 1, self.data) for m in "BCDE"]
            self.assertEqual([n_params(model) for model in models], sizes)
            for model in models:
                self.assertFalse(model.U.count_nonzero() or model.c.count_nonzero())
                for name, param in b.named_parameters():
                    self.assertTrue(torch.equal(param, model.get_parameter(name)))
            self.assertTrue(torch.equal(b.P, c.P) and torch.equal(b.P, e.P))
            self.assertFalse(torch.equal(c.P, d.P))
            self.assertTrue(torch.equal(c.log_sigma, d.log_sigma))
            self.assertEqual(c.calibration_s, d.calibration_s)
            self.assertGreater(c.init_sigma, 0)
            self.assertTrue(0.09 < float(e.keys.detach().std()) < 0.11)
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))

    def test_nested_prefixes_and_fixed_calibration(self):
        for random in (True, False):
            p, _, _ = anchors(self.data, 128, 2, random=random)
            q, _, _ = anchors(self.data, 1024, 2, random=random)
            self.assertTrue(np.array_equal(p, q[:128]))
            self.assertEqual(len(np.unique(q, axis=0)), 1024)
        a = make_model("E", 128, 2, self.data)
        b = make_model("E", 512, 2, self.data)
        self.assertTrue(torch.equal(a.W, b.W) and torch.equal(a.keys, b.keys[:128]))
        self.assertFalse(torch.equal(a.W, make_model("E", 128, 1, self.data).W))
        p = anchors(self.data, 128, 0)[0].astype(float)
        d = np.linalg.norm(p[:, None, :] - p[None, :, :], axis=-1)
        sigma = np.median(np.sort(d, axis=-1)[:, 1:5].mean(-1))
        for seed in range(3):
            for method in "CD":
                model = make_model(method, 128, seed, self.data)
                self.assertAlmostEqual(model.init_sigma, sigma)
                self.assertTrue(torch.allclose(model.log_sigma.exp(), torch.full((128,), sigma)))

    def test_fps_full_pool(self):
        x = self.data["surf_x"]
        ids = _fps(x, 12, np.random.default_rng(0))
        for i in range(1, len(ids)):
            ds = np.linalg.norm(x[:, None] - x[ids[:i]], axis=-1)
            self.assertEqual(ids[i], ds.min(axis=-1).argmax())
        with self.assertRaises(ValueError):
            _fps(np.zeros((10, 3)), 2, np.random.default_rng())

    def test_projection(self):
        for seed in (0, 1, 2):
            w = _orthogonal_gaussian(700, 35, torch.Generator().manual_seed(seed))
            self.assertLess(abs(float(w.mean())), 0.04)
            self.assertLess(abs(float(w.std()) - 1), 0.04)
            # Squared Gaussian lengths follow chi-square(35), with variance 70.
            lengths = w.square().sum(1)
            self.assertTrue(45 < float(lengths.var()) < 100)
            unit = torch.nn.functional.normalize(w[:35])
            torch.testing.assert_close(unit @ unit.T, torch.eye(35), atol=1e-5, rtol=1e-4)
            self.assertTrue((w[::35, 0] > 0).any() and (w[::35, 0] < 0).any())

    def test_tangent_and_exact_attention(self):
        x = torch.from_numpy(self.data["surf_x"][:11])
        for method in "BCDE":
            model = make_model(method, 16, 2, self.data)
            y, weights = direct(model, x)
            torch.testing.assert_close(model(x, exact=True), y, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(model.attention(x), weights, atol=1e-5, rtol=1e-4)
            model(x).square().mean().backward()
            for p in model.parameters():
                self.assertTrue(torch.isfinite(p.grad).all())

    @torch.no_grad()
    def test_positive_features_and_cache(self):
        x = torch.from_numpy(self.data["surf_x"][:17])
        for seed, alpha in [(0, 0.2), (1, 3), (2, 8)]:
            model = make_model("E", 24, seed, self.data, m=71)
            gen = torch.Generator().manual_seed(seed)
            for t in (model.U, model.c, model.b):
                t.normal_(std=0.23, generator=gen)
            model.log_alpha.fill_(math.log(alpha))
            model.log_tau.fill_(math.log(0.7))
            expected, weights = direct(model, x, features=True)
            exact, _ = direct(model, x)
            torch.testing.assert_close(model(x, exact=True), exact, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(model.feature_attention(x), weights, atol=1e-5, rtol=1e-4)
            torch.testing.assert_close(model(x), expected, atol=1e-5, rtol=1e-4)
            model.freeze()
            torch.testing.assert_close(model(x), expected, atol=1e-5, rtol=1e-4)
            model.train()
            self.assertIsNone(model._frozen)
            model.freeze()
            model.load_state_dict(model.state_dict())
            self.assertIsNone(model._frozen)
            model.freeze()
            for name in ("P", "N", "U", "c", "b", "keys"):
                delattr(model, name)
            torch.testing.assert_close(model(x), expected, atol=1e-5, rtol=1e-4)
