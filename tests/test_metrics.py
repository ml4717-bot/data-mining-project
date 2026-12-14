import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import torch
import trimesh

from moe_sdf import fixture, metrics
from moe_sdf.models import make_model


class Sphere(torch.nn.Module):
    def forward(self, x):
        return x.norm(dim=-1) - 0.6


class Constant(torch.nn.Module):
    def forward(self, x):
        return torch.ones_like(x[:, 0])


class Measurements(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        mesh = trimesh.creation.icosphere(subdivisions=3, radius=0.6)
        p, ids = trimesh.sample.sample_surface(mesh, 1200, seed=234)
        p = p.astype(np.float32)
        n = mesh.face_normals[ids].astype(np.float32)
        rng = np.random.default_rng(1)
        near = p[:32] + rng.normal(size=(32, 3)).astype("f") * 0.03
        uniform = rng.uniform(-1, 1, size=(512, 3)).astype("f")
        cls.data = dict(
            mesh=mesh,
            surf_x=p[:1024],
            surf_n=n[:1024],
            test_near_x=near,
            test_near_y=np.linalg.norm(near, axis=1) - 0.6,
            test_unif_x=uniform,
            test_unif_y=np.linalg.norm(uniform, axis=1) - 0.6,
            test_surf_x=p[1024:],
            test_surf_n=n[1024:],
        )

    def test_field_and_mesh(self):
        self.assertLess(metrics.surface_distance(self.data["mesh"], self.data), 1e-7)
        with TemporaryDirectory() as temp:
            path = Path(temp) / "sphere.ply"
            out = metrics.evaluate(Sphere(), self.data, res=32, mesh_path=path)
            self.assertTrue(path.exists())
            mesh = trimesh.load(path, process=False)
            self.assertTrue(mesh.is_volume)
        self.assertEqual(out["surface_status"], "ok")
        self.assertLess(out["surface_distance"], 0.002)
        self.assertGreater(out["normal_cos"], 0.99)
        self.assertLess(out["near_mae"], 1e-6)
        self.assertLess(out["band_mae"], 1e-6)
        self.assertEqual(out["iou"], 1.0)

    def test_no_surface_and_band_definition(self):
        data = dict(
            self.data,
            test_near_x=np.zeros((4, 3), np.float32),
            test_near_y=np.array([-0.1, 0.1, 0.09, 0.11], np.float32),
        )
        model = Constant()
        out = metrics.evaluate(model, data, res=12)
        self.assertEqual(out["surface_status"], "no_surface")
        self.assertIsNone(out["surface_distance"])
        self.assertAlmostEqual(out["band_mae"], 0.97)
        self.assertAlmostEqual(out["band_mae"], metrics.band_mae(model, data))
        self.assertEqual(out["normal_cos"], 0)
        data["test_near_y"][0] = np.nan
        with self.assertRaises(FloatingPointError):
            metrics.band_mae(model, data)

    def test_mixture_metrics(self):
        for method in "CDE":
            model = make_model(method, 12, 0, self.data, m=35)
            score = metrics.band_mae(model, self.data)
            self.assertTrue(model.training)
            self.assertIsNone(model._frozen)
            out = metrics.evaluate(model, self.data, res=9)
            self.assertAlmostEqual(out["band_mae"], score)
            json.dumps(out, allow_nan=False)
            if method == "E":
                y = metrics.predict(model, self.data["test_near_x"], exact=True)
                z = metrics.predict(model, self.data["test_near_x"])
                self.assertAlmostEqual(out["output_mae_gap"], float(np.abs(y - z).mean()))
                self.assertTrue(0 <= out["attention_l1"] <= 2)
                self.assertEqual(out["exact_band_mae"], metrics._band(y, self.data["test_near_y"]))
            else:
                self.assertTrue(1 <= out["effective_experts"] <= model.K)
                self.assertAlmostEqual(
                    out["effective_experts"], metrics.utilization(model, self.data)
                )
                self.assertGreater(out["mean_anchor_distance"], 0)

    def test_fixture(self):
        # Even a different QR basis at construction cannot change this probe.
        with patch("moe_sdf.models._orthogonal_gaussian", return_value=torch.zeros(256, 35)):
            result = fixture.check("cpu")
        self.assertEqual(
            result["input_hash"], "c7e5aaba71e88a9485de22901d77765652292de449f8ce00f7f4e68980e74f61"
        )
        self.assertEqual(
            result["weight_hashes"],
            {
                "A": "815316726e1ff748fae70044f64e461e4d442c951f39efb591387d0926f34b30",
                "B": "cf3d36e2f6085d625cf0bfa0efa59c1d71d56d514f20732bd9c24a450033d36f",
                "C": "013ac6f7f5f1309f9c98ffa12146a45cd9b1a302b718f62bd7af0914b5d7d2d7",
                "D": "ec5253e2eb4bd2d2889271b44cb38d74eadd31067917baeef14ea7f24c7c19f2",
                "E": "955c68f2745d6166158b1499d6404c5d3a350f781716eef84a814a5966cf0e01",
            },
        )
        self.assertEqual(set(result["errors"]), {"A", "B", "C", "D", "E", "E_uncached"})
        self.assertEqual(result["max_abs_error"], 0)
        json.dumps(result, allow_nan=False)
