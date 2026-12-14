"""Offline tests for enrollment, geometric supervision and cache integrity."""

import csv
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np
import trimesh

from moe_sdf import data, geometry


class TestGeometry(unittest.TestCase):
    def test_signed_sphere_and_offset(self):
        sphere = trimesh.creation.icosphere(subdivisions=3)
        sphere.invert()
        ref, info = geometry.reference(sphere)
        self.assertEqual(info["route"], "original")
        x = np.array([[0.0, 0.0, 0.0], [0.45, 0.0, 0.0], [1.0, 0.0, 0.0]])
        values = geometry.signed_distance(x, ref)
        np.testing.assert_allclose(values, [-0.9, -0.45, 0.1], atol=0.005)
        np.testing.assert_allclose(abs(values), geometry.unsigned_distance(x, ref), atol=1e-6)
        self.assertLess(info["source_to_reference"]["mean"], 1e-6)
        self.assertGreater(info["reference"]["offset_pass"], 0.99)

    def test_open_sheet(self):
        ref, info = geometry.reference(data._demo("sheet"), grid=64)
        self.assertTrue(ref.is_volume)
        self.assertEqual(info["route"], "shell")
        self.assertFalse(info["source"]["watertight"])
        self.assertIsNone(info["source"]["volume"])
        np.testing.assert_allclose(
            geometry.signed_distance([[0, 0, 0], [0, 0, 0.2]], ref),
            [-2 / 63, 0.2 - 2 / 63],
            atol=1e-5,
        )

    def test_buried_surface(self):
        outer = trimesh.creation.box()
        inner = trimesh.creation.box(extents=[0.1] * 3)
        # This small enclosed component must not create a spurious zero set.
        repaired, info = geometry.reference(trimesh.util.concatenate((outer, inner)), grid=64)
        self.assertEqual(info["source"]["components"], 2)
        self.assertFalse(info["source"]["valid"])
        self.assertEqual(info["reference"]["components"], 1)
        self.assertLess(geometry.signed_distance([[0.0, 0.0, 0.0]], repaired)[0], -0.5)
        inner.invert()
        cavity, info = geometry.reference(trimesh.util.concatenate((outer, inner)), grid=64)
        self.assertEqual(info["source"]["inward_components"], 1)
        self.assertEqual(info["route"], "shell")
        self.assertLess(geometry.signed_distance([[0.0, 0.0, 0.0]], cavity)[0], -0.5)

    def test_internal_walls_are_not_exterior(self):
        outer = trimesh.creation.box()
        inner = trimesh.creation.box(extents=[0.6] * 3)
        floor = trimesh.creation.box(extents=[0.8, 0.8, 0.02])
        r, info = geometry.reference(trimesh.util.concatenate((outer, inner, floor)), grid=64)
        self.assertTrue(r.is_volume)
        self.assertGreater(info["source_to_reference"]["p95"], 4 * 2 / 63)
        self.assertLess(info["visible_to_reference"]["p95"], 4 * 2 / 63)
        self.assertLess(info["visible_fraction"], 0.98)

    def test_wing_and_lost_protrusion(self):
        fuselage = trimesh.creation.box(extents=[0.5, 1.1, 0.55])
        wing = trimesh.creation.box(extents=[1.7, 0.2, 0.065])
        body = trimesh.util.concatenate((fuselage, wing))
        r, info = geometry.reference(body, grid=64)
        self.assertTrue(r.is_volume)
        self.assertEqual(info["route"], "shell")
        with self.assertRaisesRegex(geometry.InvalidGeometry, "displacement"):
            geometry._check_displacement(body, fuselage, {}, 64)

    def test_added_surface(self):
        outer = trimesh.creation.box()
        with self.assertRaisesRegex(geometry.InvalidGeometry, "displacement"):
            geometry._check_displacement(outer, trimesh.creation.box(extents=[1.5] * 3), {}, 64)

    def test_tiny_extra_island(self):
        hull = trimesh.creation.box()
        island = trimesh.creation.box(extents=[0.01] * 3).apply_translation([0.85, 0, 0])
        info = {}
        with self.assertRaisesRegex(geometry.InvalidGeometry, "reverse displacement"):
            geometry._check_displacement(hull, trimesh.util.concatenate((hull, island)), info, 64)
        self.assertLess(info["reference_to_source"]["p95"], 1e-6)
        self.assertGreater(info["reverse_max"], 4 * 2 / 63)

    def test_malformed(self):
        outer = trimesh.creation.box()
        outer.vertices[0, 0] = np.nan
        with self.assertRaises(geometry.InvalidGeometry):
            geometry.reference(outer)


class TestData(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        with Path(data.__file__).with_name("airplanes.csv").open() as f:
            self.ids = [row["object_id"] for row in csv.DictReader(f)]

    def test_pool_integrity(self):
        (entry,) = data.prepare("demo", self.root, 1)
        first = data.build(entry, self.root, quick=True)
        again = data.build(entry, self.root, quick=True)
        self.assertEqual(first["reference_hash"], entry["reference_hash"])
        self.assertEqual(first["split_hash"], again["split_hash"])
        # The outer radius is normalized to 0.9 before sampling the faceted torus.
        scale = 0.9 / (0.62 + 0.2)
        for prefix in ("train", "test_near", "test_unif"):
            x, y = first[prefix + "_x"], first[prefix + "_y"]
            radius = np.hypot(x[:, 0], x[:, 1])
            distance = np.hypot(radius - 0.62 * scale, x[:, 2]) - 0.2 * scale
            np.testing.assert_allclose(y, distance, atol=0.003)
        points = np.vstack(
            [first[k] for k in ("train_x", "test_near_x", "test_unif_x", "test_surf_x", "surf_x")]
        )
        self.assertEqual(len(points), len(np.unique(points, axis=0)))
        self.assertGreaterEqual(len(first["train_x"]), 4096)
        self.assertGreaterEqual(len(first["surf_x"]), 1024)
        self.assertGreaterEqual(len(first["test_near_x"]), 4096)
        np.testing.assert_allclose(np.linalg.norm(first["surf_n"], axis=1), 1.0, atol=1e-5)
        with self.assertRaisesRegex(ValueError, "source hash"):
            data.build(dict(entry, source_hash="wrong"), self.root, True)
        with self.assertRaisesRegex(ValueError, "reference hash"):
            data.build(dict(entry, reference_hash="wrong"), self.root, True)
        (path,) = (self.root / "cache").glob("samples-*.npz")
        with np.load(path) as f:
            altered = dict(f)
        altered["train_x"][0, 0] += 1
        np.savez(path, **altered)
        with self.assertRaisesRegex(ValueError, "sample cache"):
            data.build(entry, self.root, True)

    def _archive(self, names):
        archive = self.root / "02691156.zip"
        with ZipFile(archive, "w") as z:
            for i, name in enumerate(names):
                mesh = trimesh.creation.box(extents=[1.0, 1.0, 1.0 + 0.01 * i])
                z.writestr(
                    f"02691156/{name}/models/model_normalized.obj", mesh.export(file_type="obj")
                )
        return archive

    def test_shape_archive(self):
        archive = self._archive(["extra", *reversed(self.ids)])
        entries = data.prepare("shapenet", self.root, 10, archive)
        order = [0, 2, 4, 6, 8, 1, 3, 5, 7, 9]
        self.assertEqual([e["label"] for e in entries], [f"shapenet_{j}" for j in order])
        self.assertEqual([e["object_id"] for e in entries], [self.ids[j] for j in order])
        self.assertEqual(entries[8]["object_id"], "b7b8ffe2f07e4eff95dfd5eb5f06d19")
        for e in entries:
            path = self.root / e["path"]
            self.assertEqual(e["source_hash"], sha256(path.read_bytes()).hexdigest())
            self.assertEqual(e["geometry"]["route"], "original")
        self.assertEqual(data.build(entries[0], self.root, True)["mesh"].faces.shape, (12, 3))
        (self.root / entries[0]["path"]).write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "differs from archive"):
            data.prepare("shapenet", self.root, 3, archive)

    def test_bad_archives(self):
        for names in (self.ids[:9], [*self.ids[:9], "../bad"]):
            with self.assertRaises(ValueError):
                data.prepare("shapenet", self.root, 1, self._archive(names))
        with self.assertWarns(UserWarning):
            archive = self._archive([*self.ids, self.ids[0]])
        with self.assertRaisesRegex(ValueError, "unique"):
            data.prepare("shapenet", self.root, 1, archive)

    def test_wrong_thingi_receipt(self):
        path = self.root / "raw/thingi10k/736124.stl"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"wrong mesh")
        with self.assertRaisesRegex(ValueError, "receipt mismatch"):
            data.prepare("thingi10k", self.root, 1)


if __name__ == "__main__":
    unittest.main()
