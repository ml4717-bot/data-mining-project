"""Private mesh diagnostics never remove or substitute objects."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import trimesh

from inspect_meshes import inspect, inspect_reference
from moe_sdf import geometry, protocol, worker


class InspectionTests(unittest.TestCase):
    def test_solid_box_and_slice_axes(self):
        box = trimesh.creation.box(extents=(1.5, 1.0, 0.5))
        metrics, images = inspect_reference(box, 256)
        self.assertFalse(metrics["warnings"])
        self.assertAlmostEqual(metrics["volume"], 0.75)
        # At horizontal coordinate 0.625 only the two x views are inside.
        np.testing.assert_array_equal(images[:, 128, 208], [True, True, False])
        np.testing.assert_array_equal(images[:, 176, 128], [True, False, False])

    def test_open_box_passes_repair_but_prompts_review(self):
        box = trimesh.creation.box()
        for _ in range(3):
            box = box.subdivide()
        x, y, z = box.triangles_center.T
        box.update_faces((z < 0.49) | (np.hypot(x, y) > 0.15))
        mesh, info = geometry.reference(box, grid=64)
        self.assertTrue(info["reference"]["valid"])
        metrics, images = inspect_reference(mesh, 64)
        self.assertIn("possible hollow interior", metrics["warnings"])
        self.assertIn("thin walls", metrics["warnings"])
        self.assertFalse(images[:, 128, 128].any())

    def test_private_output_from_locked_manifest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError, "prepare"):
                inspect(root, "demo")
            (entry,) = worker.enroll(root, "demo", 1)
            manifest = root / "manifests" / "demo.json"
            before = manifest.read_bytes()
            inspect(root, "demo")
            dest = root / "qc" / "demo-inspection"
            (row,) = protocol.read_json(dest / "summary.json")["included"]
            self.assertEqual(row["reference_hash"], entry["reference_hash"])
            self.assertTrue((dest / "torus.png").read_bytes().startswith(b"\x89PNG"))
            self.assertEqual(manifest.read_bytes(), before)
