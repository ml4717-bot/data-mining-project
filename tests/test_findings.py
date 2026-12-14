"""Check report arithmetic against a small, deliberately incomplete surface table."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import trimesh
import numpy as np

from moe_sdf.analysis import summarize
from moe_sdf.findings import write_findings
from moe_sdf.visuals import shaded
from tests.test_analysis import fake


class Findings(unittest.TestCase):
    def test_matched_surfaces(self):
        ids = ["p", "q", "r"]
        records = fake(ids, "hybrid")
        for row in records:
            row["surface_distance"] = {"p": 1.0, "q": 2.0, "r": 3.0}[row["object_id"]]
            if row["object_id"] == "p" and row["method"] == "A" and row["seed"] == 1:
                row.update(surface_status="no_surface", surface_distance=None)
        coverage = dict(
            tier="hybrid",
            mode="study",
            by_dataset=dict(thingi10k=dict(ok=len(records), failed=0, missing=0)),
            enrollment=dict(
                thingi10k=dict(enrolled=3, requested_slots=3, reserves_used=0, unenrolled_fits=0)
            ),
        )
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            write_findings(out, coverage, *summarize("thingi10k", ids, records), None)
            report = (out / "findings.md").read_text()
            self.assertIn("2 jointly successful designs", report)
            self.assertEqual(report.count("| 2.5 |"), 5)
            self.assertIn("Joint surface distance", report)
            self.assertIn("Median surface difference", report)
            self.assertIn("Median C minus D", report)
            self.assertIn("Seeds **0,1,2**", report)
            self.assertIn("Seeds **0**", report)
            self.assertIn("0.011", report)
            self.assertIn("Exploratory only", report)
            self.assertIn("shapenet has no exchange", report)
            write_findings(out, coverage, *summarize("thingi10k", ids, []), None)
            self.assertIn("No complete five-method comparison", (out / "findings.md").read_text())

    def test_orthographic_box(self):
        mesh = trimesh.creation.box()
        img = shaded(mesh, 1.0, 48)
        self.assertEqual(img.shape, (48, 48, 3))
        self.assertTrue(np.all(img[0, 0] == 1))
        self.assertTrue(np.all(img[24, 24] < 1))
        self.assertTrue(np.isfinite(img).all())
