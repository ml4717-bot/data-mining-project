"""A development run must never borrow another accelerator's timings."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import verify
from moe_sdf import protocol, worker


class TestDevelopment(unittest.TestCase):
    def test_identity_and_receipt(self):
        e = dict(dataset="demo", object_id="torus", source_hash="original")
        d = dict(reference_hash="ref", split_hash="split")
        job = next(protocol.jobs())
        result = dict(
            params=413803,
            band_mae=0.02,
            near_mae=0.03,
            surface_status="ok",
            surface_distance=0.01,
            train_s=2,
            curve=[dict(step=6000, loss=0.02)],
        )
        with (
            TemporaryDirectory() as tmp,
            patch.object(verify, "sources", return_value=[e]),
            patch.object(verify.data, "build", return_value=d),
            patch.object(verify.fixture, "check", return_value={}),
            patch.object(verify.protocol, "jobs", return_value=[job]),
            patch.object(verify.train, "hardware", side_effect=lambda name: dict(device=name)),
            patch.object(worker, "fit_one", return_value=result) as fit,
            patch("builtins.print"),
        ):
            root = Path(tmp)
            verify.validate(root, "cpu", True)
            verify.validate(root, "cpu", True)
            self.assertEqual(fit.call_count, 1)
            done = next(root.glob("study/*/done.json"))
            row = worker.unseal(protocol.read_json(done))
            protocol.write_json(done, worker.seal(dict(row, hardware=dict(device="cuda"))))
            with self.assertRaisesRegex(ValueError, "development receipt"):
                verify.validate(root, "cpu", True)
            verify.validate(root, "cuda", True)
            for obj, key in [(e, "source_hash"), (d, "reference_hash"), (d, "split_hash")]:
                obj[key] += "-changed"
                verify.validate(root, "cuda", True)
            self.assertEqual(fit.call_count, 5)
