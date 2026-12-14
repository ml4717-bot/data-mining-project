import tempfile
import unittest
from pathlib import Path
from run import main, exit_code
from unittest.mock import patch
from moe_sdf import protocol


class CLI(unittest.TestCase):
    def test_print_plan(self):
        with tempfile.TemporaryDirectory() as t:
            f = Path(t) / "jobs.json"
            summary = main(["plan", "--json", str(f)])
            self.assertEqual(len(protocol.read_json(f)), 51)
            self.assertEqual(summary[-1]["total"], 1020)

    def test_quick_exact_scope(self):
        self.assertEqual(protocol.settings(True)["steps"], 12)
        self.assertNotEqual(
            protocol.digest(protocol.settings(True)), protocol.digest(protocol.settings())
        )

    def test_demo_limit(self):
        with self.assertRaises(ValueError):
            main(["prepare", "--limit", "3"])

    def test_no_inference_from_smoke(self):
        with self.assertRaises(ValueError):
            main(["report", "--quick", "--infer", "--inputs", "absent", "--out", "absent"])

    def test_invalid_dataset(self):
        from moe_sdf.worker import check_manifest

        with self.assertRaises(ValueError):
            check_manifest([dict(dataset="thingi10k", object_id="100028", parent_id="33732")])

    def test_missing_archive(self):
        with tempfile.TemporaryDirectory() as t, self.assertRaises(ValueError):
            main(["prepare", "--dataset", "shapenet", "--root", t])

    def test_reduced_inference_flag(self):
        args = ["report", "--inputs", "rows", "--out", "tables", "--infer-reduced"]
        with self.assertRaisesRegex(ValueError, "requires --infer"):
            main(args)
        with patch("moe_sdf.analysis.report") as report:
            main(args + ["--infer"])
            self.assertEqual(report.call_args.args[-2:], (True, True))

    def test_exit_status(self):
        self.assertEqual(exit_code({"status": "complete"}), 0)
        self.assertEqual(exit_code({"status": "failed"}), 2)
        self.assertEqual(exit_code({"status": "incomplete", "stop_reason": "minutes"}), 3)
        self.assertEqual(exit_code({"status": "incomplete", "stop_reason": "max_jobs"}), 0)

    def test_preparation_timeout(self):
        with (
            patch(
                "moe_sdf.worker.enroll",
                return_value=[dict(object_id="torus", parent_id="torus", dataset="demo")],
            ),
            patch("run.time") as clock,
        ):
            clock.perf_counter.side_effect = [0, 61]
            summary = main(["run", "--device", "cpu", "--minutes", "1", "--limit", "1"])
            self.assertEqual(summary["stop_reason"], "minutes")
            self.assertEqual(exit_code(summary), 3)
