"""Exercise the same per-object layout used for multi-GPU runs on a small CPU queue."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from moe_sdf import worker
from run import exit_code, main


class ObjectQueue(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.args = ["--root", temp.name, "--limit", "2"]
        self.cmd = ["run", "--quick", "--device", "cpu", "--threads", "2", *self.args]

    def invoke(self, *args):
        return main([*self.cmd, "--by-object", *args])

    def collect(self):
        return worker.collect(sorted(self.root.glob("quick/objects/demo/*/exchange")), True)[1]

    def test_pilot_resume_and_merge(self):
        with self.assertRaisesRegex(ValueError, "prepare"):
            self.invoke()
        main(["prepare", *self.args])
        pilot = self.invoke("--pilot")
        self.assertEqual(list(pilot["objects"]), ["torus"])
        self.assertEqual(pilot["objects"]["torus"]["completed"], 5)
        a = self.invoke("--shard", "0/2")
        b = self.invoke("--shard", "1/2")
        self.assertEqual(a["objects"]["torus"]["skipped"], 5)
        self.assertEqual(b["objects"]["sheet"]["completed"], 5)
        self.assertEqual(len(self.collect()), 10)
        with self.assertRaisesRegex(ValueError, "by-object"):
            main(self.cmd)

    def test_recorded_failure_stays_local_and_visible(self):
        main(["prepare", *self.args])
        fit = worker.fit_one

        def fail_first(job, sample, *args):
            if sample["name"] == "torus":
                raise FloatingPointError("test failure")
            return fit(job, sample, *args)

        with patch.object(worker, "fit_one", side_effect=fail_first):
            summary = self.invoke()
        self.assertEqual(exit_code(summary), 2)
        self.assertEqual(summary["objects"]["sheet"]["completed"], 5)
        self.assertEqual(len(self.collect()), 6)
        restart = self.invoke()
        self.assertEqual(restart["objects"]["torus"]["prior_failures"], 1)
        self.assertEqual(restart["objects"]["sheet"]["skipped"], 5)
        self.assertEqual(exit_code(restart), 2)

    def test_no_switching_layout_or_resetting_clock(self):
        main(["prepare", *self.args])
        with patch("run.time") as clock:
            clock.perf_counter.side_effect = [0, 61]
            self.assertEqual(exit_code(self.invoke("--minutes", "1")), 3)
        main([*self.cmd, "--max-jobs", "1"])
        with self.assertRaisesRegex(ValueError, "separate root"):
            self.invoke()
