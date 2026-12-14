import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from moe_sdf import worker
from moe_sdf.protocol import read_json, write_json, settings, digest


class Worker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.t = tempfile.TemporaryDirectory()
        cls.root = Path(cls.t.name)
        cls.entries = worker.enroll(cls.root, "demo", 1)
        cls.exchange = cls.root / "quick/exchange"
        cls.args = (cls.root, cls.entries, "core", "cpu")
        cls.summary = worker.run(*cls.args, quick=True, max_jobs=1)
        cls.record = next((cls.exchange / "records").glob("*.json"))
        cls.row = worker.unseal(read_json(cls.record))

    @classmethod
    def tearDownClass(cls):
        cls.t.cleanup()

    def test_evaluation(self):
        self.assertEqual(self.summary["completed"], 1)
        self.assertEqual(self.summary["status"], "incomplete")
        self.assertEqual(self.summary["remaining"], 4)
        self.assertEqual(self.summary["stop_reason"], "max_jobs")
        self.assertEqual(self.row["method"], "A")
        self.assertEqual(self.row["params"], 413803)
        self.assertEqual(len(self.row["curve"]), 4)
        self.assertGreaterEqual(self.row["band_mae"], 0)
        self.assertNotIn("peak_cuda_allocated_bytes", self.row)

    def test_cuda_memory_includes_evaluation(self):
        events = []

        def peak():
            events.append("peak")
            return 123456

        def evaluate(*args):
            events.append("evaluate")
            return {}

        with (
            patch.object(
                torch.cuda, "reset_peak_memory_stats", side_effect=lambda: events.append("reset")
            ),
            patch.object(torch.cuda, "max_memory_allocated", side_effect=peak),
            patch.object(worker.train, "fit", return_value={}),
            patch.object(worker.train, "sync", side_effect=lambda device: events.append("sync")),
            patch.object(worker.metrics, "evaluate", side_effect=evaluate),
        ):
            result = worker.fit_one(
                next(worker.jobs()), {}, "cuda", settings(True), self.root, "test"
            )
        self.assertEqual(result["peak_cuda_allocated_bytes"], 123456)
        self.assertEqual(events, ["reset", "evaluate", "sync", "peak"])
        row = dict(self.row, hardware={"device": "cuda"})
        with self.assertRaisesRegex(ValueError, "memory measurement"):
            worker.validate(row, settings(True))
        worker.validate(dict(row, peak_cuda_allocated_bytes=123456), settings(True))

    def test_reject_mixed_protocol(self):
        with self.assertRaises(ValueError):
            worker.collect([self.exchange], False)

    def test_manifest_limit(self):
        with self.assertRaises(ValueError):
            worker.enroll(self.root, "demo", 2)

    def test_pilot_restart_keeps_first_object(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            entries = worker.enroll(root, "demo", 2)
            args = (root, entries, "core", "cpu")
            worker.run(*args, quick=True, pilot=True, max_jobs=2)
            summary = worker.run(*args, quick=True, pilot=True)
            self.assertEqual((summary["skipped"], summary["completed"]), (2, 3))
            self.assertEqual(worker.run(*args, quick=True, pilot=True)["skipped"], 5)
            _, rows, _ = worker.collect([root / "quick" / "exchange"], True)
            self.assertEqual({r["object_id"] for r in rows}, {"torus"})
            self.assertEqual(worker.run(*args, quick=True, shard="0/2")["skipped"], 5)
            with self.assertRaisesRegex(ValueError, "core only"):
                worker.run(root, entries, "full", "cpu", quick=True, pilot=True)

    def test_missing_source(self):
        with self.assertRaises(ValueError):
            worker.collect([self.exchange, self.root / "absent"], True)

    def test_duplicate_merge(self):
        obj, r, _ = worker.collect([self.exchange, self.exchange], True)
        self.assertEqual(len(r), 1)
        self.assertEqual(len(obj), 1)

    def test_duplicate_conflict(self):
        from shutil import copytree

        second = self.root / "another"
        copytree(self.exchange, second)
        write_json(second / "records" / self.record.name, worker.seal(dict(self.row, train_s=15)))
        with self.assertRaises(ValueError):
            worker.collect([self.exchange, second], True)

    def test_receipt_integrity(self):
        obj = read_json(self.record)
        obj["band_mae"] = 0
        with self.assertRaises(ValueError):
            worker.unseal(obj)

    def test_bad_metrics(self):
        for mod in [
            dict(surface_status="other"),
            dict(curve=[dict(step=12)]),
            dict(band_mae=-1.0),
            dict(params=42),
            dict(units="mm"),
        ]:
            with self.subTest(mod=mod), self.assertRaises(ValueError):
                worker.validate(dict(self.row, **mod), settings(True))

    def test_object_lock(self):
        path = self.root / "lock"
        with worker.exclusive(path):
            with self.assertRaises(RuntimeError), worker.exclusive(path):
                self.fail("lock collision")

    def test_terminal_failure_stops_queue_and_blocks_restart(self):
        for error, attempts in [
            (RuntimeError("CUDA out of memory"), 1),
            (FloatingPointError("nonfinite"), 1),
            (OSError("I/O"), 2),
        ]:
            with self.subTest(error=error), tempfile.TemporaryDirectory() as t:
                root = Path(t)
                args = root, self.entries, "full", "cpu"
                with patch.object(worker, "fit_one", side_effect=error) as fit:
                    first = worker.run(*args, quick=True)
                    self.assertEqual(fit.call_count, attempts)
                    second = worker.run(*args, quick=True)
                    self.assertEqual(fit.call_count, attempts)
                self.assertEqual((first["failed"], first["remaining"]), (1, 50))
                self.assertEqual(first["status"], "failed")
                self.assertEqual((second["prior_failures"], second["completed"]), (1, 0))
                self.assertEqual(second["stop_reason"], "prior_failure")
                _, receipts, _ = worker.collect([root / "quick/exchange"], True)
                self.assertEqual(len(receipts), 1)
                self.assertEqual(receipts[0]["attempts"], attempts)
                self.assertEqual(receipts[0]["stage"], 1)
                self.assertEqual(len(list(root.rglob("failure-*.txt"))), attempts)

    def test_transient_retry(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            real = worker.fit_one

            def attempt(*args):
                if fit.call_count == 1:
                    raise OSError("I/O")
                return real(*args)

            with patch.object(worker, "fit_one", side_effect=attempt) as fit:
                outcome = worker.run(root, self.entries, "core", "cpu", quick=True, max_jobs=1)
            self.assertEqual((outcome["completed"], outcome["failed"]), (1, 0))
            _, receipts, _ = worker.collect([root / "quick/exchange"], True)
            self.assertEqual(receipts[0]["attempts"], 2)

    def test_pilot_to_shard_zero(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            entries = self.entries + [dict(self.entries[0], object_id="sheet", parent_id="sheet")]
            args = root, entries, "core", "cpu"
            with (
                patch.object(worker.data, "build", return_value={"split_hash": "split"}),
                patch.object(worker, "fit_one", side_effect=FloatingPointError("bad")),
            ):
                # A prior error is still terminal after a change to the shard layout.
                worker.run(*args, quick=True)
                with self.assertRaisesRegex(ValueError, "shard zero"):
                    worker.run(*args, quick=True, shard="1/2")
                second = worker.run(*args, quick=True, shard="0/2")
                self.assertEqual(second["stop_reason"], "prior_failure")

    def test_partition_validation(self):
        entries = [
            {"dataset": "demo", "object_id": "torus"},
            {"dataset": "demo", "object_id": "sheet"},
        ]
        pilot = dict(entries=entries, shard="0/1")
        a, b = [dict(pilot, shard=s) for s in ("0/2", "1/2")]
        first = dict(manifest=digest(pilot), object_id="torus", stage=1)
        worker._check_shards([pilot, a, b], [first])
        with self.assertRaisesRegex(ValueError, "shard counts"):
            worker._check_shards([a, dict(a, shard="1/3")], [])
        for change in (dict(stage=2), dict(object_id="sheet")):
            with self.assertRaisesRegex(ValueError, "first-object"):
                worker._check_shards([pilot, a, b], [dict(first, **change)])

    def test_no_external_manifest_fallback(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            info = worker.unseal(read_json(next((self.exchange / "manifests").glob("*.json"))))
            info["hardware"]["threads"] += 1
            path = root / "manifests" / (digest(info) + ".json")
            write_json(path, worker.seal(info))
            write_json(root / "records" / self.record.name, worker.seal(self.row))
            with self.assertRaisesRegex(ValueError, "local exchange"):
                worker.collect([self.exchange, root], True)

    def test_expired_after_preparation(self):
        with tempfile.TemporaryDirectory() as t, patch.object(worker, "time") as clock:
            clock.perf_counter.side_effect = [0, 0, 0, 0, 61, 61, 61]
            with (
                patch.object(worker.data, "build", return_value={}),
                patch.object(worker, "fit_one", side_effect=AssertionError("admitted too late")),
            ):
                result = worker.run(Path(t), self.entries, "core", "cpu", quick=True, minutes=1)
            self.assertEqual((result["status"], result["stop_reason"]), ("incomplete", "minutes"))
            self.assertEqual(result["remaining"], 5)

    def test_skip_completed(self):
        with patch.object(worker, "fit_one", side_effect=AssertionError("unexpected rerun")):
            for e in self.entries:
                with patch.object(worker, "queue", return_value=[(e, next(worker.jobs()))]):
                    self.assertEqual(worker.run(*self.args, quick=True)["skipped"], 1)
