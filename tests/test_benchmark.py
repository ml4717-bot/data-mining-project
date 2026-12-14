import unittest
from functools import partial

import torch

from moe_sdf.benchmark import measure, sweep


class TimingTests(unittest.TestCase):
    def test_balanced_rounds(self):
        visits = []
        cases = {i: partial(visits.append, i) for i in range(8)}
        stats = measure(cases, "cpu", repeats=20)
        rounds = [tuple(visits[i : i + 8]) for i in range(0, len(visits), 8)]
        self.assertEqual(len(rounds), 25)
        self.assertGreater(len(set(rounds[5:])), 1)
        for order in rounds:
            self.assertCountEqual(order, cases)
        for value in stats.values():
            self.assertEqual(len(value["samples_ms"]), 20)

    def test_sweep(self):
        state = torch.random.get_rng_state()
        data = sweep("cpu", quick=True, batch=1025)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        self.assertEqual(data["batch"], 1025)
        self.assertEqual(data["repeats"], 3)
        self.assertEqual(
            [(r["method"], r["k"]) for r in data["rows"]],
            [(m, k) for k in (64, 128) for m in "BCE"],
        )
        for row in data["rows"]:
            self.assertEqual(len(row["query"]["samples_ms"]), 3)
            if row["method"] == "E":
                self.assertEqual(len(row["setup"]["samples_ms"]), 3)
            else:
                self.assertIsNone(row["setup"])

    def test_batch_limits(self):
        for batch in (0, 16385):
            with self.assertRaisesRegex(ValueError, "Timing batch"):
                sweep("cpu", batch=batch)
        with self.assertRaisesRegex(ValueError, "--large"):
            sweep("cpu", large=True, batch=1025)
