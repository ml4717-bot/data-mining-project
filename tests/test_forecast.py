import unittest
from moe_sdf.forecast import estimate
from moe_sdf.protocol import jobs


def fixtures(tier="core"):
    return [
        dict(
            **j,
            hardware="cpu",
            dataset="demo",
            status="ok",
            attempts=1,
            resumed_at=0,
            object_id="torus",
            prep_s=0,
            elapsed_s=60,
        )
        for j in jobs(tier)
    ]


class Forecast(unittest.TestCase):
    def test_counts(self):
        forecasts = estimate(fixtures(), 10, 2, 1, 300)["scenarios"]
        self.assertEqual([r["fits"] for r in forecasts], [50, 150, 270, 510])
        self.assertAlmostEqual(forecasts[0]["minutes_with_reserve"], 78.33, places=2)
        self.assertEqual(forecasts[-1]["unmeasured_k_using_1024"], [128, 256, 512])
        self.assertFalse(forecasts[-1]["within_window"])

    def test_full(self):
        self.assertEqual(
            estimate(fixtures("full"), 10, 1, 1)["scenarios"][-1]["unmeasured_k_using_1024"], []
        )

    def test_each_stage_includes_one_preparation(self):
        rows = fixtures()
        for row in rows:
            row.update(prep_s=15, elapsed_s=1)
        result = estimate(rows, 10, 1, 3, 65)["scenarios"][-1]
        self.assertEqual(result["prep_stages_using_first"], [2, 3, 4])
        self.assertEqual(result["minutes_with_reserve"], 69.67)
        self.assertEqual(result["compute_usd_with_reserve"], 3.48)
        self.assertFalse(result["within_window"])

    def test_measured_reloads(self):
        rows = fixtures("full")
        for row in rows:
            row.update(prep_s=10 / row["stage"], elapsed_s=1)
        rows[-1]["prep_s"] = 4
        result = estimate(rows, 5, 2, 1)["scenarios"][-1]
        self.assertEqual(result["prep_stages_using_first"], [])
        self.assertEqual(
            result["prep_s_per_object_by_stage"], {"1": 10, "2": 5, "3": 10 / 3, "4": 4}
        )
        self.assertEqual(
            result["minutes_with_reserve"], round(45 + 3 * (51 + 10 + 5 + 10 / 3 + 4) / 45, 2)
        )

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            estimate(fixtures()[1:], 10, 1, 0)

    def test_invalid(self):
        for args in ((5, 6, 0), (10, 1, -1), (0, 0, 0)):
            with self.assertRaises(ValueError):
                estimate(fixtures(), *args)
