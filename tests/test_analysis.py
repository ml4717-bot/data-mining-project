import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch
import numpy as np
from moe_sdf.analysis import enrollment, report, summarize, holm, exact_test, METRICS, timing_figure
from moe_sdf.protocol import jobs, write_json


def fake(ids, tier="full"):
    return [
        dict(
            **{m: 0.02 for m in METRICS},
            **j,
            object_id=i,
            status="ok",
            surface_status="ok",
            params=123,
        )
        | {"band_mae": 0.01 * (ord(j["method"]) - 64) + j["seed"] * 0.001}
        for i in ids
        for j in jobs(tier)
    ]


class Analysis(unittest.TestCase):
    def test_holm(self):
        np.testing.assert_allclose(holm([0.04, 0.001, 0.01, 0.9]), [0.08, 0.004, 0.03, 0.9])

    def test_signed_rank(self):
        self.assertAlmostEqual(exact_test(np.arange(1, 9)), 2 / 256)
        self.assertAlmostEqual(exact_test([1, -1] * 4), 1)
        with self.assertRaises(ValueError):
            exact_test(range(8))

    def test_averages(self):
        ids = list("abcdefghij")
        _, s, c = summarize("shapenet", ids, fake(ids), True)
        a = next(r for r in s if r["method"] == "A" and r["scope"] == "main")
        self.assertAlmostEqual(a["band_mae"], 0.011)
        self.assertEqual(a["designs"], 10)
        self.assertEqual(c[0]["losses"], 10)
        self.assertIn("p_holm", c[0])
        self.assertNotIn("p_exact", c[4])

    def test_hybrid(self):
        ids = list("abc")
        _, s, _ = summarize("thingi10k", ids, fake(ids, "hybrid"))
        self.assertEqual(len(s), 22)
        self.assertTrue(all(v["seeds"] == ("0" if v["scope"] == "scaling" else "0,1,2") for v in s))

    def test_missing_metric(self):
        ids = list("abc")
        r = fake(ids)
        r[0].update(surface_distance=None, surface_status="no_surface")
        _, s, c = summarize("thingi10k", ids, r)
        a = next(v for v in s if v["scope"] == "main" and v["method"] == "A")
        self.assertEqual((a["surface_designs"], a["designs"], c[0]["n"]), (2, 3, 3))

    def test_failure(self):
        ids = list("abc")
        r = fake(ids)
        r[0].update(status="failed")
        _, s, c = summarize("thingi10k", ids, r)
        self.assertEqual((c[0]["n"], c[1]["n"]), (2, 2))
        self.assertEqual(c[0]["missing_pairs"], 1)
        self.assertEqual(c[1]["available_pairs"], 3)
        self.assertEqual(c[0]["seeds"], "0")
        self.assertNotIn("p_exact", c[0])

    def test_empty(self):
        d, s, c = summarize("thingi10k", ["a"], [])
        self.assertEqual(d + s, [])
        self.assertIsNone(c[0]["median_difference"])

    def test_reduced_cohort(self):
        ids = list("abcdefgh")
        rr = fake(ids, "core")

        def status(*args, **kwargs):
            return summarize("shapenet", ids, rr, *args, **kwargs)[2][0]

        self.assertNotIn("p_holm", status(True))
        self.assertIn("p_holm", status(True, True, requested=8, tier="core"))
        self.assertNotIn("p_holm", status(True, True, requested=10))
        self.assertNotIn("p_holm", status(True, True, tier="main"))
        with self.assertRaisesRegex(ValueError, "requires --infer"):
            report([], None, "core", infer_reduced=True)
        ids.pop()
        self.assertNotIn("p_holm", status(True, True))

    def test_shortfall_report(self):
        ids = list("abcdefghi")
        entries = [dict(dataset="shapenet", object_id=i, geometry={"route": "shell"}) for i in ids]
        exclusions = [dict(object_id="j", reason="invalid geometry")]
        manifests = [dict(entries=entries, exclusions=exclusions)] * 2
        rows = [
            dict(**r, dataset="shapenet", hardware=dict(device="cuda", accelerator="fake"))
            for r in fake(ids, "core")
        ]
        with (
            TemporaryDirectory() as tmp,
            patch("moe_sdf.analysis.plots"),
            patch("moe_sdf.analysis.collect", return_value=(entries, rows, manifests)),
        ):
            result = report([], Path(tmp), "core", infer=True, infer_reduced=True)
            self.assertIn("invalid geometry", (Path(tmp) / "exclusions.csv").read_text())
        self.assertEqual(result["counts"], dict(ok=45, missing=0, failed=0))
        self.assertEqual(
            result["enrollment"]["shapenet"],
            dict(
                requested_slots=10,
                enrolled=9,
                excluded_inputs=1,
                reserves_used=0,
                unfilled_slots=1,
                requested_fits=50,
                unenrolled_fits=5,
                inference="unfilled_slots",
            ),
        )

    def test_reserves_do_not_inflate_slots(self):
        entries = [dict(dataset="thingi10k", object_id="190402", slot_for="1619332")]
        exclusions = [dict(object_id=i, reason="failed checks") for i in ("1619332", "77513")]
        manifest = dict(entries=entries, exclusions=exclusions)
        stats, rejected = enrollment("thingi10k", [manifest, manifest], "core")
        self.assertEqual(stats["requested_slots"], 1)
        self.assertEqual(stats["reserves_used"], 1)
        self.assertEqual(stats["excluded_inputs"], 2)
        self.assertEqual(stats["unfilled_slots"], 0)
        self.assertEqual(rejected[0]["filled_by"], "190402")
        self.assertTrue(rejected[1]["reserve_input"])

    @patch("moe_sdf.analysis.code_hash", return_value="fixture")
    def test_timing_figure(self, _code_hash):
        sample = dict(samples_ms=[1.0, 2.0, 5.0], median_ms=2.0, iqr_ms=2.0)
        rows = [
            dict(k=k, method=m, query=sample, setup=sample if m == "E" else None)
            for m in "BCE"
            for k in (64, 128)
        ]
        data = dict(code="fixture", rows=rows, quick=True, batch=1024, repeats=3, m=256)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "input.json"
            write_json(path, data)
            with patch("moe_sdf.analysis.save"), patch("moe_sdf.analysis._plot") as plot:
                queries, setup = MagicMock(), MagicMock()
                plot.return_value.subplots.return_value = (MagicMock(), [queries, setup])
                timing_figure(Path(tmp), path, True)
                labels = [call.kwargs["label"] for call in queries.errorbar.call_args_list]
                self.assertEqual(len(labels), 3)
                self.assertNotIn("FPS", str(labels))
                setup.errorbar.assert_called_once()
                bounds = setup.errorbar.call_args.kwargs["yerr"]
                np.testing.assert_allclose(bounds, [[0.5, 0.5], [1.5, 1.5]])
            for override in ({"m": 128}, {"quick": False}, {"repeats": 1}):
                write_json(path, dict(data, **override))
                with self.assertRaisesRegex(ValueError, "timing protocol"):
                    timing_figure(Path(tmp), path, override.get("quick", True))
            altered = dict(rows[0], query=dict(sample, median_ms=99.0))
            write_json(path, dict(data, rows=[altered] + rows[1:]))
            with self.assertRaisesRegex(ValueError, "timing summary"):
                timing_figure(Path(tmp), path, True)
            write_json(path, dict(data, rows=rows[:-1]))
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                timing_figure(Path(tmp), path, True)
