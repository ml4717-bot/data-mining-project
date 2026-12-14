import unittest
from pathlib import Path
import tempfile
import torch
from moe_sdf.train import fit, objective


class Training(unittest.TestCase):
    def test_objective(self):
        x = torch.tensor([0.3, -0.3, 0.3, -0.3, 0.3], requires_grad=True)
        y = torch.tensor([0.01, 0.1, 0.1, -0.1, -0.15])
        w = objective(x, y)
        w.backward()
        self.assertAlmostEqual(float(w.detach()), (0.29 + 0.4 + 0 + 0 + 0.4) / 5, 6)
        torch.testing.assert_close(x.grad, torch.tensor([0.2, -0.2, 0.0, 0.0, 0.2]))

    def test_resume(self):
        cfg = dict(batch=16, lr=0.001, steps=12, final_lr=0.00001, checkpoint=3, delta=0.1)

        def model():
            torch.manual_seed(318)
            return torch.nn.Sequential(torch.nn.Linear(3, 1), torch.nn.Flatten(0))

        x = torch.randn(40, 3)
        d = dict(train_x=x, train_y=x[:, 0] * 0.04)
        with tempfile.TemporaryDirectory() as t:

            def run(m, tag, **kw):
                return fit(
                    m,
                    d,
                    "cpu",
                    cfg,
                    0,
                    Path(t) / (tag + ".pt"),
                    "job",
                    scorer=lambda m, d, device: m(x).abs().mean(),
                    **kw,
                )

            a, b = model(), model()
            ref = run(a, "continuous")
            with self.assertRaises(InterruptedError):
                run(model(), "interrupted", interrupt_at=6)
            c = run(b, "interrupted")
            self.assertEqual(c["resumed_at"], 6)
            self.assertEqual([s["loss"] for s in ref["curve"]], [s["loss"] for s in c["curve"]])
            for p, q in zip(a.parameters(), b.parameters()):
                self.assertTrue(torch.equal(p, q))
            with self.assertRaises(ValueError):
                fit(
                    model(),
                    d,
                    "cpu",
                    cfg,
                    1,
                    Path(t) / "interrupted.pt",
                    "job",
                    scorer=lambda *args: 0,
                )
