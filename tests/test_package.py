"""Check the upload path, defaults and shared launcher without a hosted runtime."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import zipfile


ROOT = Path(__file__).resolve().parents[1]


def cells():
    notebook = json.loads((ROOT / "training.ipynb").read_text())
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


class Notebook(unittest.TestCase):
    def test_defaults_and_syntax(self):
        source = cells()
        for cell in source:
            compile(cell, "training.ipynb", "exec")
        env = dict(Path=Path, in_colab=True, execute=self.fail)
        for cell in source[-3:]:
            exec(cell, env)
        for key in ["PREPARE", "LAUNCH", "MOUNT_DRIVE", "MEASURE"]:
            self.assertIs(env[key], False)
        self.assertIs(env["PILOT"], True)
        self.assertEqual(env["TIER"], "core")
        self.assertEqual(env["EXCHANGES"], [])

    def test_colab_zip_selection(self):
        import os
        import types

        google = types.ModuleType("google")
        google.colab = types.ModuleType("google.colab")
        google.colab.files = types.SimpleNamespace(upload=lambda: {"source.zip": buffer.getvalue()})
        modules = {"google": google, "google.colab": google.colab}
        with tempfile.TemporaryDirectory() as tmp:
            start = Path.cwd()
            target = Path(tmp) / "extract"
            try:
                os.chdir(tmp)
                buffer = io.BytesIO()
                with zipfile.ZipFile(buffer, "w") as z:
                    z.writestr("study/moe_sdf/worker.py", "")
                    z.writestr("study/requirements.txt", "")
                with (
                    patch.dict(sys.modules, modules),
                    patch.object(sys, "path", sys.path.copy()),
                    patch.object(tempfile, "mkdtemp", return_value=str(target)),
                    patch.object(subprocess, "run") as install,
                    redirect_stdout(io.StringIO()),
                ):
                    exec(cells()[0], {})
                    self.assertEqual(Path.cwd(), (target / "study").resolve())
                    self.assertIn("requirements.txt", install.call_args.args[0])
                    self.assertTrue(install.call_args.kwargs["check"])
            finally:
                os.chdir(start)


class StudyResults(unittest.TestCase):
    def test_saved_grid(self):
        import csv
        from moe_sdf.protocol import jobs

        study = ROOT / "results/study"
        with (study / "manifest.csv").open() as f:
            objects = {(r["dataset"], r["object_id"]) for r in csv.DictReader(f)}
        expected = {
            (d, obj, job["method"], job["k"], job["seed"])
            for d, obj in objects for job in jobs("full")
        }
        with (study / "runs.csv").open() as f:
            rows = list(csv.DictReader(f))
        actual = {
            (r["dataset"], r["object_id"], r["method"], int(r["k"]), int(r["seed"]))
            for r in rows
        }
        self.assertEqual(len(rows), 1020)
        self.assertEqual(len(actual), len(rows))
        self.assertEqual(actual, expected)
        self.assertTrue(all(r["status"] == r["surface_status"] == "ok" for r in rows))

    def test_analysis_notebook(self):
        notebook = json.loads((ROOT / "experiments.ipynb").read_text())
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                compile("".join(cell["source"]), "experiments.ipynb", "exec")
                self.assertFalse(any(o["output_type"] == "error" for o in cell["outputs"]))
