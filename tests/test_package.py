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
    notebook = json.loads((ROOT / "experiments.ipynb").read_text())
    return ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]


class Notebook(unittest.TestCase):
    def test_defaults_and_syntax(self):
        source = cells()
        for cell in source:
            compile(cell, "experiments.ipynb", "exec")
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
