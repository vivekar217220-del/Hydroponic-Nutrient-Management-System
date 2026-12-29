"""Offline integration checks for the repository and board client."""

import ast
import hashlib
import json
from pathlib import Path
import unittest
from unittest.mock import patch
from urllib.parse import parse_qsl
import zipfile

from tools import run_demo

ROOT = Path(__file__).resolve().parents[1]


class ProjectTests(unittest.TestCase):
    def test_notebook_matches_script(self):
        notebook = json.loads((ROOT / "training/HydroPi_Colab_Training.ipynb").read_text("utf8"))
        cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
        self.assertEqual(len(cells), 10)
        for cell in cells:
            compile(cell, "training cell", "exec")
        script = (ROOT / "training/train_colab.py").read_text("utf8")
        self.assertEqual(ast.dump(ast.parse(script)), ast.dump(ast.parse("\n".join(cells))))

    def test_dataset_and_demo_leaf(self):
        path = ROOT / "data/lettuce-v1.zip"
        self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                         "c0b0f1b0cd3d6ae222d8da161f32d6ff25b86cc1a14aeab9fc29e37b6a14cb19")
        with zipfile.ZipFile(path) as archive:
            name, = (n for n in archive.namelist() if n.startswith("test/-N/n_58_"))
            self.assertEqual(run_demo.DEFAULT_LEAF.read_bytes(), archive.read(name))

    @patch("tools.run_demo.http.client.HTTPConnection")
    def test_wire_format(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.side_effect = [
            b'{"label":"N","pump_enabled":false}',
            b'{"mode":"SIMULATION_ONLY","label":"N","pump_enabled":false}',
        ]
        run_demo.run("test-board", run_demo.DEFAULT_LEAF, run_demo.DEFAULTS)
        upload, form = connection.return_value.request.call_args_list
        method, route, body, headers = upload.args
        self.assertEqual((method, route), ("POST", "/image"))
        boundary = headers["Content-Type"].split("boundary=")[1].encode()
        head, data = body.split(b"\r\n\r\n", 1)
        self.assertIn(b'name="image"', head)
        self.assertEqual(data[12288:], b"\r\n--" + boundary + b"--\r\n")
        self.assertEqual(form.args[:2], ("POST", "/run"))
        self.assertEqual(dict(parse_qsl(form.args[2].decode())),
                         {k: str(v) for k, v in run_demo.DEFAULTS.items()})

    @patch("tools.run_demo.http.client.HTTPConnection")
    def test_rejects_unexpected_pump_flag(self, connection):
        response = connection.return_value.getresponse.return_value
        response.status = 200
        response.read.return_value = b'{"pump_enabled":true}'
        with self.assertRaises(ValueError):
            run_demo.run("test-board", run_demo.DEFAULT_LEAF, run_demo.DEFAULTS)
        self.assertEqual(connection.return_value.request.call_count, 1)
