# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path

from repair import validate
from rules import rewrite


class Guards(unittest.TestCase):
    def test_rewrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.py"
            p.write_text(
                'from __future__ import annotations\nx=m.cuda().to("cuda:1")\ntorch.cuda.synchronize()\nz=m(attn_implementation="flash_attention_2")\n'
            )
            rewrite(p, p.parent / "out")
            out = (p.parent / "out" / p.name).read_text()
            self.assertIn("npu:1", out)
            self.assertIn("torch.npu.synchronize", out)
            self.assertIn("eager", out)
            self.assertIn("cuda", p.read_text())

    def test_constraints(self):
        source = "def forward(self,x):\n    return x.mean(dim=1)"
        self.assertIn("dim=-1", validate(source, dict(old="dim=1", new="dim=-1")))
        for new in ["1); print(1", "eval(x)", "3", "1\npass"]:
            with self.assertRaises(ValueError):
                validate(source, dict(old="1", new=new))
