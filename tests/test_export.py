# SPDX-License-Identifier: Apache-2.0
import json
import tempfile
import unittest
from pathlib import Path

from hf_export import copy_weights, shards, wrapper


class Export(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / "model.safetensors.index.json"

    def test_reject_invalid_shards(self):
        for name in ("../x.safetensors", "missing.safetensors", "file.bin"):
            self.index.write_text(json.dumps({"weight_map": {"x": name}}))
            with self.assertRaises(ValueError):
                shards(self.root)

    def test_independent_shards(self):
        names = ["part1.safetensors", "part2.safetensors"]
        self.index.write_text(json.dumps({"weight_map": dict(enumerate(names))}))
        dest = self.root / "out"
        dest.mkdir()
        for name in names:
            (self.root / name).write_bytes(b"weights")
        files = copy_weights(self.root, dest)
        self.assertEqual(len(files), 3)
        for name in names:
            self.assertFalse((dest / name).samefile(self.root / name))
            self.assertEqual((dest / name).read_bytes(), b"weights")

    def test_patch_export(self):
        code = wrapper(
            "Qwen3ForCausalLM",
            "eager-fp32",
            "model.layers.0.input_layernorm",
            "def forward(self, x): return x",
            None,
        )
        self.assertIn("MethodType(forward, module)", code)
        self.assertIn("torch.float32", code)
        self.assertNotIn("from repair", code)
