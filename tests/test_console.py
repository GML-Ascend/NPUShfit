# SPDX-License-Identifier: Apache-2.0
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import console


class Chinese(unittest.TestCase):
    def test_names(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(console, "ROOTS", [Path(tmp)]),
        ):
            p = Path(tmp) / "Qwen3-0.6B"
            p.mkdir()
            (p / "config.json").touch()
            (p / "model.safetensors").touch()
            for text in [
                "把Qwen3-0.6B迁移到昇腾",
                "迁移 Qwen/Qwen3-0.6B",
                str(p),
                "迁移 " + str(p) + " 到 NPU",
            ]:
                self.assertEqual(console.parse(text), (p.resolve(), "npu:0"))
            self.assertEqual(console.parse("Qwen3-0.6B npu:2")[1], "npu:2")
            with self.assertRaises(ValueError):
                console.parse("迁移未知模型")

    def test_slash(self):
        with (
            patch.object(console, "models", return_value={}),
            patch.object(console, "say"),
        ):
            console.command("/models")
            console.command("/help")
            self.assertFalse(console.command("/exit"))


class RequiredAgent(unittest.TestCase):
    def test_removed_commands(self):
        for cmd in ("/agent off", "/agent on"):
            with self.assertRaises(ValueError):
                console.command(cmd)

    def test_missing_configuration(self):
        with (
            patch("agent.configuration", side_effect=ValueError("missing")),
            patch("console.models", return_value={}),
        ):
            with self.assertRaisesRegex(ValueError, "missing"):
                console.launch(None, "npu:0")
