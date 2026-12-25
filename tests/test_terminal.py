import unittest
from pathlib import Path

from terminal import cells, fit, suggestions


class Terminal(unittest.TestCase):
    def test_width(self):
        self.assertEqual(cells(fit("模型迁移", 7)), 7)
        self.assertEqual(cells(fit("NPU", 8)), 8)
        self.assertNotIn("\x1b", fit("\x1b[31m", 8))

    def test_menu(self):
        self.assertIn("/report", dict(suggestions("/rep", lambda: {})))
        models = lambda: {"qwen": {Path("/weights/Qwen")}}
        self.assertIn("/run Qwen", dict(suggestions("/run q", models)))
        self.assertEqual(suggestions("/agent off", models), [])
