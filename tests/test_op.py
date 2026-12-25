# SPDX-License-Identifier: Apache-2.0
import unittest

import torch
from opport import compare, expression, shim


class TestOp(unittest.TestCase):
    def test_expression(self):
        for text in (
            "x.__class__",
            "open('file')",
            "sum(x)",
            "x[0]",
            "x ** 200",
            "lambda: x",
        ):
            with self.assertRaises(ValueError):
                expression(text)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            compare({"1.x": torch.ones(2)}, "x", "cpu")

    def test_shim(self):
        scope = {}
        exec(shim("forward", "silu(x)*y"), scope)
        x = torch.randn(5)
        torch.testing.assert_close(
            scope["forward"](x, x), torch.nn.functional.silu(x) * x
        )
