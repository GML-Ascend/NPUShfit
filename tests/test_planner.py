# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import planner
from inventory import scan


class Planning(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "config.json").write_text(
            json.dumps(
                dict(model_type="qwen3", hidden_act="silu", num_hidden_layers=28)
            )
        )
        self.src = self.root / "example.py"
        self.src.write_text("import torch\nx = t.cuda()\n")
        self.ctx = planner.context(self.root, scan(self.root), 2, ":memory:")
        self.plan = dict(
            plan="eager-bf16",
            focus="MLP",
            reason="check gate",
            actions=["gate_fp32", "rewrite_scripts"],
        )

    def test_actions(self):
        with patch("agent.ask", return_value=json.dumps(self.plan)) as api:
            self.assertEqual(planner.decide(self.ctx, ["eager-bf16"]), self.plan)
            evidence = api.call_args.args[0][0]
            self.assertTrue(evidence["rules"])
            self.assertIn("Qwen3MLP", evidence["analysis"]["sources"][-1]["modules"])
        planner.review_scripts(self.root, self.root, self.ctx)
        self.assertIn("npu", (self.root / "script_review/0/example.py").read_text())
        self.assertIn(".cuda()", self.src.read_text())

    def test_rejected(self):
        for update in (
            dict(actions=["shell"]),
            dict(plan="unknown"),
            dict(focus="*"),
            dict(threshold=1),
            dict(actions=["gate_fp32"] * 2),
        ):
            with patch("agent.ask", return_value=json.dumps({**self.plan, **update})):
                with self.assertRaises(ValueError):
                    planner.decide(self.ctx, ["eager-bf16"])
        with patch("agent.ask", side_effect=ConnectionError()):
            with self.assertRaises(ConnectionError):
                planner.decide(self.ctx, ["eager-bf16"])

    def test_explicit_operator(self):
        ctx = planner.context(self.root, scan(self.root), 2, ":memory:", True)
        self.assertNotIn("gate_fp32", ctx["allowed_actions"])

    def test_replan(self):
        failed = {"plan": "eager-bf16", "passed": False}
        with patch(
            "agent.ask", return_value=json.dumps({**self.plan, "plan": "eager-fp32"})
        ) as api:
            result = planner.decide(self.ctx, ["eager-fp32"], [failed])
            self.assertEqual(result["plan"], "eager-fp32")
            self.assertEqual(api.call_args.args[0][-1], failed)
