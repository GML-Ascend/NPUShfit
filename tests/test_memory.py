# SPDX-License-Identifier: Apache-2.0
import json
import unittest
from unittest.mock import patch

from agent import require_agent, propose, ready
from experience import db, identify, local, lookup, record
from repair import validate


class Memory(unittest.TestCase):
    def setUp(self):
        self.con = db(":memory:")
        self.addCleanup(self.con.close)
        self.src = "def forward(self,x):\n    return x.mean(dim=1)"
        self.key = identify("Qwen3RMSNorm", self.src)
        self.edit = {"old": "dim=1", "new": "dim=-1"}

    def test_verified_rebinding(self):
        record(
            self.con,
            self.key,
            self.src,
            "fp32",
            "agent",
            self.edit,
            "verified",
            0.9,
            0.001,
        )
        self.assertEqual(
            next(local(self.con, self.key, self.src)), ("sqlite", self.edit)
        )
        alt = self.src.replace("x", "value").replace("dim=", "dim = ")
        k = identify("LlamaRMSNorm", alt)
        origin, edit = next(local(self.con, k, alt))
        self.assertEqual(origin, "structure")
        self.assertIn("value.mean(dim=-1)", validate(alt, edit))
        self.assertFalse(list(local(self.con, identify("MLP", alt), alt)))

    def test_failed_not_cached(self):
        record(
            self.con,
            self.key,
            self.src,
            "bf16",
            "rule",
            self.edit,
            "end_to_end",
            0.9,
            0.001,
        )
        self.assertFalse(lookup(self.con, self.key, "search_patches"))
        self.assertEqual(
            lookup(self.con, self.key, "search_failures")[0]["reason"], "end_to_end"
        )
        self.assertFalse(self.con.execute("select * from recipes").fetchall())

    def test_lookup_protocol(self):
        record(
            self.con,
            self.key,
            self.src,
            "fp32",
            "agent",
            self.edit,
            "verified",
            0.9,
            0.001,
        )
        with patch(
            "agent.ask",
            side_effect=['{"tool":"search_patches"}', json.dumps(self.edit)],
        ) as ask:
            got = propose(
                self.src, {}, lambda action: lookup(self.con, self.key, action)
            )
            self.assertEqual(got, self.edit)
            self.assertIn("dim=-1", ask.call_args.args[0][-1]["results"][0]["edit"])
        with self.assertRaises(ValueError):
            lookup(self.con, self.key, "delete")

    def test_switch(self):
        with patch.dict("os.environ", {}, clear=True):
            self.assertFalse(ready())
        with patch.dict("os.environ", NPUSHIFT_AGENT="off"):
            with self.assertRaises(ValueError):
                require_agent()
