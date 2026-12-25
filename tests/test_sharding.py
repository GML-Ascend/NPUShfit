# SPDX-License-Identifier: Apache-2.0
import unittest
import torch
from engine import verify
from console import requested_cards
from sharding import partition


class ShardingTests(unittest.TestCase):
    def test_limits(self):
        ref = {"0.0": torch.tensor([[20.0, 0.0]]), "0.1": torch.tensor([[20.0, 0.0]])}
        for k in ref:
            self.assertTrue(
                verify(ref, {**ref, k: torch.tensor([[21.0, 0.0]])})["passed"]
            )
            self.assertFalse(
                verify(ref, {**ref, k: torch.tensor([[21.01, 0.0]])})["passed"]
            )

    def test_warning(self):
        a, b = torch.tensor([[100.0, 99.0]]), torch.tensor([[99.0, 100.0]])
        r = verify({"0.0": a, "0.1": a}, {"0.0": b, "0.1": a})
        self.assertTrue(r["passed"] and r["prefill"]["warning"])

    def test_assignment(self):
        self.assertEqual(partition([2] * 28, [40, 40], 5), [0] * 14 + [1] * 14)
        self.assertEqual(partition([2, 2, 6, 6], [10, 2, 12], 8), [0, 1, 2, 2])
        with self.assertRaises(ValueError):
            partition([10, 2], [10, 10], 2)

    def test_prompt(self):
        self.assertEqual(requested_cards("用4张卡迁移 Qwen2.5-72B"), 4)
        self.assertEqual(requested_cards("迁移 Qwen2.5-72B"), 0)

    def test_streamed_cache(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        from engine import collect
        from sharding import streamed
        from transformers import LlamaConfig, LlamaForCausalLM

        cfg = LlamaConfig(
            vocab_size=32,
            hidden_size=16,
            intermediate_size=32,
            num_attention_heads=2,
            num_key_value_heads=2,
            num_hidden_layers=2,
            tie_word_embeddings=False,
        )
        cfg._attn_implementation = "eager"
        net = LlamaForCausalLM(cfg).eval()
        ids = [torch.tensor([[1, 2, 3, 4, 5, 6]])]
        with TemporaryDirectory() as tmp:
            net.save_pretrained(tmp, max_shard_size="4KB")
            replica = streamed(Path(tmp))
            reference = collect(net, ids)
            trace = []
            actual = collect(replica, ids, trace)
            self.assertEqual(len(trace), 2)
            self.assertTrue(all(p.is_meta for p in replica.parameters()))
            for key in reference:
                torch.testing.assert_close(actual[key], reference[key], rtol=0, atol=0)
