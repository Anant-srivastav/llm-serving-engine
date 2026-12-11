"""Checks on the real GPT-2 weights. Skipped until scripts/download.py has fetched them."""

import os
import unittest

import numpy as np

from engine.engine import Engine, SamplingParams
from engine.models import WEIGHTS, load
from engine.speculative import SingleSequence, speculative_generate
from gpt2.cache import gpt2_cached
from gpt2.generate import generate


def have(name):
    return os.path.exists(os.path.join(WEIGHTS, name, "model.safetensors"))


PROMPTS = ["Alan Turing theorized that computers would one day become",
           "The capital of France is",
           "def fibonacci(n):"]


@unittest.skipUnless(have("gpt2"), "GPT-2 weights not downloaded")
class TestRealBatching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok, cls.params, cls.n_head = load("gpt2")

    def test_batched_greedy_equals_original_engine(self):
        ids = [self.tok.encode(p) for p in PROMPTS]
        engine = Engine(self.params, self.n_head, n_blocks=64, max_batch_size=8)
        reqs = engine.run(ids * 2, SamplingParams(max_tokens=20, stop_at_eos=False))
        for i, req in enumerate(reqs):
            expected = generate(ids[i % 3], self.params, self.n_head, 20, use_cache=True)
            self.assertEqual(req.output_ids, expected)

    def test_batched_logits_close_to_original(self):
        # float32 sums in a different order: tiny differences are expected, large ones are bugs.
        from engine.batched_model import Item, forward
        from engine.paged_cache import PagedKVCache
        ids = [self.tok.encode(p) for p in PROMPTS]
        cache = PagedKVCache(12, 768, 64)
        items = []
        for seq in ids:
            table = []
            cache.grow(table, len(seq))
            items.append(Item(table, 0, seq))
        for seq, row in zip(ids, forward(items, self.params, self.n_head, cache)):
            ref, _ = gpt2_cached(seq, self.params, self.n_head)
            self.assertLess(np.max(np.abs(row - ref[-1])), 1e-3)


@unittest.skipUnless(have("gpt2") and have("gpt2-medium"), "GPT-2 medium weights not downloaded")
class TestRealSpeculative(unittest.TestCase):
    def test_greedy_identical_to_medium_alone(self):
        tok, small, h_small = load("gpt2")
        _, medium, h_medium = load("gpt2-medium")
        target, draft = SingleSequence(medium, h_medium), SingleSequence(small, h_small)
        ids = tok.encode(PROMPTS[0])
        alone, _ = speculative_generate(ids, target, None, 24)
        fast, stats = speculative_generate(ids, target, draft, 24, k=4)
        self.assertEqual(fast, alone)
        self.assertGreater(stats["accepted"], 0)


if __name__ == "__main__":
    unittest.main()
