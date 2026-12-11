import unittest

import numpy as np

from engine.batched_model import Item, forward
from engine.paged_cache import OutOfBlocks, PagedKVCache
from gpt2.model import gpt2
from tests.helpers import TINY, tiny_params

N_HEAD = TINY["n_head"]


def tiny_cache(n_blocks=16, block_size=4):
    return PagedKVCache(TINY["n_layer"], TINY["n_embd"], n_blocks, block_size, dtype=np.float64)


class TestPagedKVCache(unittest.TestCase):
    def test_grow_and_release(self):
        cache = tiny_cache(n_blocks=4, block_size=4)
        table = []
        cache.grow(table, 5)                      # 5 tokens need 2 blocks of 4
        self.assertEqual(len(table), 2)
        self.assertEqual(cache.n_free, 2)
        cache.grow(table, 8)                      # still fits in 2 blocks
        self.assertEqual(len(table), 2)
        cache.release(table)
        self.assertEqual(table, [])
        self.assertEqual(cache.n_free, 4)

    def test_out_of_blocks_changes_nothing(self):
        cache = tiny_cache(n_blocks=2, block_size=4)
        table = []
        self.assertFalse(cache.can_grow(table, 9))
        with self.assertRaises(OutOfBlocks):
            cache.grow(table, 9)
        self.assertEqual((table, cache.n_free), ([], 2))

    def test_slots_follow_the_block_table(self):
        # The mistake this catches: treating a sequence's tokens as contiguous in memory.
        cache = tiny_cache(block_size=4)
        np.testing.assert_array_equal(cache.slots([3, 1], 2, 7), [14, 15, 4, 5, 6])

    def test_released_blocks_are_reused(self):
        cache = tiny_cache(n_blocks=2, block_size=4)
        a, b = [], []
        cache.grow(a, 8)
        cache.release(a)
        cache.grow(b, 8)
        self.assertEqual(sorted(b), [0, 1])


class TestBatchedForward(unittest.TestCase):
    def setUp(self):
        self.params = tiny_params()

    def test_one_sequence_matches_plain_model(self):
        ids = [1, 5, 2, 7, 3, 9]
        cache, table = tiny_cache(), []
        cache.grow(table, len(ids))
        [logits] = forward([Item(table, 0, ids)], self.params, N_HEAD, cache, all_logits=True)
        np.testing.assert_allclose(logits, gpt2(ids, self.params, N_HEAD), atol=1e-9)

    def test_ragged_batch_matches_each_sequence_alone(self):
        # Three sequences of different lengths in one batch. Each must get exactly the
        # logits it would get alone: no token may attend to another sequence's tokens.
        seqs = [[1, 2, 3], [4, 5, 6, 7, 8, 9, 10], [0]]
        cache = tiny_cache()
        items = []
        for ids in seqs:
            table = []
            cache.grow(table, len(ids))
            items.append(Item(table, 0, ids))
        out = forward(items, self.params, N_HEAD, cache)
        for ids, logits in zip(seqs, out):
            np.testing.assert_allclose(logits, gpt2(ids, self.params, N_HEAD)[-1], atol=1e-9)

    def test_prefill_then_decode_across_block_boundaries(self):
        # Feed a prompt, then one token at a time, with blocks of 4 handed out in a
        # scrambled order. Positions and cache slots must stay right across the boundaries.
        ids = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5]
        cache, table = tiny_cache(block_size=4), []
        cache._free = [7, 2, 11, 5, 0]           # scramble which physical blocks are used
        cache.grow(table, 3)
        forward([Item(table, 0, ids[:3])], self.params, N_HEAD, cache)
        for n in range(3, len(ids)):
            cache.grow(table, n + 1)
            [logits] = forward([Item(table, n, [ids[n]])], self.params, N_HEAD, cache)
            np.testing.assert_allclose(logits, gpt2(ids[:n + 1], self.params, N_HEAD)[-1], atol=1e-9)

    def test_mixed_prefill_and_decode_in_one_batch(self):
        cache = tiny_cache()
        a, b = [], []
        cache.grow(a, 4)
        forward([Item(a, 0, [1, 2, 3, 4])], self.params, N_HEAD, cache)
        cache.grow(a, 5)
        cache.grow(b, 3)
        out = forward([Item(a, 4, [5]), Item(b, 0, [6, 7, 8])], self.params, N_HEAD, cache)
        np.testing.assert_allclose(out[0], gpt2([1, 2, 3, 4, 5], self.params, N_HEAD)[-1], atol=1e-9)
        np.testing.assert_allclose(out[1], gpt2([6, 7, 8], self.params, N_HEAD)[-1], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
