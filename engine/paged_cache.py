"""
A paged key/value cache.

The simple cache in gpt2/cache.py gives every sequence its own growing array. A server
holding many sequences at once cannot do that well: it does not know in advance how long
each one will get, so it would either reserve the maximum (wasting memory) or keep
reallocating (fragmenting it).

Here, as in an operating system's virtual memory, memory is cut into fixed-size BLOCKS,
each holding the keys and values of `block_size` tokens. A sequence owns a BLOCK TABLE:
the list of block numbers holding its tokens, in order. Blocks are handed out one at a
time as the sequence grows, and returned to the free list as soon as it finishes. The
waste per sequence is at most one partly filled block.

Storage: one array for keys and one for values, each (n_layer, n_blocks * block_size, n_embd).
Token number p of a sequence lives at SLOT  table[p // block_size] * block_size + p % block_size.
"""

import numpy as np


class OutOfBlocks(Exception):
    """Raised when the cache has no free block left."""


class PagedKVCache:
    def __init__(self, n_layer, n_embd, n_blocks, block_size=16, dtype=np.float32):
        self.block_size = block_size
        self.n_blocks = n_blocks
        self.k = np.zeros((n_layer, n_blocks * block_size, n_embd), dtype=dtype)
        self.v = np.zeros((n_layer, n_blocks * block_size, n_embd), dtype=dtype)
        self._free = list(range(n_blocks - 1, -1, -1))     # pop() hands out block 0 first

    @property
    def n_free(self):
        return len(self._free)

    def blocks_for(self, n_tokens):
        return -(-n_tokens // self.block_size)              # ceiling division

    def can_grow(self, table, n_tokens):
        """True if `table` can be grown to hold n_tokens without running out of blocks."""
        return self.blocks_for(n_tokens) - len(table) <= len(self._free)

    def grow(self, table, n_tokens):
        """Appends blocks to `table` (a list, changed in place) until it holds n_tokens."""
        extra = self.blocks_for(n_tokens) - len(table)
        if extra > len(self._free):
            raise OutOfBlocks(f"need {extra} blocks, {len(self._free)} free")
        for _ in range(extra):
            table.append(self._free.pop())

    def release(self, table):
        """Returns every block of `table` to the free list and empties the table."""
        self._free.extend(reversed(table))
        table.clear()

    def slots(self, table, start, end):
        """Flat slot indices of token positions start .. end-1 of a sequence."""
        pos = np.arange(start, end)
        return np.asarray(table)[pos // self.block_size] * self.block_size + pos % self.block_size
