"""
One forward pass over many sequences at once, reading and writing a paged KV cache.

Each sequence in the batch brings some NEW tokens: a whole prompt, a chunk of a prompt,
a single decode token, or a few draft tokens to verify. The new tokens of all sequences
are stacked into one (N, n_embd) matrix, so every weight matrix is read from memory once
per step instead of once per sequence. That is where batching gets its speed: a decode
step for one sequence is a matrix-VECTOR product, limited by how fast the weights can be
read, and multiplying by 32 vectors at once costs little more than by one.

Only attention depends on which sequence a token belongs to, so it runs per sequence,
over that sequence's keys and values gathered from the cache.
"""

import numpy as np

from gpt2.model import attention, causal_mask, ffn, layer_norm, linear, merge_heads, split_heads


class Item:
    """One sequence's part of a batch: its block table, tokens already cached, new tokens."""

    def __init__(self, table, n_cached, new_ids):
        self.table = table
        self.n_cached = n_cached
        self.new_ids = list(new_ids)


def forward(items, params, n_head, cache, all_logits=False):
    """
    Runs the new tokens of every item through the model and stores their keys and values
    in `cache`. Each item's block table must already have room for n_cached + len(new_ids).

    Returns one array per item: the logits of its last new token, shape (n_vocab,), or with
    all_logits=True the logits of every new token, shape (len(new_ids), n_vocab).
    """
    lengths = [len(it.new_ids) for it in items]
    ends = np.cumsum(lengths)
    starts = ends - lengths
    ids = np.concatenate([it.new_ids for it in items])
    pos = np.concatenate([np.arange(it.n_cached, it.n_cached + n) for it, n in zip(items, lengths)])
    new_slots = np.concatenate([cache.slots(it.table, it.n_cached, it.n_cached + n)
                                for it, n in zip(items, lengths)])
    all_slots = [cache.slots(it.table, 0, it.n_cached + n) for it, n in zip(items, lengths)]

    x = params["wte"][ids] + params["wpe"][pos]                          # (N, n_embd)
    for layer, block in enumerate(params["blocks"]):
        h = layer_norm(x, **block["ln_1"])
        qkv = linear(h, **block["attn"]["c_attn"])                      # (N, 3 * n_embd)
        q, k, v = np.split(qkv, 3, axis=-1)
        cache.k[layer, new_slots] = k                                   # write before reading:
        cache.v[layer, new_slots] = v                                   # new tokens see themselves
        out = np.empty_like(q)
        k_layer, v_layer = cache.k[layer], cache.v[layer]
        for i, slots in enumerate(all_slots):
            s, e = starts[i], ends[i]
            qi = split_heads(q[s:e], n_head)                            # (n_head, T_new, d)
            # np.take gathers rows about 40% faster than k_layer[slots] (measured).
            ki = split_heads(np.take(k_layer, slots, axis=0), n_head)   # (n_head, T_total, d)
            vi = split_heads(np.take(v_layer, slots, axis=0), n_head)
            # A single new token is the last one, so it may see every key: no mask needed.
            mask = 0.0 if e - s == 1 else causal_mask(e - s, len(slots), x.dtype)
            out[s:e] = merge_heads(attention(qi, ki, vi, mask))
        x = x + linear(out, **block["attn"]["c_proj"])
        x = x + ffn(layer_norm(x, **block["ln_2"]), **block["mlp"])

    # The output layer is the most expensive matmul (n_embd x 50257), so run it only on
    # the rows that are needed: usually just the last new token of each sequence.
    rows = np.arange(len(ids)) if all_logits else ends - 1
    logits = layer_norm(x[rows], **params["ln_f"]) @ params["wte"].T
    if not all_logits:
        return list(logits)
    return [logits[s:e] for s, e in zip(starts, ends)]
