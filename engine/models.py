"""Loading the real GPT-2 models from weights/<name>/."""

import os

from gpt2.weights import load_gpt2

N_HEAD = {"gpt2": 12, "gpt2-medium": 16}
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights")


def load(name):
    """Returns (tokenizer, params, n_head) for "gpt2" or "gpt2-medium"."""
    tokenizer, params = load_gpt2(os.path.join(WEIGHTS, name))
    return tokenizer, params, N_HEAD[name]
