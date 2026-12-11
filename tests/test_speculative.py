import copy
import unittest

import numpy as np

from engine.speculative import SingleSequence, probs, speculative_generate
from gpt2.generate import generate
from gpt2.model import gpt2
from tests.helpers import TINY, tiny_params

N_HEAD = TINY["n_head"]


def other_tiny_params():
    """A second tiny model that agrees with the first only some of the time: the draft."""
    p = copy.deepcopy(tiny_params())
    p["wte"] = p["wte"] * 0.7
    p["blocks"][1]["mlp"]["c_proj"]["w"] = -p["blocks"][1]["mlp"]["c_proj"]["w"]
    return p


class TestSpeculativeGreedy(unittest.TestCase):
    def setUp(self):
        self.target = SingleSequence(tiny_params(), N_HEAD, block_size=4)

    def check(self, draft, k):
        for prompt in ([1], [2, 3, 4], [9, 0, 1, 2, 3]):
            out, _ = speculative_generate(prompt, self.target, draft, n_new=9, k=k)
            self.assertEqual(out, generate(prompt, tiny_params(), N_HEAD, 9, use_cache=True))

    def test_identical_to_target_alone_with_a_bad_draft(self):
        # A draft that is often wrong must slow things down, never change the output.
        for k in (1, 2, 3, 5):
            self.check(SingleSequence(other_tiny_params(), N_HEAD, block_size=4), k)

    def test_perfect_draft_accepts_everything(self):
        draft = SingleSequence(tiny_params(), N_HEAD, block_size=4)
        out, stats = speculative_generate([1, 2], self.target, draft, n_new=9, k=4)
        self.assertEqual(stats["accepted"], stats["proposed"])
        # 9 tokens in rounds of 4 guesses + 1 bonus: 2 rounds, then 1 final round with no guess.
        self.assertEqual(stats["rounds"], 2)
        self.assertEqual(len(out), 9)

    def test_no_draft_is_plain_decoding(self):
        out, stats = speculative_generate([5, 6], self.target, None, n_new=6)
        self.assertEqual(out, generate([5, 6], tiny_params(), N_HEAD, 6, use_cache=True))
        self.assertEqual(stats["rounds"], 6)

    def test_rollback_leaves_a_correct_cache(self):
        # After a run with many rejections, the target's cache must still hold exactly the
        # keys and values of the accepted tokens: one more step must give the true logits.
        draft = SingleSequence(other_tiny_params(), N_HEAD, block_size=4)
        prompt = [3, 1, 4]
        out, stats = speculative_generate(prompt, self.target, draft, n_new=8, k=3)
        self.assertLess(stats["accepted"], stats["proposed"])         # rejections happened
        ids = prompt + out
        self.target.rollback(len(ids) - 1)
        np.testing.assert_allclose(self.target.logits(ids), gpt2(ids, tiny_params(), N_HEAD)[-1],
                                   atol=1e-9)

    def test_stops_at_eos(self):
        reference = generate([1, 2], tiny_params(), N_HEAD, 9, use_cache=True)
        eos = reference[4]
        draft = SingleSequence(other_tiny_params(), N_HEAD, block_size=4)
        out, _ = speculative_generate([1, 2], self.target, draft, n_new=9, k=3, eos_id=eos)
        self.assertEqual(out, reference[:reference.index(eos) + 1])


class TestSpeculativeSampling(unittest.TestCase):
    def test_output_follows_the_target_distribution(self):
        # The point of the acceptance rule: sampled tokens must be distributed as if the
        # target had sampled them alone, whatever the draft proposes. Draw the first token
        # many times and compare its frequencies with the target's exact probabilities.
        temperature, prompt, n = 2.0, [4, 7], 6000
        target = SingleSequence(tiny_params(), N_HEAD, block_size=4)
        draft = SingleSequence(other_tiny_params(), N_HEAD, block_size=4)
        rng = np.random.default_rng(0)
        counts = np.zeros(TINY["n_vocab"])
        for _ in range(n):
            out, _ = speculative_generate(prompt, target, draft, n_new=2, k=1,
                                          temperature=temperature, rng=rng)
            counts[out[0]] += 1
        exact = probs(gpt2(prompt, tiny_params(), N_HEAD)[-1], temperature)
        draft_p = probs(gpt2(prompt, other_tiny_params(), N_HEAD)[-1], temperature)
        # Make sure the test has teeth: the draft's distribution is clearly different.
        self.assertGreater(0.5 * np.abs(draft_p - exact).sum(), 0.15)
        total_variation = 0.5 * np.abs(counts / n - exact).sum()
        self.assertLess(total_variation, 0.03)


class TestProbs(unittest.TestCase):
    def test_greedy_is_one_hot(self):
        np.testing.assert_array_equal(probs(np.array([1.0, 3.0, 2.0]), 0), [0, 1, 0])

    def test_top_k_zeroes_the_rest(self):
        p = probs(np.array([1.0, 3.0, 2.0, 0.0]), 1.0, top_k=2)
        self.assertEqual((p[0], p[3]), (0.0, 0.0))
        self.assertAlmostEqual(p.sum(), 1.0)


if __name__ == "__main__":
    unittest.main()
