import unittest

import numpy as np

from engine.engine import Engine, SamplingParams
from gpt2.generate import generate
from tests.helpers import TINY, tiny_params

N_HEAD = TINY["n_head"]
EOS = 10                    # the tiny model's last token stands in for <|endoftext|>

PROMPTS = [[1], [2, 3, 4, 5, 6], [7, 8], [9, 0, 1, 2, 3, 4, 5], [6, 6, 6], [0, 2]]


def tiny_engine(**kw):
    kw.setdefault("n_blocks", 64)
    kw.setdefault("block_size", 2)
    kw.setdefault("max_batch_size", 4)
    kw.setdefault("max_batch_tokens", 8)
    return Engine(tiny_params(), N_HEAD, eos_id=EOS, **kw)


def reference(prompt, n_new):
    """What one request would produce alone, with the original one-sequence code."""
    return generate(prompt, tiny_params(), N_HEAD, n_new, use_cache=True)


class TestContinuousBatching(unittest.TestCase):
    def check_matches_reference(self, engine, max_tokens=7):
        sp = SamplingParams(max_tokens=max_tokens, stop_at_eos=False)
        reqs = engine.run(PROMPTS, sp)
        for prompt, req in zip(PROMPTS, reqs):
            self.assertEqual(req.output_ids, reference(prompt, max_tokens), f"prompt {prompt}")
            self.assertEqual(req.finish_reason, "length")
        self.assertEqual(engine.cache.n_free, engine.cache.n_blocks)    # nothing leaked

    def test_batched_greedy_equals_one_at_a_time(self):
        # The core promise: sharing a batch with other requests never changes your output.
        self.check_matches_reference(tiny_engine())

    def test_batch_size_one(self):
        self.check_matches_reference(tiny_engine(max_batch_size=1, max_batch_tokens=8))

    def test_chunked_prefill(self):
        # A budget of 3 tokens per step splits the 7-token prompt over several steps.
        self.check_matches_reference(tiny_engine(max_batch_size=3, max_batch_tokens=3))

    def test_preemption_keeps_outputs_identical(self):
        # 6 blocks of 2 tokens cannot hold 4 growing requests at once, so some are
        # preempted and recomputed. The outputs must not change.
        engine = tiny_engine(n_blocks=6, block_size=2)
        self.check_matches_reference(engine, max_tokens=5)
        self.assertGreater(engine.n_preemptions, 0)

    def test_requests_join_mid_flight(self):
        engine = tiny_engine(max_batch_size=2)
        sp = SamplingParams(max_tokens=6, stop_at_eos=False)
        first = engine.add_request(PROMPTS[1], sp)
        engine.step()
        engine.step()
        late = engine.add_request(PROMPTS[3], sp)
        while engine.has_work():
            engine.step()
        self.assertEqual(first.output_ids, reference(PROMPTS[1], 6))
        self.assertEqual(late.output_ids, reference(PROMPTS[3], 6))

    def test_short_request_is_not_held_up_by_long_one(self):
        # With continuous batching a 2-token request finishes long before a 12-token one.
        engine = tiny_engine(max_batch_size=2)
        long = engine.add_request([1, 2], SamplingParams(max_tokens=12, stop_at_eos=False))
        short = engine.add_request([3, 4], SamplingParams(max_tokens=2, stop_at_eos=False))
        steps_until = {}
        while engine.has_work():
            for req, _ in engine.step():
                if req.finished:
                    steps_until[req.id] = engine.n_steps
        self.assertEqual(steps_until[short.id], 2)
        self.assertEqual(steps_until[long.id], 12)

    def test_stops_at_eos(self):
        # Use as end-of-text a token the model produces mid-way, so stopping is observable.
        prompt = [1, 2]
        out = reference(prompt, 8)
        eos = next(t for t in out[1:] if t not in out[:1])
        engine = Engine(tiny_params(), N_HEAD, n_blocks=64, block_size=2, eos_id=eos)
        [req] = engine.run([prompt], SamplingParams(max_tokens=8))
        self.assertEqual(req.output_ids, out[:out.index(eos) + 1])
        self.assertLess(len(req.output_ids), 8)
        self.assertEqual(req.finish_reason, "stop")

    def test_seeded_sampling_is_reproducible_and_batch_independent(self):
        sp = SamplingParams(max_tokens=6, temperature=1.0, top_k=5, seed=42, stop_at_eos=False)
        alone = tiny_engine().run([PROMPTS[1]], sp)[0].output_ids
        crowded = tiny_engine().run(PROMPTS, sp)[1].output_ids
        expected = generate(PROMPTS[1], tiny_params(), N_HEAD, 6, rng=np.random.default_rng(42),
                            temperature=1.0, top_k=5, use_cache=True)
        self.assertEqual(alone, expected)
        self.assertEqual(crowded, expected)

    def test_abort_frees_blocks(self):
        engine = tiny_engine()
        req = engine.add_request([1, 2, 3], SamplingParams(max_tokens=10))
        engine.step()
        engine.abort(req.id)
        self.assertEqual(req.finish_reason, "abort")
        self.assertFalse(engine.has_work())
        self.assertEqual(engine.cache.n_free, engine.cache.n_blocks)

    def test_rejects_requests_that_cannot_fit(self):
        engine = tiny_engine(n_blocks=4, block_size=2)
        with self.assertRaises(ValueError):
            engine.add_request([1] * 10, SamplingParams(max_tokens=10))   # past n_ctx = 16
        with self.assertRaises(ValueError):
            engine.add_request([1] * 5, SamplingParams(max_tokens=5))     # 10 tokens > 8 slots
        with self.assertRaises(ValueError):
            engine.add_request([], SamplingParams())


if __name__ == "__main__":
    unittest.main()
