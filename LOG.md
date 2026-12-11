# Build log

Problems hit while building this project, and what caused each one.

## 1. The batched engine looked 2x slower than the original, but wasn't

- **Symptom:** with one request at a time, the new engine ran at 88 tokens/s. The
  original single-sequence engine ran at about 159.
- **How it was found:** timing one decode step on its own showed the paged forward pass
  was *faster* than the original (5.5 ms vs 7.7 ms). Running the same request twice in a
  row gave 131 tokens/s the first time and 179 the second.
- **Cause:** the first run paid one-off costs: the operating system maps the KV cache's
  memory lazily (`np.zeros` reserves it, the first write really allocates it), and
  NumPy and the CPU caches warm up.
- **Fix:** every benchmark now runs a short warm-up first, and is timed afterwards.
- **Lesson:** never compare a cold run with a warm one. Time a piece in isolation before blaming it.

## 2. A test that passed while checking nothing

- **Symptom:** the end-of-text test reported `skipped`, not `ok`.
- **Cause:** it searched for a prompt whose output contained the tiny model's
  end-of-text token (10). The tiny model never produces token 10, so the test always
  skipped, and a skip looks harmless in a long list of dots.
- **Fix:** the test now uses as end-of-text a token the model does produce mid-way, and
  asserts that the output is shorter than the limit, so stopping is actually observed.
- **Lesson:** a skipped test is a failed test you haven't looked at yet.

## 3. Checking that the sampling test can fail

- The test for speculative sampling compares token frequencies over 6000 runs with the
  target model's exact probabilities. A statistical test with a loose tolerance can pass
  for a wrong implementation.
- **Check:** broke the algorithm on purpose in two ways and ran the test:
  - replacement token drawn from `q` instead of `max(0, q - p)`: total variation 0.109, test fails;
  - every guess accepted: total variation 0.220, test fails.
  The correct version measures under 0.03. The test also asserts that the draft's own
  distribution differs from the target's by more than 0.15, so it cannot pass by accident.

## 4. The server must stop work for clients that hang up

- A streaming client that disconnects should not keep a batch slot and KV blocks busy.
- **Check:** asked for 400 tokens, hung up after the first few chunks. The engine stopped
  that request after 4 steps and every block returned to the free list.
- **How it works:** Starlette cancels the response generator when the client goes away;
  its `finally` sends an `abort` message to the engine thread.

## 5. Speculative decoding was correct, and slower

- **Symptom:** greedy output was identical to GPT-2 medium alone and acceptance was high
  (at k = 4, each GPT-2 medium pass produced 3.66 tokens on average), yet generation was
  *slower*: 0.73x at best. The textbook estimate was about 1.5x faster.
- **How it was found:** timed one GPT-2 medium pass by the number of new tokens in it:
  15 ms for 1 token, 54-57 ms for anything from 2 to 9 tokens. Then timed a single
  1024 x 4096 matmul on weights that are not in cache: 120 µs for one row, 750-790 µs for
  2 to 16 rows. Thread settings made no difference.
- **Cause:** NumPy on macOS uses Apple's Accelerate BLAS. With one row it runs a
  matrix-vector routine that streams the weights from memory at close to full speed. With
  two or more rows it switches to a matrix-matrix routine whose cost is nearly flat from
  2 to 16 rows, presumably the fixed overhead of preparing the whole weight matrix on
  every call. Speculative decoding rests on one assumption: checking k tokens costs about
  the same as decoding one. On a GPU that holds; here it costs about 3.5x.
- **What was done:** nothing in the algorithm was wrong, so it was not changed. The
  benchmark now measures pass cost against token count, reports target passes saved, and
  gives a *projected* speed-up for hardware where the assumption holds, computed only from
  measured numbers and labelled as a projection.
- **Side effect:** the same effect explains why batch size 2 was slower than batch size 1
  in the batching sweep.
- **Lesson:** an optimization is a bet on a cost model. Measure the cost model on the
  real hardware before trusting the speed-up from the paper.

## 6. A microbenchmark win that was a real-world loss

- While investigating 5, a 1024 x 4096 matmul on random weights was timed with the weight
  matrix stored column by column instead of row by row (`np.ascontiguousarray(w.T).T`:
  same shape, same values, different memory order). It was faster at every row count:
  1.1x for 1 row, 1.75x for 2-4 rows, 1.25x for 32 rows.
- Applied at load time to every weight, it made a 2-token GPT-2 medium pass about 10%
  faster. Then the batching sweep got slower at batch sizes 2-8.
- An A/B test on the real engine, both layouts alternating on the same 16 requests,
  showed column-major 15-22% *slower* for GPT-2 small at every batch size from 2 to 16
  (batch 4: 273 vs 211 tokens/s), and no different at batch size 1.
- **Fix:** reverted. The weights stay in their original layout.
- **Lesson:** a microbenchmark on made-up shapes is a hypothesis, not a result. Confirm it
  end to end, on the real model, before keeping it.
