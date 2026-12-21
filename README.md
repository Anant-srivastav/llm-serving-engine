# LLM Serving Engine From Scratch

A serving engine for GPT-2, written in NumPy on top of my
[GPT-2 inference engine](https://github.com/Anant-srivastav/gpt2-inference-engine). It
implements the core ideas behind production LLM servers such as vLLM:

- **Paged KV cache:** key/value memory in fixed-size blocks, handed out on demand like virtual memory pages
- **Continuous batching:** the batch is rebuilt at every step; finished requests leave and new ones join at once
- **Chunked prefill:** long prompts are spread over several steps so they don't freeze other users' output
- **Preemption:** when memory runs out, the newest request is evicted and later recomputed, with unchanged output
- **Speculative decoding:** GPT-2 small drafts tokens and GPT-2 medium checks several in one pass; the output distribution is provably unchanged
- **OpenAI-compatible HTTP API:** `/v1/completions` with streaming, stop strings and cancellation on disconnect

**Write-up:** [Serving GPT-2 from scratch: continuous batching, and why speculative decoding needed a GPU kernel](https://huggingface.co/spaces/ANANT786/llm-serving-from-scratch) (Hugging Face).

The model, cache, scheduler and sampling are written by hand, with no PyTorch or
`transformers`. FastAPI is used only for HTTP.

```text
$ python3 serve.py &
$ curl -N localhost:8000/v1/completions -H 'Content-Type: application/json' \
       -d '{"prompt": "The meaning of life is", "max_tokens": 20, "temperature": 0, "stream": true}'
data: {"id": "cmpl-...", "object": "text_completion", "choices": [{"text": " not", ...}]}
data: {"id": "cmpl-...", "object": "text_completion", "choices": [{"text": " the", ...}]}
...
data: [DONE]
```

## Results

All numbers were measured on an Apple M4 Pro, on the CPU only, with NumPy 2.3 (Apple
Accelerate BLAS) and Python 3.13.

### Correctness

| Check | Result |
|---|---|
| Batched output equals the original one-sequence engine, greedy, real GPT-2 | Identical, token for token |
| Output unchanged by batch composition, chunked prefill and preemption (tiny model) | Identical in every case tested |
| Speculative decoding, greedy, against GPT-2 medium alone (6 prompts x 128 tokens, k = 1-6 and 8) | Identical at every k |
| Speculative decoding, sampled: token frequencies vs the target's exact distribution | Total variation < 0.03 over 6000 draws (a broken rule gives 0.11-0.22) |
| Test suite | 37 tests pass |

### Continuous batching

64 requests on GPT-2 small (124M), prompts of 8-64 tokens, outputs of 8-256 tokens.
Each mode uses the same engine and forward pass; only the scheduling differs. Each row is the run with the median throughput out of 3.

**Online:** requests arrive at random times, 3 per second on average.

| Scheduling | Mean time to first token | Mean latency | p99 latency |
|---|---|---|---|
| One request at a time | 13.10 s | 13.88 s | 29.35 s |
| Static batching, B = 32 | 1.99 s | 4.09 s | 7.10 s |
| **Continuous batching, B = 32** | **0.04 s** | **2.43 s** | **5.15 s** |

Static batching makes a new request wait until the whole current batch is done.
Continuous batching lets it join at the very next step: **about 50x faster to the first token in the online test,
1.7x lower mean latency** than static batching.

**Offline:** all 64 requests arrive at once.

| Scheduling | Throughput | Mean latency |
|---|---|---|
| One request at a time | 167.9 tokens/s | 25.64 s |
| Static batching, B = 32 | 596.6 tokens/s | 8.11 s |
| **Continuous batching, B = 32** | **653.1 tokens/s** | **7.44 s** |

Throughput rises from 168 tokens/s at batch size 1 to **702 tokens/s at batch size 64 (4.2x)**:

![Online latency by scheduling mode, and throughput by batch size](assets/batching.png)

### HTTP server under load

`loadtest.py` against `serve.py` (GPT-2 small, max batch size 32), streaming over real
HTTP. Each client sends requests back to back (64 requests in total shared across the clients, 64 output tokens each).

| Clients | Throughput | Time to first token, p50 | p99 | Time per token, p50 |
|---|---|---|---|---|
| 1 | 165.8 tokens/s | 22 ms | 41 ms | 5.5 ms |
| 4 | 295.2 tokens/s | 56 ms | 71 ms | 12.7 ms |
| 16 | 700.7 tokens/s | 165 ms | 174 ms | 20.2 ms |
| 32 | 772.5 tokens/s | 197 ms | 330 ms | 38.9 ms |
| 64 | 801.0 tokens/s | 1395 ms | 2742 ms | 37.6 ms |

With 64 clients and a batch limit of 32, half the requests queue, which shows up in time
to first token. The test suite checks that every cache block is freed after requests finish, including requests aborted mid-generation (as on a client disconnect).

### Speculative decoding: correct, and slower on this hardware

GPT-2 small drafts k tokens, GPT-2 medium checks them in one pass. 6 prompts x 128
tokens, greedy. Baseline: GPT-2 medium alone, through the same code, at 63.4 tokens/s.

| k | Guesses accepted | Tokens per GPT-2 medium pass | Measured speed-up | Projected speed-up* |
|---|---|---|---|---|
| 1 | 87.5% | 1.87 | 0.44x | 1.35x |
| 2 | 80.7% | 2.60 | 0.56x | 1.46x |
| 4 | 67.5% | 3.66 | 0.70x | 1.43x |
| 6 | 59.6% | 4.49 | 0.73x | 1.35x |
| 8 | 51.4% | 5.02 | 0.74x | 1.22x |

The draft is good: at k = 4, each GPT-2 medium pass yields 3.66 tokens instead of 1, so
it runs 3.66x fewer times. Yet generation is slower. Speculative decoding assumes that
checking k tokens in one pass costs about the same as decoding one token. That is true on
a GPU; with NumPy on this CPU it is not:

| New tokens in one GPT-2 medium pass | 1 | 2 | 3 | 5 | 9 |
|---|---|---|---|---|---|
| Time | 15.3 ms | 53.5 ms | 54.9 ms | 54.7 ms | 57.2 ms |

The cause is the BLAS library, not the algorithm: with one row, Apple Accelerate uses a
fast matrix-vector routine, and with two or more rows a matrix-matrix routine that costs
about 3.5x as much (see [LOG.md](LOG.md), entry 5).

\* The projection assumes checking k tokens costs the same as decoding one, and uses only
measured numbers: tokens per pass / (1 + k x draft step time / target step time). It is
an estimate for hardware where that assumption holds, not a measurement.

![GPT-2 medium pass cost by token count, and measured vs projected speed-up](assets/speculative.png)

### Limits of these numbers

- **CPU only, one machine.** GPUs have very different cost models (see the section above).
- **Timings vary about 15% from run to run** on a laptop CPU, so the batching comparison uses the median of 3 runs. The batch-size sweep and load test are single runs.
- **Small models.** GPT-2 is 124M/355M parameters with a 1024-token context. The scheduling ideas carry over to big models; the exact numbers do not.
- **One process, one model.** No tensor parallelism and no prefix caching across requests.

## How to run it

```bash
pip install numpy regex fastapi uvicorn aiohttp matplotlib
```

```bash
python3 scripts/download.py
```

```bash
python3 scripts/download.py gpt2-medium
```

The first fetches GPT-2 small (about 550 MB), the second GPT-2 medium (about 1.5 GB, needed
only for speculative decoding), from [Hugging Face](https://huggingface.co/openai-community).

```bash
python3 serve.py
```

```bash
python3 -m unittest discover -s tests -t . -v
```

```bash
python3 bench_batching.py
```

```bash
python3 bench_speculative.py
```

```bash
python3 loadtest.py
```

`loadtest.py` needs `serve.py` running in another terminal.

## How it works

### One step of the engine

```text
waiting queue ──admit──▶ running requests ──▶ one forward pass ──▶ sample ──▶ stream to clients
      ▲                        │                (all requests'                     │
      └─────── preempt ────────┘                 new tokens stacked)               ▼
               (out of memory)                                              finished: free blocks
```

1. **Schedule.** Running requests come first, oldest first: each brings its one newest
   token, or the next chunk of its prompt, within a budget of 512 tokens per step. Then
   waiting requests are admitted while there is room in the batch and in the cache.
2. **Forward.** The new tokens of every request are stacked into one matrix, so each weight
   matrix is read once per step, not once per request. Only attention is done per request,
   over that request's keys and values, gathered from the paged cache.
3. **Sample** a token for every request that has finished reading its prompt, using its own
   random generator, so a request's output never depends on who else is in the batch.
4. **Finish** requests that hit their token limit or end-of-text, and free their blocks at once.

### The paged KV cache

Memory is one big array per layer, cut into blocks of 16 tokens. Each request has a
**block table**: the list of blocks holding its tokens, in order. Token `p` lives at slot
`table[p // 16] * 16 + p % 16`. Blocks are taken from a free list as a request grows and
returned when it ends, so at most one partly filled block is wasted per request. Rolling
back (for speculative decoding) only means lowering the count of cached tokens.

### Preemption

If a running request needs a block and none is free, the newest running request is
evicted: its blocks are freed and it goes back to the front of the queue. When it is
readmitted, its prompt plus the tokens it already generated are recomputed in one prefill.
A test checks that this never changes the output.

### Speculative decoding

1. The draft model proposes `d_1 .. d_k`, remembering its probabilities `p`.
2. The target model scores all of them in one pass, giving its probabilities `q`.
3. Guess `d_j` is accepted with probability `min(1, q(d_j) / p(d_j))`. At the first rejection,
   a replacement is drawn from `max(0, q - p)`, normalised. If all are accepted, a bonus
   token is drawn from the target's last row.

This rule makes the output follow the target's distribution exactly (Leviathan et al. 2023,
Chen et al. 2023). With greedy decoding it reduces to: accept while the guess equals the target's top token.

### The server

The engine runs in its own thread. HTTP handlers on the asyncio event loop send it `add`
and `abort` messages through a thread-safe queue. The engine pushes each new token into the
request's `asyncio.Queue` with `loop.call_soon_threadsafe`. Text is streamed as server-sent
events, held back while it might be the start of a stop string or half of a UTF-8 character.
When a client disconnects, its request is aborted and its memory freed.

## Code map

| File | Lines | What it does |
|---|---|---|
| [engine/paged_cache.py](engine/paged_cache.py) | ~50 | Block allocator, block tables, slot addressing |
| [engine/batched_model.py](engine/batched_model.py) | ~60 | One forward pass over many sequences of different lengths |
| [engine/engine.py](engine/engine.py) | ~180 | Scheduler: continuous batching, chunked prefill, preemption |
| [engine/speculative.py](engine/speculative.py) | ~130 | Draft-then-verify decoding with exact rejection sampling |
| [engine/server.py](engine/server.py) | ~140 | OpenAI-compatible HTTP API, streaming, cancellation |
| [engine/models.py](engine/models.py) | ~10 | Loads GPT-2 small or medium |
| [gpt2/](gpt2/) | | Model, tokenizer and weight loader, copied from the GPT-2 inference engine |
| [serve.py](serve.py) | | Starts the server |
| [bench_batching.py](bench_batching.py) | | Sequential vs static vs continuous batching |
| [bench_speculative.py](bench_speculative.py) | | Speculative decoding speed, acceptance and pass cost |
| [loadtest.py](loadtest.py) | | Many streaming HTTP clients at once |

## Tests

37 tests. 34 use the tiny 2-layer fake model from the original project and run in about
2 seconds with no download; 3 run the real models and are skipped until the weights exist.

Some tests exist to catch one specific mistake:

| Test | The mistake it catches |
|---|---|
| `test_slots_follow_the_block_table` | Treating a sequence's cached tokens as contiguous in memory |
| `test_ragged_batch_matches_each_sequence_alone` | A token attending to another request's tokens |
| `test_prefill_then_decode_across_block_boundaries` | Wrong positions or slots when a sequence crosses into a new block |
| `test_preemption_keeps_outputs_identical` | Losing or duplicating tokens when a request is evicted and recomputed |
| `test_seeded_sampling_is_reproducible_and_batch_independent` | A shared random generator, so one request's output depends on the others |
| `test_rollback_leaves_a_correct_cache` | Keeping the keys and values of rejected guesses |
| `test_output_follows_the_target_distribution` | A wrong acceptance or replacement rule in speculative sampling |
| `test_engine_is_idle_and_cache_free_afterwards` | Blocks leaked by requests cut short by a stop string |

## What I learned

See [LOG.md](LOG.md) for the problems hit while building this, what caused each one, and
how it was found. The two most instructive:

- **Speculative decoding was correct and still slower.** The algorithm's speed-up rests on
  a cost model (checking k tokens costs about as much as decoding one) that does not hold
  for NumPy on a CPU. Measuring the cost model explained it.
- **A microbenchmark win was a real-world loss.** Storing weights column by column made an
  isolated matmul up to 1.8x faster, and the real engine 15-22% slower. It was reverted.

## License

MIT, see [LICENSE](LICENSE). The GPT-2 weights (downloaded separately) are OpenAI's, also MIT.
