"""
Throughput and latency: one request at a time vs static batching vs continuous batching.

    python3 bench_batching.py

Workload: 64 requests with prompts of 8-64 tokens and outputs of 8-256 tokens (fixed
random seed, greedy decoding, no early stop), in two scenarios:
  - offline: all 64 arrive at once (a batch job),
  - online:  they arrive at random times, 3 per second on average (a live service).

All three modes use the same Engine and the same forward pass; only the scheduling differs:
  - sequential:  max_batch_size = 1
  - static:      when the engine is idle, it takes up to B waiting requests and runs them
                 until the LAST one is done; nobody joins in between
  - continuous:  max_batch_size = B; a finished request is replaced at the very next step

Each mode is run 3 times and the run with the median throughput is reported, because
timings on a laptop CPU vary by about 15% from run to run.
"""

import json
import os
import time
from collections import deque

import numpy as np

from engine.engine import Engine, SamplingParams
from engine.models import load

ROOT = os.path.dirname(os.path.abspath(__file__))
N_REQUESTS, B = 64, 32
RATE = 3.0              # requests per second in the online scenario
REPEATS = 3


def workload(tokenizer):
    rng = np.random.default_rng(0)
    with open(os.path.join(ROOT, "data", "sample.txt"), encoding="utf-8") as f:
        text_ids = tokenizer.encode(f.read())
    reqs = []
    for _ in range(N_REQUESTS):
        n_prompt = int(rng.integers(8, 65))
        start = int(rng.integers(0, len(text_ids) - n_prompt))
        reqs.append((text_ids[start:start + n_prompt], int(rng.integers(8, 257))))
    return reqs


def run(params, n_head, reqs, max_batch_size, static=False, rate=None):
    """Serves every request; returns the finished Request objects and the total seconds."""
    engine = Engine(params, n_head, n_blocks=1024, max_batch_size=max_batch_size)
    rng = np.random.default_rng(1)
    arrivals = (np.zeros(len(reqs)) if rate is None
                else np.cumsum(rng.exponential(1 / rate, len(reqs))))
    pending = deque(zip(arrivals, reqs))
    start = time.perf_counter()
    done = []
    while pending or engine.has_work():
        now = time.perf_counter() - start
        # Static batching takes new requests only once the previous batch is completely
        # done, and at most B of them. Continuous batching hands every arrival to the engine.
        limit = len(pending)
        if static:
            limit = 0 if engine.has_work() else max_batch_size
        while limit > 0 and pending and pending[0][0] <= now:
            arrival, (prompt, n) = pending.popleft()
            req = engine.add_request(prompt, SamplingParams(max_tokens=n, stop_at_eos=False))
            req.arrival_time = start + arrival
            done.append(req)
            limit -= 1
        if engine.has_work():
            engine.step()
        elif pending:
            time.sleep(max(0.0, pending[0][0] - (time.perf_counter() - start)))
    return done, time.perf_counter() - start


def median_run(*args, **kw):
    runs = [run(*args, **kw) for _ in range(REPEATS)]
    runs.sort(key=lambda r: sum(len(q.output_ids) for q in r[0]) / r[1])
    return runs[len(runs) // 2]


def summarize(name, done, seconds):
    n_out = sum(len(r.output_ids) for r in done)
    latency = np.array([r.finish_time - r.arrival_time for r in done])
    ttft = np.array([r.first_token_time - r.arrival_time for r in done])
    row = {"mode": name.strip(), "seconds": round(seconds, 2), "tokens_per_s": round(n_out / seconds, 1),
           "latency_mean_s": round(float(latency.mean()), 2),
           "latency_p99_s": round(float(np.percentile(latency, 99)), 2),
           "ttft_mean_s": round(float(ttft.mean()), 2)}
    print(f"{name:<22} {row['seconds']:7.2f} s {row['tokens_per_s']:8.1f} tok/s   "
          f"latency mean {row['latency_mean_s']:6.2f} s  p99 {row['latency_p99_s']:6.2f} s   "
          f"first token mean {row['ttft_mean_s']:6.2f} s")
    return row


def main():
    tokenizer, params, n_head = load("gpt2")
    reqs = workload(tokenizer)
    print(f"{N_REQUESTS} requests, {sum(n for _, n in reqs)} output tokens in total\n")
    run(params, n_head, reqs[:4], 4)            # warm-up: first touches of memory are slow

    rows = {}
    for scenario, rate in (("offline", None), ("online", RATE)):
        print(f"{scenario}:" + ("" if rate is None else f" {rate:g} requests/s on average"))
        rows[scenario] = [
            summarize("  sequential", *median_run(params, n_head, reqs, 1, rate=rate)),
            summarize(f"  static, B={B}", *median_run(params, n_head, reqs, B, static=True, rate=rate)),
            summarize(f"  continuous, B={B}", *median_run(params, n_head, reqs, B, rate=rate))]

    print("\nContinuous batching, offline, by batch size:")
    sweep = []
    for b in (1, 2, 4, 8, 16, 32, 64):
        done, seconds = run(params, n_head, reqs, b)
        sweep.append({"batch_size": b, **summarize(f"  B={b}", done, seconds)})

    with open(os.path.join(ROOT, "assets", "bench_batching.json"), "w") as f:
        json.dump({"modes": rows, "sweep": sweep}, f, indent=1)
    plot(rows, sweep)


def plot(rows, sweep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    online = rows["online"]
    names = [r["mode"].replace(", ", "\n") for r in online]
    a.bar(names, [r["latency_mean_s"] for r in online], color=["#9aa5b1", "#e0a458", "#3b7dd8"])
    a.set_ylim(0, 1.12 * max(r["latency_mean_s"] for r in online))
    a.set_ylabel("mean seconds from arrival to last token")
    a.set_title(f"Online: 64 requests at {RATE:g}/s, GPT-2 124M, CPU")
    for i, r in enumerate(online):
        a.text(i, r["latency_mean_s"], f"{r['latency_mean_s']:.1f} s", ha="center", va="bottom")
    xs = [s["batch_size"] for s in sweep]
    b.plot(xs, [s["tokens_per_s"] for s in sweep], "o-", color="#3b7dd8")
    b.set_xscale("log", base=2)
    b.set_xticks(xs, [str(x) for x in xs])
    b.set_xlabel("max batch size")
    b.set_ylabel("output tokens / second")
    b.set_title("Continuous batching: throughput vs batch size")
    b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "assets", "batching.png"), dpi=130)


if __name__ == "__main__":
    main()
