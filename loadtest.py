"""
Load test for the HTTP server: many streaming clients at once.

    python3 serve.py &            # in another terminal
    python3 loadtest.py

At each concurrency level C, C clients each send streaming requests back to back until
64 requests are done (prompt of 16-48 tokens, 64 output tokens). Measured on the client
side, over real HTTP:
  - time to first token (TTFT): request sent -> first text chunk received
  - time per output token (TPOT) after the first
  - total output tokens per second across all clients
"""

import argparse
import asyncio
import json
import os
import time

import aiohttp
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
N_REQUESTS, MAX_TOKENS = 64, 64


def prompts():
    rng = np.random.default_rng(0)
    with open(os.path.join(ROOT, "data", "sample.txt"), encoding="utf-8") as f:
        words = f.read().split()
    out = []
    for _ in range(N_REQUESTS):
        n = int(rng.integers(12, 36))                   # words; roughly 16-48 tokens
        start = int(rng.integers(0, len(words) - n))
        out.append(" ".join(words[start:start + n]))
    return out


async def one(session, url, prompt):
    body = {"prompt": prompt, "max_tokens": MAX_TOKENS, "temperature": 0, "stream": True}
    sent = time.perf_counter()
    first, chunks = None, 0
    async with session.post(url, json=body) as r:
        async for line in r.content:
            line = line.strip()
            if not line.startswith(b"data: ") or line == b"data: [DONE]":
                continue
            if json.loads(line[6:])["choices"][0]["text"]:
                first = first or time.perf_counter()
                chunks += 1
    end = time.perf_counter()
    return first - sent, (end - first) / max(chunks - 1, 1), end - sent


async def level(url, concurrency, all_prompts):
    queue = list(all_prompts)
    results = []

    async def client(session):
        while queue:
            results.append(await one(session, url, queue.pop()))

    async with aiohttp.ClientSession() as session:
        start = time.perf_counter()
        await asyncio.gather(*(client(session) for _ in range(concurrency)))
        seconds = time.perf_counter() - start
    ttft, tpot, _ = map(np.array, zip(*results))
    return {"concurrency": concurrency,
            "tokens_per_s": round(N_REQUESTS * MAX_TOKENS / seconds, 1),
            "ttft_p50_ms": round(float(np.median(ttft)) * 1e3),
            "ttft_p99_ms": round(float(np.percentile(ttft, 99)) * 1e3),
            "tpot_p50_ms": round(float(np.median(tpot)) * 1e3, 1)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/v1/completions")
    args = ap.parse_args()
    ps = prompts()
    await level(args.url, 4, ps[:8])                    # warm-up
    rows = []
    for c in (1, 4, 16, 32, 64):
        row = await level(args.url, c, ps)
        rows.append(row)
        print(f"{c:3d} clients: {row['tokens_per_s']:7.1f} tok/s   "
              f"TTFT p50 {row['ttft_p50_ms']:5d} ms  p99 {row['ttft_p99_ms']:5d} ms   "
              f"per token p50 {row['tpot_p50_ms']:5.1f} ms")
    with open(os.path.join(ROOT, "assets", "loadtest.json"), "w") as f:
        json.dump(rows, f, indent=1)


if __name__ == "__main__":
    asyncio.run(main())
