"""
The serving engine: continuous batching over a paged KV cache.

STATIC batching takes B requests, runs them until the LAST one finishes, then takes the
next B. A request that wants 10 tokens waits for one that wants 500, and its slot sits idle.

CONTINUOUS batching decides who is in the batch again at every single step: a finished
request leaves at once and a waiting one takes its place. Every step runs one forward pass
over all running requests:
  - a request still reading its prompt contributes a CHUNK of prompt tokens ("prefill"),
  - a request already generating contributes its one newest token ("decode").

Each step has a token budget (max_batch_tokens). Decoding requests are served first, so a
long new prompt is spread over several steps instead of freezing everyone else's output.

When the cache runs out of blocks, the NEWEST running request is PREEMPTED: its blocks are
freed and it goes back to the front of the queue. When it is admitted again, its prompt plus
everything it has generated so far is recomputed in one prefill, so its output is unchanged.
"""

import itertools
import time
from collections import deque
from dataclasses import dataclass

import numpy as np

from engine.batched_model import Item, forward
from engine.paged_cache import PagedKVCache
from gpt2.generate import sample

EOS_ID = 50256          # GPT-2's <|endoftext|>


@dataclass
class SamplingParams:
    max_tokens: int = 64
    temperature: float = 0.0        # 0 = greedy
    top_k: int | None = None
    top_p: float | None = None
    seed: int | None = None
    stop_at_eos: bool = True


class Request:
    def __init__(self, request_id, prompt_ids, params):
        self.id = request_id
        self.prompt_ids = list(prompt_ids)
        self.params = params
        self.rng = np.random.default_rng(params.seed)
        self.output_ids = []
        self.table = []             # block table in the paged cache
        self.n_cached = 0           # tokens whose keys and values are in the cache
        self.finish_reason = None   # "length", "stop" or "abort" once finished
        self.n_preempted = 0
        self.arrival_time = time.perf_counter()
        self.first_token_time = None
        self.finish_time = None

    @property
    def ids(self):
        return self.prompt_ids + self.output_ids

    @property
    def finished(self):
        return self.finish_reason is not None


class Engine:
    def __init__(self, params, n_head, n_blocks=512, block_size=16,
                 max_batch_size=32, max_batch_tokens=512, eos_id=EOS_ID):
        if max_batch_tokens < max_batch_size:
            raise ValueError("max_batch_tokens must be at least max_batch_size")
        self.params, self.n_head = params, n_head
        n_embd = params["wte"].shape[1]
        self.cache = PagedKVCache(len(params["blocks"]), n_embd, n_blocks, block_size,
                                  dtype=params["wte"].dtype)
        self.max_batch_size = max_batch_size
        self.max_batch_tokens = max_batch_tokens
        self.eos_id = eos_id
        self.n_ctx = params["wpe"].shape[0]
        self.waiting = deque()      # not yet started, or preempted
        self.running = []           # admitted, oldest first
        self._ids = itertools.count()
        self.n_steps = 0
        self.n_preemptions = 0

    def check(self, prompt_ids, params):
        """Raises ValueError if this request could never be served. Changes nothing."""
        n_total = len(prompt_ids) + params.max_tokens
        if not prompt_ids:
            raise ValueError("the prompt must have at least one token")
        if params.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if n_total > self.n_ctx:
            raise ValueError(f"{len(prompt_ids)} prompt + {params.max_tokens} new tokens "
                             f"exceed the context of {self.n_ctx}")
        if self.cache.blocks_for(n_total) > self.cache.n_blocks:
            raise ValueError("request is larger than the whole KV cache")

    def add_request(self, prompt_ids, params=None, request_id=None):
        params = params or SamplingParams()
        self.check(prompt_ids, params)
        req = Request(next(self._ids) if request_id is None else request_id, prompt_ids, params)
        self.waiting.append(req)
        return req

    def abort(self, request_id):
        for queue in (self.waiting, self.running):
            for req in list(queue):
                if req.id == request_id:
                    queue.remove(req)
                    self._finish(req, "abort")

    def has_work(self):
        return bool(self.waiting or self.running)

    def step(self):
        """
        Runs one forward pass. Returns [(request, new token id)] for every request that
        produced a token. A finished request has request.finished set and has left the engine.
        """
        batch = self._schedule()
        if not batch:
            return []
        items = [Item(req.table, req.n_cached, req.ids[req.n_cached:req.n_cached + n])
                 for req, n in batch]
        logits = forward(items, self.params, self.n_head, self.cache)
        self.n_steps += 1

        events = []
        for (req, n), row in zip(batch, logits):
            req.n_cached += n
            if req.n_cached < len(req.ids):
                continue                    # only part of the prompt so far: nothing to sample
            p = req.params
            token = sample(row, req.rng, p.temperature, p.top_k, p.top_p)
            req.output_ids.append(token)
            if req.first_token_time is None:
                req.first_token_time = time.perf_counter()
            if p.stop_at_eos and token == self.eos_id:
                self._finish(req, "stop")
            elif len(req.output_ids) >= p.max_tokens:
                self._finish(req, "length")
            events.append((req, token))
        return events

    def run(self, prompts, params=None):
        """Offline use: generates for every prompt and returns the finished requests in order."""
        reqs = [self.add_request(p, params) for p in prompts]
        while self.has_work():
            self.step()
        return reqs

    def _schedule(self):
        """Picks this step's batch: a list of (request, number of its tokens to compute)."""
        budget = self.max_batch_tokens
        batch = []
        preempted = False

        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            n = min(len(req.ids) - req.n_cached, budget)
            while not self.cache.can_grow(req.table, req.n_cached + n):
                victim = self.running.pop()             # newest request gives way
                self._preempt(victim)
                preempted = True
                if victim is req:
                    break
            if i >= len(self.running):
                break                                   # req itself was the newest: preempted
            self.cache.grow(req.table, req.n_cached + n)
            batch.append((req, n))
            budget -= n
            i += 1

        # Admit waiting requests, oldest first. After a preemption the cache is full,
        # so admitting someone new would only cause more preemptions.
        while (self.waiting and not preempted and budget > 0
               and len(self.running) < self.max_batch_size):
            req = self.waiting[0]
            n = min(len(req.ids), budget)
            if not self.cache.can_grow(req.table, n):
                break
            self.waiting.popleft()
            self.running.append(req)
            self.cache.grow(req.table, n)
            batch.append((req, n))
            budget -= n
        return batch

    def _preempt(self, req):
        self.cache.release(req.table)
        req.n_cached = 0
        req.n_preempted += 1
        self.n_preemptions += 1
        self.waiting.appendleft(req)

    def _finish(self, req, reason):
        req.finish_reason = reason
        req.finish_time = time.perf_counter()
        self.cache.release(req.table)
        if req in self.running:
            self.running.remove(req)
