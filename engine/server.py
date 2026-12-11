"""
An HTTP server that speaks the OpenAI completions API, so existing clients work unchanged.

    POST /v1/completions    {"prompt": "...", "max_tokens": 50, "stream": true, ...}
    GET  /v1/models
    GET  /stats             what the engine is doing right now

The engine runs in its own thread, stepping as long as there is work. HTTP handlers run on
the asyncio event loop. They talk through two channels:
  - handler -> engine: a thread-safe inbox of "add" and "abort" messages,
  - engine -> handler: one asyncio.Queue per request; the engine thread pushes each new
    token into it with loop.call_soon_threadsafe, the only safe way in from another thread.
So the event loop never waits on a forward pass, and the engine never waits on a slow client.
"""

import asyncio
import json
import queue
import threading
import time
import uuid

from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel

from engine.engine import SamplingParams


class CompletionRequest(BaseModel):
    prompt: str
    model: str | None = None
    max_tokens: int = 16
    temperature: float = 1.0            # the OpenAI default
    top_p: float | None = None
    top_k: int | None = None            # not in the OpenAI API, but common in servers
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False


class EngineLoop:
    """Runs engine.step() in a background thread and routes each token to its request."""

    def __init__(self, engine):
        self.engine = engine
        self.inbox = queue.SimpleQueue()
        self.streams = {}               # request id -> (event loop, asyncio.Queue)
        threading.Thread(target=self._run, daemon=True, name="engine").start()

    def submit(self, prompt_ids, params):
        """Called on the event loop. Raises ValueError for a request that can never run."""
        self.engine.check(prompt_ids, params)      # reads fixed settings only: thread-safe
        request_id = "cmpl-" + uuid.uuid4().hex[:24]
        tokens = asyncio.Queue()
        self.streams[request_id] = (asyncio.get_running_loop(), tokens)
        self.inbox.put(("add", request_id, prompt_ids, params))
        return request_id, tokens

    def abort(self, request_id):
        self.inbox.put(("abort", request_id))

    def _run(self):
        while True:
            # Take every waiting message. Sleep on the inbox only when there is nothing to run.
            while True:
                try:
                    msg = self.inbox.get(block=not self.engine.has_work())
                except queue.Empty:
                    break
                if msg[0] == "add":
                    _, request_id, prompt_ids, params = msg
                    self.engine.add_request(prompt_ids, params, request_id=request_id)
                else:
                    self.engine.abort(msg[1])
                    self.streams.pop(msg[1], None)
            for req, token in self.engine.step():
                loop, tokens = self.streams[req.id]
                loop.call_soon_threadsafe(tokens.put_nowait, (token, req.finish_reason))
                if req.finished:
                    del self.streams[req.id]


def create_app(engine, tokenizer, model_name):
    app = FastAPI(title="llm-serving-engine")
    loop = EngineLoop(engine)

    async def pieces(prompt_ids, params, stop):
        """
        Yields (new text, finish reason or None) as tokens arrive. Text is held back while
        it could still be the start of a stop string, or ends in half of a UTF-8 character.
        """
        request_id, tokens = loop.submit(prompt_ids, params)
        out, sent, done = [], 0, False
        hold = max((len(s) for s in stop), default=1) - 1
        try:
            while True:
                token, finish = await tokens.get()
                if not (finish == "stop" and token == engine.eos_id):
                    out.append(token)               # never show <|endoftext|> as text
                text = tokenizer.decode(out)
                hits = [i for i in (text.find(s, max(0, sent - hold)) for s in stop) if i >= 0]
                if hits:
                    done = True
                    yield text[sent:min(hits)], "stop", len(out)
                    return
                if finish:
                    done = True
                    yield text[sent:], finish, len(out)
                    return
                safe = min(len(text) - hold, len(text.rstrip("�")))
                if safe > sent:
                    yield text[sent:safe], None, len(out)
                    sent = safe
        finally:
            if not done:                            # stop string hit, or client went away
                loop.abort(request_id)

    def error(status, message):
        return JSONResponse({"error": {"message": message, "type": "invalid_request_error"}},
                            status_code=status)

    @app.post("/v1/completions")
    async def completions(body: CompletionRequest):
        prompt_ids = tokenizer.encode(body.prompt)
        params = SamplingParams(max_tokens=body.max_tokens, temperature=body.temperature,
                                top_k=body.top_k, top_p=body.top_p, seed=body.seed)
        stop = [body.stop] if isinstance(body.stop, str) else (body.stop or [])
        try:
            engine.check(prompt_ids, params)
        except ValueError as e:
            return error(400, str(e))
        created = int(time.time())
        base = {"object": "text_completion", "created": created, "model": model_name}

        if body.stream:
            async def sse():
                cid = "cmpl-" + uuid.uuid4().hex[:24]
                async for text, finish, _ in pieces(prompt_ids, params, stop):
                    chunk = {"id": cid, **base, "choices": [
                        {"index": 0, "text": text, "logprobs": None, "finish_reason": finish}]}
                    yield f"data: {json.dumps(chunk)}\n\n"
                yield "data: [DONE]\n\n"
            return StreamingResponse(sse(), media_type="text/event-stream")

        text, finish, n_out = "", None, 0
        async for piece, finish, n_out in pieces(prompt_ids, params, stop):
            text += piece
        return {"id": "cmpl-" + uuid.uuid4().hex[:24], **base,
                "choices": [{"index": 0, "text": text, "logprobs": None, "finish_reason": finish}],
                "usage": {"prompt_tokens": len(prompt_ids), "completion_tokens": n_out,
                          "total_tokens": len(prompt_ids) + n_out}}

    @app.get("/v1/models")
    async def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "local"}]}

    @app.get("/stats")
    async def stats():
        return {"running": len(engine.running), "waiting": len(engine.waiting),
                "free_blocks": engine.cache.n_free, "total_blocks": engine.cache.n_blocks,
                "steps": engine.n_steps, "preemptions": engine.n_preemptions}

    return app
