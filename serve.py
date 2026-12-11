"""
Starts the OpenAI-compatible server.

    python3 serve.py                          # GPT-2 small on http://127.0.0.1:8000
    python3 serve.py --model gpt2-medium --max-batch-size 16

    curl http://127.0.0.1:8000/v1/completions -H 'Content-Type: application/json' \
         -d '{"prompt": "The meaning of life is", "max_tokens": 40, "stream": true}'
"""

import argparse

import uvicorn

from engine.engine import Engine
from engine.models import N_HEAD, load
from engine.server import create_app


def main():
    ap = argparse.ArgumentParser(description="Serve GPT-2 over an OpenAI-compatible API.")
    ap.add_argument("--model", default="gpt2", choices=sorted(N_HEAD))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--max-batch-size", type=int, default=32)
    ap.add_argument("--max-batch-tokens", type=int, default=512)
    ap.add_argument("--n-blocks", type=int, default=1024, help="KV cache size, in blocks of 16 tokens")
    args = ap.parse_args()

    tokenizer, params, n_head = load(args.model)
    engine = Engine(params, n_head, n_blocks=args.n_blocks,
                    max_batch_size=args.max_batch_size, max_batch_tokens=args.max_batch_tokens)
    uvicorn.run(create_app(engine, tokenizer, args.model), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
