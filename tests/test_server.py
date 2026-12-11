import json
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

from fastapi.testclient import TestClient

from engine.engine import Engine
from engine.server import create_app
from gpt2.generate import generate
from tests.helpers import TINY, tiny_params

N_HEAD = TINY["n_head"]
EOS = 10


class LetterTokenizer:
    """Token i is the letter 'a' + i, so the tiny model's 11 tokens are 'a' .. 'k'."""

    def encode(self, text):
        return [ord(c) - ord("a") for c in text]

    def decode(self, ids):
        return "".join(chr(ord("a") + i) for i in ids)


def tiny_client(eos_id=EOS, **kw):
    engine = Engine(tiny_params(), N_HEAD, n_blocks=64, block_size=2, eos_id=eos_id,
                    max_batch_size=4, max_batch_tokens=8, **kw)
    return TestClient(create_app(engine, LetterTokenizer(), "tiny")), engine


def greedy_text(prompt, n):
    ids = generate(LetterTokenizer().encode(prompt), tiny_params(), N_HEAD, n, use_cache=True)
    return LetterTokenizer().decode(ids)


class TestCompletions(unittest.TestCase):
    def setUp(self):
        self.client, self.engine = tiny_client()

    def post(self, **body):
        return self.client.post("/v1/completions", json=body)

    def test_non_streaming(self):
        r = self.post(prompt="bcd", max_tokens=5, temperature=0)
        self.assertEqual(r.status_code, 200)
        body = r.json()
        # EOS is the 'k' token: the text must stop just before it, if it appears.
        expected = greedy_text("bcd", 5).split("k")[0]
        self.assertEqual(body["choices"][0]["text"], expected)
        self.assertEqual(body["usage"]["prompt_tokens"], 3)
        self.assertEqual(body["object"], "text_completion")

    def test_streaming_pieces_add_up(self):
        with self.client.stream("POST", "/v1/completions",
                                json={"prompt": "bcd", "max_tokens": 5, "temperature": 0,
                                      "stream": True}) as r:
            lines = [line for line in r.iter_lines() if line]
        self.assertEqual(lines[-1], "data: [DONE]")
        chunks = [json.loads(line[len("data: "):]) for line in lines[:-1]]
        text = "".join(c["choices"][0]["text"] for c in chunks)
        self.assertEqual(text, greedy_text("bcd", 5).split("k")[0])
        self.assertIsNotNone(chunks[-1]["choices"][0]["finish_reason"])
        self.assertTrue(all(c["choices"][0]["finish_reason"] is None for c in chunks[:-1]))

    def test_stop_string_cuts_the_text(self):
        full = greedy_text("ab", 8)
        stop = full[3:5]
        r = self.post(prompt="ab", max_tokens=8, temperature=0, stop=stop).json()
        self.assertEqual(r["choices"][0]["text"], full[:full.index(stop)])
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")

    def test_end_of_text_token_is_not_shown(self):
        client, _ = tiny_client(eos_id=5)               # 'f' ends the text
        r = client.post("/v1/completions", json={"prompt": "ab", "max_tokens": 8,
                                                 "temperature": 0}).json()
        self.assertEqual(r["choices"][0]["text"], greedy_text("ab", 8).split("f")[0])
        self.assertEqual(r["choices"][0]["finish_reason"], "stop")

    def test_bad_request_is_400(self):
        r = self.post(prompt="ab", max_tokens=100)      # past the tiny context of 16
        self.assertEqual(r.status_code, 400)
        self.assertIn("exceed", r.json()["error"]["message"])

    def test_concurrent_requests_all_get_their_own_answer(self):
        prompts = ["a", "bc", "def", "ghij", "ab", "cd", "efg", "hi"]
        with ThreadPoolExecutor(8) as pool:
            results = list(pool.map(
                lambda p: self.post(prompt=p, max_tokens=4, temperature=0).json(), prompts))
        for p, r in zip(prompts, results):
            self.assertEqual(r["choices"][0]["text"], greedy_text(p, 4).split("k")[0])

    def test_engine_is_idle_and_cache_free_afterwards(self):
        self.post(prompt="ab", max_tokens=8, temperature=0, stop=greedy_text("ab", 8)[2:4])
        deadline = time.time() + 2
        while self.engine.has_work() and time.time() < deadline:
            time.sleep(0.01)                            # the abort is handled on the engine thread
        stats = self.client.get("/stats").json()
        self.assertEqual((stats["running"], stats["waiting"]), (0, 0))
        self.assertEqual(stats["free_blocks"], stats["total_blocks"])

    def test_models(self):
        self.assertEqual(self.client.get("/v1/models").json()["data"][0]["id"], "tiny")


if __name__ == "__main__":
    unittest.main()
