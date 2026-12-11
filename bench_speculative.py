"""
Speculative decoding: GPT-2 small (124M) drafts, GPT-2 medium (355M) verifies.

    python3 scripts/download.py gpt2-medium     # once, about 1.5 GB
    python3 bench_speculative.py

For each number of guesses per round k, generates 128 tokens for each of 6 prompts and
reports tokens/s against GPT-2 medium decoding alone, through the same code path (k = 0).
With greedy decoding the output must be identical to GPT-2 medium alone; this is checked.

It also measures what one GPT-2 medium pass costs as a function of how many new tokens it
processes. Speculative decoding only pays off if checking k guesses costs about the same as
decoding one token. The "projected" column assumes exactly that, and is computed only from
measured numbers: tokens per round / (1 + k * draft step time / target step time).
"""

import json
import os
import time

import numpy as np

from engine.models import load
from engine.speculative import SingleSequence, speculative_generate

ROOT = os.path.dirname(os.path.abspath(__file__))
N_NEW = 128
PROMPTS = [
    "Alan Turing theorized that computers would one day become",
    "The history of the Roman Empire begins with",
    "def binary_search(arr, target):\n",
    "Here is a list of the ten largest cities in the United States:\n1.",
    "Once upon a time, in a small village at the edge of a forest,",
    "The mitochondria is the powerhouse of the cell. It produces",
]


def run(prompts_ids, target, draft, k, temperature=0.0, seed=0):
    rng = np.random.default_rng(seed)
    outs, totals = [], {"proposed": 0, "accepted": 0, "rounds": 0}
    start = time.perf_counter()
    for ids in prompts_ids:
        out, stats = speculative_generate(ids, target, draft, N_NEW, k=k,
                                          temperature=temperature, rng=rng)
        outs.append(out)
        for key in totals:
            totals[key] += stats[key]
    seconds = time.perf_counter() - start
    n = sum(len(o) for o in outs)
    return outs, n / seconds, totals


def pass_cost(seq, ids, n_tokens, repeats=8):
    """Median milliseconds for one forward pass over n_tokens new tokens, after len(ids) cached."""
    seq.reset()
    seq.logits(ids)
    times = []
    for _ in range(repeats):
        seq.rollback(len(ids))
        start = time.perf_counter()
        seq.logits(ids + [11] * n_tokens, all_logits=True)
        times.append(time.perf_counter() - start)
    return float(np.median(times)) * 1e3


def main():
    tokenizer, small, h_small = load("gpt2")
    _, medium, h_medium = load("gpt2-medium")
    target, draft = SingleSequence(medium, h_medium), SingleSequence(small, h_small)
    prompts_ids = [tokenizer.encode(p) for p in PROMPTS]
    run(prompts_ids[:1], target, draft, 4)                  # warm-up

    _, draft_tps, _ = run(prompts_ids, draft, None, 0)
    base_outs, base_tps, _ = run(prompts_ids, target, None, 0)
    print(f"GPT-2 small alone:   {draft_tps:6.1f} tok/s")
    print(f"GPT-2 medium alone:  {base_tps:6.1f} tok/s   (baseline)\n")

    costs = {t: round(pass_cost(target, prompts_ids[1] * 3, t), 1) for t in (1, 2, 3, 5, 7, 9)}
    print("One GPT-2 medium pass, by number of new tokens in it:")
    print("  " + "   ".join(f"{t} -> {ms:.1f} ms" for t, ms in costs.items()) + "\n")
    ratio = base_tps / draft_tps                 # draft step time / target step time

    rows = []
    print("Greedy:")
    for k in (1, 2, 3, 4, 5, 6, 8):
        outs, tps, st = run(prompts_ids, target, draft, k)
        same = outs == base_outs
        rate = st["accepted"] / st["proposed"]
        per_round = sum(len(o) for o in outs) / st["rounds"]
        projected = per_round / (1 + k * ratio)
        rows.append({"k": k, "tokens_per_s": round(tps, 1), "speedup": round(tps / base_tps, 2),
                     "acceptance": round(rate, 3), "tokens_per_target_pass": round(per_round, 2),
                     "projected_speedup": round(projected, 2), "identical_to_baseline": same})
        print(f"  k={k}: {tps:6.1f} tok/s  {tps / base_tps:4.2f}x   accepted {rate:5.1%}   "
              f"{per_round:4.2f} tokens per target pass   projected {projected:4.2f}x   "
              f"identical output: {same}")
        if not same:
            raise SystemExit("greedy speculative output differs from the target alone: a bug")

    best = max(rows, key=lambda r: r["tokens_per_s"])["k"]
    _, s_base, _ = run(prompts_ids, target, None, 0, temperature=0.8)
    _, s_tps, s_st = run(prompts_ids, target, draft, best, temperature=0.8)
    sampled = {"k": best, "temperature": 0.8, "baseline_tokens_per_s": round(s_base, 1),
               "tokens_per_s": round(s_tps, 1), "speedup": round(s_tps / s_base, 2),
               "acceptance": round(s_st["accepted"] / s_st["proposed"], 3)}
    print(f"\nSampling, temperature 0.8, k={best}: {s_tps:6.1f} tok/s vs {s_base:6.1f}  "
          f"{s_tps / s_base:4.2f}x   accepted {sampled['acceptance']:5.1%}")

    with open(os.path.join(ROOT, "assets", "bench_speculative.json"), "w") as f:
        json.dump({"draft_alone_tokens_per_s": round(draft_tps, 1),
                   "target_alone_tokens_per_s": round(base_tps, 1),
                   "target_pass_ms_by_new_tokens": costs,
                   "greedy": rows, "sampled": sampled}, f, indent=1)
    plot(rows, base_tps, costs)


def plot(rows, base_tps, costs):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4))
    ts = list(costs)
    a.bar([str(t) for t in ts], [costs[t] for t in ts], color="#9aa5b1")
    a.set_xlabel("new tokens in one GPT-2 medium pass")
    a.set_ylabel("milliseconds")
    a.set_title("Checking 2+ tokens costs ~3.5x one token (NumPy, CPU)")
    for i, t in enumerate(ts):
        a.text(i, costs[t], f"{costs[t]:.0f}", ha="center", va="bottom")

    ks = [r["k"] for r in rows]
    b.plot(ks, [r["speedup"] for r in rows], "o-", color="#3b7dd8", label="measured on this CPU")
    b.plot(ks, [r["projected_speedup"] for r in rows], "s--", color="#e0a458",
           label="projected if checking k tokens\ncost the same as decoding 1")
    b.axhline(1.0, color="#9aa5b1", ls=":", lw=1)
    b.set_xlabel("guesses per round (k)")
    b.set_ylabel(f"speed-up over GPT-2 medium alone ({base_tps:.0f} tok/s)")
    b.set_title("Speculative decoding, greedy")
    b.legend(fontsize=8)
    b.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(ROOT, "assets", "speculative.png"), dpi=130)


if __name__ == "__main__":
    main()
