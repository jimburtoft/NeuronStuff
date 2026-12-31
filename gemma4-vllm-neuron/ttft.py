#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Time to first token of a running vLLM server, through /v1/chat/completions (standard library only).

For each target length, builds a chat prompt whose length *as the server counts it* (chat template included, via the
server's /tokenize endpoint) is just below the target, then sends one streaming greedy request at a time and reports
the median and p90 time from sending the request to the first content token. Every prompt starts with a different
number, so no two requests share a prefix.

    python ttft.py --port 8000 --lengths 4000 8000 16000 --warmups 3 --runs 10
"""

import argparse
import json
import statistics
import time
import urllib.request

FILLER = "The history of distributed computing spans many decades and includes many reliable systems. "


def post(url, body, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def count(base, model, text):
    body = {"model": model, "messages": [{"role": "user", "content": text}], "add_generation_prompt": True}
    with post(base + "/tokenize", body) as r:
        return json.loads(r.read())["count"]


def make_prompt(base, model, nonce, target):
    head = f"Request {nonce}. Read the text below and say in one sentence what it is about. "
    lo, hi, best = 0, max(2, target // 8), head
    while lo <= hi:  # largest number of filler sentences that stays at or below the target
        mid = (lo + hi) // 2
        text = head + FILLER * mid
        if count(base, model, text) <= target:
            best, lo = text, mid + 1
        else:
            hi = mid - 1
    return best


def first_token(base, model, prompt, max_tokens):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    t0 = time.perf_counter()
    ttft, tokens = None, 0
    with post(base + "/v1/chat/completions", body) as r:
        for raw in r:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                continue
            ev = json.loads(line[5:])
            if ev.get("usage"):
                tokens = ev["usage"]["prompt_tokens"]
            for ch in ev.get("choices") or []:
                if ttft is None and (ch.get("delta") or {}).get("content"):
                    ttft = time.perf_counter() - t0
    return ttft, tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--model", default="gemma4", help="--served-model-name of the server")
    ap.add_argument("--lengths", type=int, nargs="+", default=[4000, 8000, 16000])
    ap.add_argument("--warmups", type=int, default=3)
    ap.add_argument("--runs", type=int, default=10)
    ap.add_argument("--max-tokens", type=int, default=8)
    a = ap.parse_args()
    base = f"http://{a.host}:{a.port}"
    print(f"{'target':>8} {'prompt tokens':>14} {'TTFT p50 (s)':>13} {'p90 (s)':>8}  runs")
    nonce = 0
    for target in a.lengths:
        times, toks = [], set()
        for i in range(a.warmups + a.runs):
            nonce += 1
            ttft, n = first_token(base, a.model, make_prompt(base, a.model, nonce, target), a.max_tokens)
            if ttft is None:  # no content token in the stream: try another prompt of the same length
                nonce += 1
                ttft, n = first_token(base, a.model, make_prompt(base, a.model, nonce, target), a.max_tokens)
            if i >= a.warmups and ttft is not None:
                times.append(ttft)
                toks.add(n)
        times.sort()
        p90 = times[min(len(times) - 1, int(0.9 * len(times)))]
        print(f"{target:>8} {min(toks):>6}-{max(toks):<7} {statistics.median(times):>13.3f} {p90:>8.3f}  {len(times)}",
              flush=True)


if __name__ == "__main__":
    main()
