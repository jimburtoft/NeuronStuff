"""End-to-end request latency with real inputs (tokenize -> bucket -> device -> decode), one core.

    python scripts/e2e_latency.py --root R --qpc 1,5,10,50 --iters 200 [--row-cap 512:16]

Request = one AG News article (state) x Q questions drawn from the email/AG/emotion/SST question pool (cycled).
Reports p50/p95/p99 of the full `BucketedRunner.predict` call, plus the device-only share.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from harness.validate import load_agent, load_cases  # noqa: E402
from laya_neuron.runtime import BucketedRunner  # noqa: E402
from scripts.run_neuron import build  # noqa: E402


def question_pool(cases):
    pool = {}
    for c in cases:
        for qid, q in c["questions"].items():
            pool.setdefault(qid, q)
    return list(pool.items())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--qpc", default="1,5,10,50")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--state-set", default="ag_news")
    ap.add_argument("--long", action="store_true", help="use the long_multi states (L=512)")
    ap.add_argument("--row-cap", default="")
    ap.add_argument("--json")
    for k, v in (("--attn", "explicit"), ("--head-attn", None), ("--gelu", "erf_fp32"), ("--dtype", "bf16"),
                 ("--granularity", "layer"), ("--softmax", "explicit"), ("--window-impl", "tiles")):
        ap.add_argument(k, default=v)
    ap.add_argument("--nki-min-len", type=int, default=0)
    ap.add_argument("--window-min-len", type=int, default=10 ** 9)
    ap.add_argument("--softmax-min-len", type=int, default=0)
    ap.add_argument("--head-select", action="store_true")
    ap.add_argument("--head-fp32", action="store_true")
    ap.add_argument("--resid-fp32", action="store_true")
    a = ap.parse_args()
    agent = load_agent(a.root)
    _, comp = build(a, agent)
    cap = {int(x.split(":")[0]): int(x.split(":")[1]) for x in a.row_cap.split(",") if x}
    rt = BucketedRunner(agent, comp, device="neuron", row_cap=cap)
    cases = load_cases()
    states = [c["state"] for c in cases if c["set"] == ("long_multi" if a.long else a.state_set)]
    pool = question_pool(cases)
    for q in (int(x) for x in a.qpc.split(",")):
        qs = {"%s_%d" % (pool[i % len(pool)][0], i): pool[i % len(pool)][1] for i in range(q)}
        for i in range(5):
            rt.predict(states[i % len(states)], qs)
        ts, dev = [], []
        for i in range(a.iters):
            t = time.perf_counter()
            rt.predict(states[i % len(states)], qs)
            ts.append(time.perf_counter() - t)
            dev.append(rt.last_timing["device_s"])
        ts, dev = np.array(ts) * 1e3, np.array(dev) * 1e3
        r = {"questions_per_call": q, "long": a.long, "iters": a.iters, "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG"),
             "e2e_p50_ms": round(float(np.median(ts)), 2), "e2e_p95_ms": round(float(np.percentile(ts, 95)), 2),
             "e2e_p99_ms": round(float(np.percentile(ts, 99)), 2), "device_p50_ms": round(float(np.median(dev)), 2),
             "host_share_pct": round(100 * (1 - np.median(dev) / np.median(ts)), 1),
             "decisions_per_s": round(q / (np.median(ts) / 1e3), 1)}
        print(json.dumps(r), flush=True)
        if a.json:
            with open(a.json, "a") as f:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
