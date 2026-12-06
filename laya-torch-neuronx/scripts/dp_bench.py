"""Full-device throughput: one process per NeuronCore, each timing the same fixed window.

    python scripts/dp_bench.py --root laya_ckpt --lnc 1 --L 128 --n 64 --packed
    python scripts/dp_bench.py --root laya_ckpt --lnc 1 --L 2048 --n 8 --packed --long

Each rank runs a synthetic batch of n questions at bucket length L (half of them half-length), including the
host->device copy of the inputs and the device->host copy of the logits. --packed packs the questions into rows of
L (block-diagonal attention) instead of padding every question to L. Ranks compile one at a time (file lock), wait
at a barrier, then all time the same window. The launcher prints the summed questions/s and per-rank spread.
"""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def launcher(a, rest):
    import re
    out = subprocess.run(["neuron-ls", "-j"], capture_output=True, text=True).stdout
    devs = json.loads(out)
    phys = sum(d["nc_count"] for d in devs) * int(open("/opt/aws/neuron/logical_nc_config").read().strip()
                                                    if os.path.exists("/opt/aws/neuron/logical_nc_config") else 2)
    logical = phys // a.lnc
    dp = a.dp or logical
    assert dp <= logical, "dp %d > %d logical cores at LNC=%d" % (dp, logical, a.lnc)
    run = tempfile.mkdtemp(prefix="laya_dp_")
    procs = []
    for r in range(dp):
        env = dict(os.environ, NEURON_LOGICAL_NC_CONFIG=str(a.lnc), NEURON_RT_VISIBLE_CORES=str(r),
                   LAYA_DP_RUN=run, LAYA_DP_RANK=str(r), LAYA_DP_SIZE=str(dp))
        log = open(os.path.join(run, "rank%d.log" % r), "w")
        procs.append(subprocess.Popen([sys.executable, os.path.abspath(__file__), "--worker"] + rest, env=env,
                                      stdout=log, stderr=subprocess.STDOUT))
    rcs = [p.wait() for p in procs]
    recs = []
    for r in range(dp):
        txt = open(os.path.join(run, "rank%d.log" % r)).read()
        m = re.findall(r"^LAYA_DP_RESULT (.*)$", txt, re.M)
        if rcs[r] != 0 or not m:
            print("rank %d failed (rc %d); log: %s/rank%d.log\n%s" % (r, rcs[r], run, r, txt[-2000:]))
            sys.exit(1)
        recs.append(json.loads(m[-1]))
    t0 = max(x["t0"] for x in recs); t1 = min(x["t1"] for x in recs)
    span = max(x["t1"] for x in recs) - min(x["t0"] for x in recs)
    per = [x["q_per_s"] for x in recs]
    res = {"L": a.L, "n": a.n, "packed": a.packed, "lnc": a.lnc, "dp": dp, "questions_per_s": round(sum(per), 1),
           "per_rank_spread_pct": round(100 * (max(per) - min(per)) / max(per), 2),
           "overlap_frac": round(max(0.0, t1 - t0) / span, 3), "step_ms_p50": recs[0]["step_ms_p50"]}
    print(json.dumps(res))
    if a.json:
        with open(a.json, "a") as f:
            f.write(json.dumps(res) + "\n")


def barrier(run, name, size):
    open(os.path.join(run, "%s.%s" % (name, os.environ["LAYA_DP_RANK"])), "w").close()
    while sum(1 for f in os.listdir(run) if f.startswith(name + ".")) < size:
        time.sleep(0.02)


def worker(a):
    import torch
    sys.path.insert(0, ROOT)
    from harness.validate import load_agent
    from scripts.run_neuron import build, synthetic
    run, size = os.environ["LAYA_DP_RUN"], int(os.environ["LAYA_DP_SIZE"])
    if a.long:
        a.attn, a.nki_min_len, a.window_min_len, a.swa_kernel = "nki", 1024, 1024, True
    agent = load_agent(a.root)
    _, comp = build(a, agent)
    host = synthetic(a.n, a.L, a.kmax, agent.model.encoder.config.vocab_size)
    host[1][: a.n // 2, a.L // 2:] = 0
    fwd = comp
    if a.packed:
        from laya_neuron.runtime import pack_sequences
        ids, att, mpos, mmask, qt = host
        seqs = []
        for i in range(a.n):
            n_i = int(att[i].sum())
            mk = [int(x) for x in mpos[i][mmask[i]].tolist() if int(x) < n_i]
            seqs.append({"ids": ids[i, :n_i].tolist(), "markers": mk, "qtype": int(qt[i])})
        host, _ = pack_sequences(seqs, a.L, K=a.kmax)
        fwd = comp.forward_packed

    def step():
        with torch.no_grad():
            lo, _ = fwd(*[t.to("neuron") for t in host])
            return lo.cpu()

    with open(os.path.join(run, "compile.lock"), "w") as lk:  # one compile at a time (host RAM)
        fcntl.flock(lk, fcntl.LOCK_EX)
        step()
        fcntl.flock(lk, fcntl.LOCK_UN)
    for _ in range(3):
        step()
    barrier(run, "ready", size)
    lat, t0w = [], time.time()
    t0 = time.perf_counter()
    while True:
        s = time.perf_counter(); step(); e = time.perf_counter()
        lat.append(e - s)
        if e - t0 >= a.seconds:
            break
    el = time.perf_counter() - t0
    lat.sort()
    print("LAYA_DP_RESULT " + json.dumps({"rank": int(os.environ["LAYA_DP_RANK"]), "steps": len(lat),
                                          "q_per_s": len(lat) * a.n / el, "t0": t0w, "t1": t0w + el,
                                          "step_ms_p50": round(1e3 * lat[len(lat) // 2], 3)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--root", required=True)
    ap.add_argument("--lnc", type=int, default=1)
    ap.add_argument("--dp", type=int, default=0, help="ranks (default: every logical core)")
    ap.add_argument("--seconds", type=float, default=30)
    ap.add_argument("--json")
    ap.add_argument("--n", type=int, default=64, help="questions per step")
    ap.add_argument("--L", type=int, default=128)
    ap.add_argument("--kmax", type=int, default=16)
    ap.add_argument("--packed", action="store_true")
    ap.add_argument("--long", action="store_true", help="L >= 1024 attention kernels (NKI global + fused SWA)")
    a, _ = ap.parse_known_args()
    # model options (the defaults are the tuned configuration)
    a.attn, a.head_attn, a.nki_min_len, a.window_min_len, a.swa_kernel = "explicit", None, 0, 10 ** 9, False
    a.gelu, a.dtype, a.granularity, a.softmax, a.softmax_min_len = "erf_fp32", "bf16", "layer", "explicit", 0
    a.head_select, a.head_fp32, a.resid_fp32, a.window_impl = True, False, True, "tiles"
    if a.worker:
        worker(a)
    else:
        launcher(a, [x for x in sys.argv[1:]])


if __name__ == "__main__":
    main()
