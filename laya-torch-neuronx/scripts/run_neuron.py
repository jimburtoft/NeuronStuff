"""Device runner: accuracy cases and single-core benchmarks with every model option exposed.

    python scripts/run_neuron.py oob     --root R                      # stock DecisionModel under torch.compile(neuron)
    python scripts/run_neuron.py cases   --root R --out refs/neuron_x.npz [--attn explicit] [--gelu stock] [--dtype bf16]
    python scripts/run_neuron.py bench   --root R --shapes 1x128,10x512,64x512 [--iters 50]
    python scripts/run_neuron.py fallback --root R                     # get_fallback_ops + dynamo explain at one bucket

Env honoured: NEURON_LOGICAL_NC_CONFIG, TORCH_NEURONX_DEBUG_DIR, NEURON_CC_FLAGS.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from harness.validate import load_agent, load_cases, run_cases, save, stock_forward  # noqa: E402
from laya_neuron.model import NeuronDecisionForward  # noqa: E402
from laya_neuron.runtime import BucketedRunner, DEFAULT_N, DEFAULT_L, DEFAULT_K  # noqa: E402

DEV = "neuron"


def build(a, agent):
    import torch_neuronx  # noqa: F401
    import torch._dynamo as dyn
    # one compiled function per bucket x layer variant (global/sliding, norm1): far more than the default 8
    dyn.config.cache_size_limit = 256
    if hasattr(dyn.config, "recompile_limit"):
        dyn.config.recompile_limit = 256
    if hasattr(dyn.config, "accumulated_cache_size_limit"):
        dyn.config.accumulated_cache_size_limit = 4096
    m = agent.model.eval()
    head32 = None
    if getattr(a, "head_fp32", False):
        import copy
        head32 = torch.nn.ModuleDict({"final_norm": copy.deepcopy(m.encoder.final_norm), "type_emb": copy.deepcopy(m.type_emb),
                                      "head": copy.deepcopy(m.head), "scorer": copy.deepcopy(m.scorer),
                                      "act_head": copy.deepcopy(m.act_head)}).float().eval().to(DEV)
    if a.dtype == "bf16":
        m = m.to(torch.bfloat16)
    fwd = NeuronDecisionForward(m, attn=a.attn, head_attn=a.head_attn, gelu_impl=a.gelu, nki_min_len=a.nki_min_len).eval().to(DEV)
    gran = getattr(a, "granularity", "whole")
    if gran == "layer":
        from laya_neuron.model import LayerwiseForward
        lw = LayerwiseForward(fwd, lambda f: torch.compile(f, backend="neuron", dynamic=False, fullgraph=True),
                              window_min_len=getattr(a, "window_min_len", 10 ** 9), softmax=getattr(a, "softmax", "explicit"),
                              head_select=getattr(a, "head_select", False),
                              softmax_min_len=getattr(a, "softmax_min_len", 0),
                              swa_kernel=getattr(a, "swa_kernel", False))
        lw.window_tiles = getattr(a, "window_impl", "tiles") == "tiles"
        if head32 is not None:
            lw.set_head_fp32(head32)
        lw.resid_fp32 = getattr(a, "resid_fp32", False)
        return fwd, lw
    comp = torch.compile(fwd, backend="neuron", dynamic=False, fullgraph=True)
    return fwd, comp


def synthetic(n, L, K, vocab, pad_id=0, fill=None):
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(10, vocab - 10, (n, L), generator=g)
    att = torch.ones(n, L, dtype=torch.int64)
    if fill is not None:
        att[:, fill:] = 0
        ids[:, fill:] = pad_id
    mpos = torch.randint(1, 40, (n, K), generator=g)
    mmask = torch.zeros(n, K, dtype=torch.bool)
    mmask[:, :4] = True
    qt = torch.randint(0, 3, (n,), generator=g)
    return ids, att, mpos, mmask, qt


def cmd_oob(a):
    import torch_neuronx  # noqa: F401
    agent = load_agent(a.root)
    m = agent.model.eval().to(DEV)
    comp = torch.compile(m, backend="neuron")
    case = load_cases()[0]
    from harness.validate import encode_case
    ids, internal, items, b = encode_case(agent, case)
    args = [b[k].to(DEV) for k in ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")]
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            lo, ac = comp(*args)
        lo, ac = lo.cpu(), ac.cpu()
        print("OOB compile+run %.1fs" % (time.perf_counter() - t0))
        ans = agent._decode_answers(lo.float().numpy(), torch.softmax(ac.float(), -1).numpy(), items, ids, internal, 0)
        print(json.dumps({k: v.get("choice", v.get("score", v.get("noul"))) for k, v in ans.items()}))
        ts = []
        for _ in range(20):
            t = time.perf_counter()
            with torch.no_grad():
                lo, ac = comp(*args)
            lo.cpu()
            ts.append(time.perf_counter() - t)
        print("OOB steady ms p50 %.2f (shape %s)" % (1e3 * np.median(ts), tuple(b["input_ids"].shape)))
    except Exception as e:  # first error is the port's scope
        import traceback
        traceback.print_exc()
        print("OOB FAILED after %.1fs: %s" % (time.perf_counter() - t0, str(e)[:2000]))


def cmd_cases(a):
    agent = load_agent(a.root)
    _, comp = build(a, agent)
    cap = {int(x.split(":")[0]): int(x.split(":")[1]) for x in a.row_cap.split(",") if x}
    rt = BucketedRunner(agent, comp, device=DEV, row_cap=cap)
    cases = load_cases()
    if a.limit:
        cases = cases[:a.limit]
    t0 = time.perf_counter()
    with torch.no_grad():
        out = run_cases(agent, rt.forward_batch, cases, group=a.group)
    print("cases done %.1fs (fwd %.1fs incl. compiles)" % (time.perf_counter() - t0, out["fwd_s"]))
    save(out, a.out)
    print("saved", a.out)


def cmd_cases_packed(a):
    """Accuracy through LayerwiseForward.forward_packed; rows of --pack-len, static bucket R/S per call."""
    from harness.validate import run_cases_packed
    agent = load_agent(a.root)
    _, comp = build(a, agent)
    cases = load_cases()
    if a.limit:
        cases = cases[:a.limit]
    import bisect

    def fn(t):
        ids, seg, pos, qt, slot, qc, qm, mm = t
        R = ids.shape[0]; Rb = [1, 4, 16, 64] if ids.shape[1] <= 2048 else [2, 4, 8, 16]; Rp = Rb[bisect.bisect_left(Rb, R)]
        S = slot.shape[1]; Sb = [32, 128, 512]; Sp = Sb[bisect.bisect_left(Sb, S)]
        Q = qc.shape[0]; Qb = [8, 64, 256]; Qp = Qb[bisect.bisect_left(Qb, Q)]
        L = ids.shape[1]
        pad = lambda x, shape, v=0: torch.nn.functional.pad(x, [0, shape[-1] - x.shape[-1]] + ([0, shape[0] - x.shape[0]] if x.dim() > 1 else []), value=v) if x.dim() > 1 else torch.nn.functional.pad(x, [0, shape[0] - x.shape[0]], value=v)
        ids2 = torch.full((Rp, L), agent.tok.pad_token_id, dtype=ids.dtype); ids2[:R] = ids
        seg2 = torch.zeros((Rp, L), dtype=seg.dtype); seg2[:R] = seg
        pos2 = torch.zeros((Rp, L), dtype=pos.dtype); pos2[:R] = pos
        qt2 = torch.zeros((Rp, L), dtype=qt.dtype); qt2[:R] = qt
        slot2 = torch.zeros((Rp, Sp), dtype=slot.dtype); slot2[:R, :S] = slot
        # re-index flat slot ids from R*S to Rp*Sp
        qc2 = torch.zeros((Qp,), dtype=qc.dtype); qc2[:Q] = (qc // S) * Sp + qc % S
        qm2 = torch.zeros((Qp, qm.shape[1]), dtype=qm.dtype); qm2[:Q] = (qm // S) * Sp + qm % S
        mm2 = torch.zeros((Qp, mm.shape[1]), dtype=mm.dtype); mm2[:Q] = mm; mm2[Q:, 0] = True
        with torch.no_grad():
            lo, ac = comp.forward_packed(*[x.to(DEV) for x in (ids2, seg2, pos2, qt2, slot2, qc2, qm2, mm2)])
        return lo[:Q].float().cpu().numpy(), torch.softmax(ac[:Q].float(), -1).cpu().numpy()
    t0 = time.perf_counter()
    out = run_cases_packed(agent, fn, cases, L=a.pack_len, K=a.kmax, group=a.group)
    print("packed cases done %.1fs" % (time.perf_counter() - t0))
    save(out, a.out)
    print("saved", a.out)


def cmd_bench(a):
    agent = load_agent(a.root)
    fwd, comp = build(a, agent)
    vocab = agent.model.encoder.config.vocab_size
    res = []
    for spec in a.shapes.split(","):
        n, L = (int(x) for x in spec.split("x"))
        K = a.kmax
        args = [t.to(DEV) for t in synthetic(n, L, K, vocab, fill=a.fill)]
        t0 = time.perf_counter()
        with torch.no_grad():
            lo, ac = comp(*args)
            lo.cpu()
        tc = time.perf_counter() - t0
        for _ in range(a.warmup):
            with torch.no_grad():
                comp(*args)[0].cpu()
        ts = []
        for _ in range(a.iters):
            t = time.perf_counter()
            with torch.no_grad():
                comp(*args)[0].cpu()
            ts.append(time.perf_counter() - t)
        ts = np.array(ts) * 1e3
        r = {"n": n, "L": L, "K": K, "attn": a.attn, "head_attn": a.head_attn or a.attn, "gelu": a.gelu, "dtype": a.dtype, "nki_min_len": a.nki_min_len, "granularity": a.granularity, "window_min_len": a.window_min_len, "softmax": a.softmax, "head_select": a.head_select, "softmax_min_len": a.softmax_min_len, "head_fp32": a.head_fp32, "resid_fp32": a.resid_fp32, "swa_kernel": a.swa_kernel,
             "lnc": os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"), "first_call_s": round(tc, 1),
             "p50_ms": round(float(np.median(ts)), 3), "p99_ms": round(float(np.percentile(ts, 99)), 3),
             "min_ms": round(float(ts.min()), 3), "qps": round(n / (np.median(ts) / 1e3), 1)}
        print(json.dumps(r), flush=True)
        res.append(r)
    if a.json:
        with open(a.json, "a") as f:
            for r in res:
                f.write(json.dumps(r) + "\n")


def cmd_fallback(a):
    import torch_neuronx
    agent = load_agent(a.root)
    fwd, comp = build(a, agent)
    vocab = agent.model.encoder.config.vocab_size
    args = [t.to(DEV) for t in synthetic(a.n, a.L, a.kmax, vocab, fill=a.L // 2)]
    expl = torch._dynamo.explain(fwd)(*args)
    print("graphs", expl.graph_count, "breaks", expl.graph_break_count, [str(r) for r in expl.break_reasons][:5])
    with torch.no_grad():
        comp(*args)[0].cpu()
    try:
        print("fallback ops:", torch_neuronx.get_fallback_ops())
    except Exception as e:
        print("get_fallback_ops unavailable:", e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["oob", "cases", "cases_packed", "bench", "fallback"])
    ap.add_argument("--pack-len", type=int, default=512)
    ap.add_argument("--root", required=True)
    ap.add_argument("--attn", default="explicit")
    ap.add_argument("--head-attn", default=None)
    ap.add_argument("--nki-min-len", type=int, default=0)
    ap.add_argument("--granularity", default="whole", choices=["whole", "layer"])
    ap.add_argument("--window-min-len", type=int, default=10 ** 9)
    ap.add_argument("--softmax", default="explicit", choices=["explicit", "explicit_bias"])
    ap.add_argument("--head-select", action="store_true")
    ap.add_argument("--window-impl", default="tiles", choices=["tiles", "gather"])
    ap.add_argument("--softmax-min-len", type=int, default=0)
    ap.add_argument("--row-cap", default="", help="e.g. 512:32")
    ap.add_argument("--head-fp32", action="store_true")
    ap.add_argument("--resid-fp32", action="store_true")
    ap.add_argument("--swa-kernel", action="store_true", help="sliding layers (L >= window-min-len): fused NKI band kernel")
    ap.add_argument("--gelu", default="stock")
    ap.add_argument("--dtype", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--group", type=int, default=1)
    ap.add_argument("--shapes", default="1x128,8x128,10x512,64x512")
    ap.add_argument("--kmax", type=int, default=16)
    ap.add_argument("--fill", type=int, default=None)
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--L", type=int, default=256)
    ap.add_argument("--json")
    a = ap.parse_args()
    {"oob": cmd_oob, "cases": cmd_cases, "cases_packed": cmd_cases_packed, "bench": cmd_bench,
     "fallback": cmd_fallback}[a.cmd](a)


if __name__ == "__main__":
    main()
