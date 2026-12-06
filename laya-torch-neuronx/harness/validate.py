"""Laya validation harness: CPU references, and the three-way accuracy gate for a device run.

    python harness/validate.py ref   --root <ckpt> --out refs/fp32.npz --mode fp32       # HF reference
    python harness/validate.py ref   --root <ckpt> --out refs/bf16.npz --mode bf16_autocast
    python harness/validate.py cmp   --gold refs/fp32.npz --floor refs/bf16.npz --target <target.npz>
    python harness/validate.py self  --gold refs/fp32.npz                                # sanity checks

A target run produces the same npz via `run_cases(agent, forward_fn, cases)` (see run_neuron.py), where
forward_fn(collated_batch) -> (raw option logits [N, kmax] numpy, act probs [N, 3] numpy).

Metrics (float64):
  - per question: probabilities after laya's temperature (what users read); argmax
  - three-way: err(target, fp32) vs err(bf16, fp32) for mean |dp| and max |dp|  (R = target/floor)
  - task: accuracy, ECE (answer_confidence, 15 bins), Brier, SST-5 score MAE on labeled cases
Gate (PASS): mean|dp| R <= 2.0 and max|dp| <= max(2 x floor max, 0.02); argmax disagreements vs fp32 <= floor
disagreements + 1; task accuracy within 1 case-per-100 of fp32 and |dECE| <= 0.01.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CASES = os.environ.get("LAYA_CASES", os.path.join(HERE, "data", "cases.json"))


def load_cases(path=CASES):
    with open(path) as f:
        return json.load(f)["cases"]


def load_agent(root, device="cpu"):
    os.environ.setdefault("USE_TF", "0")
    import laya
    return laya.load(root, device=device, vegaml=False)


def encode_case(agent, case):
    ml = int(os.environ.get("LAYA_MAX_LEN", "0"))
    if ml:
        agent.cfg["max_len"] = ml
    from laya.common import collate_items
    qs = case["questions"]
    ids = list(qs.keys())
    for qid in ids:
        agent._check_question(qid, qs[qid])
    internal = {qid: agent._to_internal(qs[qid]) for qid in ids}
    items = agent._encode_state(case["state"], ids, internal)
    return ids, internal, items, collate_items([items], agent.tok.pad_token_id)


def run_cases_packed(agent, packed_fn, cases, L=512, K=16, group=32):
    """Accuracy run through a packed forward: questions of `group` consecutive cases are packed into rows of L.
    packed_fn(tensors) -> (logits [Q,K] np, act probs [Q,3] np) in input order."""
    from laya_neuron.runtime import pack_sequences
    out = {"case_ids": [], "qids": [], "logits": [], "act": [], "probs": [], "answer": [], "conf": []}
    t_fwd = 0.0
    for g in range(0, len(cases), group):
        enc = [encode_case(agent, c) for c in cases[g:g + group]]
        seqs = []
        for ids, internal, items, b in enc:
            for j, it in enumerate(items):
                seqs.append({"ids": list(it["ids"]), "markers": list(it["markers"]), "qtype": int(b["qtype"][j])})
        kneed = max(len(sq["markers"]) for sq in seqs)
        Kb = K if kneed <= K else 128  # same option buckets as the per-call path (16 / 128)
        t, rows = pack_sequences(seqs, L, K=Kb)
        t0 = time.perf_counter()
        logits, act = packed_fn(t)
        t_fwd += time.perf_counter() - t0
        row = 0
        for c, (ids, internal, its, _) in zip(cases[g:g + group], enc):
            ans = agent._decode_answers(logits, act, its, ids, internal, row)
            for j, qid in enumerate(ids):
                k = len(its[j]["markers"])
                a = ans[qid]
                probs = list(a["probabilities"].values()) if "probabilities" in a else [1 - a["noul"], a["noul"]]
                out["case_ids"].append(c["id"]); out["qids"].append(qid)
                out["logits"].append(np.asarray(logits[row + j, :k], dtype=np.float64))
                out["act"].append(np.asarray(act[row + j], dtype=np.float64))
                out["probs"].append(np.asarray(probs, dtype=np.float64))
                out["answer"].append(a.get("choice", a.get("score", a.get("noul"))))
                out["conf"].append(float(a.get("answer_confidence", max(probs))))
            row += len(ids)
    out["fwd_s"] = t_fwd
    return out


def run_cases(agent, forward_fn, cases, group=1):
    """Run every case; `group` cases are concatenated into one forward (rows = sum of questions)."""
    from laya.common import collate_items
    out = {"case_ids": [], "qids": [], "logits": [], "act": [], "probs": [], "answer": [], "conf": []}
    t_fwd = 0.0
    for g in range(0, len(cases), group):
        enc = [encode_case(agent, c) for c in cases[g:g + group]]
        items = [it for e in enc for it in e[2]]
        b = collate_items([items], agent.tok.pad_token_id)
        t0 = time.perf_counter()
        logits, act = forward_fn(b)
        t_fwd += time.perf_counter() - t0
        row = 0
        for c, (ids, internal, its, _) in zip(cases[g:g + group], enc):
            ans = agent._decode_answers(logits, act, its, ids, internal, row)
            for j, qid in enumerate(ids):
                k = len(its[j]["markers"])
                a = ans[qid]
                probs = list(a["probabilities"].values()) if "probabilities" in a else [1 - a["noul"], a["noul"]]
                out["case_ids"].append(c["id"])
                out["qids"].append(qid)
                out["logits"].append(np.asarray(logits[row + j, :k], dtype=np.float64))
                out["act"].append(np.asarray(act[row + j], dtype=np.float64))
                out["probs"].append(np.asarray(probs, dtype=np.float64))
                out["answer"].append(a.get("choice", a.get("score", a.get("noul"))))
                out["conf"].append(float(a.get("answer_confidence", max(probs))))
            row += len(ids)
    out["fwd_s"] = t_fwd
    return out


def save(out, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    obj = {k: np.array(v, dtype=object) for k, v in out.items() if k != "fwd_s"}
    obj["fwd_s"] = np.array(out.get("fwd_s", 0.0))
    np.savez_compressed(path, **obj)


def load(path):
    z = np.load(path, allow_pickle=True)
    return {k: (z[k].tolist() if z[k].dtype == object else z[k]) for k in z.files}


# ----------------------------------------------------------------------------------------- reference
def stock_forward(agent, mode):
    import torch
    import laya.common as lc
    m = agent.model
    if mode == "bf16_weights":
        m = m.to(torch.bfloat16)
    # gold uses the stock HF ModernBERT path, not laya's CPU-only window/head shortcuts
    lc._can_use_cpu_windows = lambda *a, **k: False
    lc._can_use_cpu_head = lambda *a, **k: False

    @torch.no_grad()
    def fwd(b):
        args = [b[k] for k in ("input_ids", "attention_mask", "marker_pos", "marker_mask", "qtype")]
        if mode == "bf16_autocast":
            with torch.autocast("cpu", dtype=torch.bfloat16):
                lo, ac = m(*args)
        else:
            lo, ac = m(*args)
        return lo.float().numpy(), torch.softmax(ac.float(), -1).numpy()
    return fwd


# ----------------------------------------------------------------------------------------- compare
def _labels(cases):
    lab = {}
    for c in cases:
        for qid, v in (c.get("label") or {}).items():
            lab[(c["id"], qid)] = (c["set"], v)
    return lab


def ece(conf, correct, bins=15):
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return e


def task_metrics(r, cases):
    lab = _labels(cases)
    per = {}
    for cid, qid, ans, conf in zip(r["case_ids"], r["qids"], r["answer"], r["conf"]):
        if (cid, qid) not in lab:
            continue
        s, v = lab[(cid, qid)]
        d = per.setdefault(s, {"correct": [], "conf": [], "mae": []})
        if isinstance(v, bool):
            ok = (ans >= 0.5) == v
        elif s == "sst5":
            d["mae"].append(abs(float(ans) - v))
            ok = round(float(ans)) == v
        else:
            ok = ans == v
        d["correct"].append(bool(ok))
        d["conf"].append(conf)
    res = {}
    for s, d in per.items():
        c = np.asarray(d["correct"], float)
        res[s] = {"n": len(c), "acc": float(c.mean()), "ece": float(ece(d["conf"], c)),
                  "brier": float(np.mean((np.asarray(d["conf"]) - c) ** 2))}
        if d["mae"]:
            res[s]["mae"] = float(np.mean(d["mae"]))
    return res


def diff(a, b):
    assert a["case_ids"] == b["case_ids"] and a["qids"] == b["qids"], "case/question order differs"
    dp = [np.abs(np.asarray(x) - np.asarray(y)) for x, y in zip(a["probs"], b["probs"])]
    dl = [np.abs(np.asarray(x) - np.asarray(y)) for x, y in zip(a["logits"], b["logits"])]
    arg = sum(int(np.argmax(x) != np.argmax(y)) for x, y in zip(a["probs"], b["probs"]))
    return {"mean_dp": float(np.mean([d.mean() for d in dp])), "max_dp": float(max(d.max() for d in dp)),
            "mean_dlogit": float(np.mean([d.mean() for d in dl])), "max_dlogit": float(max(d.max() for d in dl)),
            "argmax_diff": arg, "n": len(dp)}


def compare(gold, floor, target, cases):
    f, t = diff(floor, gold), diff(target, gold)
    R = t["mean_dp"] / max(f["mean_dp"], 1e-12)
    tg, tt = task_metrics(gold, cases), task_metrics(target, cases)
    checks = {
        "R_mean_dp<=2": R <= 2.0,
        "max_dp": t["max_dp"] <= max(2 * f["max_dp"], 0.02),
        "argmax": t["argmax_diff"] <= f["argmax_diff"] + 1,
    }
    for s in tg:
        checks["acc_%s" % s] = abs(tt[s]["acc"] - tg[s]["acc"]) <= max(0.01, 1.0 / tg[s]["n"]) + 1e-9
        checks["ece_%s" % s] = abs(tt[s]["ece"] - tg[s]["ece"]) <= 0.01
    return {"floor_vs_fp32": f, "target_vs_fp32": t, "R": R, "task_fp32": tg, "task_target": tt,
            "task_floor": task_metrics(floor, cases), "checks": checks, "PASS": all(checks.values())}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("ref")
    r.add_argument("--root", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--mode", choices=["fp32", "bf16_autocast", "bf16_weights"], default="fp32")
    r.add_argument("--limit", type=int, default=0)
    c = sub.add_parser("cmp")
    c.add_argument("--gold", required=True)
    c.add_argument("--floor", required=True)
    c.add_argument("--target", required=True)
    c.add_argument("--json")
    s = sub.add_parser("self")
    s.add_argument("--gold", required=True)
    s.add_argument("--repeat")
    a = ap.parse_args()
    cases = load_cases()
    if a.cmd == "ref":
        cases = cases[:a.limit] if a.limit else cases
        agent = load_agent(a.root)
        out = run_cases(agent, stock_forward(agent, a.mode), cases)
        save(out, a.out)
        print("saved", a.out, len(out["qids"]), "questions, fwd %.1fs" % out["fwd_s"])
    elif a.cmd == "cmp":
        res = compare(load(a.gold), load(a.floor), load(a.target), cases)
        print(json.dumps(res, indent=1))
        if a.json:
            with open(a.json, "w") as f:
                json.dump(res, f, indent=1)
        sys.exit(0 if res["PASS"] else 1)
    elif a.cmd == "self":
        g = load(a.gold)
        d = diff(g, g)
        assert d["mean_dp"] == 0 and d["max_dp"] == 0 and d["argmax_diff"] == 0, d
        print("identical-tensor check OK", d)
        if a.repeat:
            print("run-to-run noise:", diff(load(a.repeat), g))


if __name__ == "__main__":
    main()
