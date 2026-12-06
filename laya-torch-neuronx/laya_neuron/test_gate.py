"""Accuracy gate through the public NeuronAgent API on trn2.

    python -m laya_neuron.test_gate --root <laya ckpt> --gold refs/fp32.npz --floor refs/bf16_autocast.npz
    LAYA_CASES=harness/data/cases_long_sweep.json python -m laya_neuron.test_gate --root <laya ckpt> --max-len 8192 \
        --gold refs/long_fp32.npz --floor refs/long_bf16_autocast.npz
Also checks: empty state, single question, 20-option choice, consecutive calls across buckets.
Exit 0 = PASS.
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from harness.validate import compare, load, load_cases, run_cases  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--gold", required=True)
    ap.add_argument("--floor", required=True)
    ap.add_argument("--out", default="refs/neuron_gate.npz")
    ap.add_argument("--max-len", type=int, default=None, help="e.g. 8192 for the long-context set")
    a = ap.parse_args()
    from laya_neuron import NeuronAgent
    na = NeuronAgent(a.root, max_len=a.max_len)
    if a.max_len:
        os.environ["LAYA_MAX_LEN"] = str(a.max_len)  # the harness encodes cases at the same max_len
    cases = load_cases()
    out = run_cases(na.agent, na.runner.forward_batch, cases)
    from harness.validate import save
    save(out, a.out)
    res = compare(load(a.gold), load(a.floor), load(a.out), cases)
    print(json.dumps({"R": res["R"], "target_vs_fp32": res["target_vs_fp32"], "checks": res["checks"]}, indent=1))
    ok = res["PASS"]
    # edge cases through the public API
    q1 = {"churn": {"type": "noul", "instructions": "Does the user threaten to cancel?"}}
    q20 = {"intent": {"type": "choice", "instructions": "Which section?",
                      "criteria": {"s%d" % i: "section number %d" % i for i in range(20)}}}
    for state, qs, name in (("", q1, "empty state"), ("We will cancel today.", q1, "single question"),
                            ("Sports news: the team won.", q20, "20-option choice"),
                            ("x " * 2000, {**q1, **q20}, "max-length state, mixed")):
        r = na.predict(state, qs)
        vals = [v for ans in r["answers"].values() for v in
                (ans.get("probabilities", {}).values() if "probabilities" in ans else [ans["noul"]])]
        good = all(np.isfinite(vals)) and len(r["answers"]) == len(qs)
        print("edge:", name, "OK" if good else "FAIL", json.dumps(r["answers"])[:160])
        ok = ok and good
    print("NEURON GATE", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
