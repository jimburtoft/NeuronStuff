#!/usr/bin/env python3
"""Emit a small test model as StableHLO and compile it to a NEFF with neuronx-cc.

The model is a chain of `layers` matmuls (`x = tanh(x @ W_i)`), with every weight a GRAPH
INPUT rather than a constant baked into the NEFF. Weights-as-inputs is what makes the examples
possible: the NEFF is a small program, and the weights are ordinary device tensors that can be
placed in any HBM bank, copied between banks, or swapped per request.

Input naming: the compiler names inputs `input0`, `input1`, ... by signature position.
`input0` is the activation `[rows, dim]`; `input1..inputN` are the weights `[dim, dim]`.

No Neuron device is needed to compile. Examples:

    python3 scripts/make_neff.py --out neffs/small.neff                              # 32 x 1024^2 bf16 = 64 MiB
    python3 scripts/make_neff.py --out neffs/large.neff  --layers 96 --dim 2048     # 768 MiB
    python3 scripts/make_neff.py --out neffs/small.neff  --skew                      # + one large tensor
"""
import argparse
import os
import subprocess
import sys
import tempfile


def mlir(layers: int, dim: int, rows: int, skew: bool) -> str:
    t = lambda *s: "tensor<" + "x".join(map(str, s)) + "xbf16>"
    params = [f"%x: {t(rows, dim)}"]
    body = []
    cur = "%x"
    n = 0
    for i in range(layers):
        params.append(f"%w{i}: {t(dim, dim)}")
        n += 1
        body.append(f"    %m{i} = stablehlo.dot_general {cur}, %w{i}, contracting_dims = [1] x [0] : "
                    f"({t(rows, dim)}, {t(dim, dim)}) -> {t(rows, dim)}")
        body.append(f"    %h{i} = stablehlo.tanh %m{i} : {t(rows, dim)}")
        cur = f"%h{i}"
    if skew:
        # One embedding-sized tensor (8x a layer) so the weight set is not uniform, as in real
        # models. Kept live by a matmul against its first `dim` rows' worth of columns.
        wide = dim * 8
        params.append(f"%emb: {t(dim, wide)}")
        body.append(f"    %e = stablehlo.dot_general {cur}, %emb, contracting_dims = [1] x [0] : "
                    f"({t(rows, dim)}, {t(dim, wide)}) -> {t(rows, wide)}")
        body.append(f"    %es = stablehlo.slice %e [0:{rows}, 0:{dim}] : ({t(rows, wide)}) -> {t(rows, dim)}")
        body.append(f"    %eo = stablehlo.add {cur}, %es : {t(rows, dim)}")
        cur = "%eo"
    return ("module {\n"
            f"  func.func @main({', '.join(params)}) -> {t(rows, dim)} {{\n"
            + "\n".join(body)
            + f"\n    return {cur} : {t(rows, dim)}\n  }}\n}}\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="output .neff path")
    ap.add_argument("--layers", type=int, default=32)
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--rows", type=int, default=128)
    ap.add_argument("--skew", action="store_true", help="add one 8x-wide tensor (non-uniform sizes)")
    ap.add_argument("--lnc", type=int, default=1,
                    help="compile LNC (default 1: an LNC=1 NEFF loads under both LNC=1 and LNC=2)")
    ap.add_argument("--keep-mlir", action="store_true")
    a = ap.parse_args()

    text = mlir(a.layers, a.dim, a.rows, a.skew)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    src = a.out[:-5] + ".mlir" if a.out.endswith(".neff") else a.out + ".mlir"
    with open(src, "w") as f:
        f.write(text)
    wbytes = a.layers * a.dim * a.dim * 2 + (a.dim * a.dim * 8 * 2 if a.skew else 0)
    print(f"{src}: {a.layers + (1 if a.skew else 0)} weight inputs, {wbytes / 2**20:.1f} MiB of bf16 weights")

    with tempfile.TemporaryDirectory() as wd:
        cmd = ["neuronx-cc", "compile", "--target=trn2", "--framework=XLA", os.path.abspath(src),
               "-o", os.path.abspath(a.out), f"--logical-nc-config={a.lnc}"]
        print(" ".join(cmd))
        r = subprocess.run(cmd, cwd=wd)
    if not a.keep_mlir:
        os.remove(src)
    if r.returncode != 0:
        print("neuronx-cc failed", file=sys.stderr)
        return r.returncode
    print(f"wrote {a.out} ({os.path.getsize(a.out)} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
