"""Neuron readiness check for a Keras / TF recommender, runnable on any CPU host (no Neuron device).

Given a model factory (python file exposing build_model() -> keras.Model, and sample_batch(batch) -> (x, y)),
it reports every known Trainium blocker in order, with the fix:

  1. Keras version / backend portability  (tf.keras 2.x models must move to Keras 3)
  2. TF-only layers and ops in the model  (StringLookup, Hashing, feature columns, ragged/sparse inputs, ...)
  3. Graph lowering under the JAX backend (KERAS_BACKEND=jax) -> StableHLO of a full train step
  4. Op scan of that StableHLO against known Neuron rejections (top_k, sort, f64, dynamic shapes, int64 math, ...)
  5. neuronx-cc compile of the train step for trn2 (real verdict; ~2-3 min per graph)
  6. Embedding-table inventory (sizes, vocab, which update path applies)

Usage:
  KERAS_BACKEND=jax python check_model.py --factory my_model.py [--batch 4096] [--compile] [--out report_dir]
The factory runs under KERAS_BACKEND=jax. For a TF-only model (cannot import under JAX), use --tf to run steps
1-2 + the TF-export route (tf.function jit_compile -> HLO -> StableHLO -> neuronx-cc).
"""
import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--factory", required=True)
ap.add_argument("--batch", type=int, default=4096)
ap.add_argument("--compile", action="store_true", help="run neuronx-cc (needs neuronx-cc on PATH)")
ap.add_argument("--tf", action="store_true", help="model is TF/tf.keras only: use the TF export route")
ap.add_argument("--target", default="trn2")
ap.add_argument("--out", default="readiness")
a = ap.parse_args()
a.out = os.path.abspath(a.out)
os.makedirs(a.out, exist_ok=True)
if not a.tf:
    os.environ.setdefault("KERAS_BACKEND", "jax")

findings = []


def add(level, area, msg, fix=""):
    findings.append({"level": level, "area": area, "msg": msg, "fix": fix})
    print(f"[{level}] {area}: {msg}" + (f"\n        fix: {fix}" if fix else ""), flush=True)


spec = importlib.util.spec_from_file_location("factory", a.factory)
fac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fac)
import keras  # noqa: E402

add("INFO", "env", f"keras {keras.__version__}, backend {keras.backend.backend()}")
if int(keras.__version__.split(".")[0]) < 3:
    add("BLOCK", "keras", "Keras 2 (tf.keras) model", "port to Keras 3 (keras.ops only); see README migration table")

model = fac.build_model()
x, y = fac.sample_batch(a.batch)

# ---- 2. layer scan
TF_ONLY = {"StringLookup": "move to the tf.data host pipeline; feed int32 ids",
           "IntegerLookup": "move to the host pipeline (or precompute ids)",
           "Hashing": "hash on the host; feed int32 ids",
           "TextVectorization": "host pipeline",
           "CategoryEncoding": "host pipeline, or one-hot in-graph with a static depth",
           "Discretization": "host pipeline (bucketize before the device)",
           "DenseFeatures": "feature columns are TF-only; replace with explicit Embedding/concat",
           "Normalization": "OK if adapted; otherwise normalize on host"}
emb_tables = []


def walk(layer, depth=0):
    yield layer
    for sub in getattr(layer, "_layers", []) or []:
        yield from walk(sub, depth + 1)


seen = set()
for l in walk(model):
    if id(l) in seen:
        continue
    seen.add(id(l))
    cls = type(l).__name__
    if cls in TF_ONLY:
        add("BLOCK" if cls not in ("Normalization",) else "WARN", "layer", f"{l.name}: {cls}", TF_ONLY[cls])
    if cls == "Embedding" or "embed" in cls.lower():
        for w in l.weights:
            if len(w.shape) == 2:
                emb_tables.append({"layer": l.name, "cls": cls, "rows": int(w.shape[0]), "dim": int(w.shape[1]),
                                   "MB": round(int(w.shape[0]) * int(w.shape[1]) * 4 / 1e6, 1)})
    if getattr(l, "sparse", False) or getattr(l, "ragged", False):
        add("BLOCK", "input", f"{l.name}: sparse/ragged tensors", "pad to fixed hotness + weight mask")

# ---- inputs
for k, v in (x.items() if isinstance(x, dict) else enumerate([x] if not isinstance(x, (list, tuple)) else x)):
    dt = str(getattr(v, "dtype", type(v)))
    if "int64" in dt:
        add("WARN", "input", f"{k}: int64", "use int32 ids (PyTorch Native computes int64 on 32 bits)")
    if "string" in dt or "object" in dt or "<U" in dt:
        add("BLOCK", "input", f"{k}: string input", "map strings to ids on the host")
    if "float64" in dt:
        add("WARN", "input", f"{k}: float64", "cast to float32 (f64 computes as f32 on device)")
total_mb = sum(t["MB"] for t in emb_tables)
add("INFO", "embeddings", f"{len(emb_tables)} tables, {total_mb:.0f} MB fp32: "
    + ", ".join(f"{t['layer']}[{t['rows']}x{t['dim']}]" for t in emb_tables[:12]) + (" ..." if len(emb_tables) > 12 else ""),
    "use src/recsys train.py fused-table dedup + row-wise Adagrad path; dense Adam on big tables costs ~92% of the step")
nparams = int(sum(int(__import__("numpy").prod(w.shape)) for w in model.weights))
add("INFO", "size", f"{nparams:,} params, {nparams * 4 / 1e6:.0f} MB fp32; fits one trn2 core (24 GB at LNC=2)"
    if nparams * 4 * 4 < 20e9 else f"{nparams:,} params: weights+Adam exceed one core; needs table sharding")

if a.tf:
    # TF route: export the TF train step (fwd+bwd+Adam) as HLO, convert to StableHLO with jaxlib, then scan/compile
    import tensorflow as tf
    loss_obj = getattr(fac, "tf_loss", None) or keras.losses.BinaryCrossentropy(from_logits=True)
    topt = keras.optimizers.Adam(1e-3)
    topt.build(model.trainable_variables)
    tx = {k: tf.constant(v) for k, v in x.items()} if isinstance(x, dict) else tf.constant(x)

    @tf.function(jit_compile=True)
    def tstep(xx, yy):
        with tf.GradientTape() as tape:
            l = loss_obj(yy, model(xx, training=True))
        g = tape.gradient(l, model.trainable_variables)
        topt.apply_gradients(zip(g, model.trainable_variables))
        return l
    try:
        pb = tstep.experimental_get_compiler_ir(tx, tf.constant(y))(stage="hlo_serialized")
        open(os.path.join(a.out, "train_step.hlo.pb"), "wb").write(pb)
        add("OK", "tf-export", f"TF train step exported as HLO ({len(pb) // 1024} KB)",
            "TF's .hlo.pb (64-bit ids) crashes neuronx-cc; it is converted to StableHLO next")
    except Exception as e:  # noqa: BLE001
        add("BLOCK", "tf-export", f"tf.function(jit_compile=True) failed: {str(e).splitlines()[0][:300]}",
            "an op has no XLA kernel; move it to the host pipeline")
        json.dump(findings, open(os.path.join(a.out, "findings.json"), "w"), indent=1)
        sys.exit(1)
    try:
        from jax._src.lib import _jax
        from jax._src.interpreters import mlir as jm
        from jax._src.lib.mlir import ir
        with jm.make_ir_context():
            txt = str(ir.Module.parse(_jax.mlir.hlo_to_stablehlo(pb)))
    except ImportError:
        add("WARN", "tf-export", "jax not installed in this venv; cannot convert to StableHLO",
            "pip install jax==0.11.2 (CPU) next to tensorflow")
        json.dump(findings, open(os.path.join(a.out, "findings.json"), "w"), indent=1)
        sys.exit(0)
    ncopy = txt.count("mhlo.copy")
    if ncopy:
        add("INFO", "tf-export", f"{ncopy} mhlo.copy ops (fine for the neuronx-cc CLI; strip them before loading through jax_neuronx PJRT)",
            "scripts/strip_mhlo_copy.py")
    mlir = os.path.join(a.out, "train_step.mlir")
    open(mlir, "w").write(txt)

# ---- 3. lower a full train step under JAX
def lower_jax():
    import jax
    import jax.numpy as jnp
    import optax

    loss_fn = getattr(fac, "loss_fn", None) or (lambda lo, yy: jnp.mean(optax.sigmoid_binary_cross_entropy(lo, yy)))
    tv = [v.value for v in model.trainable_variables]
    ntv = [v.value for v in model.non_trainable_variables]
    opt = optax.adam(1e-3)
    os_ = opt.init(tv)

    def step(tv, ntv, os_, x, y):
        def lf(tv):
            out, ntv2 = model.stateless_call(tv, ntv, x, training=True)
            return loss_fn(out, y), ntv2
        (l, ntv2), g = jax.value_and_grad(lf, has_aux=True)(tv)
        u, os_ = opt.update(g, os_, tv)
        return optax.apply_updates(tv, u), ntv2, os_, l

    try:
        t0 = time.time()
        t = jax.jit(step).lower(tv, ntv, os_, x, y).as_text()
        add("OK", "lowering", f"full train step lowered to StableHLO ({len(t) // 1024} KB, {time.time() - t0:.1f}s)")
        return t
    except Exception as e:  # noqa: BLE001
        add("BLOCK", "lowering", f"JAX lowering failed: {str(e).splitlines()[0][:300]}",
            "find the TF-only op in the traceback; replace with keras.ops")
        json.dump(findings, open(os.path.join(a.out, "findings.json"), "w"), indent=1)
        sys.exit(1)


def strip_sdy(t):
    """jax>=0.8 emits Shardy (sdy.*) sharding attrs; neuronx-cc CLI cannot parse them (NCC_EMOD021). Single-device
    graphs carry only an empty mesh, so dropping them is lossless. (jax_neuronx PJRT handles them itself.)"""
    t = re.sub(r"\n\s*sdy\.mesh @[^\n]*", "", t)
    t = re.sub(r"sdy\.sharding = #sdy\.sharding<@[a-z_]+, \[[^\]]*\]>(, )?", "", t)
    t = re.sub(r" \{\}(?=[,)])", "", t)
    return t.replace("{, ", "{")


if not a.tf:
    txt = strip_sdy(lower_jax())
    mlir = os.path.join(a.out, "train_step.mlir")
    open(mlir, "w").write(txt)

# ---- 4. op scan
ops = {}
for m in re.finditer(r"\b(stablehlo|chlo|mhlo)\.([a-z_]+)", txt):
    ops[m.group(0)] = ops.get(m.group(0), 0) + 1
json.dump(ops, open(os.path.join(a.out, "ops.json"), "w"), indent=1, sort_keys=True)
RULES = [
    (r"chlo\.top_k", "BLOCK", "top_k (NCC_EVRF001)", "use recsys.model.topk_mask (rank form, exact)"),
    (r"stablehlo\.sort", "BLOCK", "sort/argsort (NCC_EVRF029 on trn2)", "avoid in-graph sort; rank form or host"),
    (r"tensor<[^>]*\?", "BLOCK", "dynamic shape", "fix batch size and hotness; pad"),
    (r"\bf64\b", "WARN", "float64 in graph", "cast to float32"),
    (r"custom_call @(?!AwsNeuron)", "WARN", "foreign custom_call", "replace with keras.ops"),
    (r"stablehlo\.(while|case)", "INFO", "control flow (while/case)", "usually fine; unroll small loops for perf"),
]
for pat, lvl, what, fix in RULES:
    n = len(re.findall(pat, txt))
    if n:
        add(lvl, "ops", f"{what}: {n} occurrence(s)", fix)
nsc = ops.get("stablehlo.scatter", 0)
if nsc:
    add("PERF", "ops", f"{nsc} scatter op(s) (embedding backward); duplicate-index scatter is ~0.4 us/row on trn2",
        "train with src/recsys/train.py dedup path")
if "i64" in txt:
    add("INFO", "ops", f"int64 tensors appear {txt.count('i64')} times (usually iota/indices)",
        "fine on JAX path; on PyTorch Native keep ids int32")

# ---- 5. compile
if a.compile:
    cc = shutil.which("neuronx-cc")
    if not cc:
        add("WARN", "compile", "neuronx-cc not on PATH; skipped", "pip install neuronx-cc==2.29.* islpy==2026.1")
    else:
        t0 = time.time()
        r = subprocess.run([cc, "compile", mlir, "--framework", "XLA", "--target", a.target, "--lnc", "2",
                            "--output", os.path.join(a.out, "train_step.neff"),
                            "--logfile", os.path.join(a.out, "cc.log")], capture_output=True, text=True, cwd=a.out)
        codes = sorted(set(re.findall(r"NCC_[A-Z0-9]+", r.stdout + r.stderr)))
        if r.returncode == 0:
            add("OK", "compile", f"neuronx-cc PASS for {a.target} in {time.time() - t0:.0f}s")
        else:
            msg = [l for l in (r.stdout + r.stderr).splitlines() if "NCC_" in l or "Check failed" in l][:2]
            add("BLOCK", "compile", f"neuronx-cc FAIL rc={r.returncode} {codes} " + " | ".join(m[-250:] for m in msg),
                "read the NCC_ code in cc.log (out dir)")

blocks = sum(f["level"] == "BLOCK" for f in findings)
print(f"\nSUMMARY: {blocks} blocker(s), {sum(f['level'] == 'WARN' for f in findings)} warning(s). Report: {a.out}/")
json.dump(findings, open(os.path.join(a.out, "findings.json"), "w"), indent=1)
sys.exit(1 if blocks else 0)
