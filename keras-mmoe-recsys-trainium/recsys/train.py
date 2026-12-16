"""Train a spec-driven recommender on Trainium (JAX backend), with the fast embedding path.

Embedding update ("dedup" path, the default):
  host:   per global batch -> fused ids, np.unique, per-shard sort permutation + segment bounds over the GLOBAL unique set
  device: gather rows -> tower fwd/bwd -> per-shard cumsum segment-reduce into [UP, D] -> psum across cores ->
          row-wise Adagrad on the UP unique rows with unique-index scatters (identical on every core)
Dense (tower) params: Adam, gradients psum'd across cores. Tables/optimizer state are replicated per core.
Workarounds baked in: no donation of buffers that receive a scatter-add (on Neuron a donated scatter operand comes
back zeroed), sort-free rank top-k (Neuron rejects top_k / sort), optax's numerically stable BCE.

Usage:
  python train.py --data ~/data/criteo_x1 --batch 4096 --dp 1 --epochs 1 --eval-every 2000 --out runs/x
  python train.py ... --max-steps 500 --platform cpu       # CPU reference run with identical math
"""
import argparse
import json
import os
import sys
import threading
import queue
import time

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=4096, help="GLOBAL batch")
ap.add_argument("--dp", type=int, default=1)
ap.add_argument("--epochs", type=float, default=1.0)
ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--lr", type=float, default=1e-3, help="Adam lr (tower)")
ap.add_argument("--emb-lr", type=float, default=0.05, help="row-wise Adagrad lr (embeddings)")
ap.add_argument("--emb-l2", type=float, default=0.0)
ap.add_argument("--emb-dim", type=int, default=16)
ap.add_argument("--moe", default="soft")
ap.add_argument("--n-experts", type=int, default=8)
ap.add_argument("--cfg", default="", help="JSON overriding model config")
ap.add_argument("--eval-every", type=int, default=0)
ap.add_argument("--eval-rows", type=int, default=0, help="0 = full valid split")
ap.add_argument("--eval-split", default="valid")
ap.add_argument("--log-every", type=int, default=100)
ap.add_argument("--prefetch", type=int, default=8)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-shuffle", action="store_true")
ap.add_argument("--platform", default="")
ap.add_argument("--save", action="store_true")
ap.add_argument("--up-cap", type=int, default=-1,
                help="static unique-row slots per step. -1 = auto (1.5x max over 64 sampled batches, /4096); "
                     "0 = worst case B*fields. Overflow rows (beyond the cap) get no update that step (logged).")
ap.add_argument("--lower-only", default="", help="write the train step StableHLO to this path and exit")
ap.add_argument("--pad-id", type=int, default=-1,
                help="raw id that marks an empty multi-hot slot (weight 0). -1 = none")
a = ap.parse_args()

os.environ.setdefault("KERAS_BACKEND", "jax")
if a.platform:
    os.environ["JAX_PLATFORMS"] = a.platform
if a.platform == "cpu" and a.dp > 1:
    os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + f" --xla_force_host_platform_device_count={a.dp}"

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import optax  # noqa: E402
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P  # noqa: E402

try:
    from jax import shard_map  # jax >= 0.8
except ImportError:  # pragma: no cover
    from jax.experimental.shard_map import shard_map

sys.path.insert(0, os.path.dirname(__file__))
from model import DEFAULT_CFG, Tower  # noqa: E402

os.makedirs(a.out, exist_ok=True)
LOG = open(os.path.join(a.out, "log.jsonl"), "a")


def log(**kw):
    kw["t"] = time.time()
    LOG.write(json.dumps(kw) + "\n")
    LOG.flush()
    print(json.dumps(kw), flush=True)


# ---------------------------------------------------------------- data
spec = json.load(open(os.path.join(a.data, "spec.json")))
HOT = [f["hotness"] for f in spec["categorical"]]
FT = int(sum(HOT))
if spec.get("id_space", "global") == "global":
    V = int(spec["total_vocab"])
    LO = np.zeros(FT, np.int64)
    HI = np.full(FT, V - 1, np.int64)
else:  # per-field ids -> fuse with offsets
    vocabs = [f["max_id"] + 1 for f in spec["categorical"]]
    offs = np.cumsum([0] + vocabs[:-1])
    LO = np.repeat(offs, HOT)
    HI = np.repeat(offs + np.array(vocabs) - 1, HOT)
    V = int(sum(vocabs))
B, DP = a.batch, a.dp
assert B % DP == 0
BL = B // DP
N_LOCAL = BL * FT
D = a.emb_dim
T = spec["n_tasks"]


def load(split):
    d = {k: np.load(os.path.join(a.data, f"{split}_{k}.npy"), mmap_mode="r") for k in ("dense", "cat", "label")}
    return {k: np.ascontiguousarray(v) for k, v in d.items()}


def fuse(cat):
    """[n, FT] raw ids -> fused global ids, clipped into each field's own range (out-of-range ids read garbage)."""
    if spec.get("id_space", "global") == "global":
        return np.clip(cat, 0, V - 1).astype(np.int64)
    return np.clip(cat.astype(np.int64) + LO, LO, HI)


def size_up(cat):
    if a.up_cap == 0:
        return B * FT
    if a.up_cap > 0:
        return a.up_cap
    r = np.random.default_rng(1)
    n = len(cat)
    mx = max(len(np.unique(fuse(cat[np.sort(r.choice(n, B, replace=False))]))) for _ in range(64))
    return int(min(B * FT, np.ceil(1.5 * mx / 4096) * 4096))


UP = VTOT = PAD_IDX = None
OVERFLOW = [0, 0]


def prep(cat, dense, label):
    """Host work for one global batch: everything the device step needs, all static shapes."""
    wts = (cat != a.pad_id).astype(np.float32) if a.pad_id >= 0 else np.ones(cat.shape, np.float32)
    fid = fuse(cat)                                   # [B, FT]
    uniq, inv = np.unique(fid.reshape(-1), return_inverse=True)
    U = len(uniq)
    if U > UP:   # rows in slots >= UP are not referenced by st/en -> no update this step
        OVERFLOW[0] += 1
        OVERFLOW[1] += U - UP
        uniq = uniq[:UP]
    uq = np.concatenate([uniq, PAD_IDX[:UP - len(uniq)]]).astype(np.int32)
    inv = inv.reshape(DP, N_LOCAL)
    perm, st, en = [], [], []
    slots = np.arange(UP)
    for s in range(DP):
        o = np.argsort(inv[s], kind="stable")
        ss = inv[s][o]
        perm.append(o)
        st.append(np.searchsorted(ss, slots, "left"))
        en.append(np.searchsorted(ss, slots, "right") - 1)
    return {"fid": fid.reshape(DP, BL, FT).astype(np.int32), "w": wts.reshape(DP, BL, FT), "dense": dense.reshape(DP, BL, -1),
            "label": label.reshape(DP, BL, -1), "perm": np.stack(perm).astype(np.int32),
            "st": np.stack(st).astype(np.int32), "en": np.stack(en).astype(np.int32), "uq": uq, "U": U}


class Loader:
    """Background prefetch: a few threads run prep() (numpy sort/unique release the GIL)."""

    def __init__(self, data, steps, rng):
        self.d, self.steps = data, steps
        n = len(data["label"])
        nb = n // B
        order = np.arange(nb * B) if a.no_shuffle else rng.permutation(n)[:nb * B]
        self.idx = [order[i * B:(i + 1) * B] for i in range(nb)]
        self.q = queue.Queue(a.prefetch)
        self.next = 0
        self.lock = threading.Lock()
        self.ts = [threading.Thread(target=self.work, daemon=True) for _ in range(a.workers)]
        self.buf, self.want = {}, 0
        self.cv = threading.Condition()
        for t in self.ts:
            t.start()

    def work(self):
        while True:
            with self.lock:
                i = self.next
                self.next += 1
            if i >= self.steps:
                return
            ix = np.sort(self.idx[i % len(self.idx)])
            p = prep(self.d["cat"][ix], self.d["dense"][ix], self.d["label"][ix])
            with self.cv:
                while i - self.want >= a.prefetch:
                    self.cv.wait()
                self.buf[i] = p
                self.cv.notify_all()

    def __iter__(self):
        for i in range(self.steps):
            with self.cv:
                while i not in self.buf:
                    self.cv.wait()
                p = self.buf.pop(i)
                self.want = i + 1
                self.cv.notify_all()
            yield p


# ---------------------------------------------------------------- sizing (needs train data)
train = load("train")
UP = size_up(train["cat"])
VTOT = V + UP                     # table rows incl. a dummy pad region that is never looked up
PAD_IDX = np.arange(V, VTOT, dtype=np.int64)

# ---------------------------------------------------------------- model
cfg = dict(DEFAULT_CFG, emb_dim=D, moe=a.moe, n_experts=a.n_experts)
if a.cfg:
    cfg.update(json.loads(a.cfg))
import keras  # noqa: E402

keras.utils.set_random_seed(a.seed)
tower = Tower(cfg, spec)
tower(np.zeros((2, FT, D), np.float32), np.ones((2, FT), np.float32), np.zeros((2, spec["n_dense"]), np.float32))
tv0 = [v.value for v in tower.trainable_variables]
ntv0 = [v.value for v in tower.non_trainable_variables]
n_dense_params = int(sum(np.prod(v.shape) for v in tv0))
rng = np.random.default_rng(a.seed)
F0 = np.concatenate([rng.uniform(-0.05, 0.05, (V, D)).astype(np.float32), np.zeros((UP, D), np.float32)])
ACC0 = np.full((VTOT, D), 0.1, np.float32)          # Adagrad initial accumulator (TF default 0.1)
opt = optax.adam(a.lr)
os0 = opt.init(tv0)
log(event="setup", rows_vocab=V, emb_dim=D, table_MB=V * D * 4 / 1e6, dense_params=n_dense_params,
    model_MB=(V * D + n_dense_params) * 4 / 1e6, batch=B, dp=DP, UP=UP, cfg=cfg, devices=str(jax.devices()[:DP]))


def bce(logits, y):
    return jnp.mean(optax.sigmoid_binary_cross_entropy(logits, y))


def local_step(F, ACC, tv, ntv, os_, fid, w, dense, label, perm, st, en, uq):
    """Runs per core under shard_map. fid/dense/label/perm/st/en are this core's shard; uq is global."""
    fid, w, dense, label, perm, st, en = (x[0] for x in (fid, w, dense, label, perm, st, en))
    rows = jnp.take(F, fid.reshape(-1), axis=0).reshape(BL, FT, D)

    def lf(tv, rows):
        logits, ntv2 = tower.stateless_call(tv, ntv, rows, w, dense)
        return bce(logits, label), ntv2

    (loss, ntv2), (g, grow) = jax.value_and_grad(lf, argnums=(0, 1), has_aux=True)(tv, rows)
    # loss is a per-core mean; the global loss is the mean over cores -> scale grads by 1/DP before psum
    g = jax.tree.map(lambda x: x / DP, g)
    gs = jnp.take(grow.reshape(-1, D) / DP, perm, axis=0)
    cs = jnp.concatenate([jnp.zeros((1, D), gs.dtype), jnp.cumsum(gs, axis=0)])
    red = jnp.take(cs, en + 1, axis=0) - jnp.take(cs, st, axis=0)
    red = jnp.where((st <= en)[:, None], red, 0.0)                       # [UP, D] this core's contribution
    if DP > 1:
        red = jax.lax.psum(red, "dp")
        g = jax.lax.psum(g, "dp")
        loss = jax.lax.psum(loss, "dp") / DP
    # row-wise Adagrad on the unique rows (identical on all cores)
    cur = jnp.take(F, uq, axis=0)
    if a.emb_l2:
        red = red + a.emb_l2 * cur
    acc = jnp.take(ACC, uq, axis=0) + red * red
    ACC = ACC.at[uq].set(acc, unique_indices=True)
    F = F.at[uq].add(-a.emb_lr * red / jnp.sqrt(acc), unique_indices=True)
    upd, os_ = opt.update(g, os_, tv)
    tv = optax.apply_updates(tv, upd)
    return F, ACC, tv, ntv2, os_, loss


mesh = Mesh(np.array(jax.devices()[:DP]), ("dp",))
rep = P()
shd = P("dp")
step_fn = shard_map(local_step, mesh=mesh,
                    in_specs=(rep, rep, rep, rep, rep, shd, shd, shd, shd, shd, shd, shd, rep),
                    out_specs=(rep, rep, rep, rep, rep, rep), check_vma=False) if DP > 1 else local_step
if DP == 1:
    step = jax.jit(local_step, donate_argnums=(2, 3, 4))      # NOT F/ACC: a donated scatter-add operand comes back zeroed on Neuron
else:
    step = jax.jit(step_fn, donate_argnums=(2, 3, 4))


@jax.jit
def predict(F, tv, ntv, fid, w, dense):
    rows = jnp.take(F, fid.reshape(-1), axis=0).reshape(fid.shape[0], FT, D)
    logits, _ = tower.stateless_call(tv, ntv, rows, w, dense)
    return jax.nn.sigmoid(logits)


def auc(y, p):
    o = np.argsort(p, kind="mergesort")
    ps, ys = p[o], y[o]
    r = np.empty(len(p))
    # average ranks for ties
    _, first, cnt = np.unique(ps, return_index=True, return_counts=True)
    ranks = first + (cnt - 1) / 2.0 + 1
    r = np.repeat(ranks, cnt)
    npos = ys.sum()
    nneg = len(ys) - npos
    return float((r[ys == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


EVAL = None


def evaluate(F, tv, ntv, tag):
    global EVAL
    if EVAL is None:
        EVAL = load(a.eval_split)
        if a.eval_rows:
            EVAL = {k: v[:a.eval_rows] for k, v in EVAL.items()}
    n = len(EVAL["label"])
    EB = B
    preds = []
    t0 = time.time()
    dev = jax.devices()[0]
    F1 = jax.device_put(F, dev) if DP > 1 else F
    tv1 = jax.device_put(tv, dev) if DP > 1 else tv
    for i in range(0, n, EB):
        cat, dn = EVAL["cat"][i:i + EB], EVAL["dense"][i:i + EB]
        m = len(cat)
        if m < EB:  # pad the last batch to the static shape
            cat = np.concatenate([cat, np.zeros((EB - m, FT), cat.dtype)])
            dn = np.concatenate([dn, np.zeros((EB - m, dn.shape[1]), dn.dtype)])
        wv = (cat != a.pad_id).astype(np.float32) if a.pad_id >= 0 else np.ones(cat.shape, np.float32)
        preds.append(np.asarray(predict(F1, tv1, ntv, fuse(cat).astype(np.int32), wv, dn))[:m])
    p = np.concatenate(preds).astype(np.float64)
    y = EVAL["label"].astype(np.float64)
    pc = np.clip(p, 1e-7, 1 - 1e-7)
    res = {}
    for t in range(T):
        res[f"auc_{spec['labels'][t]}"] = auc(y[:, t], p[:, t])
        res[f"logloss_{spec['labels'][t]}"] = float(-np.mean(y[:, t] * np.log(pc[:, t]) + (1 - y[:, t]) * np.log(1 - pc[:, t])))
    log(event="eval", tag=tag, rows=n, secs=round(time.time() - t0, 1), **res)
    return res


# ---------------------------------------------------------------- train
steps_per_epoch = len(train["label"]) // B
total = int(steps_per_epoch * a.epochs)
if a.max_steps:
    total = min(total, a.max_steps)
log(event="data", train_rows=len(train["label"]), steps_per_epoch=steps_per_epoch, steps=total)

if DP > 1:
    put_r = lambda x: jax.device_put(x, NamedSharding(mesh, rep))
    put_s = lambda x: jax.device_put(x, NamedSharding(mesh, shd))
else:
    dev = jax.devices()[0]
    put_r = put_s = lambda x: jax.device_put(x, dev)
F, ACC = put_r(F0), put_r(ACC0)
tv, ntv, os_ = put_r(tv0), put_r(ntv0), put_r(os0)

if a.lower_only:
    p = prep(train["cat"][:B], train["dense"][:B], train["label"][:B])
    args = [put_s(p[k]) for k in ("fid", "w", "dense", "label", "perm", "st", "en")] + [put_r(p["uq"])]
    open(a.lower_only, "w").write(step.lower(F, ACC, tv, ntv, os_, *args).as_text())
    log(event="lowered", path=a.lower_only)
    sys.exit(0)
loader = Loader(train, total, rng)
t_last, wait_tot, losses = time.time(), 0.0, []
t_start = time.time()
for i, p in enumerate(loader):
    tw = time.time()
    args = [put_s(p[k]) for k in ("fid", "w", "dense", "label", "perm", "st", "en")] + [put_r(p["uq"])]
    F, ACC, tv, ntv, os_, loss = step(F, ACC, tv, ntv, os_, *args)
    if i < 3 or (i + 1) % a.log_every == 0 or i == total - 1:
        lv = float(loss)
        losses.append((i, lv))
        now = time.time()
        n = 1 if i < 3 else a.log_every
        log(event="train", step=i + 1, loss=lv, unique=int(p["U"]),
            ms_per_step=round((now - t_last) * 1e3 / n, 2), samples_per_s=round(B * n / (now - t_last)))
        t_last = now
    if a.eval_every and (i + 1) % a.eval_every == 0:
        evaluate(F, tv, ntv, f"step{i + 1}")
        t_last = time.time()
jax.block_until_ready(F)
wall = time.time() - t_start
log(event="done", steps=total, wall_s=round(wall, 1), samples_per_s_overall=round(total * B / wall),
    up_overflow_steps=OVERFLOW[0], up_overflow_rows=OVERFLOW[1])
final = evaluate(F, tv, ntv, "final")
if a.save:
    np.savez(os.path.join(a.out, "ckpt.npz"), F=np.asarray(F)[:V], ACC=np.asarray(ACC)[:V],
             **{f"tv{i}": np.asarray(x) for i, x in enumerate(tv)})
json.dump({"final": final, "steps": total, "wall_s": wall, "cfg": cfg, "args": vars(a)},
          open(os.path.join(a.out, "summary.json"), "w"), indent=1)
