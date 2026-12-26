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
ap.add_argument("--dedup", default="host", choices=["host", "device", "host2"],
                help="host: numpy unique/sort in the input pipeline (Trainium path). device: sort + segment_sum inside "
                     "the step (best on GPU, where duplicate-index scatter-add is fast). device requires --dp 1.")
ap.add_argument("--ablate", default="none", choices=["none", "noemb", "fwd", "nkifwd", "nkinobwd", "nocoll", "noscatter", "nosegsum", "noscatter2", "noag", "noadagrad"],
                help="profiling only: noemb = skip the embedding-row update; fwd = forward + loss only")
ap.add_argument("--emb", default="xla", choices=["xla", "nki"],
                help="nki: fused NKI forward gather+pool and backward segment-sum+Adagrad kernels (Neuron, DP=1, D=16)")
ap.add_argument("--tower-dtype", default="float32", choices=["float32", "bfloat16"],
                help="keras dtype policy for the tower (mixed_bfloat16: bf16 compute, fp32 weights)")
ap.add_argument("--nki-scatter", action="store_true", help="with --shard-update: NKI row scatter of the gathered rows")
ap.add_argument("--expert-mode", default="fused", choices=["fused", "split", "split2", "slices", "slices2"],
                help="--tower fused expert layout; slices = layer-2 per expert on column slices (no batch-dim einsums)")
ap.add_argument("--head-mode", default="batched", choices=["batched", "bcast", "pertask", "matmul", "concat", "nki", "fma", "fma2", "fma3", "fma4", "fma5", "nki5", "nkih", "abl", "abl2"],
                help="--tower fused gate mixture: bcast = broadcast-multiply + reduce (avoids a >49k-row cliff)")
ap.add_argument("--tower-chunk-rolled", action="store_true", help="use jax.lax.map (rolled) for --tower-chunk")
ap.add_argument("--tower-chunk", type=int, default=0, help="--tower fused: micro-batch size per core (0 = off)")
ap.add_argument("--table", default="replicated", choices=["replicated", "sharded"],
                help="sharded: core c holds only rows with id %% DP == c; the batch's unique rows are all-gathered "
                     "once per step and the owner updates its shard in place (no replicated write)")
ap.add_argument("--adagrad", default="xla", choices=["xla", "nki"],
                help="--shard-update --own-acc: owner Adagrad as one fused NKI kernel (nki/fused_adagrad.py)")
ap.add_argument("--small-dense", type=int, default=0,
                help="--table sharded: fields with vocab <= N use a dense replicated table updated through one-hot "
                     "matmuls (TensorE) + dense row-wise Adagrad; only the larger fields go through the sparse "
                     "dedup/gather/segsum path. 0 = off")
ap.add_argument("--device-resident", action="store_true",
                help="prep each distinct batch of the epoch once and keep its device arrays resident; later epochs reuse "
                     "them (same batch order as streaming: batch i -> i %% batches_per_epoch). Needs the batches to fit in HBM")
ap.add_argument("--bench-fixed", type=int, default=0,
                help="benchmark only: prep N batches once and cycle them (host idle -> device-bound step time)")
ap.add_argument("--worker-put", action="store_true", help="loader workers also do the device_put (async H2D)")
ap.add_argument("--worker-nice", type=int, default=0, help="nice value for the prep worker threads (Linux)")
ap.add_argument("--put-thread", action="store_true", help="device_put on a background thread (with --prefetch-device)")
ap.add_argument("--prefetch-device", type=int, default=0, help="batches transferred to device ahead of the step")
ap.add_argument("--adam-flat", action="store_true", help="dense Adam on one flattened vector")
ap.add_argument("--flat-psum", action="store_true", help="--emb nki DP>1: one concatenated psum of dense grads")
ap.add_argument("--tower", default="layers", choices=["layers", "fused"],
                help="fused: batched-weight MMoE (experts/gates/towers as a few big matmuls/einsums), same math")
ap.add_argument("--segsum", default="rmw", choices=["rmw", "scan"],
                help="--emb nki segment-sum: rmw = per-tile indirect RMW (GpSimd-bound); scan = host sort + VectorE "
                     "segmented scan + batched gathers (no indirect scatter)")
ap.add_argument("--own-acc", action="store_true",
                help="with --shard-update: unique ids grouped by id %% DP so each core owns its ids' Adagrad state")
ap.add_argument("--shard-update", action="store_true",
                help="--emb nki DP>1: reduce-scatter red, each core updates 1/DP of the unique rows, all-gather")
ap.add_argument("--lower-only", default="", help="write the train step StableHLO to this path and exit")
ap.add_argument("--pad-id", type=int, default=-1,
                help="raw id that marks an empty multi-hot slot (weight 0). -1 = none")
a = ap.parse_args()
# the NRT completion threads busy-poll by default; off frees host CPU with no step-time change (measured: JAX fast path
# 41 % -> 11 % host CPU at 9.37 ms/step). Must be set before the runtime starts.
os.environ.setdefault("NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION", "0")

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
from model import DEFAULT_CFG, Tower, TowerFused  # noqa: E402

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
# --small-dense: split the slots into sparse (large-vocab fields) and dense (small-vocab fields)
_vocab_f = ([f["max_id"] + 1 for f in spec["categorical"]] if spec.get("id_space", "global") != "global"
            else [V] * len(HOT))
SMALL_F = [i for i, v in enumerate(_vocab_f) if a.small_dense and v <= a.small_dense]
LARGE_F = [i for i in range(len(HOT)) if i not in SMALL_F]
_slot0 = np.cumsum([0] + HOT[:-1])
SSLOTS = np.array([_slot0[f] + k for f in SMALL_F for k in range(HOT[f])], np.int64)
LSLOTS = np.array([_slot0[f] + k for f in LARGE_F for k in range(HOT[f])], np.int64)
PFT = len(LSLOTS) if SMALL_F else FT                                  # slots per sample on the sparse path
N_LOCAL = BL * PFT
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
    mx = max(len(np.unique(fuse(cat[np.sort(r.choice(n, B, replace=False))])[:, LSLOTS if SMALL_F else slice(None)]))
             for _ in range(64))
    q = 4096 * DP                                   # divisible by DP x 128 for reduce-scatter + NKI tiles
    return int(min(np.ceil(B * FT / q) * q, np.ceil(1.5 * mx / q) * q))


UP = VTOT = PAD_IDX = None
OVERFLOW = [0, 0]


_TL = threading.local()


_CPERM = None
_NATIVE = {}


def _counting_perm(sl, umax):
    """Stable counting sort of positions by slot (C, 1 histogram + 1 scatter pass; ~8x faster than 2 numpy radix
    passes). Built on first use with the system C compiler; falls back to numpy if that fails."""
    global _CPERM
    if _CPERM is None:
        try:
            import ctypes
            import subprocess
            import tempfile
            src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_native", "prep_fast.c")
            so = os.path.join(tempfile.gettempdir(), f"recsys_prep_fast_{os.getuid()}.so")
            if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
                subprocess.run(["cc", "-O3", "-shared", "-fPIC", "-o", so, src], check=True, capture_output=True)
            lib = ctypes.CDLL(so)
            lib.counting_perm.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p,
                                          ctypes.c_void_p]
            lib.scan_plan.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p,
                                      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            lib.prep_fast.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32,
                                      ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
                                      ctypes.c_void_p, ctypes.c_void_p]
            lib.prep_fast.restype = ctypes.c_int64
            lib.prep_all.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_int32] + [ctypes.c_void_p] * 9
            lib.prep_all.restype = ctypes.c_int64
            lib.prep_all2.argtypes = ([ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32,
                                       ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                       ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32]
                                      + [ctypes.c_void_p] * 11)
            lib.prep_all2.restype = ctypes.c_int64
            lib.prep_all3.argtypes = (lib.prep_all2.argtypes + [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
                                                                 ctypes.c_void_p, ctypes.c_void_p])
            lib.prep_all3.restype = ctypes.c_int64
            lib.owner_plan.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            lib.owner_plan.restype = ctypes.c_int64
            lib.small_ids_T.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                                        ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
                                        ctypes.c_void_p]
            lib.small_ids.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_void_p,
                                      ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
                                      ctypes.c_void_p]
            _CPERM = lib.counting_perm
            _NATIVE["lib"] = lib
        except Exception as e:  # noqa: BLE001
            log(event="warn", msg=f"counting_perm C helper unavailable ({e}); using numpy radix")
            _CPERM = False
    sl = np.ascontiguousarray(sl, dtype=np.int32)
    if _CPERM:
        perm = np.empty(len(sl), np.int32)
        start = np.empty(umax + 1, np.int32)
        _CPERM(sl.ctypes.data, len(sl), umax, perm.ctypes.data, start.ctypes.data)
        return perm
    o1 = np.argsort((sl & 0xFFFF).astype(np.uint16), kind="stable")
    return o1[np.argsort((sl[o1] >> 16).astype(np.uint16), kind="stable")].astype(np.int32)


def _scan_plan(slot, umax):
    if _CPERM is None:
        _counting_perm(np.zeros(1, np.int32), 1)
    if _NATIVE.get("lib") is not None:
        sl = np.ascontiguousarray(slot, dtype=np.int32)
        n = len(sl)
        perm = np.empty(n, np.int32)
        cont = np.empty(n, np.float32)
        ends = np.empty(umax, np.int32)
        start = np.empty(umax + 1, np.int32)
        _NATIVE["lib"].scan_plan(sl.ctypes.data, n, umax, perm.ctypes.data, cont.ctypes.data, ends.ctypes.data,
                                 start.ctypes.data)
        return perm, cont, ends
    return _scan_plan_np(slot, umax)


def _scan_plan_np(slot, umax):
    """Host side of the sort-based segment-sum: positions sorted by slot (counting sort: bincount + cumsum + one
    stable 16/32-bit argsort only when needed), run-continue flags, each slot's last sorted index (N if empty)."""
    n = len(slot)
    sl = slot if slot.dtype == np.int32 else slot.astype(np.int32)
    cnt = np.bincount(sl, minlength=umax)[:umax]
    cum = np.cumsum(cnt)
    perm = _counting_perm(sl, umax)
    starts = cum - cnt
    cont = np.ones(n, np.float32)
    cont[starts[cnt > 0]] = 0.0                                             # run heads (sorted index of each start)
    ends = np.where(cnt > 0, cum - 1, n)
    return perm.astype(np.int32), cont, ends.astype(np.int32)


_LO = np.ascontiguousarray(np.broadcast_to(LO, (FT,)), dtype=np.int32)
_HI = np.ascontiguousarray(np.broadcast_to(HI, (FT,)), dtype=np.int32)
if SMALL_F:
    _LO = np.ascontiguousarray(_LO[LSLOTS]); _HI = np.ascontiguousarray(_HI[LSLOTS])
    VS = int(sum(_vocab_f[f] for f in SMALL_F))                         # dense table rows
    _soff = np.cumsum([0] + [_vocab_f[f] for f in SMALL_F[:-1]])
    S_OFF = np.concatenate([[_soff[j]] * HOT[f] for j, f in enumerate(SMALL_F)]).astype(np.int32)   # per small slot
    S_VOC = np.concatenate([[_vocab_f[f]] * HOT[f] for f in SMALL_F]).astype(np.int32)
    SROWS = np.concatenate([np.arange(offs[f], offs[f] + _vocab_f[f]) for f in SMALL_F])            # fused rows


def _prep_all(cat, dense, label):
    """Everything in one C call (fuse + weights + dedup/own-acc + inverse + scan plans); outputs land in fresh
    contiguous buffers that are shaped [DP, ...] for device_put without further copies."""
    tl = _TL.__dict__
    if "last" not in tl:
        tl["last"] = np.zeros(V, np.int32)
        tl["slot"] = np.zeros(V, np.int32)
        tl["start"] = np.empty(UP + 1, np.int32)
    extra = {}
    if SMALL_F:
        cs = cat[:, SSLOTS].astype(np.int32)
        extra["sid"] = (np.clip(cs, 0, S_VOC - 1) + S_OFF).reshape(DP, BL, -1).astype(np.int32)
        extra["sw"] = ((cs != a.pad_id) if a.pad_id >= 0 else np.ones(cs.shape, bool)).astype(np.float32).reshape(DP, BL, -1)
        cat = cat[:, LSLOTS]
    c = np.ascontiguousarray(cat, dtype=np.int32)
    n = B * PFT
    fid = np.empty((DP, BL, PFT), np.int32)
    w = np.empty((DP, BL, PFT), np.float32)
    inv = np.empty((DP, N_LOCAL), np.int32)
    uq = np.empty(UP, np.int32)
    perm = np.empty((DP, N_LOCAL), np.int32)
    cont = np.empty((DP, N_LOCAL), np.float32)
    ends = np.empty((DP, UP), np.int32)
    ov = np.zeros(1, np.int64)
    U = _NATIVE["lib"].prep_all(c.ctypes.data, B, PFT, _LO.ctypes.data, _HI.ctypes.data, int(a.pad_id), DP, UP,
                                tl["last"].ctypes.data, tl["slot"].ctypes.data, int(V), fid.ctypes.data, w.ctypes.data,
                                inv.ctypes.data, uq.ctypes.data, perm.ctypes.data, cont.ctypes.data, ends.ctypes.data,
                                tl["start"].ctypes.data, ov.ctypes.data)
    if ov[0]:
        OVERFLOW[0] += 1
        OVERFLOW[1] += int(ov[0])
    out = {"fid": fid, "w": w, "dense": dense.reshape(DP, BL, -1), "label": label.reshape(DP, BL, -1),
           "slot": inv, "uq": uq, "U": int(U), "perm": perm, "cont": cont, "ends": ends}
    out.update(extra)
    if a.table == "sharded":
        out["loc"] = _local_index(uq)
    return out


_COLS = np.ascontiguousarray(LSLOTS if SMALL_F else np.arange(FT), dtype=np.int32)
_SCOLS = np.ascontiguousarray(SSLOTS, dtype=np.int32)
SD_HOSTT = bool(SMALL_F) and not os.environ.get("RECSYS_SD_XLA") and not os.environ.get("RECSYS_SD_DEVT")
_F16TAB = (np.arange(-1, 1 << 15, dtype=np.float32).astype(np.float16)) if SD_HOSTT else None


def _prep_all2(ix):
    """One C call from the row indices: gather + fuse + pad weights + one-pass dedup/own-acc + scan plans."""
    tl = _TL.__dict__
    if "stamp" not in tl:
        tl["stamp"] = np.zeros(V, np.int32)
        tl["slot"] = np.zeros(V, np.int32)
        tl["start"] = np.empty(UP + 1, np.int32)
        tl["epoch"] = 0
    tl["epoch"] += 1
    d = train
    ix = np.ascontiguousarray(ix, dtype=np.int64)
    ND, NTk = d["dense"].shape[1], d["label"].shape[1]
    fid = np.empty((DP, BL, PFT), np.int32)
    w = np.empty((DP, BL, PFT), np.float32)
    dense = np.empty((DP, BL, ND), np.float32)
    label = np.empty((DP, BL, NTk), np.float32)
    inv = np.empty((DP, N_LOCAL), np.int32)
    uq = np.empty(UP, np.int32)
    perm = np.empty((DP, N_LOCAL), np.int32)
    cont = np.empty((DP, N_LOCAL), np.float32)
    ends = np.empty((DP, UP), np.int32)
    ov = np.zeros(1, np.int64)
    if SD_HOSTT:
        NS = len(SSLOTS)
        st = np.empty((DP, NS, BL), np.float16)
        U = _NATIVE["lib"].prep_all3(d["cat"].ctypes.data, d["cat"].shape[1], _COLS.ctypes.data, d["dense"].ctypes.data, ND,
                                     d["label"].ctypes.data, NTk, ix.ctypes.data, B, PFT, _LO.ctypes.data, _HI.ctypes.data,
                                     int(a.pad_id), DP, UP, tl["stamp"].ctypes.data, tl["epoch"], tl["slot"].ctypes.data,
                                     int(V), fid.ctypes.data, w.ctypes.data, dense.ctypes.data, label.ctypes.data,
                                     inv.ctypes.data, uq.ctypes.data, None if OWNER_SEG else perm.ctypes.data,
                                     cont.ctypes.data, ends.ctypes.data,
                                     tl["start"].ctypes.data, ov.ctypes.data, _SCOLS.ctypes.data, NS, S_VOC.ctypes.data,
                                     _F16TAB.ctypes.data, st.ctypes.data)
        if ov[0]:
            OVERFLOW[0] += 1
            OVERFLOW[1] += int(ov[0])
        out = {"fid": fid, "w": w, "dense": dense, "label": label, "slot": inv, "uq": uq, "U": int(U), "perm": perm,
               "cont": cont, "ends": ends, "slocT": st}
        if OWNER_SEG:
            _owner_plan(out, tl)
        if a.table == "sharded":
            out["loc"] = _local_index(uq)
        return out
    U = _NATIVE["lib"].prep_all2(d["cat"].ctypes.data, d["cat"].shape[1], _COLS.ctypes.data, d["dense"].ctypes.data, ND,
                                 d["label"].ctypes.data, NTk, ix.ctypes.data, B, PFT, _LO.ctypes.data, _HI.ctypes.data,
                                 int(a.pad_id), DP, UP, tl["stamp"].ctypes.data, tl["epoch"], tl["slot"].ctypes.data,
                                 int(V), fid.ctypes.data, w.ctypes.data, dense.ctypes.data, label.ctypes.data,
                                 inv.ctypes.data, uq.ctypes.data, perm.ctypes.data, cont.ctypes.data, ends.ctypes.data,
                                 tl["start"].ctypes.data, ov.ctypes.data)
    if ov[0]:
        OVERFLOW[0] += 1
        OVERFLOW[1] += int(ov[0])
    out = {"fid": fid, "w": w, "dense": dense, "label": label, "slot": inv, "uq": uq, "U": int(U), "perm": perm,
           "cont": cont, "ends": ends}
    if SMALL_F:
        NS = len(SSLOTS)
        if SD_HOSTT:
            st = np.empty((DP, NS, BL), np.float16)
            _NATIVE["lib"].small_ids_T(d["cat"].ctypes.data, d["cat"].shape[1], ix.ctypes.data, B, _SCOLS.ctypes.data, NS,
                                       S_VOC.ctypes.data, int(a.pad_id), DP, _F16TAB.ctypes.data, st.ctypes.data)
            out["slocT"] = st
            if a.table == "sharded":
                out["loc"] = _local_index(uq)
            return out
        sid = np.empty((DP, BL, NS), np.int32)
        sw = np.empty((DP, BL, NS), np.float32)
        _NATIVE["lib"].small_ids(d["cat"].ctypes.data, d["cat"].shape[1], ix.ctypes.data, B, _SCOLS.ctypes.data, NS,
                                 S_OFF.ctypes.data, S_VOC.ctypes.data, int(a.pad_id), sid.ctypes.data, sw.ctypes.data)
        out["sid"], out["sw"] = sid, sw
    if a.table == "sharded":
        out["loc"] = _local_index(uq)
    return out


# owner segsum (default for --small-dense; RECSYS_OWNER_SEG=0 disables): every core's row grads are all-gathered
# and each owner core reduces only its own slots (replaces per-core segsum over all UP slots + reduce-scatter)
OWNER_SEG = (os.environ.get("RECSYS_OWNER_SEG", "1" if SMALL_F else "0") == "1" and a.emb == "nki"
             and a.table == "sharded" and SD_HOSTT)          # plan is built in the prep_all3 path
# loc indices are always in range (host-built); "promise_in_bounds" drops the NaN-fill mask / OOB clamps
# joint [table | accumulator] rows (one 128 B gather + one scatter per owned row instead of 2 + 2); default with
# owner segsum, RECSYS_FA_JOINT=0 disables
FA_JOINT = os.environ.get("RECSYS_FA_JOINT", "1") == "1" and OWNER_SEG and a.adagrad != "nki"
_TAKE_MODE = os.environ.get("RECSYS_TAKE_MODE", "clip")         # jnp.take: "clip" avoids the NaN-fill mask
_SET_MODE = os.environ.get("RECSYS_SET_MODE", "promise_in_bounds")
OWN_CAP = None
if OWNER_SEG:
    _q = 4096
    OWN_CAP = int(np.ceil(float(os.environ.get("RECSYS_OWN_CAP", "1.125")) * N_LOCAL / _q) * _q)
OWN_OV = [0]


def _owner_plan(out, tl):
    """--owner-segsum: replace the per-core scan plans by per-OWNER plans over all cores' positions."""
    us = UP // DP
    if "otmp" not in tl:
        tl["otmp"] = np.empty(DP * N_LOCAL, np.int32)
        tl["ostart"] = np.empty(UP + 1, np.int32)
    perm = np.empty((DP, OWN_CAP), np.int32)
    cont = np.empty((DP, OWN_CAP), np.float32)
    ends = np.empty((DP, us), np.int32)
    ov = _NATIVE["lib"].owner_plan(out["slot"].ctypes.data, DP * N_LOCAL, DP, UP, OWN_CAP, perm.ctypes.data,
                                   cont.ctypes.data, ends.ctypes.data, tl["ostart"].ctypes.data, tl["otmp"].ctypes.data)
    if ov:
        OWN_OV[0] += int(ov)
    out["perm"], out["cont"], out["ends"] = perm, cont, ends


def _fast_path():
    return (a.emb == "nki" and a.dedup == "host2" and a.own_acc and DP > 1 and a.segsum == "scan"
            and not os.environ.get("RECSYS_PREP_PY") and not os.environ.get("RECSYS_PREP_FAST1")
            and not os.environ.get("RECSYS_PREP_ALL1"))


def _local_index(uq):
    """[DP, us] index into each owner's local shard for its owned slots: real id r -> r // DP, pad slot k of group
    c -> VL + k (a per-shard zero pad region)."""
    us = UP // DP
    u = uq.reshape(DP, us).astype(np.int64)
    pad = VL + np.arange(us, dtype=np.int64)[None, :]
    return np.where(u < V, u // DP, pad).astype(np.int32)


def _prep_fast(cat, dense, label, wts, fid):
    """C path for the production config (--emb nki --dedup host2 --own-acc --segsum scan, DP > 1)."""
    tl = _TL.__dict__
    if "last" not in tl:
        tl["last"] = np.zeros(V, np.int32)
        tl["slot"] = np.zeros(V, np.int32)
    flat = np.ascontiguousarray(fid.reshape(-1), dtype=np.int32)
    n = flat.shape[0]
    inv = np.empty(n, np.int32)
    uq = np.empty(UP, np.int32)
    ov = np.zeros(1, np.int64)
    U = _NATIVE["lib"].prep_fast(flat.ctypes.data, n, DP, UP, tl["last"].ctypes.data, tl["slot"].ctypes.data,
                                 int(V), inv.ctypes.data, uq.ctypes.data, ov.ctypes.data)
    if ov[0]:
        OVERFLOW[0] += 1
        OVERFLOW[1] += int(ov[0])
    inv2 = inv.reshape(DP, N_LOCAL)
    out = {"fid": flat.reshape(DP, BL, FT), "w": wts.reshape(DP, BL, FT), "dense": dense.reshape(DP, BL, -1),
           "label": label.reshape(DP, BL, -1), "slot": inv2, "uq": uq, "U": int(U)}
    pl = [_scan_plan(inv2[s_], UP) for s_ in range(DP)]
    out["perm"] = np.stack([x[0] for x in pl])
    out["cont"] = np.stack([x[1] for x in pl])
    out["ends"] = np.stack([x[2] for x in pl])
    return out


def prep(cat, dense, label):
    """Host work for one global batch: everything the device step needs, all static shapes."""
    if (a.emb == "nki" and a.dedup == "host2" and a.own_acc and DP > 1 and a.segsum == "scan"
            and not os.environ.get("RECSYS_PREP_PY") and not os.environ.get("RECSYS_PREP_FAST1")):
        if _CPERM is None:
            _counting_perm(np.zeros(1, np.int32), 1)
        if _NATIVE.get("lib") is not None:
            return _prep_all(cat, dense, label)     # C does fuse + pad weights itself (skip the numpy versions)
    wts = (cat != a.pad_id).astype(np.float32) if a.pad_id >= 0 else np.ones(cat.shape, np.float32)
    fid = fuse(cat)                                   # [B, FT]
    if (a.emb == "nki" and a.dedup == "host2" and a.own_acc and DP > 1 and a.segsum == "scan"
            and not os.environ.get("RECSYS_PREP_PY")):
        if _CPERM is None:
            _counting_perm(np.zeros(1, np.int32), 1)
        if _NATIVE.get("lib") is not None:
            return _prep_fast(cat, dense, label, wts, fid)
    if a.dedup == "device":
        return {"fid": fid.reshape(DP, BL, FT).astype(np.int32), "w": wts.reshape(DP, BL, FT),
                "dense": dense.reshape(DP, BL, -1), "label": label.reshape(DP, BL, -1), "U": -1}
    if a.dedup == "host2":
        # sort-free: persistent last-writer table (thread-local), O(N) numpy fancy indexing
        tl = _TL.__dict__
        if "last" not in tl:
            tl["last"] = np.zeros(V, np.int32)
            tl["slot"] = np.zeros(V, np.int32)
            tl["ar"] = np.arange(B * FT, dtype=np.int32)
        flat = fid.reshape(-1).astype(np.int32)
        last, slot, ar = tl["last"], tl["slot"], tl["ar"]
        last[flat] = ar
        rep = last[flat] == ar
        uniq = flat[rep]
        slot[uniq] = np.arange(len(uniq), dtype=np.int32)
        inv = slot[flat]
    else:
        uniq, inv = np.unique(fid.reshape(-1), return_inverse=True)
    U = len(uniq)
    if U > UP and not (a.own_acc and DP > 1):
        # rows in slots >= UP get no update this step; for the nki path, point their positions at a pad slot (UP-1,
        # whose uid is a pad row) so slot stays in range
        OVERFLOW[0] += 1
        OVERFLOW[1] += U - UP
        uniq = uniq[:UP]
        if a.emb == "nki":
            inv = np.where(inv >= UP, UP - 1, inv)
            uniq[UP - 1] = PAD_IDX[UP - 1]
    if a.own_acc and DP > 1:
        # group unique ids by owner core (id % DP), each group padded to UP/DP slots: core c always updates the
        # same ids, so the Adagrad accumulator only has to be correct on the owner (no all-gather / replicated set)
        us = UP // DP
        own = uniq % DP
        order = np.argsort(own, kind="stable")
        cnt = np.bincount(own, minlength=DP)
        if cnt.max() > us:
            OVERFLOW[0] += 1
            OVERFLOW[1] += int((cnt - us).clip(min=0).sum())
        uq = PAD_IDX[:UP].copy()
        newslot = np.empty(len(uniq), np.int64)
        st = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        for c in range(DP):
            keep = min(cnt[c], us - 1) if cnt[c] > us else cnt[c]   # on overflow keep the group's last slot a pad
            ids_c = order[st[c]:st[c] + keep]
            uq[c * us:c * us + len(ids_c)] = uniq[ids_c]
            newslot[ids_c] = c * us + np.arange(len(ids_c))
            if cnt[c] > us:   # overflow ids -> the group's pad slot (update dropped this step)
                newslot[order[st[c] + keep:st[c] + cnt[c]]] = c * us + us - 1
        uq = uq.astype(np.int32)
        inv = newslot[inv]
    else:
        uq = np.concatenate([uniq, PAD_IDX[:UP - len(uniq)]]).astype(np.int32)
    inv = inv.reshape(DP, N_LOCAL)
    perm, st, en = [], [], []
    slots = np.arange(UP)
    for s in (range(DP) if a.emb != "nki" else []):
        if a.dedup == "host2":
            # two stable 16-bit passes (numpy radix-sorts 16-bit keys) + bincount: same perm/st/en, ~4x faster
            iv = inv[s].astype(np.int64)
            o1 = np.argsort((iv & 0xFFFF).astype(np.uint16), kind="stable")
            o = o1[np.argsort((iv[o1] >> 16).astype(np.uint16), kind="stable")]
            cnt = np.bincount(iv, minlength=UP)[:UP]
            e1 = np.cumsum(cnt)
            perm.append(o)
            st.append(np.where(cnt > 0, e1 - cnt, e1 - cnt))
            en.append(e1 - 1)
            continue
        o = np.argsort(inv[s], kind="stable")
        ss = inv[s][o]
        perm.append(o)
        st.append(np.searchsorted(ss, slots, "left"))
        en.append(np.searchsorted(ss, slots, "right") - 1)
    if a.emb == "nki":
        out = {"fid": fid.reshape(DP, BL, FT).astype(np.int32), "w": wts.reshape(DP, BL, FT),
               "dense": dense.reshape(DP, BL, -1), "label": label.reshape(DP, BL, -1),
               "slot": inv.reshape(DP, N_LOCAL).astype(np.int32), "uq": uq, "U": U}
        if a.segsum == "scan":
            pl = [_scan_plan(out["slot"][s_], UP) for s_ in range(DP)]
            out["perm"] = np.stack([x[0] for x in pl]); out["cont"] = np.stack([x[1] for x in pl])
            out["ends"] = np.stack([x[2] for x in pl])
        return out
    return {"fid": fid.reshape(DP, BL, FT).astype(np.int32), "w": wts.reshape(DP, BL, FT), "dense": dense.reshape(DP, BL, -1),
            "label": label.reshape(DP, BL, -1), "perm": np.stack(perm).astype(np.int32),
            "st": np.stack(st).astype(np.int32), "en": np.stack(en).astype(np.int32), "uq": uq, "U": U}


class Loader:
    """Background prefetch: a few threads run prep() (numpy sort/unique and the ctypes C prep release the GIL)."""

    def __init__(self, data, steps, rng):
        self.d, self.steps = data, steps
        n = len(data["label"])
        nb = n // B
        self.nb, self.n = nb, n
        self.seed = int(rng.integers(1 << 31))
        if a.no_shuffle or a.device_resident or a.bench_fixed:
            # one fixed order reused every epoch (benchmark / device-resident mode only)
            order = np.arange(nb * B) if a.no_shuffle else rng.permutation(n)[:nb * B]
            self.idx = [order[i * B:(i + 1) * B] for i in range(nb)]
        else:
            self.idx = None                                 # per-epoch reshuffle (production behaviour)
            self._ep = {}
        self.q = queue.Queue(a.prefetch)
        self.next = 0
        self.lock = threading.Lock()
        self.ts = [threading.Thread(target=self.work, daemon=True) for _ in range(a.workers)]
        self.buf, self.want = {}, 0
        self.cv = threading.Condition()
        for t in self.ts:
            t.start()

    def _batch(self, i):
        if self.idx is not None:
            return self.idx[i % len(self.idx)]
        ep, j = divmod(i, self.nb)
        mk = lambda e: np.random.default_rng(self.seed + e).permutation(self.n)[:self.nb * B]
        with self.lock:
            if ep not in self._ep:
                self._ep[ep] = mk(ep)
            order = self._ep[ep]
            if (ep + 1) not in self._ep and not self._ep.get(("pending", ep + 1)):
                self._ep[("pending", ep + 1)] = True

                def _ahead(e=ep + 1):                       # next epoch's permutation off the critical path
                    o = mk(e)
                    with self.lock:
                        self._ep[e] = o
                threading.Thread(target=_ahead, daemon=True).start()
            for old in [e for e in self._ep if isinstance(e, int) and e < ep - 1]:
                del self._ep[old]
        return order[j * B:(j + 1) * B]

    def work(self):
        _aff = os.environ.get("RECSYS_WORKER_CPUS")        # e.g. "4-11": pin prep workers away from dispatch
        if _aff:
            lo_, hi_ = (int(x) for x in _aff.split("-"))
            try:
                os.sched_setaffinity(threading.get_native_id(), set(range(lo_, hi_ + 1)))
            except Exception:  # noqa: BLE001
                pass
        if a.worker_nice:
            try:   # per-thread nice (Linux): keep the main/runtime dispatch threads ahead of host prep
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), a.worker_nice)
            except Exception:  # noqa: BLE001
                pass
        while True:
            with self.lock:
                i = self.next
                self.next += 1
            if i >= self.steps:
                return
            ix = np.sort(self._batch(i))
            if _fast_path():
                if _CPERM is None:
                    _counting_perm(np.zeros(1, np.int32), 1)
                p = _prep_all2(ix)
            else:
                p = prep(self.d["cat"][ix], self.d["dense"][ix], self.d["label"][ix])
            if a.worker_put:                                 # H2D on the worker thread (async device_put)
                p = {"U": p["U"], "_dev": _to_device(p)}
            with self.cv:
                while i - self.want >= a.prefetch:
                    self.cv.wait()
                self.buf[i] = p
                self.cv.notify_all()

    def __iter__(self):
        if a.bench_fixed:
            fixed = []
            for i in range(self.steps):
                with self.cv:
                    while i not in self.buf:
                        self.cv.wait()
                    p = self.buf.pop(i)
                    self.want = i + 1
                    self.cv.notify_all()
                fixed.append(p)
                if len(fixed) == a.bench_fixed:
                    break
            for i in range(self.steps):
                yield fixed[i % len(fixed)]
            return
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
VL = -(-V // DP)                  # rows per table shard (--table sharded)
VTOT = V + UP                     # table rows incl. a dummy pad region that is never looked up
PAD_IDX = np.arange(V, VTOT, dtype=np.int64)

# ---------------------------------------------------------------- model
cfg = dict(DEFAULT_CFG, emb_dim=D, moe=a.moe, n_experts=a.n_experts, tower_chunk=a.tower_chunk,
           tower_chunk_rolled=a.tower_chunk_rolled, head_mode=a.head_mode,
           expert_mode=a.expert_mode, layout=os.environ.get("RECSYS_LAYOUT", "sm"))
if a.cfg:
    cfg.update(json.loads(a.cfg))
import keras  # noqa: E402

keras.utils.set_random_seed(a.seed)
if a.tower_dtype == "bfloat16":
    keras.mixed_precision.set_global_policy("mixed_bfloat16")
tower = TowerFused(cfg, spec) if a.tower == "fused" else Tower(cfg, spec)
tower(np.zeros((2, FT, D), np.float32), np.ones((2, FT), np.float32), np.zeros((2, spec["n_dense"]), np.float32))
tv0 = [v.value for v in tower.trainable_variables]
ntv0 = [v.value for v in tower.non_trainable_variables]
n_dense_params = int(sum(np.prod(v.shape) for v in tv0))
rng = np.random.default_rng(a.seed)
F0 = np.concatenate([rng.uniform(-0.05, 0.05, (V, D)).astype(np.float32), np.zeros((UP, D), np.float32)])
ACC0 = np.full((VTOT, D), 0.1, np.float32)          # Adagrad initial accumulator (TF default 0.1)
if a.adam_flat:
    # optax Adam over one flat vector: same math, ~5 fused elementwise ops instead of 5 x #tensors
    _shapes = [v.shape for v in tv0]
    _sizes = [int(np.prod(sh)) for sh in _shapes]

    def _flat(xs):
        return jnp.concatenate([x.reshape(-1) for x in xs])

    def _unflat(f):
        out, o = [], 0
        for sh, n in zip(_shapes, _sizes):
            out.append(f[o:o + n].reshape(sh)); o += n
        return out

    class _FlatAdam:
        def __init__(self, lr):
            self.inner = optax.adam(lr)

        def init(self, tv):
            return self.inner.init(_flat(tv))

        def update(self, g, st, tv):
            u, st = self.inner.update(_flat(g), st, _flat(tv))
            return _unflat(u), st

    opt = _FlatAdam(a.lr)
else:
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
        return bce(logits.astype(jnp.float32), label), ntv2

    if a.ablate == "fwd":
        loss, ntv2 = lf(tv, rows)
        return F, ACC, tv, ntv2, os_, loss
    (loss, ntv2), (g, grow) = jax.value_and_grad(lf, argnums=(0, 1), has_aux=True)(tv, rows)
    if a.ablate == "noemb":
        upd, os_ = opt.update(g, os_, tv)
        return F, ACC, optax.apply_updates(tv, upd), ntv2, os_, loss + 0.0 * jnp.sum(grow)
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


def device_step(F, ACC, tv, ntv, os_, fid, w, dense, label):
    """--dedup device: unique rows found on the accelerator (sort), gradients reduced with segment_sum."""
    fid, w, dense, label = fid[0], w[0], dense[0], label[0]
    flat = fid.reshape(-1)
    rows = jnp.take(F, flat, axis=0).reshape(BL, FT, D)

    def lf(tv, rows):
        logits, ntv2 = tower.stateless_call(tv, ntv, rows, w, dense)
        return bce(logits.astype(jnp.float32), label), ntv2

    (loss, ntv2), (g, grow) = jax.value_and_grad(lf, argnums=(0, 1), has_aux=True)(tv, rows)
    order = jnp.argsort(flat)
    srt = flat[order]
    first = jnp.concatenate([jnp.ones((1,), jnp.int32), (srt[1:] != srt[:-1]).astype(jnp.int32)])
    seg_sorted = jnp.cumsum(first) - 1                                   # unique-slot id per sorted position
    inv = jnp.zeros_like(seg_sorted).at[order].set(seg_sorted)           # slot id per original position
    slots = jnp.arange(UP, dtype=jnp.int32)
    uq = (V + slots).at[seg_sorted].set(srt, mode="drop")                # unused slots -> distinct pad rows
    red = jax.ops.segment_sum(grow.reshape(-1, D), inv, num_segments=UP)  # overflow slots (>= UP) dropped
    acc = jnp.take(ACC, uq, axis=0) + red * red
    ACC = ACC.at[uq].set(acc, unique_indices=True)
    F = F.at[uq].add(-a.emb_lr * red / jnp.sqrt(acc), unique_indices=True)
    upd, os_ = opt.update(g, os_, tv)
    return F, ACC, optax.apply_updates(tv, upd), ntv2, os_, loss


if a.emb == "nki":
    assert D % 16 == 0 and D <= 128, "--emb nki: --emb-dim must be a multiple of 16 (64 B rows) and <= 128"
    os.environ["RECSYS_EMB_DIM"] = str(D)       # NKI kernels read the row width at import
    for _nd in (os.path.join(os.path.dirname(__file__), "..", "nki"), os.path.join(os.path.dirname(__file__), "..", "..", "nki")):
        if os.path.isdir(_nd):
            sys.path.insert(0, _nd)
            break
    from emb_fwd import emb_fwd as _nki_emb_fwd            # noqa: E402
    from emb_bwd import emb_bwd_adagrad_inplace as _nki_emb_bwd  # noqa: E402
    from emb_bwd import emb_segsum as _nki_segsum, emb_adagrad_inplace as _nki_adagrad  # noqa: E402
    from emb_bwd import rows_set_inplace as _nki_rows_set  # noqa: E402
    from emb_bwd import rows_set_batched_inplace as _nki_rows_set_b  # noqa: E402
    from emb_bwd import emb_segsum_lnc2 as _nki_segsum_l2  # noqa: E402
    from fused_adagrad import fused_adagrad as _nki_fadagrad  # noqa: E402
    from segsum_scan import segsum_scan as _nki_segsum_scan, segsum_scan_lnc2 as _nki_segsum_scan_l2  # noqa: E402
    LNC2 = os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1") == "2"
    HOT_T = tuple(int(h) for h in HOT)

    def nki_step(F, ACC, tv, ntv, os_, fid, w, dense, label, slot, *rest):
        fid, w, dense, label, slot = fid[0], w[0], dense[0], label[0], slot[0]
        if a.segsum == "scan":
            perm, cont, ends, uq = rest[0][0], rest[1][0], rest[2][0], rest[3]
        else:
            uq = rest[0]
        pooled = _nki_emb_fwd(F, fid, w, HOT_T)                               # [BL, F*D]
        if a.ablate == "nkifwd":
            return F, ACC, tv, ntv, os_, jnp.sum(pooled)

        def lf(tv, pooled):
            logits, ntv2 = tower.stateless_call(tv, ntv, None, None, dense, pooled_in=pooled)
            return bce(logits.astype(jnp.float32), label), ntv2

        (loss, ntv2), (g, gp) = jax.value_and_grad(lf, argnums=(0, 1), has_aux=True)(tv, pooled)
        # d loss / d row[b, s] = w[b, s] * d loss / d pooled[b, field(s)]
        gpf = gp.astype(jnp.float32).reshape(BL, len(HOT_T), D)
        field_of_slot = np.repeat(np.arange(len(HOT_T)), HOT_T)
        grow = (jnp.take(gpf, field_of_slot, axis=1) * w[:, :, None]).reshape(-1, D)
        if a.ablate == "nkinobwd":
            loss = loss + 0.0 * jnp.sum(grow)
        elif DP == 1:
            F, ACC = _nki_emb_bwd(F, ACC, grow, slot, uq, float(a.emb_lr))
        else:
            if a.ablate == "nosegsum":
                red = jnp.zeros((UP, D), jnp.float32) + 0.0 * jnp.sum(grow)
            else:
                if a.segsum == "scan":
                    red = (_nki_segsum_scan_l2[2](grow / DP, perm, cont, ends, UP) if LNC2
                           else _nki_segsum_scan(grow / DP, perm, cont, ends, UP))
                else:
                    red = (_nki_segsum_l2[2](grow / DP, slot, UP) if LNC2 else _nki_segsum(grow / DP, slot, UP)[:UP])
            if a.flat_psum:
                # one all-reduce of all dense grads (concatenated) instead of one per parameter tensor
                flat = jnp.concatenate([x.reshape(-1) for x in g]) / DP
                flat = jax.lax.psum(flat, "dp")
                out, o = [], 0
                for x in g:
                    out.append(flat[o:o + x.size].reshape(x.shape)); o += x.size
                g = out
            else:
                g = jax.tree.map(lambda x: jax.lax.psum(x / DP, "dp"), g)
            loss = jax.lax.psum(loss, "dp") / DP
            if a.shard_update:
                # reduce-scatter the slot range, each core updates UP/DP rows, all-gather the new rows+acc
                us = UP // DP
                me = jax.lax.axis_index("dp")
                if a.ablate == "nocoll":
                    red_s = jax.lax.dynamic_slice_in_dim(red, me * us, us)
                else:
                    red_s = jax.lax.psum_scatter(red, "dp", scatter_dimension=0, tiled=True)  # [us, D]
                uq_s = jax.lax.dynamic_slice_in_dim(uq, me * us, us)
                if a.ablate == "noadagrad":
                    upd, os_ = opt.update(g, os_, tv)
                    return F, ACC, optax.apply_updates(tv, upd), ntv2, os_, loss + 0.0 * jnp.sum(red_s)
                if a.adagrad == "nki" and a.own_acc:
                    # fused NKI: gather F/ACC rows, update, write ACC in place, return the new rows
                    new, ACC = (_nki_fadagrad[2] if LNC2 else _nki_fadagrad)(F, ACC, red_s, uq_s, float(a.emb_lr))
                    acc = None
                else:
                    cur = jnp.take(F, uq_s, axis=0)
                    acc = jnp.take(ACC, uq_s, axis=0) + red_s * red_s
                    new = cur - a.emb_lr * red_s * jax.lax.rsqrt(acc)
                if a.own_acc:
                    if acc is not None:
                        ACC = ACC.at[uq_s].set(acc, unique_indices=True)                     # owner-only state
                    if a.ablate == "noscatter2":
                        upd, os_ = opt.update(g, os_, tv)
                        return F, ACC, optax.apply_updates(tv, upd), ntv2, os_, loss + 0.0 * jnp.sum(new)
                    if a.ablate == "noag":
                        F = F.at[uq_s].set(new, unique_indices=True)
                        upd, os_ = opt.update(g, os_, tv)
                        return F, ACC, optax.apply_updates(tv, upd), ntv2, os_, loss
                    new_all = jax.lax.all_gather(new, "dp", tiled=True)
                    if a.nki_scatter:
                        F = _nki_rows_set_b(F, uq, new_all)
                    else:
                        F = F.at[uq].set(new_all, unique_indices=True)
                    upd, os_ = opt.update(g, os_, tv)
                    return F, ACC, optax.apply_updates(tv, upd), ntv2, os_, loss
                if a.ablate == "nocoll":
                    new_all = jnp.tile(new, (DP, 1)); acc_all = jnp.tile(acc, (DP, 1))
                else:
                    new_all = jax.lax.all_gather(new, "dp", tiled=True)                     # [UP, D]
                    acc_all = jax.lax.all_gather(acc, "dp", tiled=True)
                if a.ablate == "noscatter":
                    return F, ACC, optax.apply_updates(tv, opt.update(g, os_, tv)[0]), ntv2, os_, loss + 0.0 * (jnp.sum(new_all) + jnp.sum(acc_all))
                if a.nki_scatter:
                    F, ACC = _nki_rows_set(F, ACC, uq, new_all, acc_all)
                else:
                    ACC = ACC.at[uq].set(acc_all, unique_indices=True)
                    F = F.at[uq].set(new_all, unique_indices=True)
            else:
                red = jax.lax.psum(red, "dp")
                F, ACC = _nki_adagrad(F, ACC, red, uq, float(a.emb_lr))    # identical on every core
        upd, os_ = opt.update(g, os_, tv)
        return F, ACC, optax.apply_updates(tv, upd), ntv2, os_, loss


if a.emb == "nki" and a.table == "sharded":
    assert DP > 1 and a.shard_update and a.own_acc and a.segsum == "scan", "--table sharded needs DP>1 + shard-update + own-acc + scan"

    def nki_step_sh(F, ACC, tv, ntv, os_, w, dense, label, slot, perm, cont, ends, loc):
        Fl, Al = F[0], ACC[0]                                                # this core's shard [VLT, D]
        w, dense, label, slot, perm, cont, ends, loc = (x[0] for x in (w, dense, label, slot, perm, cont, ends, loc))
        rows_own = jnp.take(Fl, loc, axis=0)                                  # [us, D] owned slots of this batch
        E = jax.lax.all_gather(rows_own, "dp", tiled=True)                    # [UP, D] batch-unique rows (slot order)
        if jax.default_backend() == "cpu":                                    # reference path for CPU testing
            r = jnp.take(E, slot.reshape(BL, FT), axis=0) * w[:, :, None]
            segs, o = [], 0
            for h in HOT_T:
                segs.append(jnp.sum(r[:, o:o + h], axis=1)); o += h
            pooled = jnp.concatenate(segs, axis=-1)
        else:
            pooled = _nki_emb_fwd(E, slot.reshape(BL, FT), w, HOT_T)

        def lf(tv, pooled):
            logits, ntv2 = tower.stateless_call(tv, ntv, None, None, dense, pooled_in=pooled)
            return bce(logits.astype(jnp.float32), label), ntv2

        (loss, ntv2), (g, gp) = jax.value_and_grad(lf, argnums=(0, 1), has_aux=True)(tv, pooled)
        gpf = gp.astype(jnp.float32).reshape(BL, len(HOT_T), D)
        field_of_slot = np.repeat(np.arange(len(HOT_T)), HOT_T)
        grow = (jnp.take(gpf, field_of_slot, axis=1) * w[:, :, None]).reshape(-1, D)
        if jax.default_backend() == "cpu":
            red = jax.ops.segment_sum(grow / DP, slot, num_segments=UP)
        elif a.ablate == "nosegsum":       # profiling: replace the segsum by a cheap same-shape dependency
            red = jnp.zeros((UP, D), jnp.float32) + jnp.sum(grow) * 1e-30
        else:
            red = (_nki_segsum_scan_l2[2](grow / DP, perm, cont, ends, UP) if LNC2
                   else _nki_segsum_scan(grow / DP, perm, cont, ends, UP))
        if a.ablate == "nocoll":
            red_s = red[:UP // DP]
            acc = jnp.take(Al, loc, axis=0) + red_s * red_s
            new = rows_own - a.emb_lr * red_s * jax.lax.rsqrt(acc)
            Al = Al.at[loc].set(acc, unique_indices=True)
            Fl = Fl.at[loc].set(new, unique_indices=True)
            g = jax.tree.map(lambda x: jax.lax.psum(x / DP, "dp"), g)
            upd, os_ = opt.update(g, os_, tv)
            return Fl[None], Al[None], optax.apply_updates(tv, upd), ntv2, os_, loss
        if a.ablate == "noscatter":        # skip the owner take/set (Adagrad on red_s only)
            g = jax.tree.map(lambda x: jax.lax.psum(x / DP, "dp"), g)
            red_s = jax.lax.psum_scatter(red, "dp", scatter_dimension=0, tiled=True)
            upd, os_ = opt.update(g, os_, tv)
            return Fl[None], Al[None], optax.apply_updates(tv, upd), ntv2, os_, loss + 0.0 * jnp.sum(red_s)
        if a.ablate == "nkinobwd":
            upd, os_ = opt.update(jax.tree.map(lambda x: jax.lax.psum(x / DP, "dp"), g), os_, tv)
            return Fl[None], Al[None], optax.apply_updates(tv, upd), ntv2, os_, loss + 0.0 * jnp.sum(grow)
        g = jax.tree.map(lambda x: jax.lax.psum(x / DP, "dp"), g)
        loss = jax.lax.psum(loss, "dp") / DP
        red_s = jax.lax.psum_scatter(red, "dp", scatter_dimension=0, tiled=True)  # [us, D] owner's summed grads
        acc = jnp.take(Al, loc, axis=0) + red_s * red_s
        new = rows_own - a.emb_lr * red_s * jax.lax.rsqrt(acc)
        Al = Al.at[loc].set(acc, unique_indices=True)
        Fl = Fl.at[loc].set(new, unique_indices=True)
        upd, os_ = opt.update(g, os_, tv)
        return Fl[None], Al[None], optax.apply_updates(tv, upd), ntv2, os_, loss


if a.emb == "nki" and a.table == "sharded" and SMALL_F:
    HOT_L = tuple(HOT[f] for f in LARGE_F)
    _SF = []                                    # (field, first small slot, hotness, row offset in S, vocab)
    _k = 0
    for _j, _f in enumerate(SMALL_F):
        _SF.append((_f, _k, HOT[_f], int(_soff[_j]), _vocab_f[_f]))
        _k += HOT[_f]

    _SPK = {}

    def small_pool_nki(S, sid, sw):
        """NKI one-hot TensorE pooling (nki/small_pool.py) with a custom VJP -> [BL, n_small*D] bf16."""
        if "f" not in _SPK:
            from small_pool import small_pool_fwd, small_pool_fwd_s, small_pool_bwd, wexp_chunks, plan as _sp_plan
            pl = _sp_plan([(_vocab_f[f], HOT[f]) for f in SMALL_F], D)
            nc = 2 if LNC2 else 1
            call = (lambda k, *x: k[nc](*x)) if nc > 1 else (lambda k, *x: k(*x))
            sel, vidc, vidr = jnp.asarray(pl["sel"]), jnp.asarray(pl["vidc"]), jnp.asarray(pl["vidr"])
            R, VS_, NB_ = pl["R"], pl["VS"], pl["NB"]
            NFs = len(SMALL_F)
            # fixed 0/1 matrices instead of gathers / scatters (TensorE, exact for 0/1 weights)
            Gm = np.zeros((R, VS_), np.float32)
            Gm[np.arange(R)[pl["valid"]], pl["srow"][pl["valid"]]] = 1.0
            Gm_j = jnp.asarray(Gm)                                                            # [R, VS] row select
            fld1h = jnp.asarray(np.eye(NFs, dtype=np.float32)[pl["fld"]])                     # [R, NF]
            # per block k: columns [b*512+off, +span) of gw hold [P, span/D, D]; pick field fld(r)-lo per row
            blk = []
            for k in range(NB_):
                c0, c1 = pl["spans"][k]
                b_, off = pl["packs"][k]
                nfk = (c1 - c0) // D
                m = np.zeros((128, nfk), np.float32)
                for p_ in range(128):
                    r = k * 128 + p_
                    if pl["valid"][r]:
                        m[p_, pl["fld"][r] - c0 // D] = 1.0
                blk.append((b_ * 512 + off, nfk, jnp.asarray(m)))

            # expanded-row layout (small_pool.plan): field j, hot copy c, vid x -> one contiguous run of v_j rows
            # per (j, c) that selects S[foff_j : foff_j + v_j]. Static slices instead of the fp32 0/1 matmul
            # (Gm [R, VS] @ S was ~0.65 ms of TensorE at N=16 on the step's critical path; same in the bwd).
            _segs, _r, _fo = [], 0, 0
            for _j, _f in enumerate(SMALL_F):
                _v, _h = _vocab_f[_f], HOT[_f]
                for _c in range(_h):
                    _segs.append((_r, _fo, _v, _j)); _r += _v
                _fo += _v
            _R0 = _r
            _WMODE = os.environ.get("RECSYS_SD_WEXP", "kernel")   # kernel (in-SBUF build, bit-exact) | mm | slice (slower)
            _WSLICE = _WMODE == "slice"
            _chunks = wexp_chunks([(_vocab_f[f], HOT[f]) for f in SMALL_F], D)

            def wexp_of(S):
                if not _WSLICE:
                    Sr = jnp.dot(Gm_j, S)                                                     # [R, D]
                    return (fld1h[:, :, None] * Sr[:, None, :]).reshape(R, -1).astype(jnp.bfloat16)
                Sb = S.astype(jnp.bfloat16)
                blocks = [jnp.pad(Sb[fo:fo + v], ((0, 0), (j * D, (NFs - 1 - j) * D))) for _, fo, v, j in _segs]
                if R > _R0:
                    blocks.append(jnp.zeros((R - _R0, NFs * D), jnp.bfloat16))
                return jnp.concatenate(blocks, 0)                                             # [R, NFs*D]

            def gw_to_gS(gw):
                g2 = jnp.sum(gw, 0)                                                           # [P, 1024]
                rows = jnp.concatenate([jnp.sum(g2[:, c:c + nfk * D].reshape(128, nfk, D) * m[:, :, None], 1)
                                        for c, nfk, m in blk], 0)                             # [R, D]
                if not _WSLICE:
                    return jnp.dot(Gm_j.T, rows)                                              # [VS, D]
                out, i = [], 0
                while i < len(_segs):                       # sum the hot copies of each field
                    r0, fo, v, j = _segs[i]
                    acc = rows[r0:r0 + v]
                    i += 1
                    while i < len(_segs) and _segs[i][3] == j:
                        acc = acc + rows[_segs[i][0]:_segs[i][0] + v]
                        i += 1
                    out.append(acc)
                return jnp.concatenate(out, 0)                                                # [VS, D]

            _ab = os.environ.get("RECSYS_SD_ABLK", "")

            @jax.custom_vjp
            def f(S, slocT):
                if "fwdk" in _ab:
                    return jnp.zeros((BL, NFs * D), jnp.bfloat16) + (1e-30 * (jnp.sum(slocT) + jnp.sum(wexp_of(S)))).astype(jnp.bfloat16)
                if _WMODE == "kernel":            # wexp built in SBUF from S (no XLA expansion on the critical path)
                    return call(small_pool_fwd_s, slocT, sel, vidc, S.astype(jnp.bfloat16), _chunks, pl["spans"], nc)
                return call(small_pool_fwd, slocT, sel, vidc, wexp_of(S), pl["spans"], nc)

            def f_fwd(S, slocT):
                return f(S, slocT), slocT

            def f_bwd(slocT, gout):
                if "bwdk" in _ab:
                    gw = jnp.zeros((nc, 128, 1024), jnp.float32) + 1e-30 * (jnp.sum(gout.astype(jnp.float32)) + jnp.sum(slocT))
                else:
                    gw = call(small_pool_bwd, gout.astype(jnp.bfloat16), slocT, sel, vidr, pl["spans"], pl["packs"], nc)
                if "glue" in _ab:
                    return jnp.zeros((VS_, D), jnp.float32) + 1e-30 * jnp.sum(gw), None
                return gw_to_gS(gw), None

            f.defvjp(f_fwd, f_bwd)
            _SPK["f"] = f
            _SPK["soff"] = jnp.asarray(S_OFF)
        if SD_HOSTT:
            return [_SPK["f"](S, sid)]                 # sid is already slocT [NS, BL] fp16 (host-built)
        sloc = jnp.where(sw > 0, sid - _SPK["soff"][None, :], -1)
        return [_SPK["f"](S, sloc.T.astype(jnp.float16))]

    def small_pool(S, sid, sw):
        """[BL, n_small_fields*D] pooled small-field embeddings via one-hot (multi-hot) matmuls on TensorE."""
        if not os.environ.get("RECSYS_SD_XLA") and jax.default_backend() != "cpu":
            return small_pool_nki(S, sid, sw)
        if sw is None:                       # host-built slocT [NS, BL] fp16 (local id, -1 = pad): reference path
            sl = sid.astype(jnp.int32).T
            sw = (sl >= 0).astype(jnp.float32)
            sid = jnp.maximum(sl, 0) + jnp.asarray(S_OFF)[None, :]
        if os.environ.get("RECSYS_SD_ABL"):
            return [jnp.zeros((BL, D), jnp.float32) + 0.0 * jnp.sum(S) for _ in _SF]
        Sb = S if os.environ.get("RECSYS_SD_BF16") is None else S.astype(jnp.bfloat16)
        mdt = Sb.dtype
        outs = []
        for f, k0, h, off, voc in _SF:
            io = jnp.arange(voc, dtype=jnp.int32)
            M = None
            for k in range(h):
                m = ((sid[:, k0 + k, None] - off) == io[None, :]).astype(mdt) * sw[:, k0 + k, None].astype(mdt)
                M = m if M is None else M + m
            outs.append(jnp.dot(M, Sb[off:off + voc], preferred_element_type=jnp.float32))
        return outs

    def nki_step_sd(F, ACC, tv, ntv, os_, w, dense, label, slot, perm, cont, ends, loc, sid, sw=None):
        (Fl, S), (Al, SA) = (F[0][0], F[1]), (ACC[0][0], ACC[1])
        w, dense, label, slot, perm, cont, ends, loc, sid = (x[0] for x in (w, dense, label, slot, perm, cont, ends, loc, sid))
        sw = sw[0] if sw is not None else None
        if FA_JOINT:                       # Fl is [VLT, 2D] = [table | accumulator]; one gather of both
            fa_rows = jnp.take(Fl, loc, axis=0, mode=_TAKE_MODE)
            rows_own, acc_old = fa_rows[:, :D], fa_rows[:, D:]
        else:
            rows_own = jnp.take(Fl, loc, axis=0, mode=_TAKE_MODE)
        E = jax.lax.all_gather(rows_own, "dp", tiled=True)
        if a.ablate == "nkifwd":           # profiling: no sparse forward gather (zeros, keeps a dependency)
            pooled_l = jnp.zeros((BL, len(HOT_L) * D), jnp.float32) + 1e-30 * jnp.sum(E)
        elif jax.default_backend() == "cpu":
            r = jnp.take(E, slot.reshape(BL, PFT), axis=0) * w[:, :, None]
            segs, o = [], 0
            for h in HOT_L:
                segs.append(jnp.sum(r[:, o:o + h], axis=1)); o += h
            pooled_l = jnp.concatenate(segs, axis=-1)
        elif LNC2 and not os.environ.get("RECSYS_EMBFWD_1"):
            pooled_l = _nki_emb_fwd[2](E, slot.reshape(BL, PFT), w, HOT_L)      # both physical cores
        else:
            pooled_l = _nki_emb_fwd(E, slot.reshape(BL, PFT), w, HOT_L)

        def lf(tv, pooled_l, S):
            sp = small_pool(S, sid, sw)
            if os.environ.get("RECSYS_SD_INTERLEAVE"):
                ch = [None] * len(HOT)
                for j, f in enumerate(LARGE_F):
                    ch[f] = pooled_l[:, j * D:(j + 1) * D]
                spl = [sp[0][:, j * D:(j + 1) * D] for j in range(len(SMALL_F))] if len(sp) == 1 else sp
                for j, o in enumerate(spl):
                    ch[SMALL_F[j]] = o.astype(jnp.float32)
                pooled = jnp.concatenate(ch, axis=-1)
            elif os.environ.get("RECSYS_SD_CONCAT"):
                # grouped field order [large..., small...]: same model up to a fixed permutation of the first
                # bottom-layer weight rows (iid init), avoids a 35-way interleaved concat
                pooled = jnp.concatenate([pooled_l.astype(sp[0].dtype)] + sp, axis=-1)
            else:
                pooled = [pooled_l] + sp            # same order, no concat: first Dense as a sum of part matmuls
            logits, ntv2 = tower.stateless_call(tv, ntv, None, None, dense, pooled_in=pooled)
            return bce(logits.astype(jnp.float32), label), ntv2

        (loss, ntv2), (g, gp, gS) = jax.value_and_grad(lf, argnums=(0, 1, 2), has_aux=True)(tv, pooled_l, S)
        gpf = gp.astype(jnp.float32).reshape(BL, len(HOT_L), D)
        _late = not os.environ.get("RECSYS_EARLY_DP")      # apply 1/DP after the reduce-scatter (fewer elements)
        _sc = 1.0 if _late else 1.0 / DP
        if all(h == 1 for h in HOT_L) and os.environ.get("RECSYS_NO_W"):   # profiling only: ignore pad weights
            grow = gpf.reshape(-1, D) * _sc
        elif all(h == 1 for h in HOT_L):                   # single-hot sparse fields: slot == field, no expansion
            grow = (gpf * (w[:, :, None] * _sc)).reshape(-1, D)
        else:
            field_of_slot = np.repeat(np.arange(len(HOT_L)), HOT_L)
            grow = (jnp.take(gpf, field_of_slot, axis=1) * (w[:, :, None] * _sc)).reshape(-1, D)
        if OWNER_SEG:
            # owner segsum: gather every core's row grads, each owner reduces only its own slots (no
            # reduce-scatter; the end-gather covers UP/DP slots instead of UP)
            grow_all = jax.lax.all_gather(grow, "dp", tiled=True)                    # [DP*N_LOCAL, D]
            if jax.default_backend() == "cpu":
                pidx = jax.lax.axis_index("dp")
                gl = jnp.concatenate([grow_all, jnp.zeros((1, D), grow_all.dtype)])
                xs = jnp.take(gl, perm, axis=0) * (jnp.arange(perm.shape[0]) < 0)[:, None]   # unused on cpu
                red = None
                sl_all = jax.lax.all_gather(slot, "dp", tiled=True)
                k0 = pidx * (UP // DP)
                loc_s = sl_all - k0
                okm = (loc_s >= 0) & (loc_s < UP // DP)
                red_own = jax.ops.segment_sum(jnp.where(okm[:, None], grow_all, 0.0), jnp.where(okm, loc_s, 0),
                                              num_segments=UP // DP) + 0.0 * jnp.sum(xs)
            else:
                red_own = (_nki_segsum_scan_l2[2](grow_all, perm, cont, ends, UP // DP) if LNC2
                           else _nki_segsum_scan(grow_all, perm, cont, ends, UP // DP))
            red = jnp.zeros((1, D), jnp.float32)
        elif jax.default_backend() == "cpu":
            red = jax.ops.segment_sum(grow, slot, num_segments=UP)
        elif a.ablate == "nosegsum":
            red = jnp.zeros((UP, D), jnp.float32) + jnp.sum(grow) * 1e-30
        else:
            red = (_nki_segsum_scan_l2[2](grow, perm, cont, ends, UP) if LNC2
                   else _nki_segsum_scan(grow, perm, cont, ends, UP))
        if a.adam_flat and os.environ.get("RECSYS_FLAT_PSUM2"):
            g = _unflat(jax.lax.psum(_flat(g) * (1.0 / DP), "dp"))
        else:
            g = jax.tree.map(lambda x: jax.lax.psum(x / DP, "dp"), g)
        gS = jax.lax.psum(gS.astype(jnp.float32) / DP, "dp")
        loss = jax.lax.psum(loss, "dp") / DP
        if a.ablate == "nkinobwd":         # profiling: no sparse backward (segsum, reduce-scatter, owner update)
            SA = SA + gS * gS
            S = S - a.emb_lr * gS * jax.lax.rsqrt(SA)
            upd, os_ = opt.update(g, os_, tv)
            return (Fl[None], S), (Al[None], SA), optax.apply_updates(tv, upd), ntv2, os_, loss + 1e-30 * jnp.sum(red)
        if a.ablate == "noscatter":        # profiling: reduce-scatter but no owner take/set
            red_s = jax.lax.psum_scatter(red, "dp", scatter_dimension=0, tiled=True)
            SA = SA + gS * gS
            S = S - a.emb_lr * gS * jax.lax.rsqrt(SA)
            upd, os_ = opt.update(g, os_, tv)
            return (Fl[None], S), (Al[None], SA), optax.apply_updates(tv, upd), ntv2, os_, loss + 1e-30 * jnp.sum(red_s)
        red_s = red_own if OWNER_SEG else jax.lax.psum_scatter(red, "dp", scatter_dimension=0, tiled=True)
        if _late:
            red_s = red_s * (1.0 / DP)
        if a.adagrad == "nki" and jax.default_backend() != "cpu":
            # fused NKI: gather Al rows, update, write Al in place (owner-only), return new rows; then set Fl rows
            new, Al = (_nki_fadagrad[2] if LNC2 else _nki_fadagrad)(Fl, Al, red_s, loc, float(a.emb_lr))
            Fl = (_nki_rows_set_b[2] if (LNC2 and os.environ.get("RECSYS_RSET_L2")) else _nki_rows_set_b)(Fl, loc, new)
        elif FA_JOINT:
            acc = acc_old + red_s * red_s
            new = rows_own - a.emb_lr * red_s * jax.lax.rsqrt(acc)
            Fl = Fl.at[loc].set(jnp.concatenate([new, acc], axis=1), unique_indices=True, mode=_SET_MODE)
        else:
            acc = jnp.take(Al, loc, axis=0, mode=_TAKE_MODE) + red_s * red_s
            new = rows_own - a.emb_lr * red_s * jax.lax.rsqrt(acc)
            Al = Al.at[loc].set(acc, unique_indices=True, mode=_SET_MODE)
            Fl = Fl.at[loc].set(new, unique_indices=True, mode=_SET_MODE)
        SA = SA + gS * gS                                     # dense Adagrad: untouched rows have gS = 0 -> no-op
        S = S - a.emb_lr * gS * jax.lax.rsqrt(SA)
        upd, os_ = opt.update(g, os_, tv)
        return (Fl[None], S), (Al[None], SA), optax.apply_updates(tv, upd), ntv2, os_, loss


mesh = Mesh(np.array(jax.devices()[:DP]), ("dp",))
rep = P()
shd = P("dp")
step_fn = shard_map(local_step, mesh=mesh,
                    in_specs=(rep, rep, rep, rep, rep, shd, shd, shd, shd, shd, shd, shd, rep),
                    out_specs=(rep, rep, rep, rep, rep, rep), check_vma=False) if DP > 1 else local_step
if a.emb == "nki" and a.table == "sharded" and SMALL_F:
    step = jax.jit(shard_map(nki_step_sd, mesh=mesh, in_specs=((shd, rep), (shd, rep), rep, rep, rep) + (shd,) * (9 if SD_HOSTT else 10),
                             out_specs=((shd, rep), (shd, rep), rep, rep, rep, rep), check_vma=False),
                   donate_argnums=(0, 1, 2, 3, 4))
elif a.emb == "nki" and a.table == "sharded":
    step = jax.jit(shard_map(nki_step_sh, mesh=mesh, in_specs=(shd, shd, rep, rep, rep) + (shd,) * 8,
                             out_specs=(shd, shd, rep, rep, rep, rep), check_vma=False), donate_argnums=(0, 1, 2, 3, 4))
elif a.emb == "nki" and DP == 1:
    step = jax.jit(nki_step, donate_argnums=(2, 3, 4))
elif a.emb == "nki":
    _ins = (rep, rep, rep, rep, rep, shd, shd, shd, shd, shd) + ((shd, shd, shd) if a.segsum == "scan" else ()) + (rep,)
    step = jax.jit(shard_map(nki_step, mesh=mesh, in_specs=_ins,
                             out_specs=(rep, rep, rep, rep, rep, rep), check_vma=False), donate_argnums=(2, 3, 4))
elif a.dedup == "device":
    assert DP == 1, "--dedup device supports --dp 1 only"
    step = jax.jit(device_step, donate_argnums=(0, 1, 2, 3, 4) if jax.default_backend() == "gpu" else (2, 3, 4))
elif DP == 1:
    step = jax.jit(local_step, donate_argnums=(2, 3, 4))      # NOT F/ACC: a donated scatter-add operand comes back zeroed on Neuron
else:
    step = jax.jit(step_fn, donate_argnums=(2, 3, 4))


@jax.jit
def predict(F, tv, ntv, fid, w, dense):
    rows = jnp.take(F, fid.reshape(-1), axis=0).reshape(fid.shape[0], FT, D)
    if SMALL_F and not os.environ.get("RECSYS_SD_INTERLEAVE"):
        # training feeds pooled fields grouped [large..., small...]; match that order here
        r = rows * w[:, :, None]
        segs, o = [], 0
        for h in HOT:
            segs.append(jnp.sum(r[:, o:o + h], axis=1)); o += h
        pooled = jnp.concatenate([segs[f] for f in LARGE_F + SMALL_F], axis=-1)
        logits, _ = tower.stateless_call(tv, ntv, None, None, dense, pooled_in=pooled)
        return jax.nn.sigmoid(logits.astype(jnp.float32))
    logits, _ = tower.stateless_call(tv, ntv, rows, w, dense)
    return jax.nn.sigmoid(logits.astype(jnp.float32))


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


def _full_table(Fs):
    """[DP, VLT, D] shards -> [V + UP, D] full table (row r from shard r % DP, local r // DP)."""
    Fs = np.asarray(Fs)
    full = np.zeros((V + UP, D), np.float32)
    for c in range(DP):
        rows = np.arange(c, V, DP)
        full[rows] = Fs[c, :len(rows)]
    return full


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
    if a.table == "sharded" and SMALL_F:
        full = _full_table(np.asarray(F[0])[..., :D] if FA_JOINT else F[0])
        full[SROWS] = np.asarray(F[1])
        F1 = jax.device_put(full, dev)
    elif a.table == "sharded":
        F1 = jax.device_put(_full_table(F), dev)
    else:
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
if a.table == "sharded":
    us_ = UP // DP
    VLT = VL + us_
    Fsh = np.zeros((DP, VLT, D), np.float32)
    for c in range(DP):
        rows = np.arange(c, V, DP)
        Fsh[c, :len(rows)] = F0[rows]
    ACCsh = np.full((DP, VLT, D), 0.1, np.float32)
    if FA_JOINT:
        Fsh = np.concatenate([Fsh, ACCsh], axis=2)            # [DP, VLT, 2D]
        ACCsh = np.zeros((DP, 1, D), np.float32)              # unused placeholder
    F, ACC = put_s(Fsh), put_s(ACCsh)
    del Fsh, ACCsh
    if SMALL_F:
        F = (F, put_r(F0[SROWS].copy()))
        ACC = (ACC, put_r(np.full((VS, D), 0.1, np.float32)))
        log(event="small_dense", small_fields=len(SMALL_F), small_rows=VS, sparse_slots=PFT)
else:
    F, ACC = put_r(F0), put_r(ACC0)
tv, ntv, os_ = put_r(tv0), put_r(ntv0), put_r(os0)

if a.lower_only:
    p = prep(train["cat"][:B], train["dense"][:B], train["label"][:B])
    keys = ("fid", "w", "dense", "label") if a.dedup == "device" else ("fid", "w", "dense", "label", "perm", "st", "en")
    args = [put_s(p[k]) for k in keys] + ([] if a.dedup == "device" else [put_r(p["uq"])])
    open(a.lower_only, "w").write(step.lower(F, ACC, tv, ntv, os_, *args).as_text())
    log(event="lowered", path=a.lower_only)
    sys.exit(0)
if a.device_resident and not a.bench_fixed:
    a.bench_fixed = len(train["label"]) // B          # every distinct batch of the epoch, in streaming order
    os.environ["RECSYS_BENCH_DEVCACHE"] = "1"
loader = Loader(train, total, rng)
t_last, wait_tot, losses = time.time(), 0.0, []
t_start = time.time()
if a.emb == "nki" and a.table == "sharded":
    _KEYS = ("w", "dense", "label", "slot", "perm", "cont", "ends", "loc") + (
        (("slocT",) if SD_HOSTT else ("sid", "sw")) if SMALL_F else ())
elif a.emb == "nki":
    _KEYS = ("fid", "w", "dense", "label", "slot") + (("perm", "cont", "ends") if a.segsum == "scan" else ())
elif a.dedup == "device":
    _KEYS = ("fid", "w", "dense", "label")
else:
    _KEYS = ("fid", "w", "dense", "label", "perm", "st", "en")


def _to_device(p):
    if a.table == "sharded":
        return [put_s(p[k]) for k in _KEYS]
    return [put_s(p[k]) for k in _KEYS] + ([] if a.dedup == "device" else [put_r(p["uq"])])


def _device_batches(it):
    """--prefetch-device N: keep N batches already transferred (device_put is async) ahead of the step.
    --put-thread: do the device_put calls on a background thread so the main thread only dispatches steps."""
    import collections
    if a.put_thread:
        q2 = queue.Queue(max(2, a.prefetch_device))

        def put_worker():
            for p in it:
                q2.put((p, _to_device(p)))
            q2.put(None)

        threading.Thread(target=put_worker, daemon=True).start()
        while True:
            x = q2.get()
            if x is None:
                return
            yield x
    q = collections.deque()
    for p in it:
        q.append((p, _to_device(p)))
        if len(q) > a.prefetch_device:
            yield q.popleft()
    while q:
        yield q.popleft()


_stream = _device_batches(loader) if a.prefetch_device > 0 else ((p, None) for p in loader)
T_PUT = [0.0, 0]
T_WAIT = [0.0]


def _timed(it):
    while True:
        t = time.time()
        try:
            x = next(it)
        except StopIteration:
            return
        T_WAIT[0] += time.time() - t
        yield x


_DEVCACHE = {}
for i, (p, _pre) in enumerate(_timed(iter(_stream))):
    tw = time.time()
    if (os.environ.get("RECSYS_BENCH_DEVCACHE") or a.device_resident) and a.bench_fixed:   # reuse device-resident args
        k = i % a.bench_fixed
        if k not in _DEVCACHE:
            _DEVCACHE[k] = _pre if _pre is not None else _to_device(p)
        args = _DEVCACHE[k]
    elif "_dev" in p:
        args = p["_dev"]
    else:
        args = _pre if _pre is not None else _to_device(p)
    T_PUT[0] += time.time() - tw
    T_PUT[1] += 1
    F, ACC, tv, ntv, os_, loss = step(F, ACC, tv, ntv, os_, *args)
    if i < 3 or (i + 1) % a.log_every == 0 or i == total - 1:
        lv = float(loss)
        losses.append((i, lv))
        now = time.time()
        n = 1 if i < 3 else a.log_every
        log(event="train", step=i + 1, loss=lv, unique=int(p["U"]), put_ms=round(T_PUT[0] * 1e3 / max(1, T_PUT[1]), 2),
            wait_ms=round(T_WAIT[0] * 1e3 / max(1, T_PUT[1]), 2),
            ms_per_step=round((now - t_last) * 1e3 / n, 2), samples_per_s=round(B * n / (now - t_last)))
        t_last = now
    if a.eval_every and (i + 1) % a.eval_every == 0:
        evaluate(F, tv, ntv, f"step{i + 1}")
        t_last = time.time()
jax.block_until_ready(F)
wall = time.time() - t_start
log(event="done", steps=total, wall_s=round(wall, 1), samples_per_s_overall=round(total * B / wall),
    up_overflow_steps=OVERFLOW[0], up_overflow_rows=OVERFLOW[1], owner_cap_dropped=OWN_OV[0])
final = evaluate(F, tv, ntv, "final")
if a.save:
    if a.table == "sharded" and SMALL_F:
        _Fs = np.asarray(F[0]); _As = np.asarray(ACC[0])
        if FA_JOINT:
            _Fs, _As = _Fs[..., :D], _Fs[..., D:]
        _Ff, _Af = _full_table(_Fs), _full_table(_As)
        _Ff[SROWS] = np.asarray(F[1]); _Af[SROWS] = np.asarray(ACC[1])
    elif a.table == "sharded":
        _Ff, _Af = _full_table(F), _full_table(ACC)
    else:
        _Ff, _Af = np.asarray(F), np.asarray(ACC)
    np.savez(os.path.join(a.out, "ckpt.npz"), F=_Ff[:V], ACC=_Af[:V],
             **{f"tv{i}": np.asarray(x) for i, x in enumerate(tv)})
json.dump({"final": final, "steps": total, "wall_s": wall, "cfg": cfg, "args": vars(a)},
          open(os.path.join(a.out, "summary.json"), "w"), indent=1)
