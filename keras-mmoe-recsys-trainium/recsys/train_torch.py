"""PyTorch trainer for the same spec-driven recommender (Keras 3 model on KERAS_BACKEND=torch, or a plain torch
port), on Trainium via PyTorch Native (torch-neuronx, torch.compile(backend="neuron")) or on CPU.

Same data, shuffling, model math, optimizers and eval as train.py (JAX), so AUC is directly comparable.

Embedding update modes (--emb):
  dense   : nn.Parameter table, autograd through F.embedding, dense Adagrad over the whole table (the "as written" way)
  rowwise : the table is a plain tensor. The host dedups the batch (np.unique), the device gathers the batch's unique
            rows, the compiled forward/backward takes the gathered rows [B, FT, D] as a grad-requiring input (so autograd
            has no scatter), and the update reduces the row grads with a host-built sorted plan
            (perm / cumsum / segment ends) and applies row-wise Adagrad to the unique rows only (index_copy).

Usage (trn2, 1 core):
  source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate
  NEURON_LOGICAL_NC_CONFIG=2 NEURON_RT_VISIBLE_CORES=0 python train_torch.py --data ~/data/kuairand1k --out runs/t \
      --batch 4096 --emb-dim 12 --pad-id 0 --emb rowwise
Multi-core: torchrun --nproc_per_node 4 train_torch.py ... --batch <global> (DDP-style all_reduce, backend="neuron")
"""
import argparse
import json
import os
import queue
import sys
import threading
import time

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--batch", type=int, default=4096, help="global batch")
ap.add_argument("--emb-dim", type=int, default=12)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--max-steps", type=int, default=0)
ap.add_argument("--lr", type=float, default=1e-3)
ap.add_argument("--emb-lr", type=float, default=0.05)
ap.add_argument("--pad-id", type=int, default=-1)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--device", default="neuron")
ap.add_argument("--impl", default="keras", choices=["keras", "torch"], help="Keras 3 Tower on torch, or plain torch")
ap.add_argument("--emb", default="rowwise", choices=["dense", "rowwise"])
ap.add_argument("--compile", default="neuron", help="torch.compile backend, or none (eager)")
ap.add_argument("--tower-dtype", default="float32", choices=["float32", "bfloat16"])
ap.add_argument("--up-cap", type=int, default=0, help="padded unique-row count per core (0 = auto)")
ap.add_argument("--log-every", type=int, default=50)
ap.add_argument("--eval-rows", type=int, default=0)
ap.add_argument("--eval-split", default="valid")
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--prefetch", type=int, default=8)
ap.add_argument("--cfg", default="", help="JSON overrides of model.DEFAULT_CFG")
ap.add_argument("--small-dense", type=int, default=0,
                help="fields with vocab <= N: dense table pooled by the NKI one-hot kernel (nki/small_pool.py); only the "
                     "larger fields use the sparse gather / segsum / row-wise update (needs --emb-fwd nki --segsum nki)")
ap.add_argument("--table", default="replicated", choices=["replicated", "sharded"],
                help="sharded: each rank owns rows id %% W == rank (joint [table | acc]); unique rows are all-gathered, "
                     "slot grads all-gathered and reduced by the owner (NKI owner segsum); no replicated update")
ap.add_argument("--emb-fwd", default="xla", choices=["xla", "nki"],
                help="nki: forward gather + pool with nki/emb_fwd.py (via nki_op); the tower takes pooled fields")
ap.add_argument("--segsum", default="index_add", choices=["index_add", "nki"],
                help="nki: per-unique-row grad reduce with the NKI sorted-scan kernel (nki/segsum_scan.py, LNC=2)")
a = ap.parse_args()

WORLD = int(os.environ.get("WORLD_SIZE", "1"))
RANK = int(os.environ.get("RANK", "0"))
if WORLD > 1:     # 4 ranks share a 12-vCPU host: keep torch's CPU thread pools small (measured -0.5 ms/step)
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")
# NRT completion threads busy-poll by default; off saves host CPU for dispatch (measured 14.63 -> 14.14 ms/step)
os.environ.setdefault("NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION", "0")
os.environ["KERAS_BACKEND"] = "torch"                # model.py imports keras; torch backend either way
os.environ["KERAS_TORCH_DEVICE"] = "cpu"               # build on CPU (Neuron rejects seeded torch.Generator), move after
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as Fn  # noqa: E402

if a.device == "neuron":
    import torch_neuronx  # noqa: F401,E402
if WORLD > 1:
    import torch.distributed as dist  # noqa: E402
    dist.init_process_group(backend="neuron" if a.device == "neuron" else "gloo")
DEV = torch.device(a.device)
if os.environ.get("RECSYS_T_PINMAIN"):          # pin this rank's main (dispatch) thread to core RANK; loaders elsewhere
    try:
        os.sched_setaffinity(0, {RANK})
    except Exception:  # noqa: BLE001
        pass
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

os.makedirs(a.out, exist_ok=True)
LOG = open(os.path.join(a.out, "log.jsonl"), "a") if RANK == 0 else None


def log(**kw):
    if RANK and kw.get("event") != "host":
        return
    if RANK:
        print(json.dumps(kw), flush=True)
        return
    kw["t"] = time.time()
    LOG.write(json.dumps(kw) + "\n")
    LOG.flush()
    print(json.dumps(kw), flush=True)


# ---------------------------------------------------------------- data (identical to train.py)
spec = json.load(open(os.path.join(a.data, "spec.json")))
HOT = [f["hotness"] for f in spec["categorical"]]
FT = int(sum(HOT))
if spec.get("id_space", "global") == "global":
    V = int(spec["total_vocab"])
    LO = np.zeros(FT, np.int64)
    HI = np.full(FT, V - 1, np.int64)
else:
    vocabs = [f["max_id"] + 1 for f in spec["categorical"]]
    offs = np.cumsum([0] + vocabs[:-1])
    LO = np.repeat(offs, HOT)
    HI = np.repeat(offs + np.array(vocabs) - 1, HOT)
    V = int(sum(vocabs))
B = a.batch
assert B % WORLD == 0
BL = B // WORLD
_vocab_f = ([f["max_id"] + 1 for f in spec["categorical"]] if spec.get("id_space", "global") != "global"
            else [V] * len(HOT))
SMALL_F = [i for i, v in enumerate(_vocab_f) if a.small_dense and v <= a.small_dense]
LARGE_F = [i for i in range(len(HOT)) if i not in SMALL_F]
_slot0 = np.cumsum([0] + HOT[:-1])
SSLOTS = np.array([_slot0[f] + k for f in SMALL_F for k in range(HOT[f])], np.int64)
LSLOTS = np.array([_slot0[f] + k for f in LARGE_F for k in range(HOT[f])], np.int64)
HOT_L = [HOT[f] for f in LARGE_F]
HOT_S = [HOT[f] for f in SMALL_F]
PFT = len(LSLOTS) if SMALL_F else FT               # slots per sample on the sparse path
if SMALL_F:
    assert a.emb_fwd == "nki" and a.segsum == "nki" and a.emb == "rowwise", "--small-dense needs the NKI path"
    _soff = np.cumsum([0] + [_vocab_f[f] for f in SMALL_F[:-1]])
    S_OFF = np.concatenate([[_soff[j]] * HOT[f] for j, f in enumerate(SMALL_F)]).astype(np.int32)
    S_VOC = np.concatenate([[_vocab_f[f]] * HOT[f] for f in SMALL_F]).astype(np.int32)
    VS = int(sum(_vocab_f[f] for f in SMALL_F))
D = a.emb_dim
T = spec["n_tasks"]
ND = spec["n_dense"]


def load(split):
    d = {k: np.load(os.path.join(a.data, f"{split}_{k}.npy"), mmap_mode="r") for k in ("dense", "cat", "label")}
    return {k: np.ascontiguousarray(v) for k, v in d.items()}


def fuse(cat):
    if spec.get("id_space", "global") == "global":
        return np.clip(cat, 0, V - 1).astype(np.int64)
    return np.clip(cat.astype(np.int64) + LO, LO, HI)


train = load("train")
def _size_up():
    """Padded unique-row count: 1.5x the max over 64 sampled batches, rounded to 4096 (like train.py); the step
    asserts if a batch ever exceeds it. Override with --up-cap."""
    if a.up_cap:
        return a.up_cap
    r = np.random.default_rng(1)
    n = len(train["label"])
    cols = LSLOTS if SMALL_F else slice(None)
    mx = max(len(np.unique(fuse(train["cat"][np.sort(r.choice(n, B, replace=False))])[:, cols])) for _ in range(64))
    return int(min(np.ceil(B * PFT / 4096) * 4096, np.ceil(1.5 * mx / 4096) * 4096))


UP = _size_up()
if a.segsum == "nki":                                  # NKI scan: UP and N must tile by 2*G = 4096
    UP = int(np.ceil(UP / 4096) * 4096)
SHARD = a.table == "sharded"
if SHARD:
    assert WORLD > 1 and a.emb_fwd == "nki" and a.segsum == "nki" and a.emb == "rowwise"
    UP = int(np.ceil(UP / (4096 * WORLD)) * 4096 * WORLD)   # owner groups of us = UP/W slots, each a multiple of 4096
    US = UP // WORLD
    VL = -(-V // WORLD)                                    # local rows per shard (id // W)
    OWN_CAP = int(np.ceil(1.125 * BL * PFT / 4096) * 4096)
NSCAN = int(np.ceil(BL * PFT / 4096) * 4096)
PAD_ROW = V                                              # table has UP extra zero rows (pad targets, never trained)


_CL = {}


_CLIB_LOCK = threading.Lock()


def _clib():
    with _CLIB_LOCK:
        return _clib_locked()


def _clib_locked():
    if "lib" not in _CL:
        import ctypes
        import subprocess
        import tempfile
        src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_native", "prep_fast.c")
        so = os.path.join(tempfile.gettempdir(), f"recsys_prep_fast_t_{os.getuid()}.so")
        if not os.path.exists(so) or os.path.getmtime(so) < os.path.getmtime(src):
            tmp = f"{so}.{os.getpid()}.tmp"              # per-process temp name: ranks compile concurrently
            flags = ["-fopenmp"] if os.environ.get("RECSYS_T_PREP6") == "1" else []
            subprocess.run(["cc", "-O3", *flags, "-shared", "-fPIC", "-o", tmp, src], check=True, capture_output=True)
            os.replace(tmp, so)
        lib = ctypes.CDLL(so)
        lib.prep_all.argtypes = ([ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p,
                                  ctypes.c_int32] + [ctypes.c_void_p] * 9)
        lib.prep_all.restype = ctypes.c_int64
        _CL["lib"] = lib
        _CL["lo"] = np.ascontiguousarray(LO, dtype=np.int32)
        _CL["hi"] = np.ascontiguousarray(HI, dtype=np.int32)
    return _CL["lib"]


_TLS = threading.local()


def _clib_scan():
    import ctypes
    lib = _clib()
    if "scan" not in _CL:
        lib.scan_plan.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32] + [ctypes.c_void_p] * 4
        lib.scan_plan.restype = None
        _CL["scan"] = lib.scan_plan
    return _CL["scan"]


def prep_c(ix):
    """C prep (nki segsum path): global-batch dedup (unique rows grouped by owner id % WORLD), inverse, and this
    rank's sorted scan plan, in one call (~8x faster than the numpy prep)."""
    lib = _clib()
    tl = _TLS.__dict__
    if "last" not in tl:
        tl["last"] = np.zeros(V, np.int32)
        tl["slot"] = np.zeros(V, np.int32)
        tl["start"] = np.empty(UP + 1, np.int32)
    cat = np.ascontiguousarray(train["cat"][ix], dtype=np.int32)
    n = B * FT
    fid = np.empty(n, np.int32); w = np.empty(n, np.float32); inv = np.empty(n, np.int32)
    uq = np.empty(UP, np.int32)
    perm = np.empty(n, np.int32); cont = np.empty(n, np.float32); ends = np.empty(WORLD * UP, np.int32)
    ov = np.zeros(1, np.int64)
    # dedup with one owner group (DP=1 in prep_fast), scan plans per rank slice (DP=WORLD) -- prep_all does both with
    # one DP, so call it with DP = WORLD only for the plans: emulate by passing WORLD and UP*WORLD slots? simpler:
    # run dedup + plans for the whole batch as WORLD shards over a shared UP-slot space (owner grouping disabled
    # by making every id map to group 0: pass DP=1 and slice the plans ourselves below).
    U = lib.prep_all(cat.ctypes.data, B, FT, _CL["lo"].ctypes.data, _CL["hi"].ctypes.data, int(a.pad_id), 1, UP,
                     tl["last"].ctypes.data, tl["slot"].ctypes.data, int(V), fid.ctypes.data, w.ctypes.data,
                     inv.ctypes.data, uq.ctypes.data, perm.ctypes.data, cont.ctypes.data, ends.ctypes.data,
                     tl["start"].ctypes.data, ov.ctypes.data)
    assert ov[0] == 0, "unique rows exceed --up-cap"
    nl = BL * FT
    invr = np.ascontiguousarray(inv[RANK * nl:(RANK + 1) * nl])
    pr = np.empty(NSCAN, np.int32); cr = np.zeros(NSCAN, np.float32); er = np.empty(UP, np.int32)
    _clib_scan()(invr.ctypes.data, nl, UP, pr.ctypes.data, cr.ctypes.data, er.ctypes.data, tl["start"].ctypes.data)
    pr[nl:] = np.arange(NSCAN - nl) % nl
    cr[nl:] = 0.0
    emp = er >= nl
    er[emp] = NSCAN + np.arange(int(emp.sum())) % 128                 # empty slots -> the 128 zero rows
    r0 = RANK * BL
    uq64 = uq.astype(np.int64)
    pads = uq64 >= V
    uq64[pads] = V + (np.arange(UP)[pads] % UP)                       # distinct pad rows
    return {"dense": train["dense"][ix[r0:r0 + BL]].astype(np.float32),
            "label": train["label"][ix[r0:r0 + BL]].astype(np.float32),
            "w": w.reshape(B, FT)[r0:r0 + BL], "inv": inv.reshape(B, FT)[r0:r0 + BL].astype(np.int64),
            "inv32": np.ascontiguousarray(inv.reshape(B, FT)[r0:r0 + BL]),
            "uq": uq64, "perm": pr, "cont": cr, "ends": er, "U": int(U)}


def prep_c2(ix):
    """One C call: global dedup (single pass, epoch stamps) + this rank's inverse / weights / dense / labels and its
    sorted scan plan. Same results as prep_c up to the (arbitrary) unique-slot order."""
    import ctypes
    lib = _clib()
    with _CL_LOCK:
        _init_pt(lib, ctypes)
    tl = _TLS.__dict__
    if "stamp" not in tl:
        tl["stamp"] = np.zeros(V, np.int32); tl["slot2"] = np.zeros(V, np.int32)
        tl["start2"] = np.empty(UP + 1, np.int32); tl["epoch"] = 0
    return _prep_c2_body(ix, lib, tl)


_CL_LOCK = threading.Lock()


def _init_pt(lib, ctypes):
    if SMALL_F and "pt2" not in _CL:
        lib.prep_torch2.argtypes = ([ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
                                     ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                     ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
                                     ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                     ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
                                     ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64] + [ctypes.c_void_p] * 8
                                    + [ctypes.c_int32, ctypes.c_void_p])
        lib.prep_torch2.restype = ctypes.c_int64
        _CL["lcols"] = np.ascontiguousarray(LSLOTS, dtype=np.int32)
        _CL["scols"] = np.ascontiguousarray(SSLOTS, dtype=np.int32)
        _CL["svoc"] = np.ascontiguousarray(S_VOC, dtype=np.int32)
        _CL["lo_l"] = np.ascontiguousarray(LO[LSLOTS], dtype=np.int32)
        _CL["hi_l"] = np.ascontiguousarray(HI[LSLOTS], dtype=np.int32)
        _CL["f16tab"] = np.arange(-1, 1 << 15, dtype=np.float32).astype(np.float16)
        _CL["pt2"] = True
    if "pt" not in _CL:
        lib.prep_torch.argtypes = ([ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
                                    ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                    ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_void_p,
                                    ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64] + [ctypes.c_void_p] * 8
                                   + [ctypes.c_int32, ctypes.c_void_p])
        lib.prep_torch.restype = ctypes.c_int64
        _CL["cat32"] = np.ascontiguousarray(train["cat"], dtype=np.int32)
        _CL["dense32"] = np.ascontiguousarray(train["dense"], dtype=np.float32)
        _CL["label32"] = np.ascontiguousarray(train["label"], dtype=np.float32)
        _CL["pt"] = True


def _prep_c2_body(ix, lib, tl):
    tl["epoch"] += 1
    ix64 = np.ascontiguousarray(ix, dtype=np.int64)
    if SMALL_F:
        return _prep_c2_small(ix64, lib, tl)
    nl = BL * FT
    o = {"w": np.empty((BL, FT), np.float32), "inv32": np.empty((BL, FT), np.int32),
         "dense": np.empty((BL, ND), np.float32), "label": np.empty((BL, T), np.float32),
         "uq": np.empty(UP, np.int64), "perm": np.empty(NSCAN, np.int32), "cont": np.empty(NSCAN, np.float32),
         "ends": np.empty(UP, np.int32)}
    U = lib.prep_torch(_CL["cat32"].ctypes.data, FT, _CL["dense32"].ctypes.data, ND, _CL["label32"].ctypes.data, T,
                       ix64.ctypes.data, B, RANK * BL, BL, _CL["lo"].ctypes.data, _CL["hi"].ctypes.data,
                       int(a.pad_id), UP, tl["stamp"].ctypes.data, tl["epoch"], tl["slot2"].ctypes.data, int(V),
                       o["uq"].ctypes.data, o["w"].ctypes.data, o["inv32"].ctypes.data, o["dense"].ctypes.data,
                       o["label"].ctypes.data, o["perm"].ctypes.data, o["cont"].ctypes.data, o["ends"].ctypes.data,
                       NSCAN, tl["start2"].ctypes.data)
    assert U >= 0, "unique rows exceed --up-cap"
    o["inv"] = o["inv32"].astype(np.int64)
    o["U"] = int(U)
    return o


def _prep_c2_small(ix64, lib, tl):
    NS = len(SSLOTS)
    o = {"w": np.empty((BL, PFT), np.float32), "inv32": np.empty((BL, PFT), np.int32),
         "dense": np.empty((BL, ND), np.float32), "label": np.empty((BL, T), np.float32),
         "uq": np.empty(UP, np.int64), "perm": np.empty(NSCAN, np.int32), "cont": np.empty(NSCAN, np.float32),
         "ends": np.empty(UP, np.int32), "slocT": np.empty((NS, BL), np.float16)}
    U = lib.prep_torch2(_CL["cat32"].ctypes.data, FT, _CL["lcols"].ctypes.data, PFT, _CL["scols"].ctypes.data, NS,
                        _CL["svoc"].ctypes.data, _CL["f16tab"].ctypes.data, o["slocT"].ctypes.data,
                        _CL["dense32"].ctypes.data, ND, _CL["label32"].ctypes.data, T,
                        ix64.ctypes.data, B, RANK * BL, BL, _CL["lo_l"].ctypes.data, _CL["hi_l"].ctypes.data,
                        int(a.pad_id), UP, tl["stamp"].ctypes.data, tl["epoch"], tl["slot2"].ctypes.data, int(V),
                        o["uq"].ctypes.data, o["w"].ctypes.data, o["inv32"].ctypes.data, o["dense"].ctypes.data,
                        o["label"].ctypes.data, o["perm"].ctypes.data, o["cont"].ctypes.data, o["ends"].ctypes.data,
                        NSCAN, tl["start2"].ctypes.data)
    assert U >= 0, "unique rows exceed --up-cap"
    o["U"] = int(U)
    return o


def _prep_shard(ix):
    return _prep_shard_all(ix, only=RANK)


def _prep_shard_all(ix, only=None):
    """Global dedup + owner plans once; returns the per-rank dicts (list of WORLD, or one if only is set)."""
    import ctypes
    lib = _clib()
    with _CL_LOCK:
        _init_pt(lib, ctypes)
        if "pt3" not in _CL:
            lib.prep_torch3.argtypes = ([ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p,
                                         ctypes.c_int32, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                                         ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int32,
                                         ctypes.c_void_p, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
                                         ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                         ctypes.c_void_p, ctypes.c_int32, ctypes.c_void_p, ctypes.c_int64]
                                        + [ctypes.c_void_p] * 6)
            lib.prep_torch3.restype = ctypes.c_int64
            lib.owner_plan.argtypes = [ctypes.c_void_p, ctypes.c_int64, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
                                       ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
            lib.owner_plan.restype = ctypes.c_int64
            if not SMALL_F:
                _CL["lcols"] = np.arange(FT, dtype=np.int32); _CL["scols"] = np.zeros(1, np.int32)
                _CL["svoc"] = np.ones(1, np.int32); _CL["lo_l"] = _CL["lo"]; _CL["hi_l"] = _CL["hi"]
                _CL["f16tab"] = np.arange(-1, 1 << 15, dtype=np.float32).astype(np.float16)
            _CL["pt3"] = True
    tl = _TLS.__dict__
    if "stamp" not in tl:
        tl["stamp"] = np.zeros(V, np.int32); tl["slot2"] = np.zeros(V, np.int32); tl["epoch"] = 0
        tl["ostart"] = np.empty(UP + 1, np.int32); tl["otmp"] = np.empty(B * PFT, np.int32)
    tl["epoch"] += 1
    ix64 = np.ascontiguousarray(ix, dtype=np.int64)
    NS = len(SSLOTS) if SMALL_F else 0
    o = {"w": np.empty((BL, PFT), np.float32), "inv32": np.empty((BL, PFT), np.int32),
         "dense": np.empty((BL, ND), np.float32), "label": np.empty((BL, T), np.float32),
         "uq": np.empty(UP, np.int64)}
    if SMALL_F:
        o["slocT"] = np.empty((NS, BL), np.float16)
    invg = np.empty(B * PFT, np.int32)
    ranks = [only] if only is not None else list(range(WORLD))
    extra = {}
    r_first = ranks[0]
    U = lib.prep_torch3(_CL["cat32"].ctypes.data, FT, _CL["lcols"].ctypes.data, PFT, _CL["scols"].ctypes.data, NS,
                        _CL["svoc"].ctypes.data, _CL["f16tab"].ctypes.data,
                        o["slocT"].ctypes.data if SMALL_F else None,
                        _CL["dense32"].ctypes.data, ND, _CL["label32"].ctypes.data, T, ix64.ctypes.data, B,
                        r_first * BL, BL, _CL["lo_l"].ctypes.data, _CL["hi_l"].ctypes.data, int(a.pad_id), WORLD, UP,
                        tl["stamp"].ctypes.data, tl["epoch"], tl["slot2"].ctypes.data, int(V), o["uq"].ctypes.data,
                        o["w"].ctypes.data, o["inv32"].ctypes.data, invg.ctypes.data, o["dense"].ctypes.data,
                        o["label"].ctypes.data)
    assert U >= 0, "owner group overflow: raise --up-cap"
    # owner plan for THIS rank's slots over all ranks' positions (rank-major = all_gather order)
    perm = np.empty((WORLD, OWN_CAP), np.int32); cont = np.empty((WORLD, OWN_CAP), np.float32)
    ends = np.empty((WORLD, US), np.int32)
    ov = lib.owner_plan(invg.ctypes.data, B * PFT, WORLD, UP, OWN_CAP, perm.ctypes.data, cont.ctypes.data,
                        ends.ctypes.data, tl["ostart"].ctypes.data, tl["otmp"].ctypes.data)
    assert ov == 0, "owner position cap overflow"
    outs = []
    for r_ in ranks:
        if r_ == r_first:
            orr = o
        else:     # per-sample fields for rank r_ (the C pass filled r_first's); slocT / w / inv from the global pass
            orr = _rank_slice(ix64, invg, r_)
        orr["perm"], orr["cont"], orr["ends"] = perm[r_].copy(), cont[r_].copy(), ends[r_].copy()
        u = o["uq"][r_ * US:(r_ + 1) * US]
        orr["loc"] = np.where(u < V, u // WORLD, VL + np.arange(US)).astype(_LOC_DT)
        orr["U"] = int(U)
        orr["uq"] = o["uq"]
        outs.append(orr)
    return outs[0] if only is not None else outs


def _rank_slice(ix64, invg, r_):
    """Rank r_'s per-sample inputs from the global inverse (no second dedup): w, inv32, dense, label, slocT."""
    sl = ix64[r_ * BL:(r_ + 1) * BL]
    cat = _CL["cat32"][sl]
    lc = cat[:, _CL["lcols"]]
    o = {"inv32": np.ascontiguousarray(invg.reshape(B, PFT)[r_ * BL:(r_ + 1) * BL]),
         "w": ((lc != a.pad_id) if a.pad_id >= 0 else np.ones(lc.shape, bool)).astype(np.float32),
         "dense": _CL["dense32"][sl], "label": _CL["label32"][sl]}
    if SMALL_F:
        sc = cat[:, _CL["scols"]]
        v = np.where(sc == a.pad_id, -1, np.clip(sc, 0, _CL["svoc"][None, :] - 1)) if a.pad_id >= 0 else \
            np.clip(sc, 0, _CL["svoc"][None, :] - 1)
        o["slocT"] = np.ascontiguousarray(v.T.astype(np.float16))
    return o


SHARE = os.environ.get("RECSYS_T_SHARE", "0") == "1" and WORLD > 1 and a.table == "sharded"   # measured slower than per-rank prep
_SHM_DIR = f"/dev/shm/recsys_{os.environ.get('MASTER_PORT', '0')}"
if SHARE:
    os.makedirs(_SHM_DIR, exist_ok=True)


_PREP6 = os.environ.get("RECSYS_T_PREP6", "0") == "1"      # OpenMP per-sample phase (measured: no gain)
_SLOC_RM = os.environ.get("RECSYS_T_SLOCRM", "1") == "1"
_RAWROW = os.environ.get("RECSYS_T_RAWROW", "0") == "1"      # raw rows to device (measured slower: 14.7 vs 13.6 ms)   # small ids row-major int16; transposed on device
SHM = os.environ.get("RECSYS_T_SHM", "1") == "1" and WORLD > 1 and a.table == "sharded"   # rank 0 preps all ranks once
_SHM_SLOTS = int(os.environ.get("RECSYS_T_SLOTS", "8"))


# loc holds row indices < VL+US (~131k): int32 is sufficient and halves its H2D (0.52 -> 0.26 MB/rank/batch).
_LOC_DT = np.int32 if os.environ.get("RECSYS_T_LOC32", "1") == "1" else np.int64


def _slice_spec():
    """(name, shape, dtype) of each per-rank array produced by prep_torch4 for ONE rank."""
    NS = len(SSLOTS) if SMALL_F else 0
    sl = (("sraw", (BL, FT), np.int32) if _RAWROW else ("sloc", (BL, NS), np.int16)) if _SLOC_RM else ("slocT", (NS, BL), np.float16)
    return [("w", (BL, PFT), np.float32), ("inv32", (BL, PFT), np.int32), ("dense", (BL, ND), np.float32),
            ("label", (BL, T), np.float32), sl, ("uq", (UP,), np.int64),
            ("perm", (OWN_CAP,), np.int32), ("cont", (OWN_CAP,), np.float32), ("ends", (US,), np.int32),
            ("loc", (US,), _LOC_DT), ("U", (1,), np.int64)]


def _prep_all4(ix):
    """All ranks' inputs in ONE C pass (prep_torch4) + owner plans -> dict name -> array [W, ...]."""
    import ctypes
    lib = _clib()
    if "pt3" not in _CL:
        _prep_shard_all(ix, only=0)                            # initialises pt3 bindings / owner_plan (takes the lock)
    with _CL_LOCK:
        if "pt4" not in _CL:
            lib.prep_torch4.argtypes = lib.prep_torch3.argtypes
            lib.prep_torch4.restype = ctypes.c_int64
            lib.prep_torch5.argtypes = lib.prep_torch3.argtypes
            lib.prep_torch5.restype = ctypes.c_int64
            lib.prep_torch6.argtypes = lib.prep_torch3.argtypes
            lib.prep_torch6.restype = ctypes.c_int64
            _CL["pt4"] = True
    tl = _TLS.__dict__
    if "stamp" not in tl:
        tl["stamp"] = np.zeros(V, np.int32); tl["slot2"] = np.zeros(V, np.int32); tl["epoch"] = 0
        tl["ostart"] = np.empty(UP + 1, np.int32); tl["otmp"] = np.empty(B * PFT, np.int32)
    tl["epoch"] += 1
    ix64 = np.ascontiguousarray(ix, dtype=np.int64)
    NS = len(SSLOTS) if SMALL_F else 0
    _skip_uq = SHARD and os.environ.get("RECSYS_T_ALLKEYS", "0") != "1"   # uq is not consumed on the sharded path
    o = {k: np.empty((WORLD,) + sh, dt) for k, sh, dt in _slice_spec() if not (_skip_uq and k == "uq")}
    invg = np.empty(B * PFT, np.int32)
    uq = np.empty(UP, np.int64)
    if _RAWROW and "pt7" not in _CL:
        lib.prep_torch7.argtypes = lib.prep_torch3.argtypes
        lib.prep_torch7.restype = ctypes.c_int64
        _CL["pt7"] = True
    _fn = (lib.prep_torch7 if _RAWROW else (lib.prep_torch6 if _PREP6 else lib.prep_torch5)) if _SLOC_RM else lib.prep_torch4
    _slbuf = (o["sraw"] if _RAWROW else o["sloc"]) if _SLOC_RM else o["slocT"]
    U = _fn(_CL["cat32"].ctypes.data, FT, _CL["lcols"].ctypes.data, PFT, _CL["scols"].ctypes.data, NS,
                        _CL["svoc"].ctypes.data, _CL["f16tab"].ctypes.data, _slbuf.ctypes.data,
                        _CL["dense32"].ctypes.data, ND, _CL["label32"].ctypes.data, T, ix64.ctypes.data, B,
                        0, BL, _CL["lo_l"].ctypes.data, _CL["hi_l"].ctypes.data, int(a.pad_id), WORLD, UP,
                        tl["stamp"].ctypes.data, tl["epoch"], tl["slot2"].ctypes.data, int(V), uq.ctypes.data,
                        o["w"].ctypes.data, o["inv32"].ctypes.data, invg.ctypes.data, o["dense"].ctypes.data,
                        o["label"].ctypes.data)
    assert U >= 0, "owner group overflow"
    ov = lib.owner_plan(invg.ctypes.data, B * PFT, WORLD, UP, OWN_CAP, o["perm"].ctypes.data, o["cont"].ctypes.data,
                        o["ends"].ctypes.data, tl["ostart"].ctypes.data, tl["otmp"].ctypes.data)
    assert ov == 0
    if not _skip_uq:
        o["uq"][:] = uq[None, :]                    # 8.4 MB broadcast; skipped when no rank reads it
    u = uq.reshape(WORLD, US)
    o["loc"][:] = np.where(u < V, u // WORLD, VL + np.arange(US)[None, :])
    o["U"][:] = U
    return o


def _epoch_order(seed, n, nb, ep):
    return np.sort(np.random.default_rng(seed + ep).permutation(n)[:nb * B].reshape(nb, B), axis=1)


def _epoch_batch(seed, n, nb, i, cache, lock):
    """Batch i with a fresh shuffle per epoch (production behaviour). The next epoch's order is computed on a
    background thread when an epoch starts (a ~0.3 s permutation + sort would otherwise stall the pipeline)."""
    ep, j = divmod(i, nb)
    with lock:
        if ep not in cache:
            cache[ep] = _epoch_order(seed, n, nb, ep)
        cur = cache[ep]
        if (ep + 1) not in cache and not cache.get(("pending", ep + 1)):
            cache[("pending", ep + 1)] = True

            def _ahead(e=ep + 1):
                o = _epoch_order(seed, n, nb, e)
                with lock:
                    cache[e] = o
            threading.Thread(target=_ahead, daemon=True).start()
        for old in [e for e in cache if isinstance(e, int) and e < ep - 1]:
            del cache[old]
    return cur[j]


class PrecompLoader:
    """Option B: prep every batch of the run ONCE, before training, into a memory-mapped file per rank
    (/dev/shm by default); training only copies its slice -> no prep threads compete with dispatch during training.
    Rank 0 runs RECSYS_T_PRECOMP_PROCS producer processes over the batch list; others wait on a done flag."""

    def __init__(self, steps, rng):
        import multiprocessing as _mp
        n = len(train["label"]); nb = n // B
        order = rng.permutation(n)[:nb * B]
        self.idx = [np.sort(order[i * B:(i + 1) * B]) for i in range(nb)]
        self.steps = steps
        spec = _slice_spec()
        self.offs, o = {}, 0
        for k, sh, dt in spec:
            nbytes = int(np.prod(sh)) * np.dtype(dt).itemsize
            self.offs[k] = (o, sh, dt); o += (nbytes + 63) // 64 * 64
        self.per_rank = o
        self.nuniq = min(steps, len(self.idx))                 # distinct batches (epochs reuse the same shuffle)
        d = os.environ.get("RECSYS_T_PRECOMP_DIR", "/dev/shm")
        tag = os.environ.get("MASTER_PORT", "0")
        self.paths = [f"{d}/recsys_pre_{tag}_r{r}.bin" for r in range(WORLD)]
        flag = f"{d}/recsys_pre_{tag}.done"
        t0 = time.time()
        if RANK == 0:
            for pth in self.paths + [flag]:
                if os.path.exists(pth):
                    os.remove(pth)
            for pth in self.paths:
                with open(pth, "wb") as f:
                    f.truncate(self.per_rank * self.nuniq)
            npc = int(os.environ.get("RECSYS_T_PRECOMP_PROCS", "8"))
            ps = [_mp.get_context("fork").Process(target=self._fill, args=(j, npc)) for j in range(npc)]
            for pr in ps:
                pr.start()
            for pr in ps:
                pr.join()
            open(flag, "w").close()
        dist.barrier()
        self.mm = np.memmap(self.paths[RANK], dtype=np.uint8, mode="r", shape=(self.per_rank * self.nuniq,))
        log(event="precomp", batches=self.nuniq, MB_per_rank=round(self.per_rank * self.nuniq / 1e6), secs=round(time.time() - t0, 1))

    def _fill(self, j, n):
        mms = [np.memmap(pth, dtype=np.uint8, mode="r+", shape=(self.per_rank * self.nuniq,)) for pth in self.paths]
        for i in range(j, self.nuniq, n):
            o = _prep_all4(self.idx[i])
            for r in range(WORLD):
                for k, (off, sh, dt) in self.offs.items():
                    if k not in o:                    # e.g. uq, not produced when no rank consumes it
                        continue
                    base = i * self.per_rank + off
                    np.ndarray(sh, dt, mms[r], base)[...] = o[k][r]
        for m in mms:
            m.flush()

    def __iter__(self):
        zc = os.environ.get("RECSYS_T_PRECOMP_ZC", "1") == "1"   # immutable after the fill: zero-copy views are safe
        for i in range(self.steps):
            j = i % self.nuniq
            p = {k: np.ndarray(sh, dt, self.mm, j * self.per_rank + off) for k, (off, sh, dt) in self.offs.items()}
            if not zc:
                p = {k: v.copy() for k, v in p.items()}
            p["U"] = int(p["U"][0])
            yield p

    def device_batches(self):
        """Every distinct batch uploaded to device ONCE (all epochs reuse them): no per-step H2D at all."""
        out = []
        for j in range(self.nuniq):
            h = {k: np.ndarray(sh, dt, self.mm, j * self.per_rank + off) for k, (off, sh, dt) in self.offs.items()}
            d = {k: torch.from_numpy(np.ascontiguousarray(v)).to(DEV) for k, v in h.items() if k != "U"}
            out.append((int(h["U"][0]), d))
        return out


# Keys the fused step actually reads. `uq` (UP int64 = 2.1 MB/batch, 32 % of the H2D payload) is produced by
# the host prep for the owner plan but is NEVER read on device -- it was being transferred every step.
_STEP_KEYS = ("loc", "inv32", "w", "dense", "label", "slocT", "sloc", "sraw", "perm", "cont", "ends")
if not SHARD:                      # the replicated-table path gathers with uq instead of loc
    _STEP_KEYS = _STEP_KEYS + ("uq",)


class ShmLoader:
    """Rank 0 runs the prep (worker threads, prep_torch4 = all ranks in one pass) and writes each rank's slice into a
    ring of shared-memory slots; ranks 1..W-1 read theirs. Per-slot seq numbers / acks in a small control array."""

    def __init__(self, steps, rng):
        from multiprocessing import shared_memory
        n = len(train["label"]); nb = n // B
        self.n, self.nb = n, nb
        self.seed = int(rng.integers(1 << 31))
        self._ep, self._eplock = {}, threading.Lock()
        if os.environ.get("RECSYS_T_SAMEORDER") == "1":        # old behaviour: one shuffle reused every epoch
            order = rng.permutation(n)[:nb * B]
            self.idx = [np.sort(order[i * B:(i + 1) * B]) for i in range(nb)]
        else:
            self.idx = None
        self.steps = steps
        spec = _slice_spec()
        self.offs, o = {}, 0
        for k, sh, dt in spec:
            nbytes = int(np.prod(sh)) * np.dtype(dt).itemsize
            self.offs[k] = (o, sh, dt); o += (nbytes + 63) // 64 * 64
        self.per_rank = o
        self.slot_bytes = o * WORLD
        tag = os.environ.get("MASTER_PORT", "0")
        name, cname = f"recsys_ring_{tag}", f"recsys_ctl_{tag}"
        if RANK == 0:
            for nm in (name, cname):
                try:
                    shared_memory.SharedMemory(name=nm).unlink()
                except FileNotFoundError:
                    pass
            self.shm = shared_memory.SharedMemory(name=name, create=True, size=self.slot_bytes * _SHM_SLOTS)
            self.ctl = shared_memory.SharedMemory(name=cname, create=True, size=8 * (_SHM_SLOTS + WORLD))
            np.ndarray((_SHM_SLOTS + WORLD,), np.int64, self.ctl.buf)[:] = -1
        dist.barrier()
        if RANK:
            self.shm = shared_memory.SharedMemory(name=name)
            self.ctl = shared_memory.SharedMemory(name=cname)
        self.seq = np.ndarray((_SHM_SLOTS,), np.int64, self.ctl.buf, 0)            # batch index in each slot
        self.ack = np.ndarray((WORLD,), np.int64, self.ctl.buf, 8 * _SHM_SLOTS)    # last batch consumed per rank
        # only ring the keys a consumer rank actually uses: "U" is read from the header, and `uq` is
        # never sent to device on the sharded path (measured), so copying it into shm is pure memcpy.
        self._ring_keys = [k for k in self.offs if k == "U" or k in _STEP_KEYS]   # subset _prep_all4 produces
        self.dist = os.environ.get("RECSYS_T_DISTPROD", "0") == "1"      # every rank produces i % W == RANK (measured slower: dispatch contention)
        if RANK == 0 or self.dist:
            self.next, self.lock = (RANK if self.dist else 0), threading.Lock()
            self.cv = threading.Condition()
            _np = int(os.environ.get("RECSYS_T_NPROD", "0"))
            if _np > 0:
                # N single-threaded producer PROCESSES (fork), producer j makes batches i % N == j; optionally pinned
                # to the cores after the W dispatch threads (RECSYS_T_PRODPIN=1)
                import multiprocessing as _mp
                self.procs = [_mp.get_context("fork").Process(target=self._producer_j, args=(j, _np), daemon=True)
                              for j in range(_np)]
                for pr in self.procs:
                    pr.start()
            elif os.environ.get("RECSYS_T_SHMPROC", "0") == "1":   # measured: no gain (15.6-16.1 vs 15.2 ms)
                # producer threads in a forked child process: rank 0's dispatch thread does not share their GIL
                import multiprocessing as _mp
                self.proc = _mp.get_context("fork").Process(target=self._producer_main, daemon=True)
                self.proc.start()
            else:
                for _ in range(a.workers):
                    threading.Thread(target=self.work, daemon=True).start()

    def _producer_j(self, j, n):
        if os.environ.get("RECSYS_T_PRODPIN", "1") == "1":
            ncpu = os.cpu_count()
            free = list(range(WORLD, ncpu))
            try:
                os.sched_setaffinity(0, set(free))
            except Exception:  # noqa: BLE001
                pass
        for i in range(j, self.steps, n):
            self._make(i)

    def _make(self, i):
        slot = i % _SHM_SLOTS
        t0 = time.perf_counter()
        while int(self.ack.min()) < i - _SHM_SLOTS:
            time.sleep(0.0002)
        t1 = time.perf_counter()
        o = _prep_all4(self._batch(i))
        t2 = time.perf_counter()
        if os.environ.get("RECSYS_T_PRODLOG") == "1" and i % 50 == 0:
            print(json.dumps({"event": "prod", "i": i, "ack_wait_ms": round((t1 - t0) * 1e3, 2),
                              "prep_ms": round((t2 - t1) * 1e3, 2), "pid": os.getpid()}), flush=True)
        for r in range(WORLD):
            for k in self._ring_keys:
                self._view(slot, r, k)[...] = o[k][r]
        self.seq[slot] = i

    def _producer_main(self):
        ts = [threading.Thread(target=self.work, daemon=True) for _ in range(a.workers)]
        for t_ in ts:
            t_.start()
        for t_ in ts:
            t_.join()

    def _batch(self, i):
        if self.idx is not None:
            return self.idx[i % len(self.idx)]
        return _epoch_batch(self.seed, self.n, self.nb, i, self._ep, self._eplock)

    def _view(self, slot, r, k):
        o, sh, dt = self.offs[k]
        base = slot * self.slot_bytes + r * self.per_rank + o
        return np.ndarray(sh, dt, self.shm.buf, base)

    def work(self):
        while True:
            with self.lock:
                i = self.next; self.next += (WORLD if self.dist else 1)
            if i >= self.steps:
                return
            slot = i % _SHM_SLOTS
            _t0 = time.perf_counter()
            while int(self.ack.min()) < i - _SHM_SLOTS:          # slot still held by a rank that has not consumed it
                time.sleep(0.0002)
            _t1 = time.perf_counter()
            o = _prep_all4(self._batch(i))
            _t2 = time.perf_counter()
            for r in range(WORLD):
                for k in self._ring_keys:
                    self._view(slot, r, k)[...] = o[k][r]
            if os.environ.get("RECSYS_T_PRODLOG") == "1" and i % 50 == 0:
                print(json.dumps({"event": "prod", "i": i, "ack_wait_ms": round((_t1 - _t0) * 1e3, 2),
                                  "prep_ms": round((_t2 - _t1) * 1e3, 2),
                                  "ring_ms": round((time.perf_counter() - _t2) * 1e3, 2),
                                  "tid": threading.get_native_id()}), flush=True)
            self.seq[slot] = i                                   # publish (after the data writes)

    def _read(self, slot):
        # copy out: a zero-copy view raced with the asynchronous (non_blocking) H2D of the slot (the slot can be
        # rewritten once every rank has acked; the in-flight copy then read new data -- changed losses)
        return {k: self._view(slot, RANK, k).copy() for k in self.offs}

    def __iter__(self):
        for i in range(self.steps):
            slot = i % _SHM_SLOTS
            while int(self.seq[slot]) != i:
                time.sleep(0.0001)
            p = self._read(slot)
            p["U"] = int(p["U"][0])
            self.ack[RANK] = i
            yield p


def _prep_shard_shared(ix, i):
    """Rank-r loader i-th batch: rank r computes the FULL prep for batch i only if i % W == r (round robin), stores
    every rank's slice to /dev/shm, and the other ranks read theirs -> each global batch is deduped ONCE."""
    owner = i % WORLD
    path = f"{_SHM_DIR}/b{i}_r{RANK}.npz"
    if owner == RANK:
        outs = _prep_shard_all(ix)
        for r_, o_ in enumerate(outs):
            if r_ == RANK:
                continue
            tmp = f"{_SHM_DIR}/b{i}_r{r_}.tmp.npz"
            np.savez(tmp, **{k: v for k, v in o_.items() if k != "U"}, U=np.array(o_["U"]))
            os.replace(tmp, f"{_SHM_DIR}/b{i}_r{r_}.npz")
        return outs[RANK]
    while not os.path.exists(path):
        time.sleep(0.0005)
    with np.load(path) as z:
        o = {k: z[k] for k in z.files}
    os.remove(path)
    o["U"] = int(o["U"])
    return o


def prep(ix, i=None):
    if SHARD and SHARE and i is not None:
        return _prep_shard_shared(ix, i)
    if SHARD:
        return _prep_shard(ix)
    if a.segsum == "nki" and a.emb == "rowwise" and os.environ.get("RECSYS_T_CPREP", "2") == "2":
        return prep_c2(ix)
    if a.segsum == "nki" and a.emb == "rowwise" and os.environ.get("RECSYS_T_CPREP", "2") == "1":
        return prep_c(ix)
    return prep_py(ix)


def prep_py(ix):
    """Per-rank host work for one global batch: this rank's slice (ids, weights, dense, labels) plus the unique rows
    of the GLOBAL batch, so every rank has the same unique set and the per-row grads can simply be all-reduced."""
    catg = train["cat"][ix]
    fidg = fuse(catg)
    ix = ix[RANK * BL:(RANK + 1) * BL]
    cat = catg[RANK * BL:(RANK + 1) * BL]
    fid = fidg[RANK * BL:(RANK + 1) * BL]
    w = (cat != a.pad_id).astype(np.float32) if a.pad_id >= 0 else np.ones(cat.shape, np.float32)
    out = {"dense": train["dense"][ix].astype(np.float32), "label": train["label"][ix].astype(np.float32), "w": w}
    if a.emb == "dense":
        out["fid"] = fid.astype(np.int64)
        return out
    uq, invg = np.unique(fidg.reshape(-1), return_inverse=True)
    inv = invg.reshape(B, FT)[RANK * BL:(RANK + 1) * BL].reshape(-1)
    U = len(uq)
    assert U <= UP, (U, UP)
    uqp = np.full(UP, PAD_ROW, np.int64)
    uqp[:U] = uq
    uqp[U:] = PAD_ROW + np.arange(UP - U) % UP           # distinct pad rows (unique-index copy stays unique)
    inv = inv.astype(np.int64)
    out.update(inv=inv.reshape(BL, FT), uq=uqp, U=U)
    if a.segsum == "nki":        # sorted plan for the NKI scan; N padded to a multiple of 2*G (both LNC=2 halves)
        n = BL * FT
        o1 = np.argsort(inv, kind="stable")
        ss = inv[o1]
        perm = (np.arange(NSCAN) % n).astype(np.int32)                   # pads: distinct rows, never read
        perm[:n] = o1
        cont = np.zeros(NSCAN, np.float32)
        cont[1:n] = (ss[1:] == ss[:-1])
        cnt = np.bincount(inv, minlength=UP)
        ends = np.where(cnt > 0, np.cumsum(cnt) - 1, NSCAN + np.arange(UP) % 128).astype(np.int32)
        out.update(perm=perm, cont=cont, ends=ends)
    if TSEG:     # host-built sorted segment plan: grad rows sorted by unique slot + one-hot-free segment sum
        perm = np.argsort(inv, kind="stable")
        cnt = np.bincount(inv, minlength=UP)
        out["perm"] = perm.astype(np.int64)
        out["seg"] = np.repeat(np.arange(UP), cnt).astype(np.int64)      # sorted slot of each sorted position
    return out


def _proc_worker(qin, qout):
    while True:
        item = qin.get()
        if item is None:
            return
        i, ix = item
        qout.put((i, prep(ix)))


class ProcLoader:
    """prep() in worker PROCESSES (fork): no GIL contention with the dispatch thread. Results in step order."""

    def __init__(self, steps, rng):
        import multiprocessing as mp
        n = len(train["label"])
        nb = n // B
        order = rng.permutation(n)[:nb * B]
        self.idx = [np.sort(order[i * B:(i + 1) * B]) for i in range(nb)]
        self.steps = steps
        ctx = mp.get_context("fork")
        self.qin, self.qout = ctx.Queue(), ctx.Queue(a.prefetch)
        self.ps = [ctx.Process(target=_proc_worker, args=(self.qin, self.qout), daemon=True) for _ in range(a.workers)]
        for pr in self.ps:
            pr.start()
        self.sent = 0
        for _ in range(min(steps, a.prefetch + a.workers)):
            self._send()

    def _send(self):
        if self.sent < self.steps:
            self.qin.put((self.sent, self.idx[self.sent % len(self.idx)]))
            self.sent += 1

    def __iter__(self):
        buf = {}
        for i in range(self.steps):
            while i not in buf:
                j, p = self.qout.get()
                buf[j] = p
            self._send()
            yield buf.pop(i)
        for _ in self.ps:
            self.qin.put(None)


class Loader:
    def __init__(self, steps, rng):
        n = len(train["label"])
        nb = n // B
        order = rng.permutation(n)[:nb * B]
        self.idx = [np.sort(order[i * B:(i + 1) * B]) for i in range(nb)]
        self.steps = steps
        self.buf, self.want, self.next = {}, 0, 0
        self.cv = threading.Condition()
        self.lock = threading.Lock()
        for _ in range(a.workers):
            threading.Thread(target=self.work, daemon=True).start()

    def work(self):
        _nice = int(os.environ.get("RECSYS_T_NICE", "0"))
        if _nice:
            try:
                os.setpriority(os.PRIO_PROCESS, threading.get_native_id(), _nice)
            except Exception:  # noqa: BLE001
                pass
        if os.environ.get("RECSYS_T_PINMAIN"):
            try:
                os.sched_setaffinity(threading.get_native_id(), set(range(WORLD, os.cpu_count())))
            except Exception:  # noqa: BLE001
                pass
        _cpus = os.environ.get("RECSYS_T_CPUS")             # e.g. "8-11": pin loader threads (per rank offsets)
        if _cpus:
            lo_, hi_ = (int(v) for v in _cpus.split("-"))
            try:
                os.sched_setaffinity(threading.get_native_id(), set(range(lo_, hi_ + 1)))
            except Exception:  # noqa: BLE001
                pass
        while True:
            with self.lock:
                i = self.next
                self.next += 1
            if i >= self.steps:
                return
            p = prep(self.idx[i % len(self.idx)], i)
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


# ---------------------------------------------------------------- model
import model as M  # noqa: E402

cfg = dict(M.DEFAULT_CFG, emb_dim=D)
if a.cfg:
    cfg.update(json.loads(a.cfg))
torch.manual_seed(a.seed)


def _runs():
    """Group consecutive single-hot fields into runs: (slot start, n slots, multi-hot?)."""
    runs, o, cur = [], 0, None
    for h in HOT:
        if h == 1:
            if cur is None:
                cur = [o, 0]
            cur[1] += 1
        else:
            if cur is not None:
                runs.append((cur[0], cur[1], False)); cur = None
            runs.append((o, h, True))
        o += h
    if cur is not None:
        runs.append((cur[0], cur[1], False))
    return runs


RUNS = _runs()


def _runs_for(hot):
    runs, o, cur = [], 0, None
    for h in hot:
        if h == 1:
            if cur is None:
                cur = [o, 0]
            cur[1] += 1
        else:
            if cur is not None:
                runs.append((cur[0], cur[1], False)); cur = None
            runs.append((o, h, True))
        o += h
    if cur is not None:
        runs.append((cur[0], cur[1], False))
    return runs


RUNS_L = _runs_for(HOT_L)
RUNS_S = _runs_for(HOT_S)


def pool_runs_for(rows, w, runs):
    out = []
    for s0, n, multi in runs:
        if multi:
            out.append((rows[:, s0:s0 + n] * w[:, s0:s0 + n, None]).sum(1))
        else:
            out.append(rows[:, s0:s0 + n].reshape(rows.shape[0], n * rows.shape[2]))
    return out


def pool_runs(rows, w):
    """Pooled [B, F*D] pieces: one contiguous slice per run of single-hot fields (no per-field slicing / 35-way concat,
    which compiles to a ~120 ms cliff at 24k rows), a weighted sum per multi-hot field."""
    out = []
    for s0, n, multi in RUNS:
        if multi:
            out.append((rows[:, s0:s0 + n] * w[:, s0:s0 + n, None]).sum(1))
        else:
            out.append(rows[:, s0:s0 + n].reshape(rows.shape[0], n * rows.shape[2]))
    return out


_MIXBF = os.environ.get("RECSYS_T_MIXBF", "1") == "1"
_FUSE1 = os.environ.get("RECSYS_T_FUSE1") == "1"
_L0SPLIT = os.environ.get("RECSYS_T_L0SPLIT", "1") == "1"
_HALFG = os.environ.get("RECSYS_T_HALFG") == "1"
_REUSE_OWN = os.environ.get("RECSYS_T_REUSE", "1") == "1"
_SPFIRST = os.environ.get("RECSYS_T_SPFIRST") == "1"


class TorchTower(nn.Module):
    """Plain torch port of model.Tower (soft MMoE)."""

    def __init__(self):
        super().__init__()
        din = D * len(HOT) + ND
        bl, h = [], din
        for u in cfg["bottom"]:
            bl += [nn.Linear(h, u), nn.ReLU()]
            h = u
        self.bottom = nn.Sequential(*bl)
        H = h

        def mlp(units, h0):
            ls, h1 = [], h0
            for u in units:
                ls += [nn.Linear(h1, u), nn.ReLU()]
                h1 = u
            return nn.Sequential(*ls), h1
        self.experts = nn.ModuleList([mlp(cfg["expert"], H)[0] for _ in range(cfg["n_experts"])])
        U2 = cfg["expert"][-1]
        self.gates = nn.ModuleList([nn.Linear(H, cfg["n_experts"]) for _ in range(T)])
        self.towers = nn.ModuleList([nn.Sequential(mlp(cfg["tower"], U2)[0], nn.Linear(cfg["tower"][-1], 1))
                                     for _ in range(T)])

    def forward(self, rows, w, dense, pooled=None):
        if _XBF:
            return self.forward_xbf(rows, w, dense, pooled)
        parts = (pool_runs(rows, w) if pooled is None else (list(pooled) if isinstance(pooled, (list, tuple)) else [pooled])) + [dense]
        # first Linear as a sum of per-part matmuls on column slices of its weight: no concat (a concat feeding the
        # matmul compiled to ~8.4 ms of 2-element transposes at 24k rows; split-K is 0.8 ms)
        l0 = self.bottom[0]
        acc, o = None, 0
        if _L0SPLIT and len(parts) == len(self.l0_parts):
            for xp, wp in zip(parts, self.l0_parts):
                y = torch.nn.functional.linear(xp, wp)
                acc = y if acc is None else acc + y
        else:
            for xp in parts:
                n = xp.shape[-1]
                y = torch.nn.functional.linear(xp, l0.weight[:, o:o + n])
                acc = y if acc is None else acc + y
                o += n
        x = torch.relu(acc + l0.bias)
        for lyr in list(self.bottom)[2:]:
            x = lyr(x)
        if _FUSE1:   # experts' first layers and the gates as ONE matmul each (same weights, concatenated)
            E_ = len(self.experts)
            W1 = torch.cat([e[0].weight for e in self.experts], 0)
            b1 = torch.cat([e[0].bias for e in self.experts], 0)
            U1 = self.experts[0][0].out_features
            e1 = torch.relu(torch.nn.functional.linear(x, W1, b1))
            exl = []
            for k, e in enumerate(self.experts):
                h_ = e1[:, k * U1:(k + 1) * U1]
                for lyr in list(e)[2:]:
                    h_ = lyr(h_)
                exl.append(h_)
            Wg = torch.cat([g.weight for g in self.gates], 0)
            bg = torch.cat([g.bias for g in self.gates], 0)
            glog = torch.nn.functional.linear(x, Wg, bg)
            gts = [torch.softmax(glog[:, t * E_:(t + 1) * E_], -1) for t in range(len(self.gates))]
        else:
            exl = [e(x) for e in self.experts]                 # per-expert [B, U2] (no stack -> no batch einsum)
            gts = None
        outs = []
        for ti, (g, tw) in enumerate(zip(self.gates, self.towers)):
            gt = torch.softmax(g(x), -1) if gts is None else gts[ti]   # [B, E]
            if _MIXBF:
                gt = gt.to(exl[0].dtype)                       # mix in the experts' (bf16) dtype
            mt = gt[:, 0:1] * exl[0]
            for k in range(1, len(exl)):
                mt = mt + gt[:, k:k + 1] * exl[k]              # broadcast FMAs (VectorE), not an 8-wide matmul
            outs.append(tw(mt))
        return torch.cat(outs, -1)

    def forward_xbf(self, rows, w, dense, pooled=None):
        relu = _relu_t
        """Same math with explicit bf16 casts (no autocast): every Linear's weight / bias and input cast to bf16
        once; the gate softmax in fp32; the mix as a broadcast multiply + sum over a stacked [B, E, U2]."""
        bf = torch.bfloat16
        L = lambda x, m: torch.nn.functional.linear(x, m.weight.to(bf), m.bias.to(bf))
        parts = (pool_runs(rows, w) if pooled is None else (list(pooled) if isinstance(pooled, (list, tuple)) else [pooled])) + [dense]
        acc = None
        for xp, wp in zip(parts, self.l0_parts):
            y = torch.nn.functional.linear(xp.to(bf), wp.to(bf))
            acc = y if acc is None else acc + y
        x = relu(acc + self.bottom[0].bias.to(bf))
        for lyr in list(self.bottom)[2:]:
            x = L(x, lyr) if isinstance(lyr, nn.Linear) else (relu(x) if isinstance(lyr, nn.ReLU) else lyr(x))

        def seq(x_, sq):
            for lyr in sq:
                if isinstance(lyr, nn.Linear):
                    x_ = L(x_, lyr)
                elif isinstance(lyr, nn.Sequential):
                    x_ = seq(x_, lyr)
                elif isinstance(lyr, nn.ReLU):
                    x_ = relu(x_)
                else:
                    x_ = lyr(x_)
            return x_
        # RECSYS_T_EXLIST=1: keep the experts as a LIST of [B, U2] and mix with 2-D FMAs, the way the JAX path
        # does. Stacking to [B, E, U2] puts E between the batch and the contraction axis, so every consumer of
        # `ex` needs a relayout -- the profile attributes 0.29 ms of fwd TE transposes to this line (torch 0.336
        # vs JAX 0.108 ms of tower-fwd transposes).
        _exlist = os.environ.get("RECSYS_T_EXLIST", "1") == "1"
        exl = [seq(x, e) for e in self.experts]                             # E x [B, U2] bf16
        ex = torch.stack(exl, 1) if not _exlist else exl[0]                 # [B, E, U2]; placeholder if _exlist
        outs = []
        if _GATES1:     # all task gates as ONE matmul [H, T*E] (standalone tower 8.79 -> 8.36 ms)
            Tn, En = len(self.gates), len(exl)
            Wg = torch.cat([g.weight for g in self.gates], 0).to(bf)
            bg = torch.cat([g.bias for g in self.gates], 0).to(bf)
            gall = torch.softmax(torch.nn.functional.linear(x, Wg, bg).float().reshape(-1, Tn, En), -1).to(bf)
            if _NKIMIX is not None:                 # NKI mixture fwd / bwd (VectorE, one read of each expert row)
                mix = _NKIMIX(gall, torch.stack(exl, 1) if _exlist else ex)                                 # [B, T, U2] bf16
                for t, tw in enumerate(self.towers):
                    outs.append(seq(mix[:, t], tw))
                return torch.cat(outs, -1)
            for t, tw in enumerate(self.towers):
                if _exlist:                       # 2-D broadcast FMAs on [B, U2] (no 3-D reduction)
                    g_t = gall[:, t]
                    mt = g_t[:, 0:1] * exl[0]
                    for k in range(1, len(exl)):
                        mt = mt + g_t[:, k:k + 1] * exl[k]
                    outs.append(seq(mt, tw))
                else:
                    outs.append(seq((gall[:, t].unsqueeze(-1) * ex).sum(1), tw))
            return torch.cat(outs, -1)
        for g, tw in zip(self.gates, self.towers):
            gt = torch.softmax(L(x, g).float(), -1).to(bf)
            if _exlist:
                mt = gt[:, 0:1] * exl[0]
                for k in range(1, len(exl)):
                    mt = mt + gt[:, k:k + 1] * exl[k]
            else:
                mt = (gt.unsqueeze(-1) * ex).sum(1)
            outs.append(seq(mt, tw))
        return torch.cat(outs, -1)


class _ReluSaveOut(torch.autograd.Function):
    """relu whose backward uses the saved OUTPUT (mask = y > 0 in its own dtype): avoids the bf16 -> uint8 mask casts
    of the stock relu backward (standalone tower fwd+bwd 10.2 -> 8.95 ms). torch.func-compatible (setup_context)."""
    @staticmethod
    def forward(x):
        return torch.relu(x)

    @staticmethod
    def setup_context(ctx, inputs, output):
        ctx.save_for_backward(output)

    @staticmethod
    def backward(ctx, g):
        (y,) = ctx.saved_tensors
        return torch.where(y > 0, g, torch.zeros((), dtype=g.dtype, device=g.device))


_GATES1 = os.environ.get("RECSYS_T_GATES1", "1") == "1"
_NKIMIX = None


def _setup_nkimix():
    """RECSYS_T_NKIMIX=1: the MMoE mixture via nki/mix_kernel.py mix_fwd2 / mix_bwd2 (exact fp32 accumulation)."""
    global _NKIMIX
    if os.environ.get("RECSYS_T_NKIMIX") != "1" or a.device != "neuron":
        return
    for _nd in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nki"),
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "nki")):
        if os.path.isdir(_nd):
            sys.path.insert(0, _nd)
            break
    import mix_kernel as _MK  # noqa: E402
    from torch_neuronx import nki_op  # noqa: E402
    nc = 2 if os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2") == "2" else 1
    Tn, En = len(spec["labels"]), cfg["n_experts"]

    @nki_op("recsys::mix_fwd", mutates_args={})
    def _mf(g2: torch.Tensor, ex2: torch.Tensor) -> torch.Tensor:
        return _MK.mix_fwd2[nc](g2, ex2, Tn, En, nc) if nc > 1 else _MK.mix_fwd2(g2, ex2, Tn, En, 1)

    @nki_op("recsys::mix_bwd", mutates_args={})
    def _mb(dm2: torch.Tensor, g2: torch.Tensor, ex2: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _MK.mix_bwd2[nc](dm2, g2, ex2, Tn, En, nc) if nc > 1 else _MK.mix_bwd2(dm2, g2, ex2, Tn, En, 1)

    class _Mix(torch.autograd.Function):
        @staticmethod
        def forward(g, ex):
            Bn = g.shape[0]
            return _mf(g.reshape(Bn, -1).float(), ex.reshape(Bn, -1)).reshape(Bn, Tn, -1)

        @staticmethod
        def setup_context(ctx, inputs, output):
            ctx.save_for_backward(*inputs)

        @staticmethod
        def backward(ctx, gm):
            g, ex = ctx.saved_tensors
            Bn = g.shape[0]
            dg, dex = _mb(gm.reshape(Bn, -1).to(ex.dtype).contiguous(), g.reshape(Bn, -1).float(), ex.reshape(Bn, -1))
            return dg.reshape(g.shape).to(g.dtype), dex.reshape(ex.shape)

    _NKIMIX = _Mix.apply
_relu_t = _ReluSaveOut.apply if os.environ.get("RECSYS_T_RELU", "saveout") == "saveout" else torch.relu


_setup_nkimix()
_XBF = (os.environ.get("RECSYS_T_XBF", "1") == "1" and a.tower_dtype == "bfloat16" and a.impl == "torch"
        and a.emb_fwd == "nki" and os.environ.get("RECSYS_T_L0SPLIT", "1") == "1")


if a.impl == "keras":
    import keras  # noqa: E402
    keras.utils.set_random_seed(a.seed)
    tower = M.Tower(cfg, spec)
    tower(np.zeros((2, FT, D), np.float32), np.ones((2, FT), np.float32), np.zeros((2, ND), np.float32))
    from keras.src.backend.torch.ops import core as _kcore
    tower = tower.to(DEV)
    _kcore.DEFAULT_DEVICE = a.device
else:
    tower = TorchTower()
    if os.environ.get("RECSYS_T_INIT", "glorot") == "glorot":     # match Keras Dense defaults (glorot_uniform, zero bias)
        for mod in tower.modules():
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                nn.init.zeros_(mod.bias)
    # first-layer weight as separate per-part parameters (same values): [large pooled | small pooled | dense]
    _widths = ([len(HOT_L) * D, len(HOT_S) * D, ND] if SMALL_F else [len(HOT) * D, ND])
    tower.l0_parts = nn.ParameterList()
    if _L0SPLIT and a.emb_fwd == "nki":
        _o = 0
        _w0 = tower.bottom[0].weight.data
        for _n in _widths:
            tower.l0_parts.append(nn.Parameter(_w0[:, _o:_o + _n].clone()))
            _o += _n
        tower.bottom[0].weight.requires_grad_(False)
    tower = tower.to(DEV)
if a.tower_dtype == "bfloat16":
    TDT = torch.bfloat16
else:
    TDT = None
params = [p for p in tower.parameters() if p.requires_grad]
n_dense = sum(p.numel() for p in params)
FLAT = os.environ.get("RECSYS_T_FLAT", "1") == "1"
if WORLD > 1:                                            # identical init on every rank
    with torch.no_grad():
        for p in params:
            dist.broadcast(p.data, 0)
if FLAT:
    # one flat fp32 parameter; every module parameter becomes a view into it, so the dense all-reduce and Adam run on
    # a single tensor (same math as per-tensor Adam)
    with torch.no_grad():
        flat_p = torch.cat([p.detach().reshape(-1) for p in params]).to(DEV)
        _pad = (-flat_p.numel()) % 128
        flat_p = torch.cat([flat_p, torch.zeros(_pad, device=DEV)]).reshape(128, -1)   # 2-D: Adam on 128 partitions
    flat_p = nn.Parameter(flat_p)
    flat_p.grad = torch.zeros_like(flat_p)
    _o = 0
    _fd = flat_p.data.reshape(-1)
    for p in params:
        n = p.numel()
        p.data = _fd[_o:_o + n].view_as(p)
        _o += n
    _NFLAT = flat_p.numel()

    _NPAD = _NFLAT - sum(p.numel() for p in params)

    def _cat_grads(*gs):
        if os.environ.get("RECSYS_T_CATPAD", "one") == "one":
            # one concat including the zero pad (no second full-buffer copy)
            parts = [g.reshape(-1) for g in gs]
            if _NPAD:
                parts.append(torch.zeros(_NPAD, device=gs[0].device, dtype=gs[0].dtype))
            return torch.cat(parts).reshape(flat_p.shape)
        f = torch.cat([g.reshape(-1) for g in gs])
        return torch.cat([f, torch.zeros(_NFLAT - f.numel(), device=f.device, dtype=f.dtype)]).reshape(flat_p.shape)
    opt = torch.optim.Adam([flat_p], lr=a.lr, foreach=True)
else:
    opt = torch.optim.Adam(params, lr=a.lr, foreach=True)

rng = np.random.default_rng(a.seed)
F0 = np.concatenate([rng.uniform(-0.05, 0.05, (V, D)).astype(np.float32), np.zeros((UP, D), np.float32)])
TJOINT = a.emb == "rowwise" and os.environ.get("RECSYS_T_JOINT", "1") == "1"
if a.emb == "dense":
    table = nn.Parameter(torch.from_numpy(F0).to(DEV))
    acc_t = torch.full_like(table, 0.1)
elif SHARD:
    # local shard: rows id = RANK + W*j (j < VL), plus US zero pad rows; joint [table | acc]
    _ids = np.arange(RANK, V, WORLD)
    _loc = np.zeros((VL + US, 2 * D), np.float32)
    _loc[:len(_ids), :D] = F0[_ids]
    _loc[:, D:] = 0.1
    table = torch.from_numpy(_loc).to(DEV)
    acc_t = None
    del _loc
else:
    if TJOINT:      # [V+UP, 2D] = [table | accumulator]: one row gather + one index_put_ per update
        table = torch.from_numpy(np.concatenate([F0, np.full((V + UP, D), 0.1, np.float32)], 1)).to(DEV)
        acc_t = None
    else:
        table = torch.from_numpy(F0).to(DEV)
        acc_t = torch.full((V + UP, D), 0.1, device=DEV)
if SMALL_F:
    _srows = np.concatenate([np.arange(LO[_slot0[f]], LO[_slot0[f]] + _vocab_f[f]) for f in SMALL_F])
    S_tab = torch.from_numpy(F0[_srows].copy()).to(DEV).requires_grad_(True)       # [VS, D] dense small table
    S_acc = torch.full((VS, D), 0.1, device=DEV)
log(event="start", impl=a.impl, emb=a.emb, compile=a.compile, world=WORLD, B=B, D=D, V=V, UP=UP,
    dense_params=int(n_dense), table_MB=round((V + UP) * D * 4 / 1e6, 1))


def bce(logits, y):   # explicit stable form (compiled F.binary_cross_entropy_with_logits is wrong for |x| > ~50)
    x = logits.float()
    return torch.mean(x.clamp_min(0) - x * y + torch.log1p(torch.exp(-x.abs())))


def fwd_loss(rows, w, dense, y, pooled=None, spooled=None):
    if spooled is not None:
        pooled = [pooled, spooled]
    kw = {} if pooled is None else {"pooled": pooled}
    if _XBF:
        lg = tower(rows, w, dense, **kw)
    elif TDT is not None:
        with torch.autocast(device_type="cpu" if a.device == "cpu" else "neuron", dtype=TDT):
            lg = tower(rows, w, dense, **kw)
    else:
        lg = tower(rows, w, dense, **kw)
    return bce(lg, y) * (1.0 / WORLD) if (WORLD > 1 and FLAT) else bce(lg, y)


def gather_rows(table, uq, inv):
    if TJOINT:
        return table[uq][:, :D][inv]                       # contiguous 2D-row gather, then slice (a strided [uq, :D] gather was 4x slower)
    return table[uq][inv]                                  # [BL, FT, D]: unique rows, then expand by inverse


TSEG = os.environ.get("RECSYS_T_SEG") == "1"


def emb_reduce_sorted(g_rows, w, perm, seg):
    """Same result, from rows pre-sorted by slot: index_add_ with a sorted index (contiguous runs)."""
    g = (g_rows * w[:, :, None]).reshape(-1, D)[perm]
    return torch.zeros(UP, D, device=g.device, dtype=g.dtype).index_add_(0, seg, g)


def emb_reduce(g_rows, w, inv):
    """g_rows [BL, FT, D] -> [UP, D] grad per unique row. index_add_ over the inverse (eager: ~10 ms at 160k rows;
    torch.cumsum on device is ~430 ms eager and its compile does not finish)."""
    return torch.zeros(UP, D, device=g_rows.device, dtype=g_rows.dtype).index_add_(
        0, inv.reshape(-1), (g_rows * w[:, :, None]).reshape(-1, D))


def emb_apply_joint(table, red, uq):
    ta = table[uq]                                         # [UP, 2D]
    a_new = ta[:, D:] + red * red
    t_new = ta[:, :D] - a.emb_lr * red * torch.rsqrt(a_new)
    table.index_put_((uq,), torch.cat([t_new, a_new], 1))
    return table


def emb_apply(table, acc, red, uq):
    """Row-wise Adagrad on the unique rows only, in place (compiled index_put_: ~4 ms)."""
    a_new = acc[uq] + red * red
    t_new = table[uq] - a.emb_lr * red * torch.rsqrt(a_new)
    table.index_put_((uq,), t_new)
    acc.index_put_((uq,), a_new)
    return table, acc


def adagrad_dense(table, acc, g):
    acc2 = acc + g * g
    return table - a.emb_lr * g * torch.rsqrt(acc2), acc2


CB = None if a.compile == "none" else a.compile
comp = (lambda f: torch.compile(f, backend=CB)) if CB else (lambda f: f)
c_fwd_loss = comp(fwd_loss)
c_gather = comp(gather_rows)
c_reduce = emb_reduce if os.environ.get("RECSYS_T_REDUCE", "eager") == "eager" else comp(emb_reduce)
c_apply = comp(emb_apply)
c_apply_j = comp(emb_apply_joint)


def gather_unique(table, uq):
    return (table[uq][:, :D] if TJOINT else table[uq]).contiguous()


c_gather_u = comp(gather_unique)
_FOS_T = None


def expand_pooled_grad(gp, w):
    """d loss / d pooled [B, F*D] -> per-slot row grads [B, FT, D] = gp[field(slot)] * w[slot]. Built from contiguous
    runs (single-hot runs are a reshape; a multi-hot field repeats its grad over its slots)."""
    Bn = gp.shape[0]
    parts, fo = [], 0
    for s0, n, multi in (RUNS_L if SMALL_F else RUNS):
        if multi:
            parts.append(gp[:, fo * D:(fo + 1) * D].unsqueeze(1).expand(Bn, n, D)); fo += 1
        else:
            parts.append(gp[:, fo * D:(fo + n) * D].reshape(Bn, n, D)); fo += n
    return torch.cat(parts, 1) * w[:, :, None]


c_expand = comp(expand_pooled_grad)
c_embpool = (lambda r, E, inv, w: EmbPool.apply(r, E, inv, w)) if a.emb_fwd == "nki" else None
if a.segsum == "nki":
    for _nd in (os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "nki"),
                os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "nki")):
        if os.path.isdir(_nd):
            sys.path.insert(0, _nd)
            break
    os.environ["RECSYS_EMB_DIM"] = str(D)
    import segsum_scan as _SS  # noqa: E402
    from torch_neuronx import nki_op  # noqa: E402
    _LNC = int(os.environ.get("NEURON_LOGICAL_NC_CONFIG", "2"))

    @nki_op("recsys::segsum_scan", mutates_args={})
    def _nki_segsum(grow: torch.Tensor, perm: torch.Tensor, cont: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
        if _LNC == 2:
            return _SS.segsum_scan_lnc2[2](grow, perm, cont, ends, UP)
        return _SS.segsum_scan(grow, perm, cont, ends, UP)

    if a.emb_fwd == "nki":
        import emb_fwd as _EF  # noqa: E402
        HOTT = tuple(HOT_L if SMALL_F else HOT)

        @nki_op("recsys::emb_fwd", mutates_args={})
        def _nki_embfwd(E: torch.Tensor, inv: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            return _EF.emb_fwd[2](E, inv, w, HOTT) if _LNC == 2 else _EF.emb_fwd(E, inv, w, HOTT)

        _FOS = torch.tensor(np.repeat(np.arange(len(HOT)), HOT))            # field of slot

        class EmbPool(torch.autograd.Function):
            """pooled = emb_fwd(E, inv, w); the grad wrt rows_dummy is the grad of pooled [B, F*D] (the per-slot expand
            and segsum happen outside). torch.func-compatible (setup_context)."""
            @staticmethod
            def forward(rows_dummy, E, inv, w):
                return _nki_embfwd(E, inv, w)

            @staticmethod
            def setup_context(ctx, inputs, output):
                pass

            @staticmethod
            def backward(ctx, g):
                return g, None, None, None                     # grad wrt "rows_dummy" := grad of pooled [B, F*D]

    if SMALL_F:
        import small_pool as _SPm  # noqa: E402
        _pl = _SPm.plan([(_vocab_f[f], HOT[f]) for f in SMALL_F], D)
        _NC = 2 if _LNC == 2 else 1
        _sel = torch.from_numpy(_pl["sel"]).to(DEV)
        _vidc = torch.from_numpy(_pl["vidc"]).to(DEV)
        _vidr = torch.from_numpy(_pl["vidr"]).to(DEV)
        _R, _NB = _pl["R"], _pl["NB"]
        _Gm = np.zeros((_R, VS), np.float32)
        _Gm[np.arange(_R)[_pl["valid"]], _pl["srow"][_pl["valid"]]] = 1.0
        _Gm_t = torch.from_numpy(_Gm).to(DEV)                                    # [R, VS] row select
        _fld1h = torch.from_numpy(np.eye(len(SMALL_F), dtype=np.float32)[_pl["fld"]]).to(DEV)
        _blk = []
        for k in range(_NB):
            c0, c1 = _pl["spans"][k]
            b_, off = _pl["packs"][k]
            nfk = (c1 - c0) // D
            m = np.zeros((128, nfk), np.float32)
            for p_ in range(128):
                r = k * 128 + p_
                if _pl["valid"][r]:
                    m[p_, _pl["fld"][r] - c0 // D] = 1.0
            _blk.append((b_ * 512 + off, nfk, torch.from_numpy(m).to(DEV)))
        _SPANS, _PACKS = _pl["spans"], _pl["packs"]

        @nki_op("recsys::small_pool_fwd", mutates_args={})
        def _sp_fwd(slocT: torch.Tensor, sel: torch.Tensor, vidc: torch.Tensor, wexp: torch.Tensor) -> torch.Tensor:
            k = _SPm.small_pool_fwd
            return k[_NC](slocT, sel, vidc, wexp, _SPANS, _NC) if _NC > 1 else k(slocT, sel, vidc, wexp, _SPANS, _NC)

        @nki_op("recsys::small_pool_bwd", mutates_args={})
        def _sp_bwd(g: torch.Tensor, slocT: torch.Tensor, sel: torch.Tensor, vidr: torch.Tensor) -> torch.Tensor:
            k = _SPm.small_pool_bwd
            return (k[_NC](g, slocT, sel, vidr, _SPANS, _PACKS, _NC) if _NC > 1
                    else k(g, slocT, sel, vidr, _SPANS, _PACKS, _NC))

        def _wexp_of(S):
            Sr = _Gm_t @ S                                                       # [R, D]
            return (_fld1h[:, :, None] * Sr[:, None, :]).reshape(_R, -1).to(torch.bfloat16)

        def _gw_to_gS(gw):
            g2 = gw.sum(0)                                                       # [P, 1024]
            rows_ = torch.cat([(g2[:, c:c + nfk * D].reshape(128, nfk, D) * m[:, :, None]).sum(1)
                               for c, nfk, m in _blk], 0)                       # [R, D]
            return _Gm_t.t() @ rows_                                             # [VS, D]

        _inside = (os.environ.get("RECSYS_T_FUSED", "1" if (a.table == "sharded" and a.small_dense) else "0") == "1")
        # inside the single compiled step the helpers are traced inline (a nested torch.compile breaks torch.func)
        _c_gw = _gw_to_gS if _inside else comp(_gw_to_gS)
        _c_wexp = _wexp_of if _inside else comp(_wexp_of)

        class _SmallPoolFn(torch.autograd.Function):
            """pooled = small_pool_fwd(slocT, wexp(S)); wexp is passed in (computed outside, no grad through it):
            the backward returns dS directly (no differentiable ops inside forward -> torch.func-friendly)."""
            @staticmethod
            def forward(S, slocT, wexp):
                return _sp_fwd(slocT, _sel, _vidc, wexp)

            @staticmethod
            def setup_context(ctx, inputs, output):
                ctx.save_for_backward(inputs[1])

            @staticmethod
            def backward(ctx, g):
                (slocT,) = ctx.saved_tensors
                return _c_gw(_sp_bwd(g.to(torch.bfloat16).contiguous(), slocT, _sel, _vidr)), None, None

        class SmallPool:
            @staticmethod
            def apply(S, slocT):
                return _SmallPoolFn.apply(S, slocT, _c_wexp(S.detach()))

    if SHARD:
        @nki_op("recsys::segsum_own", mutates_args={})
        def _nki_segsum_own(grow: torch.Tensor, perm: torch.Tensor, cont: torch.Tensor, ends: torch.Tensor) -> torch.Tensor:
            if _LNC == 2:
                return _SS.segsum_scan_lnc2[2](grow, perm, cont, ends, US)
            return _SS.segsum_scan(grow, perm, cont, ends, US)

        def reduce_own(gall, perm, cont, ends):
            return _nki_segsum_own(gall, perm, cont, ends)

        def apply_own(table, red, loc):
            ta = table[loc]
            a_new = ta[:, D:] + red * red
            t_new = ta[:, :D] - a.emb_lr * red * torch.rsqrt(a_new)
            table.index_put_((loc,), torch.cat([t_new, a_new], 1))
            return table

        def gather_own(table, loc):
            return table[loc][:, :D].contiguous()

        c_reduce_own = comp(reduce_own)
        c_apply_own = comp(apply_own)
        c_gather_own = comp(gather_own)

    def emb_reduce_nki(g_rows, w, perm, cont, ends):
        return _nki_segsum((g_rows * w[:, :, None]).reshape(-1, D).contiguous(), perm, cont, ends)
    c_reduce_n = comp(emb_reduce_nki)
c_reduce_s = emb_reduce_sorted if os.environ.get("RECSYS_T_REDUCE", "eager") == "eager" else comp(emb_reduce_sorted)
c_adagrad = comp(adagrad_dense)


def small_adagrad(S, Sa, g):
    Sa.add_(g * g)
    S.data.sub_(a.emb_lr * g * torch.rsqrt(Sa))


c_sada = comp(small_adagrad)
c_opt_step = comp(opt.step)
c_cat_grads = comp(_cat_grads) if FLAT else None


def allreduce_grads():
    """Dense grads: one all-reduce over a flat buffer (one collective instead of one per tensor)."""
    if WORLD == 1:
        return
    if FLAT:
        dist.all_reduce(flat_p.grad)           # loss was pre-scaled by 1/WORLD: no divide graph
        return
    flat = torch.cat([p.grad.reshape(-1) for p in params])
    dist.all_reduce(flat)
    flat.div_(WORLD)
    o = 0
    for p in params:
        n = p.numel()
        p.grad.copy_(flat[o:o + n].view_as(p.grad))
        o += n


PROF = {}
_SYNC = bool(os.environ.get("RECSYS_TSYNC"))


_STEPNO = [0]


def _tick(name, t0):
    if _SYNC and _STEPNO[0] >= 5:                         # skip compile steps
        torch.neuron.synchronize() if hasattr(torch, "neuron") and a.device == "neuron" else None
        now = time.perf_counter()
        PROF[name] = PROF.get(name, 0.0) + (now - t0)
        return now
    return t0


_PIN = os.environ.get("RECSYS_T_PIN") == "1"


def _dev_keys(p):
    if os.environ.get("RECSYS_T_ALLKEYS", "0") == "1":
        return [k for k in p if k != "U"]
    return [k for k in p if k != "U" and k in _STEP_KEYS]


def to_dev(p):
    ks = _dev_keys(p)
    if _PIN:
        return {k: torch.from_numpy(p[k]).pin_memory().to(DEV, non_blocking=True) for k in ks}
    return {k: torch.from_numpy(p[k]).to(DEV, non_blocking=True) for k in ks}


_NEXT = [None]
_H2D_AT = os.environ.get("RECSYS_T_H2D_AT", "bwd")


_INPLACE = os.environ.get("RECSYS_T_INPLACE", "1") == "1"
FUSED = os.environ.get("RECSYS_T_FUSED", "1" if (a.table == "sharded" and a.small_dense) else "0") == "1"   # one compiled graph per step
if FUSED:
    import torch.distributed._functional_collectives as _fc
    assert SHARD and SMALL_F and FLAT, "RECSYS_T_FUSED needs --table sharded --small-dense N (fast config)"
    _GRP = list(range(WORLD))
    _adam_m = torch.zeros_like(flat_p)
    _adam_v = torch.zeros_like(flat_p)
    _adam_t = torch.zeros((), device=DEV)
    _b1, _b2, _eps = 0.9, 0.999, 1e-8
    _pnames = [p_ for p_ in params]
    _BFW = os.environ.get("RECSYS_T_BFW") == "1" and TDT is not None
    _named = [(nm, p_) for nm, p_ in tower.named_parameters() if p_.requires_grad]
    assert [id(p_) for _, p_ in _named] == [id(p_) for p_ in _pnames], "flat layout must follow named_parameters order"

    def _fused_step(table, S_tab, S_acc, flatp, am, av, at, loc, inv32, w, dense, label, slocT, perm, cont, ends):
        if slocT.dtype == torch.int32:                         # raw rows [BL, FT] int32 -> small ids [NS, BL] fp16
            sc = slocT[:, _SC_T]                               # [BL, NS] raw small-field ids
            v = torch.minimum(torch.clamp(sc, min=0), _SV_T - 1)
            if a.pad_id >= 0:
                v = torch.where(sc == a.pad_id, torch.full_like(v, -1), v)
            slocT = v.t().contiguous().to(torch.float16)
        elif slocT.dtype == torch.int16:                       # row-major [BL, NS] int16 -> [NS, BL] fp16
            slocT = slocT.t().contiguous().to(torch.float16)
        # 1. owned rows -> all_gather -> E [UP, D]
        ta_own = table[loc]                                       # [US, 2D] owned rows (reused by the update)
        own = (table[:, :D][loc] if _HALFG else ta_own[:, :D]).contiguous()
        E = _fc.all_gather_tensor(own, 0, _GRP)
        if _FUNC:
            # functional grads (torch.func): the whole step traces into ONE graph (no autograd-engine split into
            # fwd / bwd NEFFs). Params come from the flat buffer as views.
            E = _fc.wait_tensor(E) if hasattr(_fc, "wait_tensor") else E
            fl = flatp.reshape(-1).clone()                        # snapshot: flatp is updated in place below
            pd, o = {}, 0
            for nm, p_ in _named:
                n = p_.numel(); pd[nm] = fl[o:o + n].view(p_.shape); o += n
            sink0 = torch.zeros(BL, len(HOT_L) * D, device=table.device)

            def _lossf(pd_, sink_, St_):
                pooled_ = EmbPool.apply(sink_, E, inv32, w)
                sp_ = SmallPool.apply(St_, slocT)
                lg_ = torch.func.functional_call(tower, pd_, (sink_, w, dense), {"pooled": [pooled_, sp_]})
                return bce(lg_, label) * (1.0 / WORLD)
            (gpd, gsink, gS), loss = torch.func.grad_and_value(_lossf, argnums=(0, 1, 2))(pd, sink0, S_tab.detach().clone())
            gflat = _cat_grads(*[gpd[nm] for nm, _ in _named])
        else:
          with torch.enable_grad():
              if _LEAVES:     # persistent leaf tensors (no per-step zeros / copy NEFFs); values unused / = S_tab
                  sink = _SINK
                  St = S_tab
              else:
                  sink = torch.zeros(BL, len(HOT_L) * D, device=table.device, requires_grad=True)
                  St = S_tab.detach().requires_grad_(True)
              if _SPFIRST:
                  sp = SmallPool.apply(St, slocT)
                  pooled = EmbPool.apply(sink, E, inv32, w)
              else:
                  pooled = EmbPool.apply(sink, E, inv32, w)
                  sp = SmallPool.apply(St, slocT)
              if _BFW:
                  # bf16 weight copies made ONCE (one cast of the flat buffer) and the tower run without autocast;
                  # grads flow back through the single cast to the fp32 master weights
                  fb = flatp.detach().requires_grad_(True)
                  fbb = fb.to(torch.bfloat16).reshape(-1)
                  wmap, o = {}, 0
                  for p_ in _pnames:
                      n = p_.numel(); wmap[p_] = fbb[o:o + n].view(p_.shape); o += n
                  with torch.nn.utils.stateless._reparametrize_module(tower, {nm: wmap[p_] for nm, p_ in _named}):
                      lg = tower(sink, w, dense.to(torch.bfloat16), pooled=[pooled.to(torch.bfloat16), sp.to(torch.bfloat16)])
                  loss = bce(lg, label) * (1.0 / WORLD)
                  gs2 = torch.autograd.grad(loss, [fb, sink, St])
                  gs = None
              else:
                  loss = fwd_loss(sink, w, dense, label, pooled, sp)
                  gs = torch.autograd.grad(loss, _pnames + [sink, St])
        if _FUNC:
            pass
        elif _BFW:
            gflat, gsink, gS = gs2[0], gs2[1], gs2[2]
        else:
            gS = gs[-1]
            gsink = gs[-2]
            gflat = _cat_grads(*gs[:-2])
        if _GDUMP:
            _GD.append((gflat.detach().clone(), gsink.detach().clone(), gS.detach().clone()))
        # 2. dense grads: all_reduce (loss is pre-scaled by 1/W) + Adam (manual, same math as torch.optim.Adam)
        gflat = _fc.all_reduce(gflat, "sum", _GRP)
        at2 = at + 1
        am2 = _b1 * am + (1 - _b1) * gflat
        av2 = _b2 * av + (1 - _b2) * gflat * gflat
        mhat = am2 / (1 - _b1 ** at2)
        vhat = av2 / (1 - _b2 ** at2)
        newp = flatp - a.lr * mhat / (torch.sqrt(vhat) + _eps)
        if _INPLACE:
            flatp.copy_(newp)
        # 3. sparse rows: expand -> all_gather -> owner segsum -> owner Adagrad
        gslot = expand_pooled_grad(gsink, w).reshape(-1, D).contiguous()
        gall = _fc.all_gather_tensor(gslot, 0, _GRP)
        red = _nki_segsum_own(gall, perm, cont, ends)
        ta = ta_own if _REUSE_OWN else table[loc]
        a_new = ta[:, D:] + red * red
        t_new = ta[:, :D] - a.emb_lr * red * torch.rsqrt(a_new)
        table.index_put_((loc,), torch.cat([t_new, a_new], 1))
        # 4. small dense table
        gS = _fc.all_reduce(gS, "sum", _GRP)
        S_acc2 = S_acc + gS * gS
        S_new = S_tab - a.emb_lr * gS * torch.rsqrt(S_acc2)
        if _INPLACE:
            with torch.no_grad():
                S_tab.copy_(S_new)
        return loss.detach(), newp, am2, av2, at2, S_new, S_acc2

    if os.environ.get("RECSYS_T_DYNCFG") == "1":
        import torch._dynamo as _dyn
        _dyn.config.guard_nn_modules = False          # module attributes are not guarded (constant model)
        try:
            _dyn.config.skip_tensor_guards_with_matching_dict_tags = True
        except Exception:  # noqa: BLE001
            pass
        try:
            torch._C._dynamo.eval_frame._set_lru_cache(False)   # noqa: SLF001
        except Exception:  # noqa: BLE001
            pass
    _LEAVES = os.environ.get("RECSYS_T_LEAVES", "1") == "1"
    # NOTE: torch-neuronx release notes list torch.func among the unsupported APIs. This path measures faster
    # at K=1 but is off by default and should not be treated as a supported configuration.
    _FUNC = os.environ.get("RECSYS_T_FUNC") == "1"
    _GDUMP = os.environ.get("RECSYS_T_GDUMP") == "1"
    _GD = []
    if _LEAVES:
        _SINK = torch.zeros(BL, len(HOT_L) * D, device=DEV, requires_grad=True)
        _S_LEAF = S_tab.detach().clone().requires_grad_(True)     # the small table itself as a grad leaf
    _SC_T = torch.from_numpy(np.ascontiguousarray(SSLOTS, dtype=np.int64)).to(DEV)
    _SV_T = torch.from_numpy(np.ascontiguousarray(S_VOC, dtype=np.int32)).to(DEV)
    # RECSYS_T_CAUTOGRAD=1: compiled autograd traces the backward into the same graph as the forward, which is
    # the structural fix for this backend emitting several graphs per training step.
    # STATUS (torch 2.14.0 / torch-neuronx 2.14.3.1.4): works at world=1, fails at world>1 with
    # "IndexError: list index out of range" inside the generated AOT backward prologue. The prologue is built
    # with fewer arguments than the graph indexes, and its opaque-object list is empty even though the graph
    # contains NKI custom ops. Reported upstream; kept behind this flag for retesting on a newer release.
    # Off by default: nothing here depends on it, and it has no measured speedup for this model.
    if os.environ.get("RECSYS_T_CAUTOGRAD") == "1":
        try:
            torch._dynamo.config.compiled_autograd = True
        except Exception:  # noqa: BLE001
            pass
    _c_fused = torch.compile(_fused_step, backend=CB) if CB else _fused_step
    KSTEP = int(os.environ.get("RECSYS_T_KSTEP", "1"))

    def _fused_k(table, S_tab, S_acc, flatp, am, av, at, locs, inv32s, ws, denses, labels, slocs, perms, conts, endss):
        """K training steps in ONE compiled region (Python / Dynamo / AOT overhead paid once per K steps)."""
        losses = []
        for k in range(KSTEP):
            loss, newp, am, av, at, S_new, S_acc = _fused_step(
                table, S_tab, S_acc, flatp, am, av, at, locs[k], inv32s[k], ws[k], denses[k], labels[k], slocs[k],
                perms[k], conts[k], endss[k])
            losses.append(loss)
        return torch.stack(losses), newp, am, av, at, S_new, S_acc

    _c_fused_k = (torch.compile(_fused_k, backend=CB) if CB else _fused_k) if KSTEP > 1 else None
    if os.environ.get("RECSYS_T_SKIPGUARD") == "1" and CB:
        _c_fused_sg0 = _c_fused
        _SG = {"n": 0}

        def _c_fused(*xs):            # after warm-up: skip guard evaluation (shapes / dtypes never change)
            if _SG["n"] < 3:
                _SG["n"] += 1
                return _c_fused_sg0(*xs)
            with torch.compiler.set_stance(skip_guard_eval_unsafe=True):
                return _c_fused_sg0(*xs)
    if os.environ.get("RECSYS_T_NOGUARD") == "1" and CB:
        # after the first compile, skip Dynamo guard evaluation on every call (shapes/dtypes never change here)
        _c_fused_g = _c_fused
        _FG = {"n": 0}

        def _c_fused(*xs):
            if _FG["n"] < 3:
                _FG["n"] += 1
                return _c_fused_g(*xs)
            with torch.compiler.set_stance("fail_on_recompile"):
                return _c_fused_g(*xs)


FPROF = {"h2d": 0.0, "call": 0.0, "copy": 0.0, "pre": 0.0, "n": 0}
_H2D_THREAD = os.environ.get("RECSYS_T_H2DTHREAD", "0") == "1"   # measured slower (GIL)
if _H2D_THREAD:
    from concurrent.futures import ThreadPoolExecutor as _TPE
    _H2D_POOL = _TPE(max_workers=1)


def step_fused(p, t=None, p_next=None):
    global _adam_m, _adam_v, _adam_t, S_acc
    _a = time.perf_counter()
    if t is not None and hasattr(t, "result"):
        t = t.result()
    if t is None:
        t = to_dev(p)
    if os.environ.get("RECSYS_T_SYNCPRE") == "1":
        torch.neuron.synchronize()
        FPROF["sync"] = FPROF.get("sync", 0.0) + (time.perf_counter() - _a if _STEPNO[0] >= 20 else 0.0)
    _b = time.perf_counter()
    if p_next is not None and _INPLACE and _H2D_THREAD:
        _NEXT[0] = _H2D_POOL.submit(to_dev, p_next)          # next batch's H2D on a side thread (a Future)
    elif p_next is not None and _INPLACE and _H2D_AT != "after":   # next batch's H2D BEFORE the step is queued
        _q0 = time.perf_counter()
        _NEXT[0] = to_dev(p_next)
        if _STEPNO[0] >= 20:
            FPROF["todev"] = FPROF.get("todev", 0.0) + time.perf_counter() - _q0
    loss, newp, _adam_m, _adam_v, _adam_t, S_new, S_acc = _c_fused(
        table, (_S_LEAF if _LEAVES else S_tab.detach()), S_acc, flat_p.data, _adam_m, _adam_v, _adam_t, t["loc"], t["inv32"], t["w"],
        t["dense"], t["label"], next(t[k] for k in ("slocT", "sloc", "sraw") if k in t), t["perm"], t["cont"], t["ends"])
    if p_next is not None and _INPLACE and _H2D_AT == "after" and not _H2D_THREAD:
        _NEXT[0] = to_dev(p_next)
    _c = time.perf_counter()
    if not _INPLACE:
        with torch.no_grad():
            flat_p.data.copy_(newp)
            S_tab.data.copy_(S_new)
    _d = time.perf_counter()
    if p_next is not None and not _INPLACE:
        _NEXT[0] = to_dev(p_next)
    _e = time.perf_counter()
    if _STEPNO[0] >= 20:
        FPROF["h2d"] += _b - _a; FPROF["call"] += _c - _b; FPROF["copy"] += _d - _c; FPROF["pre"] += _e - _d
        FPROF["n"] += 1
    _STEPNO[0] += 1
    return loss


def step_fused_k(ps, ts):
    """ps: list of KSTEP host batches; ts: their device dicts (stacked along a new leading dim)."""
    global _adam_m, _adam_v, _adam_t, S_acc
    keys = ["loc", "inv32", "w", "dense", "label", next(k for k in ("slocT", "sloc", "sraw") if k in ts), "perm", "cont", "ends"]
    losses, newp, _adam_m, _adam_v, _adam_t, S_new, S_acc = _c_fused_k(
        table, (_S_LEAF if _LEAVES else S_tab.detach()), S_acc, flat_p.data, _adam_m, _adam_v, _adam_t,
        *[ts[k] for k in keys])
    _STEPNO[0] += KSTEP
    return losses


def stack_dev(ps, keys=None):
    """One H2D per key for K batches: np.stack on host, then a single non_blocking copy.
    Only the keys the device step consumes are transferred (RECSYS_T_ALLKEYS=1 restores the old behaviour)."""
    if keys is None:
        keys = [k for k in ps[0] if k != "U"]
        if os.environ.get("RECSYS_T_ALLKEYS", "0") != "1":
            keys = [k for k in keys if k in _STEP_KEYS]
    return {k: torch.from_numpy(np.stack([p[k] for p in ps])).to(DEV, non_blocking=True) for k in keys}


def step(p, t=None, p_next=None):
    global table, acc_t
    if FUSED:
        return step_fused(p, t, p_next)
    t0 = time.perf_counter()
    if t is None:
        t = to_dev(p)
    if not FLAT:
        opt.zero_grad(set_to_none=True)
    if a.emb == "dense":
        if table.grad is not None:
            table.grad = None
        rows = Fn.embedding(t["fid"], table)
        loss = c_fwd_loss(rows, t["w"], t["dense"], t["label"])
        loss.backward()
        allreduce_grads()
        if WORLD > 1:
            dist.all_reduce(table.grad)
            table.grad.div_(WORLD)
        with torch.no_grad():
            nt, acc_t = c_adagrad(table.data, acc_t, table.grad)
            table.data.copy_(nt)
    else:
        t0 = _tick("h2d", t0)
        if a.emb_fwd == "nki":
            # gather the batch-unique rows [UP, D] (compiled), then the NKI gather + pool on device; pooled is the
            # grad-carrying input, rows.grad (per slot) comes from EmbPool.backward
            with torch.no_grad():
                if SHARD:   # owned rows of the batch's unique set, then all_gather -> [UP, D] in slot order
                    own = c_gather_own(table, t["loc"])
                    E = torch.empty(UP, D, device=DEV)
                    dist.all_gather_into_tensor(E, own)
                else:
                    E = c_gather_u(table, t["uq"])
            rows = torch.zeros(BL, len(HOT_L) * D, device=DEV).requires_grad_(True)   # grad sink: d loss / d pooled (sparse fields)
            pooled = c_embpool(rows, E, t["inv32"], t["w"])
            sp = SmallPool.apply(S_tab, t["slocT"]) if SMALL_F else None
            t0 = _tick("gather", t0)
            loss = c_fwd_loss(rows, t["w"], t["dense"], t["label"], pooled, sp)
            if p_next is not None and _H2D_AT == "fwd":
                _NEXT[0] = to_dev(p_next)
        else:
            with torch.no_grad():
                rows = c_gather(table, t["uq"], t["inv"])
            rows.requires_grad_(True)
            t0 = _tick("gather", t0)
            loss = c_fwd_loss(rows, t["w"], t["dense"], t["label"])
        t0 = _tick("fwd", t0)
        if FLAT:      # grads as outputs (no per-parameter accumulate graphs), one concat into the flat grad
            gs = torch.autograd.grad(loss, params + [rows] + ([S_tab] if SMALL_F else []))
            if SMALL_F:
                gS = gs[-1]
                gs = gs[:-1]
            flat_p.grad = c_cat_grads(*gs[:-1])
            rows.grad = gs[-1]
            if p_next is not None and _H2D_AT == "bwd":   # next batch's H2D after the bwd is queued
                _NEXT[0] = to_dev(p_next)
        else:
            loss.backward()
        t0 = _tick("bwd", t0)
        allreduce_grads()
        with torch.no_grad():
            if SHARD:
                gslot = c_expand(rows.grad, t["w"]).reshape(-1, D).contiguous()       # [BL*PFT, D]
                gall = torch.empty(WORLD * gslot.shape[0], D, device=DEV)
                dist.all_gather_into_tensor(gall, gslot)                             # rank-major positions
                t0 = _tick("emb_reduce", t0)
                red = c_reduce_own(gall, t["perm"], t["cont"], t["ends"])            # [US, D] owner rows
                c_apply_own(table, red, t["loc"])
                red = None
            elif a.segsum == "nki":
                gslot = (c_expand(rows.grad, t["w"]) if a.emb_fwd == "nki" else rows.grad)
                red = c_reduce_n(gslot, t["w"] if a.emb_fwd != "nki" else torch.ones_like(t["w"]), t["perm"], t["cont"], t["ends"])
                if WORLD > 1:
                    t0 = _tick("emb_reduce", t0)
            elif TSEG:
                red = c_reduce_s(rows.grad, t["w"], t["perm"], t["seg"])
            else:
                red = c_reduce(rows.grad, t["w"], t["inv"])
            if SHARD:
                red = None
            if WORLD > 1 and red is not None:                  # same global unique set on every rank
                dist.all_reduce(red)                           # loss pre-scaled by 1/WORLD (FLAT)
                if not FLAT:
                    red.div_(WORLD)
                t0 = _tick("emb_allreduce", t0)
            if SHARD:
                pass
            elif TJOINT:
                c_apply_j(table, red, t["uq"])
            else:
                c_apply(table, acc_t, red, t["uq"])
            if SMALL_F:                                        # dense small table: all-reduce + dense Adagrad
                if WORLD > 1:
                    dist.all_reduce(gS)
                c_sada(S_tab, S_acc, gS)
        t0 = _tick("emb_update", t0)
    c_opt_step()
    _tick("adam", t0)
    _STEPNO[0] += 1
    return loss.detach()


def auc(y, p):
    o = np.argsort(p, kind="mergesort")
    ps, ys = p[o], y[o]
    _, first, cnt = np.unique(ps, return_index=True, return_counts=True)
    r = np.repeat(first + (cnt - 1) / 2.0 + 1, cnt)
    npos = ys.sum()
    return float((r[ys == 1].sum() - npos * (npos + 1) / 2) / (npos * (len(ys) - npos)))


def _full_from_shards():
    """All ranks: gather every shard's [VL, D] table rows; returns the [V + UP, D] full table on rank 0."""
    loc = table[:VL, :D].contiguous()
    allp = torch.empty(WORLD * VL, D, device=DEV)
    dist.all_gather_into_tensor(allp, loc)
    if RANK:
        return None
    a3 = allp.reshape(WORLD, VL, D).transpose(0, 1).reshape(WORLD * VL, D)   # row id = j*W + r
    return torch.cat([a3[:V], torch.zeros(UP, D, device=DEV)], 0)


def evaluate(tag):
    full = _full_from_shards() if SHARD else None
    if RANK:
        return
    ev = load(a.eval_split)
    if a.eval_rows:
        ev = {k: v[:a.eval_rows] for k, v in ev.items()}
    n, EB, preds = len(ev["label"]), 8192, []
    t0 = time.time()
    if SMALL_F:       # training feeds pooled fields grouped [large..., small...]; same order here
        Sfull = torch.zeros(V, D, device=DEV)

        def _pred(tb, fid, w, dn):
            r = tb[fid]
            lp = torch.cat(pool_runs_for(r[:, LSLOTS], w[:, LSLOTS], RUNS_L), -1)
            spp = torch.cat(pool_runs_for(r[:, SSLOTS], w[:, SSLOTS], RUNS_S), -1)
            with torch.autocast(device_type="cpu" if a.device == "cpu" else "neuron", dtype=TDT, enabled=TDT is not None):
                lg = tower(r, w, dn, pooled=[lp, spp])
            return torch.sigmoid(lg.float())
        c_pred = comp(_pred)
    else:
        c_pred = comp(lambda tb, fid, w, dn: torch.sigmoid(tower(tb[fid], w, dn).float()))
    with torch.no_grad():
        for i in range(0, n, EB):
            cat, dn = ev["cat"][i:i + EB], ev["dense"][i:i + EB]
            m = len(cat)
            if m < EB:
                cat = np.concatenate([cat, np.zeros((EB - m, FT), cat.dtype)])
                dn = np.concatenate([dn, np.zeros((EB - m, ND), dn.dtype)])
            w = (cat != a.pad_id).astype(np.float32) if a.pad_id >= 0 else np.ones(cat.shape, np.float32)
            tb = full if SHARD else (table.data if isinstance(table, nn.Parameter) else (table[:, :D] if TJOINT else table))
            if SMALL_F:
                if i == 0:
                    tbf = tb.clone()
                    tbf[torch.from_numpy(_srows).to(DEV)] = (_S_LEAF if (FUSED and _LEAVES) else S_tab).detach()
                tb = tbf
            pr = c_pred(tb, torch.from_numpy(fuse(cat)).to(DEV), torch.from_numpy(w).to(DEV),
                        torch.from_numpy(dn.astype(np.float32)).to(DEV))
            preds.append(pr.cpu().numpy()[:m])
    p = np.concatenate(preds).astype(np.float64)
    y = ev["label"].astype(np.float64)
    res = {f"auc_{spec['labels'][k]}": auc(y[:, k], p[:, k]) for k in range(T)}
    log(event="eval", tag=tag, rows=n, secs=round(time.time() - t0, 1), **res)


steps_per_epoch = len(train["label"]) // B
total = steps_per_epoch * a.epochs
if a.max_steps:
    total = min(total, a.max_steps)
_FIXED = int(os.environ.get("RECSYS_T_FIXED", "0"))       # benchmark: reuse the first N batches (host idle)
_LC = ProcLoader if os.environ.get("RECSYS_T_PROC", "1") == "1" else Loader
if SHM and SHARD:
    _LC = ShmLoader
# default for the sharded fast path: precompute all distinct batches once and keep them on device when they fit
# (RECSYS_T_DEVRES_MAX_GB per rank, default 6); otherwise stream from the precomputed /dev/shm file
_pre_bytes = sum(int(np.prod(sh)) * np.dtype(dt).itemsize for _, sh, dt in _slice_spec()) * (len(train["label"]) // B) \
    if (SHARD and WORLD > 1 and FUSED) else 0
_PRE_DEF = "0"   # benchmark-only: precomputed / device-resident batches reuse ONE shuffle every epoch
if os.environ.get("RECSYS_T_PRECOMP", _PRE_DEF) == "1" and SHARD and WORLD > 1:
    log(event="warning", msg="RECSYS_T_PRECOMP: one shuffle reused every epoch (benchmark mode, not production)")
    _LC = PrecompLoader
    os.environ.setdefault("RECSYS_T_DEVRES", "1" if _pre_bytes / 1e9 <= float(os.environ.get("RECSYS_T_DEVRES_MAX_GB", "6")) else "0")
loader = _LC(min(total, _FIXED) if _FIXED else total, np.random.default_rng(a.seed))
t_last, last_i = time.time(), 0
t0 = time.time()
def _batches():
    if not _FIXED:
        yield from loader
        return
    fx = list(loader)
    for i in range(total):
        yield fx[i % len(fx)]


HOST = {"wait": 0.0, "step": 0.0, "h2d": 0.0, "loss": 0.0}
_DEVRES = os.environ.get("RECSYS_T_DEVRES") == "1" and isinstance(loader, PrecompLoader) and FUSED
if _DEVRES:
    _dbs = loader.device_batches()
    log(event="devres", batches=len(_dbs))
    if KSTEP > 1:
        _keys = [k for k in _dbs[0][1]]
        # groups follow the global step order i -> batch i % nb (exactly the K=1 order); the group pattern repeats
        # every lcm(nb, K) steps
        import math as _math
        _nb = len(_dbs)
        _ng = _math.lcm(_nb, KSTEP) // KSTEP
        _groups = [{k: torch.stack([_dbs[(g * KSTEP + q) % _nb][1][k] for q in range(KSTEP)]) for k in _keys}
                   for g in range(_ng)]
    i = 0
    while i < total:
        _h1 = time.perf_counter()
        if KSTEP > 1:
            gi = (i // KSTEP) % len(_groups)
            losses = step_fused_k(None, _groups[gi]); nstep = KSTEP
        else:
            U_, d_ = _dbs[i % len(_dbs)]
            losses = step_fused(None, d_, None).reshape(1); nstep = 1
        if i >= 20:
            HOST["step"] += time.perf_counter() - _h1
        for q in range(nstep):
            j = i + q
            if j < 3 or (j + 1) % a.log_every == 0 or j == total - 1:
                lv = float(losses[q]) * (WORLD if (WORLD > 1 and FLAT) else 1)
                now = time.time()
                ms = (now - t_last) * 1e3 / max(1, j + 1 - last_i)
                log(event="train", step=j + 1, loss=lv, unique=0, ms_per_step=round(ms, 2), samples_per_s=round(B / ms * 1e3))
                t_last, last_i = now, j + 1
        i += nstep
    total = i
_it = iter(_batches() if not _DEVRES else [])
_pn = next(_it, None) if not _DEVRES else None
_tn = None
_AHEAD = int(os.environ.get("RECSYS_T_AHEAD", "1"))     # H2D issued this many steps ahead (2 = double buffer)
if FUSED and _AHEAD == 2:
    import collections as _col
    _dq = _col.deque()                                     # (p, device tensors) already issued
    _dq.append((_pn, to_dev(_pn)))                      # batch 0 was already pulled above (was skipped before)
    for _ in range(1):
        _pp = next(_it, None)
        if _pp is not None:
            _dq.append((_pp, to_dev(_pp)))
if FUSED and KSTEP > 1 and not _DEVRES:
    i = 0
    _grp = [_pn] + [next(_it) for _ in range(KSTEP - 1)]        # _pn = batch 0 (already pulled above)
    _tdev = stack_dev(_grp)
    # 2-groups-ahead H2D (RECSYS_T_H2D_KAHEAD=2, default): issue group n+1's copies BEFORE queueing group n's
    # step, so the non_blocking H2D has the whole step to land instead of being waited on at the next iteration.
    _KAHEAD = int(os.environ.get("RECSYS_T_H2D_KAHEAD", "1"))   # 2 = pre-issue before the step: measured a wash
    _pend = None
    while i + KSTEP <= total:
        _h0 = time.perf_counter()
        _nxt = [next(_it, None) for _ in range(KSTEP)] if i + 2 * KSTEP <= total else None
        _h1 = time.perf_counter()
        if _KAHEAD >= 2 and _nxt is not None:
            _pend = stack_dev(_nxt)                         # issue BEFORE the step call
        _h15 = time.perf_counter()
        losses = step_fused_k(_grp, _tdev)
        _h2 = time.perf_counter()
        if _KAHEAD >= 2:
            _tdev_n = _pend
        elif _nxt is not None:
            _tdev_n = stack_dev(_nxt)                       # next group's H2D after this group is queued
        _h3 = time.perf_counter()
        if _KAHEAD >= 2:
            _h2, _h3 = _h2 - (_h15 - _h1), _h3 - (_h15 - _h1)   # attribute the pre-issue to h2d, not step
        if i >= 20:
            HOST["wait"] += _h1 - _h0
            HOST["step"] += _h2 - _h1
            HOST["h2d"] += _h3 - _h2
            HOST["loss"] += 0.0
        for k in range(KSTEP):
            j = i + k
            if j < 3 or (j + 1) % a.log_every == 0 or j == total - 1:
                lv = float(losses[k]) * (WORLD if (WORLD > 1 and FLAT) else 1)
                now = time.time()
                ms = (now - t_last) * 1e3 / max(1, j + 1 - last_i)
                log(event="train", step=j + 1, loss=lv, unique=int(_grp[k].get("U", 0)), ms_per_step=round(ms, 2),
                    samples_per_s=round(B / ms * 1e3))
                t_last, last_i = now, j + 1
        i += KSTEP
        if _nxt is None:
            break
        _grp, _tdev = _nxt, _tdev_n
    total = i
for i in range(total if not ((FUSED and KSTEP > 1) or _DEVRES) else 0):
    if FUSED and _AHEAD == 2:
        _h0 = time.perf_counter()
        p, tdev = _dq.popleft()
        _pp = next(_it, None)                              # batch i+2 (host)
        _h1 = time.perf_counter()
        loss = step_fused(p, tdev, None)
        if _pp is not None:                                # issue i+2's H2D right after step i is queued
            _dq.append((_pp, to_dev(_pp)))
        if i >= 20:
            HOST["wait"] += _h1 - _h0
            HOST["step"] += time.perf_counter() - _h1
        if i < 3 or (i + 1) % a.log_every == 0 or i == total - 1:
            lv = float(loss) * (WORLD if (WORLD > 1 and FLAT) else 1)
            now = time.time()
            ms = (now - t_last) * 1e3 / max(1, i + 1 - last_i)
            log(event="train", step=i + 1, loss=lv, unique=int(p.get("U", 0)), ms_per_step=round(ms, 2),
                samples_per_s=round(B / ms * 1e3))
            t_last, last_i = now, i + 1
        continue
    p = _pn
    _h0 = time.perf_counter()
    _pn = next(_it, None)
    _h1 = time.perf_counter()
    _NEXT[0] = None
    loss = step(p, _tn, _pn if os.environ.get("RECSYS_T_PREH2D", "1") == "1" else None)
    _tn = _NEXT[0]
    if i >= 20:
        HOST["wait"] += _h1 - _h0
        HOST["step"] += time.perf_counter() - _h1
    if i < 3 or (i + 1) % a.log_every == 0 or i == total - 1:
        lv = float(loss) * (WORLD if (WORLD > 1 and FLAT) else 1)
        now = time.time()
        ms = (now - t_last) * 1e3 / max(1, i + 1 - last_i)
        log(event="train", step=i + 1, loss=lv, unique=int(p.get("U", 0)), ms_per_step=round(ms, 2),
            samples_per_s=round(B / ms * 1e3))
        t_last, last_i = now, i + 1
wall = time.time() - t0
if FUSED and _GDUMP and RANK == 0:
    np.savez(os.environ.get("RECSYS_T_GDUMP_OUT", "/tmp/gdump.npz"), **{f"{k}{i}": t.float().cpu().numpy() for i, g in enumerate(_GD[:2]) for k, t in zip(("flat", "sink", "S"), g)})
if os.environ.get("RECSYS_DUMP") and RANK == 0:
    np.savez(os.environ["RECSYS_DUMP"], *[p.detach().cpu().numpy() for p in params],
             table=(table.data if isinstance(table, nn.Parameter) else table)[:V, :D].cpu().numpy())
log(event="host", rank=RANK, loader_wait_ms=round(HOST["wait"] * 1e3 / max(1, total - 20), 2),
    step_call_ms=round(HOST["step"] * 1e3 / max(1, total - 20), 2),
    h2d_ms=round(HOST.get("h2d", 0.0) * 1e3 / max(1, total - 20), 2),
    loss_sync_ms=round(HOST.get("loss", 0.0) * 1e3 / max(1, total - 20), 2),
    **({f"fused_{k}_ms": round(v * 1e3 / max(1, FPROF["n"]), 2) for k, v in FPROF.items() if k != "n"} if FUSED else {}))
log(event="done", steps=total, wall_s=round(wall, 1), **({"prof_ms_per_step": {k: round(v * 1e3 / max(1, total - 5), 2) for k, v in PROF.items()}} if PROF else {}))
evaluate("final")
if WORLD > 1:
    dist.barrier()            # keep every rank (and the shared compile service) alive until rank 0's eval is done
    dist.destroy_process_group()
