# source: new (Keras-Recsys, 2026-12-22)
"""Small-vocab field pooling on TensorE via one-hot matmuls (fwd + bwd), for --small-dense.

Small fields (vocab <= ~1k) are expanded to R "rows" = sum over small slots of the field vocab (multi-hot slots
repeat their field's vocab), padded to NB blocks of 128. Row r has (slot(r), vid(r), field(r)).

  slocT [NS, BL] fp16  local id of small slot s for sample b (-1 = pad / empty)
  sel   [NS, R] fp16   sel[s, r] = 1 if slot(r) == s
  vidc  [P, NB] fp32   vid of row k*128 + p (-2 for pad rows)
  vidr  [P, R] fp32    vid(r) broadcast over partitions (bwd sample-major compare)
  wexp  [R, C] bf16    wexp[r, field(r)*D + d] = S[row(r), d], 0 elsewhere (C = n_small_fields * D)

fwd: pooled[b, c] = sum_r onehot[b, r] * wexp[r, c]              (onehotT built rows-on-partitions)
bwd: gw[r, c]     = sum_b onehot[b, r] * g[b, c]  (only c in field(r)'s D columns are used; packed in PSUM)

LNC=2: call kernel[2]; program pid takes samples [pid*BL/2, (pid+1)*BL/2).
"""
import nki
import nki.isa as nisa
import nki.language as nl

import os as _os
P = 128
# Static DMA (dge_mode=none) for compile-time-known transfers. DEFAULT OFF ("auto").
# Standalone it is a clear win (emb_fwd 117->101 us, segsum 302->277, GpSimd to ~0), but IN THE REAL STEP it is
# 41 % SLOWER (13.26 vs 9.24 ms fixed): the static descriptors are generated at NEFF load into a fixed ring that
# the 4 ranks then contend on, and the step runs these kernels 100s of times per second rather than once.
# Keep "none" only for isolated/standalone kernel runs.
_DGE = {"none": nisa.dge_mode.none, "hw": nisa.dge_mode.hwdge, "sw": nisa.dge_mode.swdge,
        "auto": nisa.dge_mode.unknown}[_os.environ.get("RECSYS_SP_DGE", "auto")]
NT = 512
SPLIT = _os.environ.get("RECSYS_SP_SPLIT", "0") == "1"     # PSUM->SBUF output copies on ScalarE (VectorE does the compares)


def _eng(k):
    return (nisa.engine.scalar if (SPLIT and k % 2) else nisa.engine.vector)


# compare-engine rotation for the one-hot builds: string of v/g/s, e.g. "vg" alternates VectorE / GpSimd
_CMP = _os.environ.get("RECSYS_SP_CMP", "v")
_EMAP = {"v": nisa.engine.vector, "g": nisa.engine.gpsimd, "s": nisa.engine.scalar}


def _ceng(k):
    return _EMAP[_CMP[k % len(_CMP)]]


@nki.jit
def small_pool_fwd(slocT, sel, vidc, wexp, spans: tuple, ncores: int):
    NS, BL = slocT.shape
    R, C = wexp.shape
    NB = R // P
    out = nl.ndarray((BL, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    pid = nl.program_id(0) if ncores > 1 else 0
    nst = BL // NT // ncores
    sel_s = nl.ndarray((NS, R), dtype=nl.float16, buffer=nl.sbuf)
    nisa.dma_copy(dst=sel_s, src=sel, dge_mode=_DGE)
    vc = nl.ndarray((P, NB), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=vc, src=vidc, dge_mode=_DGE)
    w_s = nl.ndarray((P, NB, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    for k in range(NB):
        nisa.dma_copy(dst=w_s[0:P, k, 0:C], src=wexp[k * P:(k + 1) * P, 0:C], dge_mode=_DGE)
    for i in range(nst):
        n0 = (pid * nst + i) * NT
        st = nl.ndarray((NS, NT), dtype=nl.float16, buffer=nl.sbuf)
        nisa.dma_copy(dst=st, src=slocT[0:NS, n0:n0 + NT], dge_mode=_DGE)
        oh = nl.ndarray((P, NB, NT), dtype=nl.bfloat16, buffer=nl.sbuf)          # onehotT: rows x samples
        for k in range(NB):
            ex = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ex, stationary=sel_s[0:NS, k * P:(k + 1) * P], moving=st, accumulate=False)
            nisa.tensor_scalar(dst=oh[0:P, k, 0:NT], data=ex, op0=nl.equal, operand0=vc[0:P, k:k + 1], engine=_ceng(k))
        for q in range(NT // P):
            ps = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.psum)
            for k in range(NB):
                c0, c1 = (0, C) if k == 0 else spans[k]
                nisa.nc_matmul(dst=ps[0:P, c0:c1], stationary=oh[0:P, k, q * P:(q + 1) * P],
                               moving=w_s[0:P, k, c0:c1], accumulate=(k > 0))
            o = nl.ndarray((P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o, src=ps, engine=(nisa.engine.scalar if SPLIT else nisa.engine.vector))
            nisa.dma_copy(dst=out[n0 + q * P:n0 + (q + 1) * P, 0:C], src=o, dge_mode=_DGE)
    return out


def wexp_chunks(fields, D):
    """Static DMA plan for building wexp in-kernel from the compact table S [VS, D]: tuples
    (block k, partition p0, rows n, S row s0, column c0) meaning wexp rows k*P+p0 .. +n = S[s0 .. s0+n] at cols c0."""
    out, r, fo = [], 0, 0
    for j, (v, h) in enumerate(fields):
        for _ in range(h):
            x = 0
            while x < v:
                k, p0 = divmod(r + x, P)
                n = min(v - x, P - p0)
                out.append((k, p0, n, fo + x, j * D))
                x += n
            r += v
        fo += v
    return tuple(out)


@nki.jit
def small_pool_fwd_s(slocT, sel, vidc, Sb, chunks: tuple, spans: tuple, ncores: int):
    """small_pool_fwd with wexp built in SBUF from Sb [VS, D] bf16 (no XLA-side expansion before the call)."""
    NS, BL = slocT.shape
    R = sel.shape[1]
    NB = R // P
    Dd = Sb.shape[1]
    C = max(c0 for _, _, _, _, c0 in chunks) + Dd
    out = nl.ndarray((BL, C), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    pid = nl.program_id(0) if ncores > 1 else 0
    nst = BL // NT // ncores
    sel_s = nl.ndarray((NS, R), dtype=nl.float16, buffer=nl.sbuf)
    nisa.dma_copy(dst=sel_s, src=sel, dge_mode=_DGE)
    vc = nl.ndarray((P, NB), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=vc, src=vidc, dge_mode=_DGE)
    w_s = nl.ndarray((P, NB, C), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.memset(dst=w_s, value=0.0)
    for k, p0, n, s0, c0 in chunks:
        nisa.dma_copy(dst=w_s[p0:p0 + n, k, c0:c0 + Dd], src=Sb[s0:s0 + n, 0:Dd], dge_mode=_DGE)
    for i in range(nst):
        n0 = (pid * nst + i) * NT
        st = nl.ndarray((NS, NT), dtype=nl.float16, buffer=nl.sbuf)
        nisa.dma_copy(dst=st, src=slocT[0:NS, n0:n0 + NT], dge_mode=_DGE)
        oh = nl.ndarray((P, NB, NT), dtype=nl.bfloat16, buffer=nl.sbuf)
        for k in range(NB):
            ex = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=ex, stationary=sel_s[0:NS, k * P:(k + 1) * P], moving=st, accumulate=False)
            nisa.tensor_scalar(dst=oh[0:P, k, 0:NT], data=ex, op0=nl.equal, operand0=vc[0:P, k:k + 1])
        for q in range(NT // P):
            ps = nl.ndarray((P, C), dtype=nl.float32, buffer=nl.psum)
            for k in range(NB):
                c0, c1 = (0, C) if k == 0 else spans[k]
                nisa.nc_matmul(dst=ps[0:P, c0:c1], stationary=oh[0:P, k, q * P:(q + 1) * P],
                               moving=w_s[0:P, k, c0:c1], accumulate=(k > 0))
            o = nl.ndarray((P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=o, src=ps, engine=(nisa.engine.scalar if SPLIT else nisa.engine.vector))
            nisa.dma_copy(dst=out[n0 + q * P:n0 + (q + 1) * P, 0:C], src=o, dge_mode=_DGE)
    return out


@nki.jit
def small_pool_bwd(g, slocT, sel, vidr, spans: tuple, packs: tuple, ncores: int):
    """g [BL, C] bf16 -> gw [ncores, P, 2*NT] fp32: block k's [P, span_k] partial sums at packs[k] = (bank, off)."""
    NS, BL = slocT.shape
    R = sel.shape[1]
    NB = R // P
    C = g.shape[1]
    gw = nl.ndarray((ncores, P, 2 * NT), dtype=nl.float32, buffer=nl.shared_hbm)
    pid = nl.program_id(0) if ncores > 1 else 0
    nst = BL // NT // ncores
    sel_s = nl.ndarray((NS, R), dtype=nl.float16, buffer=nl.sbuf)
    nisa.dma_copy(dst=sel_s, src=sel, dge_mode=_DGE)
    vr = nl.ndarray((P, R), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=vr, src=vidr, dge_mode=_DGE)
    accA = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.psum)
    accB = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.psum)
    accs = (accA, accB)
    first = True
    for i in range(nst):
        n0 = (pid * nst + i) * NT
        st = nl.ndarray((NS, NT), dtype=nl.float16, buffer=nl.sbuf)
        nisa.dma_copy(dst=st, src=slocT[0:NS, n0:n0 + NT], dge_mode=_DGE)
        for q in range(NT // P):
            oh = nl.ndarray((P, R), dtype=nl.bfloat16, buffer=nl.sbuf)           # sample-major one-hot
            for c in range((R + NT - 1) // NT):
                r0, r1 = c * NT, min(R, (c + 1) * NT)
                ex = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.psum)
                nisa.nc_matmul(dst=ex[0:P, 0:r1 - r0], stationary=st[0:NS, q * P:(q + 1) * P],
                               moving=sel_s[0:NS, r0:r1], accumulate=False)
                nisa.tensor_tensor(dst=oh[0:P, r0:r1], data1=ex[0:P, 0:r1 - r0], data2=vr[0:P, r0:r1], op=nl.equal,
                                   engine=_ceng(c))
            gs = nl.ndarray((P, C), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=gs, src=g[n0 + q * P:n0 + (q + 1) * P, 0:C], dge_mode=_DGE)
            for k in range(NB):
                c0, c1 = spans[k]
                bank, off = packs[k]
                nisa.nc_matmul(dst=accs[bank][0:P, off:off + c1 - c0], stationary=oh[0:P, k * P:(k + 1) * P],
                               moving=gs[0:P, c0:c1], accumulate=not first)
            first = False
    for bank in range(2):
        o = nl.ndarray((P, NT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=o, src=accs[bank])
        nisa.dma_copy(dst=gw[pid, 0:P, bank * NT:(bank + 1) * NT], src=o, dge_mode=_DGE)
    return gw


def plan(fields, D):
    """fields: list of (vocab, hotness) for the small fields, in pooled order. Returns the static plan + host
    constant arrays (numpy)."""
    import numpy as np
    rows = []                                    # (slot, vid, field)
    s = 0
    for j, (v, h) in enumerate(fields):
        for _ in range(h):
            rows += [(s, x, j) for x in range(v)]
            s += 1
    NS = s
    R0 = len(rows)
    NB = -(-R0 // P)
    R = NB * P
    C = len(fields) * D
    slot = np.full(R, -1, np.int64); vid = np.full(R, -2.0, np.float32); fld = np.zeros(R, np.int64)
    for r, (s_, x, j) in enumerate(rows):
        slot[r], vid[r], fld[r] = s_, x, j
    sel = np.zeros((NS, R), np.float16)
    sel[slot[:R0], np.arange(R0)] = 1
    vidc = vid.reshape(NB, P).T.copy()
    vidr = np.broadcast_to(vid[None, :], (P, R)).astype(np.float32).copy()
    spans = []
    for k in range(NB):
        fs = fld[k * P:(k + 1) * P][slot[k * P:(k + 1) * P] >= 0]
        lo = int(fs.min()) if len(fs) else 0
        hi = int(fs.max()) if len(fs) else 0
        spans.append((lo * D, (hi + 1) * D))
    # pack block spans into two 512-col PSUM banks (first-fit decreasing)
    order = sorted(range(NB), key=lambda k: -(spans[k][1] - spans[k][0]))
    fill = [0, 0]
    packs = [None] * NB
    for k in order:
        w = spans[k][1] - spans[k][0]
        b = 0 if fill[0] + w <= NT else 1
        assert fill[b] + w <= NT, "small fields too wide for 2 PSUM banks"
        packs[k] = (b, fill[b])
        fill[b] += w
    # S row of each expanded row (field offset + vid), for building wexp and aggregating gw
    foff = np.cumsum([0] + [v for v, _ in fields[:-1]])
    srow = np.where(slot >= 0, foff[fld] + np.maximum(vid, 0).astype(np.int64), 0)
    # bwd extraction: gw_packed[p, bank*512 + off + (fld*D - c0) + d] -> grow[k*P + p, d]
    ext = np.zeros((R, D), np.int64)
    for r in range(R):
        k, p = divmod(r, P)
        b, off = packs[k]
        ext[r] = b * NT + off + (fld[r] * D - spans[k][0]) + np.arange(D)
    return dict(NS=NS, R=R, NB=NB, C=C, sel=sel, vidc=vidc, vidr=vidr, spans=tuple(spans), packs=tuple(packs),
                slot=slot, fld=fld, srow=srow, valid=(slot >= 0), ext=ext, VS=int(sum(v for v, _ in fields)))
