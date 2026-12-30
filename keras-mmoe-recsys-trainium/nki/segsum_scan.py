# source: new (Keras-Recsys, 2026-12-18). Sort-based segment-sum: no indirect scatter / RMW at all.
"""Segment-sum of row gradients by sorted segmented scan (VectorE), with batched gathers only.

Inputs
  grow [N, 16] fp32   row gradients in natural position order
  perm [N] int32      positions sorted by slot (host)
  cont [N] fp32       cont[j] = 1 if slot(perm[j]) == slot(perm[j-1]) else 0  (cont[0] = 0)
  ends [umax] int32   ends[u] = last sorted index j with slot u, or N for an empty slot (reads a zero row)
Output
  red [umax, 16] fp32 = sum over k with slot[k] == u of grow[k]

Per chunk of G = 2048 sorted positions (partition p holds sorted positions base + p*MB + m, m < MB):
  1. batched gather: X[p, m, :] = grow[perm[base + p*MB + m]]
  2. per column d: S[:, :, d] = scan(cont with column m=0 zeroed, X[:, :, d])      (run sums inside a partition)
  3. tails T[p] = S[p, MB-1]; cross-partition carry by a scan over partitions on the transposed tails, seeded with the
     previous chunk's carry; S += mask(first run of the partition continues from the previous one) * carry_in
  4. contiguous store of S to scanned[base : base + G]
Final: red[u] = scanned[ends[u]] (batched gather; row N is zero).
"""
import nki
import nki.isa as nisa
import nki.language as nl

P = 128
import os as _os
# Static DMA (dge_mode=none) for compile-time-known transfers. DEFAULT OFF ("auto").
# Standalone it is a clear win (emb_fwd 117->101 us, segsum 302->277, GpSimd to ~0), but IN THE REAL STEP it is
# 41 % SLOWER (13.26 vs 9.24 ms fixed): the static descriptors are generated at NEFF load into a fixed ring that
# the 4 ranks then contend on, and the step runs these kernels 100s of times per second rather than once.
# Keep "none" only for isolated/standalone kernel runs.
_DGE = {"none": nisa.dge_mode.none, "hw": nisa.dge_mode.hwdge, "sw": nisa.dge_mode.swdge,
        "auto": nisa.dge_mode.unknown}[_os.environ.get("RECSYS_SEG_DGE", "auto")]
D = int(_os.environ.get("RECSYS_EMB_DIM", "16"))
# Sorted positions per partition. Chunk G = P*MB. MB=32 measured faster than 16 on a many-slot workload
# (Criteo_x1, 26 single-hot slots, N/core = 638,976: 14.50 -> 14.31-14.46 ms/step) and neutral on a
# few-slot one (KuaiRand, 3 sparse slots: 11.37 vs 11.34). Larger chunks mean fewer cross-partition
# carry fix-ups per step; MB=8 is clearly worse (16.29 ms) and MB=64 turns back down (14.56).
MB = int(_os.environ.get("RECSYS_SEG_MB", "32"))
G = P * MB
VEC = _os.environ.get("RECSYS_SEG_VEC", "1") == "1"   # broadcast scan / fix-up instead of per-column loops


def _gather_rows(src, idx_hbm, off):
    """[P, MB*D] tile: row (p, m) = src[idx_hbm[off + p*MB + m]] (DMA batching; index tile read column-major)."""
    ld = nl.ndarray((P, MB), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ld, src=idx_hbm.ap(pattern=[[1, P], [P, MB]], offset=off), dge_mode=_DGE)
    it = nl.ndarray((P, MB), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=it, data=ld, op0=nl.add, operand0=0)
    x = nl.ndarray((P, MB * D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=src.ap(pattern=[[D, G], [1, D]], vector_offset=it, indirect_dim=0))
    return x


def _scan_chunks(grow, perm, cont, scanned, carry_hbm, c_start, n_chunks, pid):
    """Segmented scan of sorted chunks [c_start, c_start + n_chunks) into scanned; final carry -> carry_hbm[pid]."""
    ones_d = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones_d, value=1.0)
    zeros_mb = nl.ndarray((P, MB), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zeros_mb, value=0.0)
    carry = nl.ndarray((D, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=carry, value=0.0)
    xs = [_gather_rows(grow, perm, c_start * G)]
    for ci_ in range(n_chunks):
        c = c_start + ci_
        base = c * G
        if ci_ + 1 < n_chunks:
            xs.append(_gather_rows(grow, perm, base + G))          # prefetch next chunk (issued before this compute)
        x = xs[ci_]
        x3 = x.reshape((P, MB, D))
        cf = nl.ndarray((P, MB), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=cf, src=cont.ap(pattern=[[MB, P], [1, MB]], offset=base), dge_mode=_DGE)      # cf[p, m] = cont[base+p*MB+m]
        cz = nl.ndarray((P, MB), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=cz, src=cf)
        nisa.memset(dst=cz[0:P, 0:1], value=0.0)                                         # break at partition start
        s = nl.ndarray((P, MB, D), dtype=nl.float32, buffer=nl.sbuf)
        if VEC:
            # one scan over the d-major view [P, D, MB]: the flattened sequence resets at every m=0 (cz[:, 0] = 0)
            nisa.tensor_tensor_scan(dst=s.permute((0, 2, 1)), data0=cz.expand_dim(1).broadcast(1, D),
                                    data1=x3.permute((0, 2, 1)), initial=0.0, op0=nl.multiply, op1=nl.add)
        else:
            for d in range(D):
                nisa.tensor_tensor_scan(dst=s[0:P, 0:MB, d], data0=cz, data1=x3[0:P, 0:MB, d], initial=0.0,
                                        op0=nl.multiply, op1=nl.add)
        # mask[p, m] = 1 while the partition's first run continues the previous partition's last run
        msk = nl.ndarray((P, MB), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor_scan(dst=msk, data0=cf, data1=zeros_mb, initial=1.0, op0=nl.multiply, op1=nl.add)
        # cross-partition carries in transposed space [D, P]
        tails_t_ps = nl.ndarray((D, P), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=tails_t_ps, data=s[0:P, MB - 1, 0:D])
        tails_t = nl.ndarray((D, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=tails_t, src=tails_t_ps)
        allc = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)                       # whole partition one run
        nisa.tensor_scalar(dst=allc, data=ones_d, op0=nl.multiply, operand0=msk[0:P, MB - 1:MB])
        allc_t_ps = nl.ndarray((D, P), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=allc_t_ps, data=allc)
        allc_t = nl.ndarray((D, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=allc_t, src=allc_t_ps)
        c0 = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)                         # first pos continues
        nisa.tensor_scalar(dst=c0, data=ones_d, op0=nl.multiply, operand0=cf[0:P, 0:1])
        c0_t_ps = nl.ndarray((D, P), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=c0_t_ps, data=c0)
        c0_t = nl.ndarray((D, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=c0_t, src=c0_t_ps)
        # full[p] = tails[p] + allc[p] * full[p-1]   (full[-1] = carry from the previous chunk)
        full = nl.ndarray((D, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor_scan(dst=full, data0=allc_t, data1=tails_t, initial=carry, op0=nl.multiply, op1=nl.add)
        # carry_in[p] = c0[p] * full[p-1]
        ci_t = nl.ndarray((D, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=ci_t[0:D, 1:P], data1=full[0:D, 0:P - 1], data2=c0_t[0:D, 1:P], op=nl.multiply)
        nisa.tensor_tensor(dst=ci_t[0:D, 0:1], data1=carry, data2=c0_t[0:D, 0:1], op=nl.multiply)
        nisa.tensor_copy(dst=carry, src=full[0:D, P - 1:P])
        ci_ps = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=ci_ps, data=ci_t)
        ci = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ci, src=ci_ps)
        if VEC:
            fx = nl.ndarray((P, MB, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=fx, data1=msk.expand_dim(2).broadcast(2, D), data2=ci.expand_dim(1).broadcast(1, MB),
                               op=nl.multiply)
            nisa.tensor_tensor(dst=s, data1=s, data2=fx, op=nl.add)
        else:
            for d in range(D):
                nisa.scalar_tensor_tensor(dst=s[0:P, 0:MB, d], data=msk, op0=nl.multiply, operand0=ci[0:P, d:d + 1],
                                          op1=nl.add, operand1=s[0:P, 0:MB, d])
        nisa.dma_copy(dst=scanned.ap(pattern=[[MB * D, P], [1, MB * D]], offset=base * D),
                      src=s.reshape((P, MB * D)))

    if carry_hbm is not None:
        ct_ps = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_transpose(dst=ct_ps, data=carry)
        ct = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ct, src=ct_ps)
        nisa.dma_copy(dst=carry_hbm[pid:pid + 1, :], src=ct, dge_mode=_DGE)


@nki.jit
def segsum_scan(grow, perm, cont, ends, umax: int):
    N = perm.shape[0]                 # scan length (== grow rows, or an owner's padded position list)
    NC = N // G
    scanned = nl.ndarray((N + P, D), dtype=nl.float32, buffer=nl.shared_hbm)
    red = nl.ndarray((umax, D), dtype=nl.float32, buffer=nl.shared_hbm)
    z = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=z, value=0.0)
    nisa.dma_copy(dst=scanned.ap(pattern=[[D, P], [1, D]], offset=N * D), src=z, dge_mode=_DGE)        # zero rows N .. N+127
    _scan_chunks(grow, perm, cont, scanned, None, 0, NC, 0)
    rs = [_gather_rows(scanned, ends, 0)]
    for g in range(umax // G):
        if g + 1 < umax // G:
            rs.append(_gather_rows(scanned, ends, (g + 1) * G))
        nisa.dma_copy(dst=red.ap(pattern=[[MB * D, P], [1, MB * D]], offset=g * G * D), src=rs[g], dge_mode=_DGE)
    return red


def host_plan(slot, umax):
    """perm, cont, ends for segsum_scan (numpy). slot: [N] int in [0, umax)."""
    import numpy as np
    slot = np.asarray(slot).astype(np.int64)
    n = len(slot)
    o1 = np.argsort((slot & 0xFFFF).astype(np.uint16), kind="stable")
    perm = o1[np.argsort((slot[o1] >> 16).astype(np.uint16), kind="stable")]
    ss = slot[perm]
    cont = np.zeros(n, np.float32)
    cont[1:] = (ss[1:] == ss[:-1])
    cnt = np.bincount(slot, minlength=umax)[:umax]
    ends = np.where(cnt > 0, np.cumsum(cnt) - 1, n)
    return perm.astype(np.int32), cont, ends.astype(np.int32)


@nki.jit
def segsum_scan_lnc2(grow, perm, cont, ends, umax: int):
    """LNC=2 (call segsum_scan_lnc2[2](...)): core 0 scans sorted chunks [0, NC/2), core 1 [NC/2, NC) concurrently.
    After a barrier, core 1 adds core 0's final carry to the leading run of its first chunk (a run crossing the
    split). The fix-up
    applies the carry over the continued run for up to FIX_CHUNKS chunks)."""
    N = perm.shape[0]                 # scan length (== grow rows, or an owner's padded position list)
    NC = N // G
    H = NC // 2
    pid = nl.program_id(0)
    scanned = nl.ndarray((N + P, D), dtype=nl.float32, buffer=nl.shared_hbm)
    carry_hbm = nl.ndarray((2, D), dtype=nl.float32, buffer=nl.shared_hbm)
    red = nl.ndarray((umax, D), dtype=nl.float32, buffer=nl.shared_hbm)
    if pid == 0:
        z = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=z, value=0.0)
        nisa.dma_copy(dst=scanned.ap(pattern=[[D, P], [1, D]], offset=N * D), src=z, dge_mode=_DGE)
    _scan_chunks(grow, perm, cont, scanned, carry_hbm, pid * H, NC - H if pid == 1 else H, pid)
    nisa.core_barrier(data=scanned, cores=(0, 1))
    nisa.core_barrier(data=carry_hbm, cores=(0, 1))          # every cross-core-written tensor needs its own barrier
    if pid == 1:
        c0 = nl.ndarray((1, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=c0, src=carry_hbm[0:1, :], dge_mode=_DGE)
        onesrow = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=onesrow, value=1.0)
        c0bp = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.psum)
        nisa.nc_matmul(dst=c0bp, stationary=onesrow, moving=c0)                         # c0 broadcast to all p
        c0b = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=c0b, src=c0bp)
        zeros_mb = nl.ndarray((P, MB), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zeros_mb, value=0.0)
        zr = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=zr, value=0.0)
        alive = nl.ndarray((1, 1), dtype=nl.float32, buffer=nl.sbuf)                     # run still continuing
        nisa.memset(dst=alive, value=1.0)
        for f in range(min(FIX_CHUNKS, NC - H)):
            base = (H + f) * G
            cf = nl.ndarray((P, MB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=cf, src=cont.ap(pattern=[[MB, P], [1, MB]], offset=base), dge_mode=_DGE)
            mloc = nl.ndarray((P, MB), dtype=nl.float32, buffer=nl.sbuf)                 # within-partition prefix prod
            nisa.tensor_tensor_scan(dst=mloc, data0=cf, data1=zeros_mb, initial=1.0, op0=nl.multiply, op1=nl.add)
            allc_ps = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=allc_ps, data=mloc[0:P, MB - 1:MB])
            allc = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=allc, src=allc_ps)
            pref = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.sbuf)                  # inclusive prod over p
            nisa.tensor_tensor_scan(dst=pref, data0=allc, data1=zr, initial=alive, op0=nl.multiply, op1=nl.add)
            prev = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.sbuf)                  # exclusive prod (x alive)
            nisa.tensor_copy(dst=prev[0:1, 0:1], src=alive)
            nisa.tensor_copy(dst=prev[0:1, 1:P], src=pref[0:1, 0:P - 1])
            nisa.tensor_copy(dst=alive, src=pref[0:1, P - 1:P])
            prev_ps = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=prev_ps, data=prev)
            prevc = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=prevc, src=prev_ps)
            mask = nl.ndarray((P, MB), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=mask, data=mloc, op0=nl.multiply, operand0=prevc)
            sc = nl.ndarray((P, MB * D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=sc, src=scanned.ap(pattern=[[MB * D, P], [1, MB * D]], offset=base * D), dge_mode=_DGE)
            sc3 = sc.reshape((P, MB, D))
            for d in range(D):
                nisa.scalar_tensor_tensor(dst=sc3[0:P, 0:MB, d], data=mask, op0=nl.multiply,
                                          operand0=c0b[0:P, d:d + 1], op1=nl.add, operand1=sc3[0:P, 0:MB, d])
            nisa.dma_copy(dst=scanned.ap(pattern=[[MB * D, P], [1, MB * D]], offset=base * D), src=sc, dge_mode=_DGE)
    nisa.core_barrier(data=scanned, cores=(0, 1))
    ng = umax // G
    for g in range(ng):
        if g % 2 == pid:
            r = _gather_rows(scanned, ends, g * G)
            nisa.dma_copy(dst=red.ap(pattern=[[MB * D, P], [1, MB * D]], offset=g * G * D), src=r, dge_mode=_DGE)
    return red


FIX_CHUNKS = 4    # a run continuing across the LNC=2 split is fixed over at most this many chunks (4 x 2048 ids);
                  # longer runs need the host to pre-reduce (a single id appearing > 8k times in one core's batch)
