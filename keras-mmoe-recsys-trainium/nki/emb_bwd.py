# source: new (Keras-Recsys, 2026-12-17); segment reduction recipe (equality matrix + TensorE sum + first-
#   occurrence redirect + dma_compute RMW) from nkilib 2.34 experimental/misc/scatter_add_dedup.py (_tile_eq,
#   _tile_rows, _tile_sums, _accumulate_tile); modified: accumulate into compact unique slots, fused row-wise Adagrad.
"""Fused embedding backward + row-wise Adagrad (single physical core / LNC=1 for now).

Inputs (D = 16 fp32, 64 B rows):
  table [V, D] fp32, acc [V, D] fp32     -- embedding table and Adagrad accumulator (updated rows written to outputs)
  grow  [N, D] fp32                      -- per-position row gradients (from the tower backward)
  slot  [N] int32                        -- dense unique slot per position (0 <= slot < U)
  uid   [UMAX] int32                     -- unique table row per slot; slots >= U hold V (out of range -> skipped)
  lr (float), umax (int)
Outputs:
  table_out [V, D], acc_out [V, D]       -- copies of table / acc with the touched rows updated
     (in training these would alias the inputs; here outputs are fresh tensors, so the copy is O(V) -- excluded from
      the per-id timing by measuring the update pass separately via `copy=False`)

Math (identical to train.py local_step):  red[u] = sum_{k: slot[k]=u} grow[k]
  a = acc[uid[u]] + red[u]^2 ; acc[uid[u]] = a ; table[uid[u]] -= lr * red[u] / sqrt(a)
"""
import os as _os
import nki
import nki.isa as nisa
import nki.language as nl

P = 128
D = 16


@nki.jit
def emb_bwd_adagrad_inplace(table, acc, grow, slot, uid, lr: float):
    """Same math, updating table/acc IN PLACE (returned -> aliased under jax.jit). uid entries must be valid rows
    (pad slots point at dedicated pad rows whose red is 0, so their update is a no-op)."""
    _bwd_body(table, acc, table, acc, grow, slot, uid, lr, 0)
    return table, acc


@nki.jit
def emb_bwd_adagrad(table, acc, grow, slot, uid, lr: float, copy: int = 1):
    V = table.shape[0]
    tab_out = nl.ndarray((V, D), dtype=nl.float32, buffer=nl.shared_hbm)
    acc_out = nl.ndarray((V, D), dtype=nl.float32, buffer=nl.shared_hbm)
    _bwd_body(table, acc, tab_out, acc_out, grow, slot, uid, lr, copy)
    return tab_out, acc_out


def _bwd_body(table, acc, tab_out, acc_out, grow, slot, uid, lr, copy):
    V = table.shape[0]
    N = grow.shape[0]
    UMAX = uid.shape[0]
    T = N // P
    red = nl.ndarray((UMAX + P, D), dtype=nl.float32, buffer=nl.shared_hbm)       # + scratch rows for repeats
    if copy:
        t3 = table.reshape((V // P, P, D))
        a3 = acc.reshape((V // P, P, D))
        to3 = tab_out.reshape((V // P, P, D))
        ao3 = acc_out.reshape((V // P, P, D))
        for c in range(V // P):
            x = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=x, src=t3[c])
            nisa.dma_copy(dst=to3[c], src=x)
            y = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=y, src=a3[c])
            nisa.dma_copy(dst=ao3[c], src=y)

    _segsum_body(red, grow, slot, UMAX, T)
    _adagrad_body(tab_out, acc_out, red, uid, lr)


def _segsum_body(red, grow, slot, UMAX, T):
    # constants
    ones = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    rr = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=rr, pattern=[[1, P]], offset=0, channel_multiplier=0)            # rr[p, m] = m
    qq = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.iota(dst=qq, pattern=[[0, 1]], offset=0, channel_multiplier=1)            # p
    low = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)                     # low[p, m] = m < p (earlier)
    nisa.tensor_scalar(dst=low, data=rr, op0=nl.less, operand0=qq)
    scratch = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=scratch, data=qq, op0=nl.add, operand0=float(UMAX))      # UMAX + p

    # 0. zero the compact reduction buffer
    z = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=z, value=0.0)
    r3 = red.reshape(((UMAX + P) // P, P, D))
    for c in range((UMAX + P) // P):
        nisa.dma_copy(dst=r3[c], src=z)

    # 1. segment-sum: per 128-position tile, sum repeats on TensorE, first occurrence RMW-adds into red[slot].
    #    Slot and grad loads are batched MBS tiles at a time (one DMA each per group) to cut fixed DMA cost.
    MBS = 16 if T % 16 == 0 else 1
    for gi in range(T // MBS):
        base = gi * MBS * P
        si_all = nl.ndarray((P, MBS), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=si_all, src=slot.ap(pattern=[[1, P], [P, MBS]], offset=base))       # [p, m] = slot[base+m*P+p]
        g_all = nl.ndarray((P, MBS, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=g_all, src=grow.ap(pattern=[[D, P], [P * D, MBS], [1, D]], offset=base * D))
        sf_all = nl.ndarray((P, MBS), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=sf_all, src=si_all)
        rows_all = nl.ndarray((P, MBS), dtype=nl.int32, buffer=nl.sbuf)
        sum_all = nl.ndarray((P, MBS, D), dtype=nl.float32, buffer=nl.sbuf)
        for m in range(MBS):
            sf = sf_all[0:P, m:m + 1]
            rb = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rb, data=ones, op0=nl.multiply, operand0=sf)        # rb[p, k] = s[p]
            rt = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=rt, data=rb)                                          # rt[p, k] = s[k]
            eq = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=eq, data=rt, op0=nl.equal, operand0=sf)              # eq[p, k] = s[p] == s[k]
            earlier = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=earlier, data1=eq, data2=low, op=nl.multiply)
            dup = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_reduce(dst=dup, op=nl.max, data=earlier, axis=1, keepdims=True)
            gap = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=gap, data1=scratch, data2=sf, op=nl.subtract)
            rows_f = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=rows_f, data1=dup, data2=gap, op=nl.multiply)
            nisa.tensor_tensor(dst=rows_f, data1=rows_f, data2=sf, op=nl.add)           # first ? slot : UMAX + p
            # repeats -> beyond the buffer: skipped by the RMW (oob_mode.skip), saving their DMA packets
            big = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=big, data=dup, op0=nl.multiply, operand0=float(4 * (UMAX + P)))
            nisa.tensor_tensor(dst=rows_f, data1=rows_f, data2=big, op=nl.add)
            nisa.tensor_copy(dst=rows_all[0:P, m:m + 1], src=rows_f)
            sp = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=sp, stationary=eq, moving=g_all[0:P, m, 0:D])             # eq^T @ g = group sums
            nisa.tensor_copy(dst=sum_all[0:P, m, 0:D], src=sp)
        # phase 2: issue the group's RMWs back to back (measured -3.6 % vs interleaving)
        for m in range(MBS):
            view = red.ap(pattern=[[D, P], [1, D]], offset=0, vector_offset=rows_all[0:P, m:m + 1], indirect_dim=0)
            nisa.dma_compute(dst=view, srcs=[view, sum_all[0:P, m, 0:D]], reduce_op=nl.add, unique_indices=True,
                             oob_mode=nisa.oob_mode.skip)


def _adagrad_body(tab_out, acc_out, red, uid, lr):
    UMAX = uid.shape[0]
    r3 = red.reshape((red.shape[0] // P, P, D))
    # 2. row-wise Adagrad over the UMAX slots (slots >= U have uid = V -> gathers/scatters skipped)
    u3 = uid.reshape((UMAX // P, P, 1))
    for c in range(UMAX // P):
        ui = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ui, src=u3[c])
        ue = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ue, data=ui, op0=nl.add, operand0=0)
        rv = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=rv, src=r3[c])
        cur = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=cur, value=0.0)
        nisa.dma_copy(dst=cur, src=tab_out.ap(pattern=[[D, P], [1, D]], vector_offset=ue, indirect_dim=0),
                      oob_mode=nisa.oob_mode.skip)
        av = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.memset(dst=av, value=0.0)
        nisa.dma_copy(dst=av, src=acc_out.ap(pattern=[[D, P], [1, D]], vector_offset=ue, indirect_dim=0),
                      oob_mode=nisa.oob_mode.skip)
        sq = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=sq, data1=rv, data2=rv, op=nl.multiply)
        nisa.tensor_tensor(dst=av, data1=av, data2=sq, op=nl.add)                  # a = acc + red^2
        rs = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=rs, data=av, op=nl.rsqrt)                               # 1/sqrt(a)
        st = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_tensor(dst=st, data1=rv, data2=rs, op=nl.multiply)
        nisa.tensor_scalar(dst=st, data=st, op0=nl.multiply, operand0=-lr)
        nisa.tensor_tensor(dst=cur, data1=cur, data2=st, op=nl.add)                 # table -= lr * red / sqrt(a)
        nisa.dma_copy(dst=acc_out.ap(pattern=[[D, P], [1, D]], vector_offset=ue, indirect_dim=0), src=av,
                      oob_mode=nisa.oob_mode.skip)
        nisa.dma_copy(dst=tab_out.ap(pattern=[[D, P], [1, D]], vector_offset=ue, indirect_dim=0), src=cur,
                      oob_mode=nisa.oob_mode.skip)



@nki.jit
def emb_segsum(grow, slot, umax: int):
    """Per-core part of the backward: red[u] = sum_{slot[k]=u} grow[k], into a fresh [umax + 128, D] buffer
    (the last 128 rows are scratch for in-tile repeats; callers use red[:umax])."""
    N = grow.shape[0]
    T = N // P
    red = nl.ndarray((umax + P, D), dtype=nl.float32, buffer=nl.shared_hbm)
    _segsum_body(red, grow, slot, umax, T)
    return red


@nki.jit
def emb_adagrad_inplace(table, acc, red, uid, lr: float):
    """table/acc updated in place for the UMAX slots given the (already all-reduced) red [>= UMAX, D]."""
    _adagrad_body(table, acc, red, uid, lr)
    return table, acc


@nki.jit
def rows_set_inplace(table, acc, uid, new, accn):
    """table[uid[u]] = new[u]; acc[uid[u]] = accn[u]  (uid unique; plain 64 B row scatters, in place)."""
    U = uid.shape[0]
    u3 = uid.reshape((U // P, P, 1))
    n3 = new.reshape((U // P, P, D))
    a3 = accn.reshape((U // P, P, D))
    for c in range(U // P):
        ui = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ui, src=u3[c])
        ue = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=ue, data=ui, op0=nl.add, operand0=0)
        x = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=x, src=n3[c])
        y = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=y, src=a3[c])
        nisa.dma_copy(dst=table.ap(pattern=[[D, P], [1, D]], vector_offset=ue, indirect_dim=0), src=x,
                      oob_mode=nisa.oob_mode.skip)
        nisa.dma_copy(dst=acc.ap(pattern=[[D, P], [1, D]], vector_offset=ue, indirect_dim=0), src=y,
                      oob_mode=nisa.oob_mode.skip)
    return table, acc


@nki.jit
def rows_set_batched_inplace(table, uid, new):
    """table[uid[u]] = new[u] for unique uid, in place, D=16 fp32. Plain 64 B row scatters, 128 rows per DMA, but the
    index/row loads are batched (one [128, 16]-row tile load per 2048 rows) to cut descriptor/launch overhead."""
    U = uid.shape[0]
    MBS = 16
    G = P * MBS
    for g in range(U // G):
        ids = nl.ndarray((P, MBS), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ids, src=uid.ap(pattern=[[MBS, P], [1, MBS]], offset=g * G))      # ids[p, m] = uid[g*G+p*MBS+m]
        rows = nl.ndarray((P, MBS * D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows, src=new.ap(pattern=[[MBS * D, P], [1, MBS * D]], offset=g * G * D))
        for m in range(MBS):
            ue = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=ue, data=ids[0:P, m:m + 1], op0=nl.add, operand0=0)
            nisa.dma_copy(dst=table.ap(pattern=[[D, P], [1, D]], vector_offset=ue, indirect_dim=0),
                          src=rows[0:P, m * D:(m + 1) * D], oob_mode=nisa.oob_mode.skip)
    return table


@nki.jit
def emb_segsum_sorted(grow, perm, pslot, prow, nrows: int, umax: int):
    """Two-level segment-sum using a host-provided sort permutation.

    perm  [N] int32 : positions sorted by slot (host: stable argsort of slot)
    pslot [N] int32 : slot[perm[j]] (sorted slots)
    prow  [N] int32 : for sorted position j, the compacted row of its (tile, slot) group if j is the first of the
                      group within its tile, else a scratch row nrows + p. Tile of j = (j // 2048, j % 16) -- the
                      128 positions {base + p*16 + m}; p = (j % 2048) // 16.
    nrows           : number of compacted rows (= sum over tiles of distinct slots per tile), padded to 128
    Level 1 (per tile of 128 sorted positions): batched gather of grow[perm], eq-matrix TensorE sums, plain scatter
             of the first-of-run sums to part[prow] (each compacted row written exactly once).
    Level 2: emb segsum of part [nrows, D] over its slot list (part_slot = pslot of the run heads), RMW into red.
    """
    N = grow.shape[0]
    T = N // P
    part = nl.ndarray((nrows + P, D), dtype=nl.float32, buffer=nl.shared_hbm)
    part_slot = nl.ndarray((nrows + P, 1), dtype=nl.int32, buffer=nl.shared_hbm)
    ones = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    # pad part_slot with a scratch slot so level 2 ignores unused rows
    padv = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
    nisa.memset(dst=padv, value=umax)
    ps3 = part_slot.reshape(((nrows + P) // P, P, 1))
    for c in range((nrows + P) // P):
        nisa.dma_copy(dst=ps3[c], src=padv)
    zr = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=zr, value=0.0)
    pa3 = part.reshape(((nrows + P) // P, P, D))
    for c in range((nrows + P) // P):
        nisa.dma_copy(dst=pa3[c], src=zr)
    MBS = 16
    for gi in range(T // MBS):
        base = gi * MBS * P
        pi = nl.ndarray((P, MBS), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=pi, src=perm.ap(pattern=[[1, P], [P, MBS]], offset=base))            # [p, m] = perm[base+m*P+p]
        pe = nl.ndarray((P, MBS), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=pe, data=pi, op0=nl.add, operand0=0)
        gg = nl.ndarray((P, MBS * D), dtype=nl.float32, buffer=nl.sbuf)                       # row (p, m): pos p*MBS+m
        nisa.dma_copy(dst=gg, src=grow.ap(pattern=[[D, P * MBS], [1, D]], vector_offset=pe, indirect_dim=0))
        # batched gather semantics (simulator-verified): gg row (p, m) = grow[perm[base + p*MBS + m]]. A "tile" for the
        # eq-matrix is column m = sorted positions {base + p*MBS + m : p} (spaced MBS apart). Equal-slot detection does
        # not need contiguity; the host computes run heads per that same tile definition.
        sl = nl.ndarray((P, MBS), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=sl, src=pslot.ap(pattern=[[MBS, P], [1, MBS]], offset=base))        # [p, m] = pslot[base+p*MBS+m]
        rw = nl.ndarray((P, MBS), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=rw, src=prow.ap(pattern=[[MBS, P], [1, MBS]], offset=base))
        slf = nl.ndarray((P, MBS), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=slf, src=sl)
        for m in range(MBS):
            sf = slf[0:P, m:m + 1]
            rb = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=rb, data=ones, op0=nl.multiply, operand0=sf)
            rt = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_transpose(dst=rt, data=rb)
            eq = nl.ndarray((P, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=eq, data=rt, op0=nl.equal, operand0=sf)
            sp = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=sp, stationary=eq, moving=gg[0:P, m * D:(m + 1) * D])
            summed = nl.ndarray((P, D), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=summed, src=sp)
            re = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
            nisa.tensor_scalar(dst=re, data=rw[0:P, m:m + 1], op0=nl.add, operand0=0)
            nisa.dma_copy(dst=part.ap(pattern=[[D, P], [1, D]], vector_offset=re, indirect_dim=0), src=summed)
            nisa.dma_copy(dst=part_slot.ap(pattern=[[1, P], [1, 1]], vector_offset=re, indirect_dim=0),
                          src=sl[0:P, m:m + 1])
    red = nl.ndarray((umax + P + P, D), dtype=nl.float32, buffer=nl.shared_hbm)
    _segsum_body(red, part, part_slot, umax + P, nrows // P)        # scratch rows [nrows, nrows+P) excluded
    return red


@nki.jit
def emb_segsum_lnc2(grow, slot, umax: int):
    """emb_segsum for LNC=2 (call as emb_segsum_lnc2[2](...)): each physical core takes alternate 2048-id groups into
    its own buffer, then each folds half of the output after a core barrier. Measured 2.02x vs 1 core."""
    N = grow.shape[0]
    import segsum_sched as _SS
    return _SS.segsum_v(grow, slot, umax, 1, 0, 16, 1, 1, 0, 1)

