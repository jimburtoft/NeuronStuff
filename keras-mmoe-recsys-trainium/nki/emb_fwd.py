# source: new (Keras-Recsys, 2026-12-17)
"""Fused embedding forward: batched indirect gather of all slots + multi-hot pooling, one kernel.

Inputs:  table [V, D] fp32 (D = 16), fid [B, FT] int32 (fused ids, in range), w [B, FT] fp32 (slot weights; 0 = pad)
         hot (tuple of per-field slot counts, sum = FT; compile-time)
Output:  pooled [B, F*D] fp32 with pooled[b, f*D:(f+1)*D] = sum_{s in field f} w[b, s] * table[fid[b, s]]
         rows   [B, FT, D] fp32 (optional, return_rows=1): the gathered rows (needed by nothing in the backward --
         the tower backward needs only pooled; d pooled / d row = w -> row grad = w * d pooled), so normally 0.

Layout: one partition per sample (128 samples per tile); the FT slots of a sample are gathered with DMA batching:
index tile (128, FT) read column-major -> rows land row-major [128, FT*D] = per sample its FT rows contiguous.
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
        "auto": nisa.dge_mode.unknown}[_os.environ.get("RECSYS_EMB_DGE", "auto")]
D = int(_os.environ.get("RECSYS_EMB_DIM", "16"))


KT = int(_os.environ.get("RECSYS_EMB_KT", "16"))   # 128-sample tiles per gather / load / store (32+ fails at runtime: NRT timeout)
# rows per partition per indirect gather (K * FT) above ~48-64 fails on hardware (sequencer BAD_OPCODE: KT=16 x FT=12
# and KT=1 x FT=39 both fail, KT=4 x FT=12 = 48 works); cap it
MAXR = int(_os.environ.get("RECSYS_EMB_MAXR", "48"))


@nki.jit
def emb_fwd(table, fid, w, hot: tuple):
    """pooled[b, f*D:(f+1)*D] = sum over field f's slots s of w[b, s] * table[fid[b, s]].
    LNC=2: call emb_fwd[2](...) to split the tiles over both physical cores. K = KT tiles (KT*128 samples) per
    indirect gather / index load / weight load / output store: sample b = base + p*K + k, so every per-partition
    DMA is contiguous and the gather covers K*FT rows per partition (descriptor overhead per row drops ~K-fold)."""
    B, FT = fid.shape
    F = len(hot)
    pooled = nl.ndarray((B, F * D), dtype=nl.float32, buffer=nl.shared_hbm)
    npg = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    nt = B // P // npg
    K = KT
    while K > 1 and (nt % K or K * FT > MAXR):
        K //= 2
    for t_ in range(nt // K):
        base = (pid * nt + t_ * K) * P                     # first sample of this K-tile group
        # gather reads the index tile column-major: ldT[p', c'] must equal fid_flat[base*FT + c'*P + p']
        ldT = nl.ndarray((P, K * FT), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ldT, src=fid.ap(pattern=[[1, P], [P, K * FT]], offset=base * FT), dge_mode=_DGE)
        it = nl.ndarray((P, K * FT), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=it, data=ldT, op0=nl.add, operand0=0)
        rows = nl.ndarray((P, K * FT * D), dtype=nl.float32, buffer=nl.sbuf)
        if K * FT <= MAXR:
            nisa.dma_copy(dst=rows, src=table.ap(pattern=[[D, P * K * FT], [1, D]], vector_offset=it, indirect_dim=0))
        else:   # split the indirect gather into column chunks of <= MAXR rows per partition (hardware limit)
            for c0 in range(0, K * FT, MAXR):
                c1 = min(K * FT, c0 + MAXR)
                itc = nl.ndarray((P, c1 - c0), dtype=nl.int32, buffer=nl.sbuf)
                nisa.tensor_copy(dst=itc, src=it[0:P, c0:c1])
                nisa.dma_copy(dst=rows[0:P, c0 * D:c1 * D],
                              src=table.ap(pattern=[[D, P * (c1 - c0)], [1, D]], vector_offset=itc, indirect_dim=0))
        # rows[p, (k*FT + s)*D : +D] = table[fid[base + p*K + k, s]]
        wt = nl.ndarray((P, K * FT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wt, src=w.ap(pattern=[[K * FT, P], [1, K * FT]], offset=base * FT), dge_mode=_DGE)
        rows3 = rows.reshape((P, K * FT, D))
        nisa.tensor_tensor(dst=rows3, data1=rows3, data2=wt.expand_dim(2).broadcast(2, D), op=nl.multiply)
        if all(h == 1 for h in hot):
            out = rows                                     # single-hot fields: pooled == weighted rows
        else:
            out = nl.ndarray((P, K * F * D), dtype=nl.float32, buffer=nl.sbuf)
            for k in range(K):
                o0 = k * F * D
                r0 = k * FT
                s0 = 0
                run_start = None
                for f in range(F + 1):
                    single = f < F and hot[f] == 1
                    if single and run_start is None:
                        run_start = (f, s0)
                    if (not single) and run_start is not None:
                        f0, sa = run_start
                        nisa.tensor_copy(dst=out[0:P, o0 + f0 * D:o0 + f * D],
                                         src=rows[0:P, (r0 + sa) * D:(r0 + s0) * D])
                        run_start = None
                    if f < F and hot[f] > 1:
                        h = hot[f]
                        nisa.tensor_reduce(dst=out[0:P, o0 + f * D:o0 + (f + 1) * D],
                                           data=rows3[0:P, r0 + s0:r0 + s0 + h, 0:D].permute((0, 2, 1)),
                                           op=nl.add, axis=2)
                    if f < F:
                        s0 += hot[f]
        nisa.dma_copy(dst=pooled.ap(pattern=[[K * F * D, P], [1, K * F * D]], offset=base * F * D), src=out, dge_mode=_DGE)
    return pooled
