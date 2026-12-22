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
D = int(_os.environ.get("RECSYS_EMB_DIM", "16"))


@nki.jit
def emb_fwd(table, fid, w, hot: tuple):
    B, FT = fid.shape
    F = len(hot)
    pooled = nl.ndarray((B, F * D), dtype=nl.float32, buffer=nl.shared_hbm)
    npg = nl.num_programs(0) if nl.program_ndim() > 0 else 1        # LNC=2: call emb_fwd[2](...) to split tiles
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    nt = B // P // npg
    for t_ in range(nt):
        t = pid * nt + t_
        # index tile must be laid out so that hardware read order (column-major) == desired output order
        # (row-major [p, s]): ldT[p', s'] with ldT.T.flatten() == fid[t*P:(t+1)*P].flatten()  -> load transposed
        ldT = nl.ndarray((P, FT), dtype=nl.int32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ldT, src=fid.ap(pattern=[[1, P], [P, FT]], offset=t * P * FT))
        it = nl.ndarray((P, FT), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=it, data=ldT, op0=nl.add, operand0=0)
        rows = nl.ndarray((P, FT * D), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=rows, src=table.ap(pattern=[[D, P * FT], [1, D]], vector_offset=it, indirect_dim=0))
        # rows[p, s*D:(s+1)*D] = table[ fid_flat[t*P*FT + p*FT + s] ]  ... where fid_flat is row-major [B, FT]
        #   == table[fid[t*P + p, s]]   (sample p, slot s)
        wt = nl.ndarray((P, FT), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=wt, src=w[t * P:(t + 1) * P, :])
        out = nl.ndarray((P, F * D), dtype=nl.float32, buffer=nl.sbuf)
        # (1) one weighted multiply over all slots: rows3[p, s, d] *= w[p, s]  (w broadcast along D)
        rows3 = rows.reshape((P, FT, D))
        nisa.tensor_tensor(dst=rows3, data1=rows3, data2=wt.expand_dim(2).broadcast(2, D), op=nl.multiply)
        # (2) single-slot fields are a straight copy; multi-hot fields get a reduce over their slots
        s0 = 0
        run_start = None
        for f in range(F + 1):
            single = f < F and hot[f] == 1
            if single and run_start is None:
                run_start = (f, s0)
            if (not single) and run_start is not None:
                f0, sa = run_start
                nisa.tensor_copy(dst=out[0:P, f0 * D:f * D], src=rows[0:P, sa * D:s0 * D])
                run_start = None
            if f < F and hot[f] > 1:
                h = hot[f]
                nisa.tensor_reduce(dst=out[0:P, f * D:(f + 1) * D],
                                   data=rows3[0:P, s0:s0 + h, 0:D].permute((0, 2, 1)), op=nl.add, axis=2)
            if f < F:
                s0 += hot[f]
        nisa.dma_copy(dst=pooled[t * P:(t + 1) * P, :], src=out)
    return pooled
