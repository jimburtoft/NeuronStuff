# source: new
"""Fused MMoE head: gate softmax + mixture + task towers, forward and backward, one sample per partition.

Inputs (sample-major, B rows):
  ex   [B, E*U2]  bf16   expert outputs (after relu), expert e at columns [e*U2, (e+1)*U2)
  gl   [B, T*E]   fp32   gate logits (h @ wg + bg)
  wtb  [U2, T*Ut] bf16   task-tower weights, task t at columns [t*Ut, (t+1)*Ut)
  bt   [T*Ut]     fp32,  wo [T*Ut] fp32, bo [T] fp32
Forward:  g = softmax_e(gl);  mix_t = sum_e g_te ex_e;  a_t = relu(mix_t @ wt_t + bt_t);  y_t = a_t . wo_t + bo_t
Backward (dy [B, T] fp32): returns dex [B, E*U2] bf16, dgl [B, T*E] fp32, and per-core partial weight grads
  dwt [nc, U2, T*Ut] fp32 (sum over the core's samples of mix_t^T dz_t), dbt/dwo [nc, P, T*Ut] fp32 partials
  (summed over partitions by the caller).
The tower matmul needs mix_t^T (U2 on partitions): one TensorE transpose per task per 128-sample tile.
"""
import nki
import nki.isa as nisa
import nki.language as nl

P = 128
import os as _os
BF16ACC = _os.environ.get("RECSYS_HK_BF16", "0") == "1"   # bf16 accumulators -> VectorE 2x perf mode
# stride-0 free-axis broadcast -> wider VectorE instructions. Measured on trn2 (24576 rows, LNC=2):
#   fwd 928 -> 781 us (adopted); bwd 1539 -> 2414 us (rejected: the dg reduce needs a permuted access
#   pattern, which costs VectorE more than the narrow chain it replaces).
BCAST = _os.environ.get("RECSYS_HK_BCAST", "1") == "1"
BCAST_BWD = _os.environ.get("RECSYS_HK_BCAST_BWD", "0") == "1"
# Static DMA: all shapes here are compile-time known. Measured on eh_kernel: GpSimd 1132 -> 6.8 us,
# DMA 917 -> 848 us (lessons: optimization/static_dma_dge_mode_none_cuts_descriptor_overhead.md).
_DGE = {"none": nisa.dge_mode.none, "hw": nisa.dge_mode.hwdge, "sw": nisa.dge_mode.swdge,
        "auto": nisa.dge_mode.unknown}[_os.environ.get("RECSYS_HK_DGE", "none")]
_GDT = nl.bfloat16 if BF16ACC else nl.float32


def _ident(dt):
    i = nl.ndarray((P, P), dtype=dt, buffer=nl.sbuf)
    nisa.iota(dst=i, pattern=[[1, P]], offset=0, channel_multiplier=-1)           # i[p, f] = f - p
    nisa.tensor_scalar(dst=i, data=i, op0=nl.equal, operand0=0.0)
    return i


@nki.jit
def head_fwd(ex, gl, wt, btc, woc, T: int, E: int, ncores: int):
    """-> y [B, T] fp32 (no bo), mix [B, T*U2] bf16, aT [T*Ut, B] bf16, g [B, T*E] fp32 (softmax gates)."""
    B = ex.shape[0]
    U2 = ex.shape[1] // E
    Ut = btc.shape[0]
    y = nl.ndarray((B, T), dtype=nl.float32, buffer=nl.shared_hbm)
    mix = nl.ndarray((B, T * U2), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    aT = nl.ndarray((T * Ut, B), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    gout = nl.ndarray((B, T * E), dtype=nl.float32, buffer=nl.shared_hbm)
    nt = B // P // ncores
    pid = nl.program_id(0) if ncores > 1 else 0
    wt_s = nl.ndarray((U2, T * Ut), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wt_s, src=wt, dge_mode=_DGE)
    bt_s = nl.ndarray((Ut, T), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=bt_s, src=btc, dge_mode=_DGE)
    wo_s = nl.ndarray((Ut, T), dtype=nl.bfloat16, buffer=nl.sbuf)
    nisa.dma_copy(dst=wo_s, src=woc, dge_mode=_DGE)
    ident = _ident(nl.bfloat16)
    for i in range(nt):
        r0 = (pid * nt + i) * P
        xs = nl.ndarray((P, E * U2), dtype=ex.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=ex[r0:r0 + P, :], dge_mode=_DGE)
        gs = _softmax_tile(gl, r0, T, E)
        nisa.dma_copy(dst=gout[r0:r0 + P, :], src=gs, dge_mode=_DGE)
        mb = nl.ndarray((P, T * U2), dtype=nl.bfloat16, buffer=nl.sbuf)
        if BCAST:
            # one wide multiply + one wide add per expert at width T*U2, instead of T ops at width U2:
            # x_e broadcast over tasks (stride 0), gate broadcast over U2 (stride 0). 24x128 -> 15x384.
            gE = nl.ndarray((P, E, T), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=gE, src=gs.reshape((P, T, E)).permute((0, 2, 1)))
            acc = nl.ndarray((P, T, U2), dtype=nl.float32, buffer=nl.sbuf)
            tt = nl.ndarray((P, T, U2), dtype=nl.float32, buffer=nl.sbuf)
            mb3 = mb.reshape((P, T, U2))
            xs3 = xs.reshape((P, E, U2))
            for e in range(E):
                xb = xs3[0:P, e, 0:U2].expand_dim(1).broadcast(1, T)
                gb = gE[0:P, e, 0:T].expand_dim(2).broadcast(2, U2)
                if e == 0:
                    nisa.tensor_tensor(dst=acc, data1=xb, data2=gb, op=nl.multiply)
                else:
                    nisa.tensor_tensor(dst=tt, data1=xb, data2=gb, op=nl.multiply)
                    nisa.tensor_tensor(dst=mb3 if e == E - 1 else acc, data1=tt, data2=acc, op=nl.add)
        else:
            _mix_tile(mb, xs, gs, T, E, U2, nl.bfloat16 if BF16ACC else nl.float32)
        nisa.dma_copy(dst=mix[r0:r0 + P, :], src=mb, dge_mode=_DGE)
        yp = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.psum)
        for t in range(T):
            mtp = nl.ndarray((U2, P), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_matmul(dst=mtp, stationary=mb[0:P, t * U2:(t + 1) * U2], moving=ident, is_transpose=True)
            mT = nl.ndarray((U2, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=mT, src=mtp, engine=nisa.engine.scalar)
            zp = nl.ndarray((Ut, P), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=zp, stationary=wt_s[0:U2, t * Ut:(t + 1) * Ut], moving=mT)
            at = nl.ndarray((Ut, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.activation(dst=at, op=nl.relu, data=zp, bias=bt_s[0:Ut, t:t + 1])
            nisa.dma_copy(dst=aT[t * Ut:(t + 1) * Ut, r0:r0 + P], src=at, dge_mode=_DGE)
            nisa.nc_matmul(dst=yp[0:P, t:t + 1], stationary=at, moving=wo_s[0:Ut, t:t + 1])
        ys = nl.ndarray((P, T), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_copy(dst=ys, src=yp)
        nisa.dma_copy(dst=y[r0:r0 + P, :], src=ys, dge_mode=_DGE)
    return y, mix, aT, gout


def _softmax_tile(gl, r0, T, E):
    gs = nl.ndarray((P, T * E), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=gs, src=gl[r0:r0 + P, :], dge_mode=_DGE)
    for t in range(T):
        sl = gs[0:P, t * E:(t + 1) * E]
        mx = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.tensor_reduce(dst=mx, op=nl.maximum, data=sl, axis=1, negate=True)
        ssum = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.activation(dst=sl, op=nl.exp, data=sl, bias=mx, reduce_op=nl.add, reduce_res=ssum,
                        reduce_cmd=nisa.reduce_cmd.reset_reduce)
        rs = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
        nisa.reciprocal(dst=rs, data=ssum)
        nisa.tensor_scalar(dst=sl, data=sl, op0=nl.multiply, operand0=rs)
    return gs


def _mix_tile(mb, xs, gs, T, E, U2, acc_dt=nl.float32):
    """mb[:, t*U2:(t+1)*U2] = sum_e gs[:, t*E+e] * xs[:, e*U2:(e+1)*U2]."""
    for t in range(T):
        acc = nl.ndarray((P, U2), dtype=acc_dt, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=acc, data=xs[0:P, 0:U2], op0=nl.multiply, operand0=gs[0:P, t * E:t * E + 1])
        for e in range(1, E):
            dst = mb[0:P, t * U2:(t + 1) * U2] if e == E - 1 else acc
            nisa.scalar_tensor_tensor(dst=dst, data=xs[0:P, e * U2:(e + 1) * U2], op0=nl.multiply,
                                      operand0=gs[0:P, t * E + e:t * E + e + 1], op1=nl.add, operand1=acc)


@nki.jit
def head_bwd(dy, ex, gs_in, mix, aT, wtT, wor, T: int, E: int, ncores: int):
    """dy [B, T] fp32 -> dex [B, E*U2] bf16, dgl [B, T*E] fp32, dwt [nc, U2, T*Ut] fp32,
    dbt / dwo partials [nc, Ut, nt*T] fp32 (sum over the last axis gives per-task [Ut] after reshape)."""
    B = ex.shape[0]
    U2 = ex.shape[1] // E
    Ut = wtT.shape[0] // T
    nt = B // P // ncores
    pid = nl.program_id(0) if ncores > 1 else 0
    dex = nl.ndarray((B, E * U2), dtype=nl.bfloat16, buffer=nl.shared_hbm)
    dgl = nl.ndarray((B, T * E), dtype=nl.float32, buffer=nl.shared_hbm)
    dwt = nl.ndarray((ncores, U2, T * Ut), dtype=nl.float32, buffer=nl.shared_hbm)
    dbt = nl.ndarray((ncores, Ut, nt * T), dtype=nl.float32, buffer=nl.shared_hbm)
    dwo = nl.ndarray((ncores, Ut, nt * T), dtype=nl.float32, buffer=nl.shared_hbm)
    wtT_s = nl.ndarray((Ut, T, U2), dtype=nl.bfloat16, buffer=nl.sbuf)
    for t in range(T):
        nisa.dma_copy(dst=wtT_s[0:Ut, t, 0:U2], src=wtT[t * Ut:(t + 1) * Ut, 0:U2], dge_mode=_DGE)
    wo_r = nl.ndarray((1, T * Ut), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=wo_r, src=wor, dge_mode=_DGE)
    ones = nl.ndarray((1, Ut), dtype=nl.float32, buffer=nl.sbuf)
    nisa.memset(dst=ones, value=1.0)
    ident = _ident(nl.bfloat16)
    dbt_s = nl.ndarray((Ut, nt * T), dtype=nl.float32, buffer=nl.sbuf)
    dwo_s = nl.ndarray((Ut, nt * T), dtype=nl.float32, buffer=nl.sbuf)
    dwt_p = nl.ndarray((U2, T * Ut), dtype=nl.float32, buffer=nl.psum)
    junk = nl.ndarray((Ut, P), dtype=nl.float32, buffer=nl.sbuf)
    for i in range(nt):
        r0 = (pid * nt + i) * P
        xs = nl.ndarray((P, E * U2), dtype=ex.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=ex[r0:r0 + P, :], dge_mode=_DGE)
        gs = nl.ndarray((P, T * E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gs, src=gs_in[r0:r0 + P, :], dge_mode=_DGE)
        ms = nl.ndarray((P, T * U2), dtype=nl.bfloat16, buffer=nl.sbuf)
        nisa.dma_copy(dst=ms, src=mix[r0:r0 + P, :], dge_mode=_DGE)
        dmx = nl.ndarray((P, T * U2), dtype=nl.bfloat16, buffer=nl.sbuf)   # bf16: VectorE 2x in the chains below
        for t in range(T):
            col = i * T + t
            dyr = nl.ndarray((1, P), dtype=nl.float32, buffer=nl.sbuf)
            nisa.dma_copy(dst=dyr, src=dy.ap(pattern=[[0, 1], [T, P]], offset=r0 * T + t), dge_mode=_DGE)
            at = nl.ndarray((Ut, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.dma_copy(dst=at, src=aT[t * Ut:(t + 1) * Ut, r0:r0 + P], dge_mode=_DGE)
            Gp = nl.ndarray((Ut, P), dtype=nl.float32, buffer=nl.psum)          # wo_t[u] * dy[b]
            nisa.nc_matmul(dst=Gp, stationary=wo_r[0:1, t * Ut:(t + 1) * Ut], moving=dyr)
            Dp = nl.ndarray((Ut, P), dtype=nl.float32, buffer=nl.psum)          # dy[b] broadcast
            nisa.nc_matmul(dst=Dp, stationary=ones, moving=dyr)
            nisa.scalar_tensor_tensor(dst=junk, data=at, op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                      operand1=Dp, reduce_res=dwo_s[0:Ut, col:col + 1])
            dzT = nl.ndarray((Ut, P), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=dzT, data=at, op0=nl.greater, operand0=0.0, op1=nl.multiply, operand1=Gp)
            nisa.tensor_reduce(dst=dbt_s[0:Ut, col:col + 1], op=nl.add, data=dzT, axis=1)
            # dz sample-major for the weight grad
            dzp = nl.ndarray((P, Ut), dtype=nl.bfloat16, buffer=nl.psum)
            nisa.nc_matmul(dst=dzp, stationary=dzT, moving=ident[0:Ut, 0:Ut], is_transpose=True)
            dz = nl.ndarray((P, Ut), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=dz, src=dzp, engine=nisa.engine.scalar)
            nisa.nc_matmul(dst=dwt_p[0:U2, t * Ut:(t + 1) * Ut], stationary=ms[0:P, t * U2:(t + 1) * U2],
                           moving=dz, accumulate=(i > 0))
            dmp = nl.ndarray((P, U2), dtype=nl.float32, buffer=nl.psum)
            nisa.nc_matmul(dst=dmp, stationary=dzT, moving=wtT_s[0:Ut, t, 0:U2])
            nisa.activation(dst=dmx[0:P, t * U2:(t + 1) * U2], op=nl.copy, data=dmp)
        # mixture + softmax backward (VectorE)
        dgs = nl.ndarray((P, T * E), dtype=nl.float32, buffer=nl.sbuf)
        dxs = nl.ndarray((P, E * U2), dtype=nl.bfloat16, buffer=nl.sbuf)
        jk2 = nl.ndarray((P, U2), dtype=_GDT, buffer=nl.sbuf)
        gsb = gs
        if BF16ACC:
            gsb = nl.ndarray((P, T * E), dtype=nl.bfloat16, buffer=nl.sbuf)
            nisa.tensor_copy(dst=gsb, src=gs)
        if BCAST_BWD:
            # dex chain and dg reductions at width T*U2 using stride-0 broadcasts (2304x128 -> fewer, wider):
            #   dex_e = sum_t g_te * dmx_t     -> broadcast g over U2, dmx is already [T, U2]
            #   dg_te = sum_u x_eu * dmx_tu    -> broadcast x_e over tasks, reduce per task
            gE = nl.ndarray((P, E, T), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_copy(dst=gE, src=gs.reshape((P, T, E)).permute((0, 2, 1)))
            dmx3 = dmx.reshape((P, T, U2))
            xs3 = xs.reshape((P, E, U2))
            prod = nl.ndarray((P, T, U2), dtype=nl.float32, buffer=nl.sbuf)
            dgE = nl.ndarray((P, E, T), dtype=nl.float32, buffer=nl.sbuf)
            for e in range(E):
                gb = gE[0:P, e, 0:T].expand_dim(2).broadcast(2, U2)
                nisa.tensor_tensor(dst=prod, data1=dmx3, data2=gb, op=nl.multiply)          # width T*U2
                nisa.tensor_reduce(dst=dxs[0:P, e * U2:(e + 1) * U2].expand_dim(1),
                                   data=prod.permute((0, 2, 1)), op=nl.add, axis=2)          # sum over tasks
                xb = xs3[0:P, e, 0:U2].expand_dim(1).broadcast(1, T)
                nisa.tensor_tensor(dst=prod, data1=dmx3, data2=xb, op=nl.multiply)          # width T*U2
                nisa.tensor_reduce(dst=dgE[0:P, e, 0:T].expand_dim(2), data=prod, op=nl.add, axis=2)
            nisa.tensor_copy(dst=dgs.reshape((P, T, E)), src=dgE.permute((0, 2, 1)))
        else:
          for e in range(E):
            acc = nl.ndarray((P, U2), dtype=_GDT, buffer=nl.sbuf)
            xe = xs[0:P, e * U2:(e + 1) * U2]
            for t in range(T):
                dt = dmx[0:P, t * U2:(t + 1) * U2]
                ge = gsb[0:P, t * E + e:t * E + e + 1]
                dst = dxs[0:P, e * U2:(e + 1) * U2] if t == T - 1 else acc
                if t == 0:
                    nisa.tensor_scalar(dst=acc, data=dt, op0=nl.multiply, operand0=ge)
                else:
                    nisa.scalar_tensor_tensor(dst=dst, data=dt, op0=nl.multiply, operand0=ge, op1=nl.add, operand1=acc)
                nisa.scalar_tensor_tensor(dst=jk2, data=xe, op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                          operand1=dt, reduce_res=dgs[0:P, t * E + e:t * E + e + 1])
        nisa.dma_copy(dst=dex[r0:r0 + P, :], src=dxs, dge_mode=_DGE)
        # dgl = g * (dg - sum_e g dg)
        gd = nl.ndarray((P, T * E), dtype=nl.float32, buffer=nl.sbuf)
        out = nl.ndarray((P, T * E), dtype=nl.float32, buffer=nl.sbuf)
        for t in range(T):
            s_ = nl.ndarray((P, 1), dtype=nl.float32, buffer=nl.sbuf)
            nisa.scalar_tensor_tensor(dst=gd[0:P, t * E:(t + 1) * E], data=gs[0:P, t * E:(t + 1) * E], op0=nl.multiply,
                                      operand0=1.0, op1=nl.multiply, operand1=dgs[0:P, t * E:(t + 1) * E], reduce_res=s_)
            nisa.scalar_tensor_tensor(dst=out[0:P, t * E:(t + 1) * E], data=dgs[0:P, t * E:(t + 1) * E],
                                      op0=nl.subtract, operand0=s_, op1=nl.multiply, operand1=gs[0:P, t * E:(t + 1) * E])
        nisa.dma_copy(dst=dgl[r0:r0 + P, :], src=out, dge_mode=_DGE)
    dws = nl.ndarray((U2, T * Ut), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_copy(dst=dws, src=dwt_p)
    nisa.dma_copy(dst=dwt[pid], src=dws, dge_mode=_DGE)
    nisa.dma_copy(dst=dbt[pid], src=dbt_s, dge_mode=_DGE)
    nisa.dma_copy(dst=dwo[pid], src=dwo_s, dge_mode=_DGE)
    return dex, dgl, dwt, dbt, dwo
