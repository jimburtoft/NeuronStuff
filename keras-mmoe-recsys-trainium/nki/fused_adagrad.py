# source: new (Keras-Recsys, 2026-12-20)
"""Owner-side fused row-wise Adagrad for the sharded embedding update (replaces XLA take/rsqrt/set).

Inputs (this core's owned slice, us = UP/DP slots, us % 2048 == 0):
  F    [V, 16] fp32  table (read only here; the replicated write happens after the all-gather)
  ACC  [V, 16] fp32  Adagrad accumulator, updated IN PLACE for the owned rows (returned -> aliased)
  red  [us, 16] fp32 summed gradient per owned slot (after reduce-scatter)
  uq   [us] int32    table row per owned slot (pad slots point at dedicated pad rows; their red is 0)
Outputs:
  new  [us, 16] fp32 updated table rows (contiguous, for the all-gather)
  ACC  (aliased)

  a = ACC[uq] + red^2;  ACC[uq] = a;  new = F[uq] - lr * red / sqrt(a)
LNC=2: call fused_adagrad[2](...) -- each physical core does half the 2048-row groups.
"""
import nki
import nki.isa as nisa
import nki.language as nl

P = 128
D = 16
MB = 16
G = P * MB


def _gather(src, idx_hbm, off):
    """[P, MB*D]: row (p, m) = src[idx_hbm[off + p*MB + m]]."""
    ld = nl.ndarray((P, MB), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ld, src=idx_hbm.ap(pattern=[[1, P], [P, MB]], offset=off))
    it = nl.ndarray((P, MB), dtype=nl.int32, buffer=nl.sbuf)
    nisa.tensor_scalar(dst=it, data=ld, op0=nl.add, operand0=0)
    x = nl.ndarray((P, MB * D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=x, src=src.ap(pattern=[[D, G], [1, D]], vector_offset=it, indirect_dim=0))
    return x


def _body(F, ACC, red, uq, new, lr, g):
    off = g * G
    cur = _gather(F, uq, off)
    acc = _gather(ACC, uq, off)
    r = nl.ndarray((P, MB * D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.dma_copy(dst=r, src=red.ap(pattern=[[MB * D, P], [1, MB * D]], offset=off * D))   # row (p,m) = red[off+p*MB+m]
    sq = nl.ndarray((P, MB * D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=sq, data1=r, data2=r, op=nl.multiply)
    nisa.tensor_tensor(dst=acc, data1=acc, data2=sq, op=nl.add)                          # a = acc + red^2
    rs = nl.ndarray((P, MB * D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.activation(dst=rs, data=acc, op=nl.rsqrt)
    st = nl.ndarray((P, MB * D), dtype=nl.float32, buffer=nl.sbuf)
    nisa.tensor_tensor(dst=st, data1=r, data2=rs, op=nl.multiply)
    nisa.scalar_tensor_tensor(dst=cur, data=st, op0=nl.multiply, operand0=-lr, op1=nl.add, operand1=cur)
    nisa.dma_copy(dst=new.ap(pattern=[[MB * D, P], [1, MB * D]], offset=off * D), src=cur)
    # scatter the new accumulator rows (unique rows) -- one 128-row indirect DMA per column m
    ld = nl.ndarray((P, MB), dtype=nl.int32, buffer=nl.sbuf)
    nisa.dma_copy(dst=ld, src=uq.ap(pattern=[[MB, P], [1, MB]], offset=off))                # ld[p, m] = uq[off+p*MB+m]
    for m in range(MB):
        it = nl.ndarray((P, 1), dtype=nl.int32, buffer=nl.sbuf)
        nisa.tensor_scalar(dst=it, data=ld[0:P, m:m + 1], op0=nl.add, operand0=0)
        nisa.dma_copy(dst=ACC.ap(pattern=[[D, P], [1, D]], offset=0, vector_offset=it, indirect_dim=0),
                      src=acc[0:P, m * D:(m + 1) * D])


@nki.jit
def fused_adagrad(F, ACC, red, uq, lr: float):
    us = red.shape[0]
    NG = us // G
    new = nl.ndarray((us, D), dtype=nl.float32, buffer=nl.shared_hbm)
    npg = nl.num_programs(0) if nl.program_ndim() > 0 else 1
    pid = nl.program_id(0) if nl.program_ndim() > 0 else 0
    for g in range(NG):
        if g % npg == pid:
            _body(F, ACC, red, uq, new, lr, g)
    return new, ACC
