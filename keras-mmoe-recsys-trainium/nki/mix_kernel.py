# source: new (Keras-Recsys, 2026-12-22)
"""NKI MMoE mixture forward / backward (sample-major; replaces the batched einsum `bte,bev->btv` and its two
backward einsums, which XLA lowers to ~6 ms of tiny TensorE matmuls + transposes at 32k rows per core).

  g   [B, T*E]   gate probabilities (bf16/fp32), row-major [B, T, E]
  ex  [B, E*U2]  expert outputs, row-major [B, E, U2]
  fwd: mix [B, T*U2]   mix[b, t, v] = sum_e g[b, t, e] * ex[b, e, v]
  bwd: dg  [B, T*E]    dg[b, t, e]  = sum_v dmix[b, t, v] * ex[b, e, v]
       dex [B, E*U2]   dex[b, e, v] = sum_t g[b, t, e] * dmix[b, t, v]

Layout: J consecutive samples per partition (tile = 128*J samples; each partition's DMA is contiguous); all math
on VectorE with free-axis broadcasts, fp32 in SBUF. `ncores` = 2 under LNC=2 (call kernel[2]); each program does
half of the tiles.
"""
import nki
import nki.isa as nisa
import nki.language as nl

P = 128


def _tiles(B, J, ncores):
    S = P * J
    assert B % (S * ncores) == 0, (B, S, ncores)
    nt = B // S // ncores
    pid = nl.program_id(0) if ncores > 1 else 0
    return S, nt, pid


@nki.jit
def mix_fwd(g, ex, T: int, E: int, J: int, ncores: int):
    B = g.shape[0]
    U2 = ex.shape[1] // E
    mix = nl.ndarray((B, T * U2), dtype=ex.dtype, buffer=nl.shared_hbm)
    S, nt, pid = _tiles(B, J, ncores)
    for i in range(nt):
        r0 = (pid * nt + i) * S
        gs = nl.ndarray((P, J * T * E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gs, src=g[r0:r0 + S, :].reshape((P, J * T * E)))
        xs = nl.ndarray((P, J * E * U2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=ex[r0:r0 + S, :].reshape((P, J * E * U2)))
        g4 = gs.reshape((P, J, T, E))
        x4 = xs.reshape((P, J, E, U2))
        ms = nl.ndarray((P, J * T * U2), dtype=nl.float32, buffer=nl.sbuf)
        m4 = ms.reshape((P, J, T, U2))
        for t in range(T):
            prod = nl.ndarray((P, J, E, U2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=x4, data2=g4[0:P, 0:J, t, 0:E].expand_dim(3).broadcast(3, U2),
                               op=nl.multiply)
            nisa.tensor_reduce(dst=m4[0:P, 0:J, t, 0:U2], data=prod.permute((0, 1, 3, 2)), op=nl.add, axis=3)
        nisa.dma_copy(dst=mix[r0:r0 + S, :].reshape((P, J * T * U2)), src=ms)
    return mix


@nki.jit
def mix_bwd(dmix, g, ex, T: int, E: int, J: int, ncores: int):
    B = g.shape[0]
    U2 = ex.shape[1] // E
    dg = nl.ndarray((B, T * E), dtype=g.dtype, buffer=nl.shared_hbm)
    dex = nl.ndarray((B, E * U2), dtype=ex.dtype, buffer=nl.shared_hbm)
    S, nt, pid = _tiles(B, J, ncores)
    for i in range(nt):
        r0 = (pid * nt + i) * S
        gs = nl.ndarray((P, J * T * E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gs, src=g[r0:r0 + S, :].reshape((P, J * T * E)))
        xs = nl.ndarray((P, J * E * U2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=ex[r0:r0 + S, :].reshape((P, J * E * U2)))
        ds = nl.ndarray((P, J * T * U2), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=ds, src=dmix[r0:r0 + S, :].reshape((P, J * T * U2)))
        g4 = gs.reshape((P, J, T, E))
        x4 = xs.reshape((P, J, E, U2))
        d4 = ds.reshape((P, J, T, U2))
        dgs = nl.ndarray((P, J * T * E), dtype=nl.float32, buffer=nl.sbuf)
        dg4 = dgs.reshape((P, J, T, E))
        dxs = nl.ndarray((P, J * E * U2), dtype=nl.float32, buffer=nl.sbuf)
        dx4 = dxs.reshape((P, J, E, U2))
        for t in range(T):
            db = d4[0:P, 0:J, t, 0:U2].expand_dim(2).broadcast(2, E)          # [P, J, E, U2]
            gb = g4[0:P, 0:J, t, 0:E].expand_dim(3).broadcast(3, U2)          # [P, J, E, U2]
            prod = nl.ndarray((P, J, E, U2), dtype=nl.float32, buffer=nl.sbuf)
            nisa.tensor_tensor(dst=prod, data1=x4, data2=db, op=nl.multiply)
            nisa.tensor_reduce(dst=dg4[0:P, 0:J, t, 0:E], data=prod, op=nl.add, axis=3)
            if t == 0:
                nisa.tensor_tensor(dst=dx4, data1=db, data2=gb, op=nl.multiply)
            else:
                p2 = nl.ndarray((P, J, E, U2), dtype=nl.float32, buffer=nl.sbuf)
                nisa.tensor_tensor(dst=p2, data1=db, data2=gb, op=nl.multiply)
                nisa.tensor_tensor(dst=dx4, data1=dx4, data2=p2, op=nl.add)
        nisa.dma_copy(dst=dg[r0:r0 + S, :].reshape((P, J * T * E)), src=dgs)
        nisa.dma_copy(dst=dex[r0:r0 + S, :].reshape((P, J * E * U2)), src=dxs)
    return dg, dex


# ---- v2: one sample per partition; the gate is a per-partition scalar, so each (t, e) term is ONE fused
# multiply-add (scalar_tensor_tensor) and each dg entry is ONE multiply + free-axis reduce.
@nki.jit
def mix_fwd2(g, ex, T: int, E: int, ncores: int):
    B = g.shape[0]
    U2 = ex.shape[1] // E
    mix = nl.ndarray((B, T * U2), dtype=ex.dtype, buffer=nl.shared_hbm)
    nt = B // P // ncores
    pid = nl.program_id(0) if ncores > 1 else 0
    for i in range(nt):
        r0 = (pid * nt + i) * P
        gs = nl.ndarray((P, T * E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gs, src=g[r0:r0 + P, :])
        xs = nl.ndarray((P, E * U2), dtype=ex.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=ex[r0:r0 + P, :])
        ms = nl.ndarray((P, T * U2), dtype=nl.float32, buffer=nl.sbuf)
        for t in range(T):
            acc = ms[0:P, t * U2:(t + 1) * U2]
            nisa.tensor_scalar(dst=acc, data=xs[0:P, 0:U2], op0=nl.multiply, operand0=gs[0:P, t * E:t * E + 1])
            for e in range(1, E):
                nisa.scalar_tensor_tensor(dst=acc, data=xs[0:P, e * U2:(e + 1) * U2], op0=nl.multiply,
                                          operand0=gs[0:P, t * E + e:t * E + e + 1], op1=nl.add, operand1=acc)
        mo = nl.ndarray((P, T * U2), dtype=ex.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=mo, src=ms)
        nisa.dma_copy(dst=mix[r0:r0 + P, :], src=mo)
    return mix


@nki.jit
def mix_bwd2(dmix, g, ex, T: int, E: int, ncores: int):
    B = g.shape[0]
    U2 = ex.shape[1] // E
    dg = nl.ndarray((B, T * E), dtype=nl.float32, buffer=nl.shared_hbm)
    dex = nl.ndarray((B, E * U2), dtype=ex.dtype, buffer=nl.shared_hbm)
    nt = B // P // ncores
    pid = nl.program_id(0) if ncores > 1 else 0
    for i in range(nt):
        r0 = (pid * nt + i) * P
        gs = nl.ndarray((P, T * E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gs, src=g[r0:r0 + P, :])
        xs = nl.ndarray((P, E * U2), dtype=ex.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=ex[r0:r0 + P, :])
        ds = nl.ndarray((P, T * U2), dtype=dmix.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=ds, src=dmix[r0:r0 + P, :])
        dgs = nl.ndarray((P, T * E), dtype=nl.float32, buffer=nl.sbuf)
        dxs = nl.ndarray((P, E * U2), dtype=nl.float32, buffer=nl.sbuf)
        junk = nl.ndarray((P, U2), dtype=nl.float32, buffer=nl.sbuf)
        for e in range(E):
            acc = dxs[0:P, e * U2:(e + 1) * U2]
            xe = xs[0:P, e * U2:(e + 1) * U2]
            for t in range(T):
                dt = ds[0:P, t * U2:(t + 1) * U2]
                ge = gs[0:P, t * E + e:t * E + e + 1]
                if t == 0:
                    nisa.tensor_scalar(dst=acc, data=dt, op0=nl.multiply, operand0=ge)
                else:
                    nisa.scalar_tensor_tensor(dst=acc, data=dt, op0=nl.multiply, operand0=ge, op1=nl.add,
                                              operand1=acc)
                nisa.scalar_tensor_tensor(dst=junk, data=xe, op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                          operand1=dt, reduce_res=dgs[0:P, t * E + e:t * E + e + 1])
        dxo = nl.ndarray((P, E * U2), dtype=ex.dtype, buffer=nl.sbuf)
        nisa.tensor_copy(dst=dxo, src=dxs)
        nisa.dma_copy(dst=dg[r0:r0 + P, :], src=dgs)
        nisa.dma_copy(dst=dex[r0:r0 + P, :], src=dxo)
    return dg, dex


# ---- v3: like v2 but all VectorE outputs in the 16-bit dtype of ex (VectorE "performance mode": 2-4x for bf16 in/out
# with unit-stride SBUF operands); gates as bf16 per-partition scalars. dg reduce kept in fp32 (accum_out).
@nki.jit
def mix_fwd3(g, ex, T: int, E: int, ncores: int):
    B = g.shape[0]
    U2 = ex.shape[1] // E
    mix = nl.ndarray((B, T * U2), dtype=ex.dtype, buffer=nl.shared_hbm)
    nt = B // P // ncores
    pid = nl.program_id(0) if ncores > 1 else 0
    for i in range(nt):
        r0 = (pid * nt + i) * P
        gs = nl.ndarray((P, T * E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gs, src=g[r0:r0 + P, :])
        xs = nl.ndarray((P, E * U2), dtype=ex.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=ex[r0:r0 + P, :])
        ms = nl.ndarray((P, T * U2), dtype=ex.dtype, buffer=nl.sbuf)
        for t in range(T):
            acc = ms[0:P, t * U2:(t + 1) * U2]
            nisa.tensor_scalar(dst=acc, data=xs[0:P, 0:U2], op0=nl.multiply, operand0=gs[0:P, t * E:t * E + 1])
            for e in range(1, E):
                nisa.scalar_tensor_tensor(dst=acc, data=xs[0:P, e * U2:(e + 1) * U2], op0=nl.multiply,
                                          operand0=gs[0:P, t * E + e:t * E + e + 1], op1=nl.add, operand1=acc)
        nisa.dma_copy(dst=mix[r0:r0 + P, :], src=ms)
    return mix


@nki.jit
def mix_bwd3(dmix, g, ex, T: int, E: int, ncores: int):
    B = g.shape[0]
    U2 = ex.shape[1] // E
    dg = nl.ndarray((B, T * E), dtype=nl.float32, buffer=nl.shared_hbm)
    dex = nl.ndarray((B, E * U2), dtype=ex.dtype, buffer=nl.shared_hbm)
    nt = B // P // ncores
    pid = nl.program_id(0) if ncores > 1 else 0
    for i in range(nt):
        r0 = (pid * nt + i) * P
        gs = nl.ndarray((P, T * E), dtype=nl.float32, buffer=nl.sbuf)
        nisa.dma_copy(dst=gs, src=g[r0:r0 + P, :])
        xs = nl.ndarray((P, E * U2), dtype=ex.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=xs, src=ex[r0:r0 + P, :])
        ds = nl.ndarray((P, T * U2), dtype=dmix.dtype, buffer=nl.sbuf)
        nisa.dma_copy(dst=ds, src=dmix[r0:r0 + P, :])
        dgs = nl.ndarray((P, T * E), dtype=nl.float32, buffer=nl.sbuf)
        dxs = nl.ndarray((P, E * U2), dtype=ex.dtype, buffer=nl.sbuf)
        junk = nl.ndarray((P, U2), dtype=ex.dtype, buffer=nl.sbuf)
        for e in range(E):
            acc = dxs[0:P, e * U2:(e + 1) * U2]
            xe = xs[0:P, e * U2:(e + 1) * U2]
            for t in range(T):
                dt = ds[0:P, t * U2:(t + 1) * U2]
                ge = gs[0:P, t * E + e:t * E + e + 1]
                if t == 0:
                    nisa.tensor_scalar(dst=acc, data=dt, op0=nl.multiply, operand0=ge)
                else:
                    nisa.scalar_tensor_tensor(dst=acc, data=dt, op0=nl.multiply, operand0=ge, op1=nl.add,
                                              operand1=acc)
                nisa.scalar_tensor_tensor(dst=junk, data=xe, op0=nl.multiply, operand0=1.0, op1=nl.multiply,
                                          operand1=dt, reduce_res=dgs[0:P, t * E + e:t * E + e + 1])
        nisa.dma_copy(dst=dg[r0:r0 + P, :], src=dgs)
        nisa.dma_copy(dst=dex[r0:r0 + P, :], src=dxs)
    return dg, dex
