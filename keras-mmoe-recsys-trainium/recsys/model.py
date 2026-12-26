"""Spec-driven recommender for Trainium (Keras 3, backend-agnostic keras.ops).

All embedding tables live in ONE fused table [total_vocab, dim] addressed by global ids (per-field ranges come from
the data spec). This is what makes the fast embedding update possible: one dedup + one unique-index scatter per step
(see train.py). The model never gathers from the table itself during training -- train.py passes the gathered rows
in as `rows` [B, F_total, D] -- so the dense MLP/MoE part is a plain differentiable function of (rows, dense).

Architecture knobs (config dict):
  emb_dim, bottom [units], experts n_experts x [units], moe "soft" (MMoE per-task gates) | "topk" (k of E, rank form),
  tower [units], n_tasks (from spec)
"""
import keras
from keras import layers, ops


def mlp(units, name, last_act="relu"):
    import os as _o
    ls = []
    for j, u in enumerate(units):
        act = last_act if j == len(units) - 1 else "relu"
        if act == "relu" and _o.environ.get("RECSYS_RELU") == "mask":
            act = lambda x: _relu_mask(x)                     # noqa: E731  (saved-output VJP, see _relu_mask)
        ls.append(layers.Dense(u, activation=act, name=f"{name}_{j}"))
    return keras.Sequential(ls, name=name)


def topk_mask(logits, k):
    """Sort-free top-k softmax weights (exact; ties broken by lower index). Neuron rejects chlo.top_k / sort."""
    e = logits.shape[-1]
    li, lj = ops.expand_dims(logits, 2), ops.expand_dims(logits, 1)
    tie = ops.cast(ops.arange(e)[None, :] < ops.arange(e)[:, None], logits.dtype)
    beats = ops.cast(lj > li, logits.dtype) + ops.cast(lj == li, logits.dtype) * tie
    sel = ops.stop_gradient(ops.cast(ops.sum(beats, axis=2) < k, logits.dtype))
    return ops.softmax(logits + (sel - 1.0) * 1e9, axis=-1) * sel


class Tower(keras.Model):
    """Everything after the embedding lookup. inputs: rows [B, F_total, D], weights [B, F_total], dense [B, n_dense]."""

    def __init__(self, cfg, spec, **kw):
        super().__init__(**kw)
        self.cfg, self.spec = cfg, spec
        self.hot = [f["hotness"] for f in spec["categorical"]]
        self.bottom = mlp(cfg["bottom"], "bottom")
        self.experts = [mlp(cfg["expert"], f"expert{i}") for i in range(cfg["n_experts"])]
        T = spec["n_tasks"]
        if cfg["moe"] == "soft":
            self.gates = [layers.Dense(cfg["n_experts"], name=f"gate{t}") for t in range(T)]
        else:
            self.router = layers.Dense(cfg["n_experts"], name="router")
        self.towers = [keras.Sequential([*(layers.Dense(u, activation="relu") for u in cfg["tower"]), layers.Dense(1)],
                                        name=f"tower{t}") for t in range(T)]

    def call(self, rows, weights, dense, pooled_in=None):
        # pool multi-hot fields: weighted sum over each field's slots (einsum, no reduce-mean).
        # pooled_in [B, F*D]: already pooled (fused NKI forward) -> skip the gather/pool part.
        if pooled_in is not None:
            x = ops.concatenate([pooled_in, dense], axis=-1)
        else:
            pooled, o = [], 0
            for h in self.hot:
                r, w = rows[:, o:o + h, :], weights[:, o:o + h]
                pooled.append(ops.einsum("bhd,bh->bd", r, w) if h > 1 else r[:, 0, :])
                o += h
            x = ops.concatenate(pooled + [dense], axis=-1)
        h = self.bottom(x)
        ex = ops.stack([e(h) for e in self.experts], axis=1)  # [B, E, d]
        outs = []
        if self.cfg["moe"] == "soft":
            for g, tw in zip(self.gates, self.towers):
                outs.append(tw(ops.einsum("be,bed->bd", ops.softmax(g(h), axis=-1), ex)))
        else:
            mixed = ops.einsum("be,bed->bd", topk_mask(self.router(h), self.cfg["top_k"]), ex)
            outs = [tw(mixed) for tw in self.towers]
        return ops.concatenate(outs, axis=-1)  # [B, T] logits


class FusedTower(keras.layers.Layer):
    """Same function as Tower (soft MMoE), but with batched weights so XLA sees a few large ops:
       bottom (2 Dense) -> experts layer 1 as ONE [H, E*U1] matmul -> layer 2 as ONE batched einsum [E, U1, U2]
       -> all task gates as ONE [H, T*E] matmul -> mixture einsum -> towers as batched einsums [T, U2, Ut], [T, Ut, 1].
    Parameter count and math are identical to Tower(moe="soft")."""

    def __init__(self, cfg, spec, **kw):
        super().__init__(**kw)
        assert cfg["moe"] == "soft" and len(cfg["expert"]) == 2 and len(cfg["tower"]) == 1
        self.cfg, self.spec = cfg, spec
        self.E, self.T = cfg["n_experts"], spec["n_tasks"]
        self.U1, self.U2 = cfg["expert"]
        self.Ut = cfg["tower"][0]
        self.bottom = mlp(cfg["bottom"], "bottom")

    def build(self, x_shape):
        H = self.cfg["bottom"][-1]
        E, T, U1, U2, Ut = self.E, self.T, self.U1, self.U2, self.Ut
        gu = keras.initializers.GlorotUniform
        z = keras.initializers.Zeros()
        # glorot per expert matches Dense(U1) init scale (fan_in H, fan_out U1)
        lim1 = (6.0 / (H + U1)) ** 0.5
        self.w1 = self.add_weight(shape=(H, E * U1), initializer=keras.initializers.RandomUniform(-lim1, lim1), name="ex_w1")
        self.b1 = self.add_weight(shape=(E * U1,), initializer=z, name="ex_b1")
        lim2 = (6.0 / (U1 + U2)) ** 0.5
        self.w2 = self.add_weight(shape=(E, U1, U2), initializer=keras.initializers.RandomUniform(-lim2, lim2), name="ex_w2")
        self.b2 = self.add_weight(shape=(E, U2), initializer=z, name="ex_b2")
        limg = (6.0 / (H + E)) ** 0.5
        self.wg = self.add_weight(shape=(H, T * E), initializer=keras.initializers.RandomUniform(-limg, limg), name="gate_w")
        self.bg = self.add_weight(shape=(T * E,), initializer=z, name="gate_b")
        limt = (6.0 / (U2 + Ut)) ** 0.5
        self.wt = self.add_weight(shape=(T, U2, Ut), initializer=keras.initializers.RandomUniform(-limt, limt), name="tw_w")
        self.bt = self.add_weight(shape=(T, Ut), initializer=z, name="tw_b")
        limo = (6.0 / (Ut + 1)) ** 0.5
        self.wo = self.add_weight(shape=(T, Ut), initializer=keras.initializers.RandomUniform(-limo, limo), name="out_w")
        self.bo = self.add_weight(shape=(T,), initializer=z, name="out_b")

    def call_parts(self, parts):
        """Same as call(concat(parts, -1)) without materialising the concat: the first bottom Dense is applied as a
        sum of per-part matmuls on row slices of its kernel (the concat's backward slices disappear too)."""
        d0 = self.bottom.layers[0]
        cd = d0.compute_dtype
        k = ops.cast(d0.kernel, cd)
        import os as _os
        if _os.environ.get("RECSYS_PARTS_MERGE") and len(parts) > 2:
            # concat only the narrow parts (first + last), keep the wide one(s) separate
            sizes = [p_.shape[-1] for p_ in parts]
            wide = max(range(len(parts)), key=lambda i: sizes[i])
            offs = [sum(sizes[:i]) for i in range(len(parts))]
            narrow = [i for i in range(len(parts)) if i != wide]
            xn = ops.concatenate([ops.cast(parts[i], cd) for i in narrow], axis=-1)
            kn = ops.concatenate([k[offs[i]:offs[i] + sizes[i]] for i in narrow], axis=0)
            acc = ops.matmul(xn, kn) + ops.matmul(ops.cast(parts[wide], cd), k[offs[wide]:offs[wide] + sizes[wide]])
        else:
            acc, o = None, 0
            for xp in parts:
                n = xp.shape[-1]
                y = ops.matmul(ops.cast(xp, cd), k[o:o + n])
                acc = y if acc is None else acc + y
                o += n
        h = ops.relu(acc + ops.cast(d0.bias, cd))
        if _os.environ.get("RECSYS_BOT2", "") == "raw":
            for lyr in self.bottom.layers[1:]:
                h = ops.relu(ops.matmul(h, ops.cast(lyr.kernel, cd)) + ops.cast(lyr.bias, cd))
        else:
            for lyr in self.bottom.layers[1:]:
                h = lyr(h)
        if self.cfg.get("layout") == "fm":
            return self._call_fm(h)
        return self._call1(None, h=h)

    def _call_fm(self, h):
        """Feature-major experts / gates / towers: activations [F, B] (contraction over partitions), same math."""
        E, T, U1, U2 = self.E, self.T, self.U1, self.U2
        dt = h.dtype
        c = lambda w: ops.cast(w, dt)
        hT = ops.transpose(h)                                                            # [H, B]
        e1 = ops.relu(ops.matmul(ops.transpose(c(self.w1)), hT) + c(self.b1)[:, None])  # [E*U1, B]
        e1 = ops.reshape(e1, (E, U1, -1))
        ex = ops.relu(ops.einsum("euv,eub->evb", c(self.w2), e1) + c(self.b2)[:, :, None])   # [E, U2, B]
        g = ops.softmax(ops.reshape(ops.matmul(ops.transpose(c(self.wg)), hT) + c(self.bg)[:, None], (T, E, -1)), axis=1)
        mix = g[:, 0, None, :] * ex[None, 0]
        for e in range(1, E):
            mix = mix + g[:, e, None, :] * ex[None, e]                                   # [T, U2, B]
        t1 = ops.relu(ops.einsum("tvw,tvb->twb", c(self.wt), mix) + c(self.bt)[:, :, None])  # [T, Ut, B]
        return ops.transpose(ops.sum(t1 * c(self.wo)[:, :, None], axis=1) + c(self.bo)[:, None])   # [B, T]

    def call(self, x):
        chunk = self.cfg.get("tower_chunk", 0)
        if chunk and x.shape[0] > chunk and x.shape[0] % chunk == 0:
            # micro-batch the tower so per-chunk intermediates stay small (the compiler slows sharply past ~49k
            # rows per core with [B, 2048] bf16 intermediates); same math, results concatenated
            n = x.shape[0] // chunk
            xs = ops.reshape(x, (n, chunk, x.shape[1]))
            if self.cfg.get("tower_chunk_rolled", False):
                import jax
                ys = jax.lax.map(self._call1, xs)                            # rolled loop: one body, n iterations
                return ops.reshape(ys, (x.shape[0], -1))
            outs = [self._call1(xs[i]) for i in range(n)]
            return ops.concatenate(outs, axis=0)
        return self._call1(x)

    def _call1(self, x, h=None):
        E, T, U1, U2 = self.E, self.T, self.U1, self.U2
        if h is None:
            h = self.bottom(x)                                               # [B, H]
        dt = h.dtype
        c = lambda w: ops.cast(w, dt)
        mode = self.cfg.get("expert_mode", "fused")
        if mode == "slices":
            # layer 1 as ONE [H, E*U1] matmul; layer 2 per expert on column slices of it (2-D matmuls, no batch-dim
            # einsum: measured 1.61 -> 0.36 ms fwd, 1.97 -> 0.75 ms bwd at 32k rows/core); output kept 2-D [B, E*U2]
            e1 = ops.relu(ops.matmul(h, c(self.w1)) + c(self.b1))                          # [B, E*U1]
            exs = [ops.relu(ops.matmul(e1[:, e * U1:(e + 1) * U1], c(self.w2)[e]) + c(self.b2)[e]) for e in range(E)]
            head = self.cfg.get("head_mode", "batched")
            g = ops.softmax(ops.reshape(ops.matmul(h, c(self.wg)) + c(self.bg), (-1, T, E)), axis=-1)   # [B, T, E]
            # mixture without a batch-dim einsum: mix_t = sum_e g[:, t, e] * ex_e  (VectorE FMAs on [B, U2])
            outs = []
            for t in range(T):
                mt = g[:, t, 0:1] * exs[0]
                for e in range(1, E):
                    mt = mt + g[:, t, e:e + 1] * exs[e]
                t1 = ops.relu(ops.matmul(mt, c(self.wt)[t]) + c(self.bt)[t])                 # [B, Ut]
                outs.append(ops.matmul(t1, ops.expand_dims(c(self.wo)[t], -1)) + c(self.bo)[t])
            return ops.concatenate(outs, axis=-1)
        if self.cfg.get("head_mode") in ("fma3", "fma4", "fma5", "nki5", "nkih", "abl", "abl2"):
            import os as _os
            l2 = _os.environ.get("RECSYS_L2", "einsum")
            if _os.environ.get("RECSYS_FUSE_GATE"):
                # experts layer 1 and the gate logits share h: one [H, E*U1 + T*E] matmul
                wcat = ops.concatenate([c(self.w1), c(self.wg)], axis=1)
                bcat = ops.concatenate([c(self.b1), c(self.bg)], axis=0)
                z = ops.matmul(h, wcat) + bcat
                e1 = ops.relu(z[:, :E * U1])
                self._glog = z[:, E * U1:]
            else:
                e1 = ops.relu(ops.matmul(h, c(self.w1)) + c(self.b1))
                self._glog = None
            if l2 == "slices":       # layer 2 per expert on column slices of layer 1 (2-D matmuls)
                self._exl = [ops.relu(ops.matmul(e1[:, e * U1:(e + 1) * U1], c(self.w2)[e]) + c(self.b2)[e])
                             for e in range(E)]
            elif l2 == "split":      # layer 1 AND 2 per expert (no wide [B, E*U1] tensor)
                w1 = ops.reshape(c(self.w1), (-1, E, U1)); b1 = ops.reshape(c(self.b1), (E, U1))
                self._exl = [ops.relu(ops.matmul(ops.relu(ops.matmul(h, w1[:, e, :]) + b1[e]), c(self.w2)[e])
                                      + c(self.b2)[e]) for e in range(E)]
            else:                    # layer 2 batched einsum, then unstack into a list
                ex = ops.relu(ops.einsum("beu,euv->bev", ops.reshape(e1, (-1, E, U1)), c(self.w2)) + c(self.b2))
                self._exs = ex
                self._exl = ops.unstack(ex, axis=1) if self.cfg.get("head_mode") not in ("nki5", "nkih", "abl", "abl2") else None
            mode = "_done"
        if mode == "_done":
            pass
        elif mode == "slices2":
            # layer 2 per expert on column slices (2-D matmuls), then stack for the original batched head
            e1 = ops.relu(ops.matmul(h, c(self.w1)) + c(self.b1))
            ex = ops.stack([ops.relu(ops.matmul(e1[:, e * U1:(e + 1) * U1], c(self.w2)[e]) + c(self.b2)[e])
                            for e in range(E)], axis=1)                                     # [B, E, U2]
            e1 = None
        elif mode == "split":
            # experts layer 1 as E separate [H, U1] matmuls (small [B, U1] intermediates); layer 2 batched
            w1 = ops.reshape(c(self.w1), (-1, E, U1))
            b1 = ops.reshape(c(self.b1), (E, U1))
            e1 = ops.stack([ops.relu(ops.matmul(h, w1[:, e, :]) + b1[e]) for e in range(E)], axis=1)   # [B, E, U1]
        elif mode != "slices2":
            e1 = ops.relu(ops.matmul(h, c(self.w1)) + c(self.b1))           # [B, E*U1]
            e1 = ops.reshape(e1, (-1, E, U1))
        if mode in ("slices2", "_done"):
            pass
        elif mode in ("split", "split2"):
            # layer 2 per expert too: [B, U1] @ [U1, U2]
            ex = ops.stack([ops.relu(ops.matmul(e1[:, e, :], c(self.w2)[e]) + c(self.b2)[e]) for e in range(E)], axis=1)
        else:
            ex = ops.relu(ops.einsum("beu,euv->bev", e1, c(self.w2)) + c(self.b2))   # [B, E, U2]
        head = self.cfg.get("head_mode", "batched")
        if head == "matmul":
            # mixture as a 2-D matmul over the flattened (E, U2) axis with a block-diagonal-free formulation:
            # mix[b, t, v] = sum_e g[b, t, e] * ex[b, e, v]  ==  per-row outer weighting; compute
            # for each task t:  mix_t = sum_e g[:, t, e:e+1] * ex[:, e, :]   (E broadcast-FMAs on [B, U2], no batched dot)
            wg = ops.reshape(c(self.wg), (-1, T * E)); g = ops.softmax(ops.reshape(ops.matmul(h, wg) + c(self.bg), (-1, T, E)), axis=-1)
            outs = []
            for t in range(T):
                mt = g[:, t, 0:1] * ex[:, 0, :]
                for e in range(1, E):
                    mt = mt + g[:, t, e:e + 1] * ex[:, e, :]
                t1 = ops.relu(ops.matmul(mt, c(self.wt)[t]) + c(self.bt)[t])
                outs.append(ops.matmul(t1, ops.expand_dims(c(self.wo)[t], -1)) + c(self.bo)[t])
            return ops.concatenate(outs, axis=-1)
        if head == "pertask":
            # per-task gate / mixture / tower (as in the layers Tower), same weights
            wg = ops.reshape(c(self.wg), (-1, T, E)); bg = ops.reshape(c(self.bg), (T, E))
            outs = []
            for t in range(T):
                gt = ops.softmax(ops.matmul(h, wg[:, t, :]) + bg[t], axis=-1)            # [B, E]
                mt = ops.einsum("be,bev->bv", gt, ex)                                    # [B, U2]
                t1 = ops.relu(ops.matmul(mt, c(self.wt)[t]) + c(self.bt)[t])             # [B, Ut]
                outs.append(ops.matmul(t1, ops.expand_dims(c(self.wo)[t], -1)) + c(self.bo)[t])
            return ops.concatenate(outs, axis=-1)
        _gl = getattr(self, "_glog", None) if mode == "_done" else None
        g = ops.reshape(_gl if _gl is not None else ops.matmul(h, c(self.wg)) + c(self.bg), (-1, T, E))
        g = ops.softmax(g, axis=-1)                                          # [B, T, E]
        if head == "concat":
            # gates batched; mixture einsum; task towers as ONE block-diagonal [T*U2, T*Ut] matmul + [T*Ut, T]
            # (measured: head fwd+bwd 5.15 -> 4.83 ms at 32k rows; tower 11.2 -> 10.3 ms)
            mix = ops.einsum("bte,bev->btv", g, ex)                                       # [B, T, U2]
            import jax
            bd = jax.scipy.linalg.block_diag(*[c(self.wt)[t] for t in range(T)])          # [T*U2, T*Ut]
            t1 = ops.relu(ops.matmul(ops.reshape(mix, (-1, T * U2)), bd) + ops.reshape(c(self.bt), (-1,)))
            bo = jax.scipy.linalg.block_diag(*[ops.expand_dims(c(self.wo)[t], -1) for t in range(T)])  # [T*Ut, T]
            return ops.matmul(t1, bo) + c(self.bo)
        if head == "bcast":
            # mixture as broadcast-multiply + reduce over E (batch-dim einsum avoided: it hits a >49k-row cliff)
            mix = ops.sum(ops.expand_dims(g, -1) * ops.expand_dims(ex, 1), axis=2)      # [B, T, U2]
            t1 = ops.relu(ops.concatenate([ops.matmul(mix[:, t, :], c(self.wt)[t])[:, None, :] for t in range(T)], 1)
                          + c(self.bt))                                                  # [B, T, Ut]
            return ops.sum(t1 * c(self.wo), axis=-1) + c(self.bo)
        if head == "abl2":
            # timing ablation: bottom MLP kept, EXPERTS + gates + mixture + towers all removed.
            # (9.33 - this) = XLA's in-step marginal cost of the region a fused experts+head kernel replaces.
            y = ops.broadcast_to(ops.mean(h[:, :1], axis=-1, keepdims=True), (ops.shape(h)[0], T))
            z = (ops.sum(c(self.w1)) + ops.sum(c(self.b1)) + ops.sum(c(self.w2)) + ops.sum(c(self.b2))
                 + ops.sum(c(self.wg)) + ops.sum(c(self.bg)) + ops.sum(c(self.wt)) + ops.sum(c(self.bt))
                 + ops.sum(c(self.wo)) + ops.sum(c(self.bo)))
            return y + 0.0 * ops.cast(z, y.dtype)
        if head == "abl":
            # timing ablation only: no mixture / tower head (bound on what any head kernel can save)
            ex = self._exs if getattr(self, "_exs", None) is not None else ops.stack(self._exl, axis=1)
            _gl = getattr(self, "_glog", None)
            glog = _gl if _gl is not None else ops.matmul(h, c(self.wg)) + c(self.bg)
            y = ops.mean(ex[:, :T, :], axis=-1) + ops.mean(ops.reshape(glog, (-1, T, E)), axis=-1)
            return y + 0.0 * (ops.sum(c(self.wt)) + ops.sum(c(self.bt)) + ops.sum(c(self.wo)) + ops.sum(c(self.bo)))
        if head == "nkih":
            # fused NKI head: softmax + mixture + task towers fwd / bwd in one kernel each (nki/head_kernel.py)
            ex = self._exs if getattr(self, "_exs", None) is not None else ops.stack(self._exl, axis=1)
            _gl = getattr(self, "_glog", None)
            glog = _gl if _gl is not None else ops.matmul(h, c(self.wg)) + c(self.bg)
            return nki_head(glog, ex, c(self.wt), c(self.bt), c(self.wo), c(self.bo), T, E)
        if head == "nki":
            mix = nki_mix(g, ex)                                             # NKI VectorE mixture fwd/bwd
        elif head == "fma2":
            mix = fma_mix(g, ex)
        elif head == "nki5":
            # NKI mixture (one read of each expert row per sample) + fma5's per-task 2-D tower matmuls
            ex = self._exs if getattr(self, "_exs", None) is not None else ops.stack(self._exl, axis=1)
            mix = nki_mix(g, ex)                                             # [B, T, U2]
            outs = []
            for t in range(T):
                t1 = ops.relu(ops.matmul(mix[:, t], c(self.wt)[t]) + c(self.bt)[t])
                outs.append(ops.sum(t1 * c(self.wo)[t], axis=-1, keepdims=True) + c(self.bo)[t])
            return ops.concatenate(outs, axis=-1)
        elif head in ("fma3", "fma4", "fma5"):
            # ex unstacked into a LIST of per-expert [B, U2]: autodiff of the per-expert uses produces a stack in
            # the backward instead of E pad + add pairs (device 18.2 -> 17.4 ms)
            exl = self._exl
            if head == "fma5" and _os_env("RECSYS_ZMIX"):
                # tower matmul before the mixture (linear): z_t = sum_e g_te (ex_e @ wt_t). One [B*E, U2] x
                # [U2, T*Ut] TensorE matmul, then the T*E FMAs run on Ut (64) columns instead of U2 (128).
                Ut = self.Ut
                wcat = ops.concatenate([c(self.wt)[t] for t in range(T)], axis=1)          # [U2, T*Ut]
                if _os_env("RECSYS_ZMIX") == "list":
                    Zl = [ops.matmul(exl[e], wcat) for e in range(E)]                       # E x [B, T*Ut]
                else:
                    exs = self._exs if getattr(self, "_exs", None) is not None else ops.stack(exl, axis=1)
                    Z = ops.reshape(ops.matmul(ops.reshape(exs, (-1, U2)), wcat), (-1, E, T * Ut))
                    Zl = [Z[:, e] for e in range(E)]
                outs = []
                for t in range(T):
                    zt = g[:, t, 0:1] * Zl[0][:, t * Ut:(t + 1) * Ut]
                    for e in range(1, E):
                        zt = zt + g[:, t, e:e + 1] * Zl[e][:, t * Ut:(t + 1) * Ut]
                    t1 = ops.relu(zt + c(self.bt)[t])
                    outs.append(ops.sum(t1 * c(self.wo)[t], axis=-1, keepdims=True) + c(self.bo)[t])
                return ops.concatenate(outs, axis=-1)
            if head == "fma3":
                mix = g[:, :, 0, None] * exl[0][:, None, :]
                for e in range(1, E):
                    mix = mix + g[:, :, e, None] * exl[e][:, None, :]
            else:
                import os as _os
                if _os.environ.get("RECSYS_GATES") == "pertask":
                    wg = ops.reshape(c(self.wg), (-1, T, E)); bg = ops.reshape(c(self.bg), (T, E))
                    gl = [ops.softmax(ops.matmul(h, wg[:, t, :]) + bg[t], axis=-1) for t in range(T)]
                else:
                    gl = [g[:, t, :] for t in range(T)]                      # per-task gates [B, E]
                mts = []
                for t in range(T):
                    mt = gl[t][:, 0:1] * exl[0]
                    for e in range(1, E):
                        mt = mt + gl[t][:, e:e + 1] * exl[e]
                    mts.append(mt)                                           # [B, U2]
                if head == "fma5":                                           # per-task 2-D tower matmuls
                    mode5 = _os.environ.get("RECSYS_HEAD5", "sum")
                    if mode5 == "bd":
                        # 3 task towers as ONE block-diagonal matmul [B, T*U2] x [T*U2, T*Ut] + [T*Ut, T]
                        import jax
                        mcat = ops.concatenate(mts, axis=-1)
                        bd = jax.scipy.linalg.block_diag(*[c(self.wt)[t] for t in range(T)])
                        t1 = ops.relu(ops.matmul(mcat, bd) + ops.reshape(c(self.bt), (-1,)))
                        bo = jax.scipy.linalg.block_diag(*[ops.expand_dims(c(self.wo)[t], -1) for t in range(T)])
                        return ops.matmul(t1, bo) + c(self.bo)
                    outs = []
                    for t in range(T):
                        t1 = ops.relu(ops.matmul(mts[t], c(self.wt)[t]) + c(self.bt)[t])
                        if mode5 == "mm":
                            outs.append(ops.matmul(t1, ops.expand_dims(c(self.wo)[t], -1)) + c(self.bo)[t])
                        else:
                            outs.append(ops.sum(t1 * c(self.wo)[t], axis=-1, keepdims=True) + c(self.bo)[t])
                    return ops.concatenate(outs, axis=-1)
                mix = ops.stack(mts, axis=1)
        elif head == "fma":
            # mixture as E broadcast multiply-adds on [B, T, U2] (no batch-dim einsum): tower-only 11.2 -> 10.9 ms
            mix = g[:, :, 0, None] * ex[:, None, 0, :]
            for e in range(1, E):
                mix = mix + g[:, :, e, None] * ex[:, None, e, :]
        else:
            mix = ops.einsum("bte,bev->btv", g, ex)                          # [B, T, U2]
        t1 = ops.relu(ops.einsum("btv,tvw->btw", mix, c(self.wt)) + c(self.bt))  # [B, T, Ut]
        return ops.sum(t1 * c(self.wo), axis=-1) + c(self.bo)                # [B, T]


import os as _os_m
_RELU = {}


def _relu_mask(x):
    """relu with a hand VJP: backward = g * (y > 0) using the saved output (one multiply instead of compare+select)."""
    if "f" not in _RELU:
        import jax
        import jax.numpy as jnp

        @jax.custom_vjp
        def f(x):
            return jnp.maximum(x, 0)

        def f_fwd(x):
            y = jnp.maximum(x, 0)
            return y, y

        def f_bwd(y, g):
            if _os_m.environ.get("RECSYS_RELU_BWD", "where") == "where":
                return (jnp.where(y > 0, g, jnp.zeros((), g.dtype)),)
            return (g * (y > 0).astype(g.dtype),)

        f.defvjp(f_fwd, f_bwd)
        _RELU["f"] = f
    return _RELU["f"](x)


if _os_m.environ.get("RECSYS_RELU") == "mask":
    _orig_relu = ops.relu
    ops = type("ops_shim", (), {k: getattr(ops, k) for k in dir(ops) if not k.startswith("__")})
    ops.relu = staticmethod(_relu_mask)
    # the bottom MLP Dense layers get it through mlp() (activation resolved at layer build time)


_FMA = {}


def fma_mix(g, ex):
    """mix[b,t,v] = sum_e g[b,t,e] ex[b,e,v] as broadcast FMAs, with a hand VJP: dex built per expert and stacked
    (no pad + add from autodiff of the slices), dg per (t, e) as a multiply + reduce over v."""
    if "f" not in _FMA:
        import jax
        import jax.numpy as jnp

        def fwd_math(g, ex):
            E = ex.shape[1]
            m = g[:, :, 0, None] * ex[:, None, 0, :]
            for e in range(1, E):
                m = m + g[:, :, e, None] * ex[:, None, e, :]
            return m

        @jax.custom_vjp
        def f(g, ex):
            return fwd_math(g, ex)

        def f_fwd(g, ex):
            return fwd_math(g, ex), (g, ex)

        def f_bwd(res, dm):
            g, ex = res
            T, E = g.shape[1], ex.shape[1]
            dm = dm.astype(ex.dtype)
            dex = []
            for e in range(E):
                acc = g[:, 0, e, None] * dm[:, 0, :]
                for t in range(1, T):
                    acc = acc + g[:, t, e, None] * dm[:, t, :]
                dex.append(acc)
            dex = jnp.stack(dex, axis=1)                                           # [B, E, U2]
            dg = jnp.sum(dm[:, :, None, :].astype(jnp.float32) * ex[:, None, :, :].astype(jnp.float32), axis=-1)
            return dg.astype(g.dtype), dex.astype(ex.dtype)

        f.defvjp(f_fwd, f_bwd)
        _FMA["f"] = f
    return _FMA["f"](g, ex)


_MIX = {}


def _os_env(k):
    import os
    return os.environ.get(k, "")


_HEAD = {}


def nki_head(glog, ex, wt, bt, wo, bo, T, E):
    """logits [B, T] = towers(mixture(softmax(glog), ex)) via nki/head_kernel.py, custom VJP. Falls back to XLA
    math (same formulas) on CPU or when B does not tile."""
    import os
    import jax
    import jax.numpy as jnp
    B = ex.shape[0]
    U2 = ex.shape[-1]
    Ut = wt.shape[-1]
    ncores = 2 if os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1") == "2" else 1
    wt_, bt_, wo_, bo_ = wt, bt, wo, bo
    exf = ex.reshape(B, E * U2)
    if jax.default_backend() == "cpu" or B % (128 * ncores) != 0:
        g = jax.nn.softmax(glog.reshape(B, T, E).astype(jnp.float32), axis=-1)
        mix = jnp.einsum("bte,beu->btu", g, exf.reshape(B, E, U2).astype(jnp.float32))
        a = jax.nn.relu(jnp.einsum("btu,tuv->btv", mix, wt_) + bt_)
        return jnp.einsum("btv,tv->bt", a, wo_) + bo_
    if "fn" not in _HEAD:
        import sys
        for _nd in (os.path.join(os.path.dirname(__file__), "..", "nki"), os.path.join(os.path.dirname(__file__), "..", "..", "nki")):
            if os.path.isdir(_nd):
                sys.path.insert(0, _nd)
                break
        from head_kernel import head_fwd, head_bwd

        def call(k, *args):
            return k[ncores](*args) if ncores > 1 else k(*args)

        @jax.custom_vjp
        def f(glog2, ex2, wt2, bt2, wo2):
            return _fwd(glog2, ex2, wt2, bt2, wo2)[0]

        def _fwd(glog2, ex2, wt2, bt2, wo2):
            wtk = jnp.concatenate([wt2[t] for t in range(T)], 1).astype(jnp.bfloat16)          # [U2, T*Ut]
            y, mix, aT, gs = call(head_fwd, ex2.astype(jnp.bfloat16), glog2.astype(jnp.float32), wtk,
                                  bt2.T.astype(jnp.float32), wo2.T.astype(jnp.bfloat16), T, E, ncores)
            return y, (ex2, gs, mix, aT, wt2, bt2, wo2)

        def f_fwd(glog2, ex2, wt2, bt2, wo2):
            return _fwd(glog2, ex2, wt2, bt2, wo2)

        def f_bwd_xla(res, dy):
            """XLA backward on the kernel's own saved fwd tensors (isolates the fwd kernel's cost)."""
            ex2, gs, mix, aT, wt2, bt2, wo2 = res
            B2 = ex2.shape[0]
            g3 = gs.reshape(B2, T, E)
            mix3 = mix.reshape(B2, T, U2).astype(jnp.float32)
            z = jnp.einsum("btu,tuv->btv", mix3, wt2) + bt2
            a_ = jax.nn.relu(z)
            dz = (dy[:, :, None] * wo2[None]) * (z > 0)
            dwt = jnp.einsum("btu,btv->tuv", mix3, dz)
            dmix = jnp.einsum("btv,tuv->btu", dz, wt2)
            X3 = ex2.reshape(B2, E, U2).astype(jnp.float32)
            dex = jnp.einsum("bte,btu->beu", g3, dmix).reshape(B2, E * U2)
            dgv = jnp.einsum("btu,beu->bte", dmix, X3)
            dgl = (g3 * (dgv - jnp.sum(g3 * dgv, -1, keepdims=True))).reshape(B2, T * E)
            return (dgl, dex.astype(ex2.dtype), dwt.astype(wt2.dtype), dz.sum(0).astype(bt2.dtype),
                    jnp.einsum("btv,bt->tv", a_, dy).astype(wo2.dtype))

        def f_bwd(res, dy):
            ex2, gs, mix, aT, wt2, bt2, wo2 = res
            wtT = jnp.concatenate([wt2[t].T for t in range(T)], 0).astype(jnp.bfloat16)        # [T*Ut, U2]
            dex, dgl, dwt, dbt, dwo = call(head_bwd, dy.astype(jnp.float32), ex2.astype(jnp.bfloat16), gs, mix, aT,
                                           wtT, wo2.reshape(1, T * Ut).astype(jnp.float32), T, E, ncores)
            dwt = jnp.sum(dwt, 0)                                                              # [U2, T*Ut]
            dwt = jnp.stack([dwt[:, t * Ut:(t + 1) * Ut] for t in range(T)])                   # [T, U2, Ut]
            dbt = jnp.sum(dbt, 0).reshape(Ut, -1, T).sum(1).T                                  # [T, Ut]
            dwo = jnp.sum(dwo, 0).reshape(Ut, -1, T).sum(1).T
            return (dgl, dex.astype(ex2.dtype), dwt.astype(wt2.dtype),
                    dbt.astype(bt2.dtype), dwo.astype(wo2.dtype))

        f.defvjp(f_fwd, f_bwd if os.environ.get("RECSYS_HK_PART", "both") == "both" else f_bwd_xla)
        _HEAD["fn"] = f
    y = _HEAD["fn"](glog.astype(jnp.float32), exf, wt_, bt_, wo_)
    return y + bo_


def nki_mix(g, ex):
    """mix[b,t,v] = sum_e g[b,t,e] ex[b,e,v] via NKI kernels (nki/mix_kernel.py) with a custom VJP.
    Falls back to the einsum when B does not tile."""
    import os
    import jax
    import jax.numpy as jnp
    B, T, E = g.shape
    U2 = ex.shape[-1]
    ncores = 2 if os.environ.get("NEURON_LOGICAL_NC_CONFIG", "1") == "2" else 1
    J = int(os.environ.get("RECSYS_MIX_J", "4"))
    if B % (128 * J * ncores) != 0:
        return jnp.einsum("bte,bev->btv", g, ex)
    if "fn" not in _MIX:
        import sys
        for _nd in (os.path.join(os.path.dirname(__file__), "..", "nki"), os.path.join(os.path.dirname(__file__), "..", "..", "nki")):
            if os.path.isdir(_nd):
                sys.path.insert(0, _nd)
                break
        from mix_kernel import mix_fwd, mix_bwd, mix_fwd2, mix_bwd2
        v2 = os.environ.get("RECSYS_MIX_V", "2") == "2"     # v2: one sample per partition, fused FMA chains

        def call(k, *args):
            return k[ncores](*args) if ncores > 1 else k(*args)

        @jax.custom_vjp
        def f(g2, ex2):
            if v2:
                return call(mix_fwd2, g2.astype(jnp.float32), ex2, T, E, ncores)
            return call(mix_fwd, g2, ex2, T, E, J, ncores)

        def f_fwd(g2, ex2):
            return f(g2, ex2), (g2, ex2)

        def f_bwd(res, dm):
            g2, ex2 = res
            if v2:
                dg, dex = call(mix_bwd2, dm.astype(ex2.dtype), g2.astype(jnp.float32), ex2, T, E, ncores)
            else:
                dg, dex = call(mix_bwd, dm.astype(ex2.dtype), g2, ex2, T, E, J, ncores)
            return dg.astype(g2.dtype), dex.astype(ex2.dtype)

        f.defvjp(f_fwd, f_bwd)
        _MIX["fn"] = f
    return _MIX["fn"](g.reshape(B, T * E), ex.reshape(B, E * U2)).reshape(B, T, U2)


class TowerFused(keras.Model):
    """Drop-in for Tower (same call signature) using FusedTower."""

    def __init__(self, cfg, spec, **kw):
        super().__init__(**kw)
        self.hot = [f["hotness"] for f in spec["categorical"]]
        self.core = FusedTower(cfg, spec)

    def call(self, rows, weights, dense, pooled_in=None):
        if isinstance(pooled_in, (list, tuple)):
            return self.core.call_parts(list(pooled_in) + [dense])
        if pooled_in is not None:
            x = ops.concatenate([pooled_in, dense], axis=-1)
        else:
            pooled, o = [], 0
            for h in self.hot:
                r, w = rows[:, o:o + h, :], weights[:, o:o + h]
                pooled.append(ops.einsum("bhd,bh->bd", r, w) if h > 1 else r[:, 0, :])
                o += h
            x = ops.concatenate(pooled + [dense], axis=-1)
        return self.core(x)


DEFAULT_CFG = {"emb_dim": 16, "bottom": [512, 256], "n_experts": 8, "expert": [256, 128], "moe": "soft", "top_k": 2,
               "tower": [64]}
