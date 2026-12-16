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
    ls = []
    for j, u in enumerate(units):
        ls.append(layers.Dense(u, activation=(last_act if j == len(units) - 1 else "relu"), name=f"{name}_{j}"))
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

    def call(self, rows, weights, dense):
        # pool multi-hot fields: weighted sum over each field's slots (einsum, no reduce-mean)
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


DEFAULT_CFG = {"emb_dim": 16, "bottom": [512, 256], "n_experts": 8, "expert": [256, 128], "moe": "soft", "top_k": 2,
               "tower": [64]}
