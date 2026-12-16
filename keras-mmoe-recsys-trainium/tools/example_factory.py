"""Example factory for tools/check_model.py: a typical 'as-written' Keras recommender with the usual problems
(top_k MoE routing, int64 ids, a Hashing layer). Copy this file and point build_model/sample_batch at your model."""
import keras
import numpy as np
from keras import layers, ops

VOCABS = [100_000, 50_000, 10_000]


class Rec(keras.Model):
    def __init__(self, use_hashing=False):
        super().__init__()
        self.use_hashing = use_hashing
        self.hash = layers.Hashing(num_bins=10_000) if use_hashing else None
        self.embs = [layers.Embedding(v, 16) for v in VOCABS]
        self.bottom = layers.Dense(128, activation="relu")
        self.experts = [layers.Dense(64, activation="relu") for _ in range(4)]
        self.router = layers.Dense(4)
        self.head = layers.Dense(1)

    def call(self, x):
        e = [emb(x[f"c{i}"]) for i, emb in enumerate(self.embs)]
        h = self.bottom(ops.concatenate(e + [x["dense"]], -1))
        ex = ops.stack([f(h) for f in self.experts], 1)
        v, idx = ops.top_k(self.router(h), 2)
        w = ops.einsum("bk,bke->be", ops.softmax(v), ops.one_hot(idx, 4))
        return self.head(ops.einsum("be,bed->bd", w, ex))


def build_model():
    m = Rec()
    m(sample_batch(8)[0])
    return m


def sample_batch(b):
    rng = np.random.default_rng(0)
    x = {f"c{i}": rng.integers(0, v, b).astype("int64") for i, v in enumerate(VOCABS)}
    x["dense"] = rng.standard_normal((b, 8)).astype("float32")
    return x, (rng.random((b, 1)) > 0.7).astype("float32")
