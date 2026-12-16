"""Convert a CSV recommender dataset into fixed-shape .npy arrays + a feature spec (spec.json).

The spec is the contract between data and model (src/recsys/). For your own dataset, write a small adapter that
emits the same files: <split>_dense.npy float32 [N, n_dense], <split>_cat.npy int32 [N, sum(hotness)],
<split>_label.npy float32 [N, n_tasks], plus spec.json.

Criteo_x1 (reczoo): label,I1..I13 (already normalised),C1..C26 (already global integer ids, one shared id space).

Usage: python prep_csv.py --src ~/data --dst ~/data/criteo_x1 [--max-rows N]
"""
import argparse
import json
import os
import time

import numpy as np
import pyarrow as pa
import pyarrow.csv as pcsv

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--splits", default="train,valid,test")
ap.add_argument("--label-cols", default="label")
ap.add_argument("--dense-prefix", default="I")
ap.add_argument("--cat-prefix", default="C")
ap.add_argument("--max-rows", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.dst, exist_ok=True)

spec = None
cat_max = None
for split in a.splits.split(","):
    t0 = time.time()
    path = os.path.join(a.src, f"{split}.csv")
    reader = pcsv.open_csv(path, read_options=pcsv.ReadOptions(block_size=1 << 26))
    names = reader.schema.names
    labels = a.label_cols.split(",")
    dense = [n for n in names if n.startswith(a.dense_prefix) and n[len(a.dense_prefix):].isdigit()]
    cats = [n for n in names if n.startswith(a.cat_prefix) and n[len(a.cat_prefix):].isdigit()]
    parts = {"dense": [], "cat": [], "label": []}
    n = 0
    for batch in reader:
        tb = pa.Table.from_batches([batch])
        parts["dense"].append(np.stack([tb[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in dense], 1))
        parts["cat"].append(np.stack([tb[c].to_numpy(zero_copy_only=False).astype(np.int64) for c in cats], 1))
        parts["label"].append(np.stack([tb[c].to_numpy(zero_copy_only=False).astype(np.float32) for c in labels], 1))
        n += tb.num_rows
        if a.max_rows and n >= a.max_rows:
            break
    out = {k: np.concatenate(v) for k, v in parts.items()}
    if a.max_rows:
        out = {k: v[:a.max_rows] for k, v in out.items()}
    assert out["cat"].min() >= 0 and out["cat"].max() < 2 ** 31
    m = out["cat"].max(0)
    cat_max = m if cat_max is None else np.maximum(cat_max, m)
    out["cat"] = out["cat"].astype(np.int32)
    out["dense"] = np.nan_to_num(out["dense"])
    for k, v in out.items():
        np.save(os.path.join(a.dst, f"{split}_{k}.npy"), v)
    print(f"{split}: {len(out['label'])} rows, dense {out['dense'].shape}, cat {out['cat'].shape}, "
          f"pos rate {out['label'].mean(0)}, {time.time() - t0:.0f}s", flush=True)
    spec = {"dense": dense, "labels": labels}
    cat_names = cats

# Criteo_x1 ids are global (each field occupies its own range of one shared id space).
spec["id_space"] = "global"
spec["total_vocab"] = int(cat_max.max()) + 1
spec["categorical"] = [{"name": c, "hotness": 1, "max_id": int(mx)} for c, mx in zip(cat_names, cat_max)]
spec["n_dense"] = len(spec["dense"])
spec["n_tasks"] = len(spec["labels"])
json.dump(spec, open(os.path.join(a.dst, "spec.json"), "w"), indent=1)
print("spec:", {k: v for k, v in spec.items() if k != "categorical"})
