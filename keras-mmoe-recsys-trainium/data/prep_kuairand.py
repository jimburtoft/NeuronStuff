"""KuaiRand-1K -> fixed-shape arrays + spec.json for recsys/ (multi-task MMoE example).

Source: HF dataset RuihaoZhang/KuaiRand-1k (ids already mapped to dense ints; 0 = missing/pad).
  standard_interactions.csv  user_id,video_id,time_ms,is_click,is_like,is_follow,is_comment,is_forward,long_view
  user_features_mapped.csv   user_id + 25 categorical user fields
  item_features_mapped.csv   video_id,music_id,author_id,video_duration,tag("a,b,.."),upload_type,music_type,video_type

Per interaction: 26 user fields + 7 single item fields + tag (multi-hot, 5 slots, pad 0) + hour-of-day (categorical)
= 35 fields / 39 id slots; 2 dense (hour, weekday, scaled); 3 tasks: is_click, long_view, is_like.
Split by time: last 10% of interactions (by time_ms) -> test, previous 10% -> valid.
Usage: python prep_kuairand.py --src DIR_WITH_CSVS --dst OUT
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--src", required=True)
ap.add_argument("--dst", required=True)
ap.add_argument("--tag-slots", type=int, default=5)
ap.add_argument("--tasks", default="is_click,long_view,is_like")
a = ap.parse_args()
os.makedirs(a.dst, exist_ok=True)
t0 = time.time()

inter = pd.read_csv(os.path.join(a.src, "standard_interactions.csv"))
users = pd.read_csv(os.path.join(a.src, "user_features_mapped.csv"))
items = pd.read_csv(os.path.join(a.src, "item_features_mapped.csv"), dtype={"tag": str})
print(f"read: {len(inter)} interactions, {len(users)} users, {len(items)} items, {time.time() - t0:.0f}s", flush=True)

# tag -> fixed [n_items, slots] int32, 0 = pad (mapped ids start at 1)
tags = np.zeros((len(items), a.tag_slots), np.int32)
for i, s in enumerate(items["tag"].fillna("").values):
    if s:
        v = [int(x) for x in s.split(",")[:a.tag_slots]]
        tags[i, :len(v)] = v
item_idx = pd.Series(np.arange(len(items)), index=items["video_id"].values)
user_idx = pd.Series(np.arange(len(users)), index=users["user_id"].values)

inter = inter.sort_values("time_ms", kind="stable").reset_index(drop=True)
ii = item_idx.reindex(inter["video_id"].values).values
ui = user_idx.reindex(inter["user_id"].values).values
ok = ~(np.isnan(ii) | np.isnan(ui))
inter, ii, ui = inter[ok].reset_index(drop=True), ii[ok].astype(np.int64), ui[ok].astype(np.int64)
print(f"joined: {len(inter)} rows kept ({(~ok).sum()} dropped), {time.time() - t0:.0f}s", flush=True)

ucols = list(users.columns)                                   # includes user_id
icols = ["video_id", "music_id", "author_id", "video_duration", "upload_type", "music_type", "video_type"]
U = users[ucols].values.astype(np.int64)[ui]
I = items[icols].values.astype(np.int64)[ii]
# ids in the mapped files start at 0 for video/user ids; shift every single-slot field by +1 so 0 is free for "missing"
U = U + 1
I = I + 1
T = tags[ii]                                                  # already 0-pad, >=1 real
ts = pd.to_datetime(inter["time_ms"].values, unit="ms", utc=True).tz_convert("Asia/Shanghai")
hour = ts.hour.values.astype(np.int64)
cat = np.concatenate([U, I, (hour + 1)[:, None], T], 1).astype(np.int64)
dense = np.stack([hour / 23.0, ts.weekday.values / 6.0], 1).astype(np.float32)
tasks = a.tasks.split(",")
label = inter[tasks].values.astype(np.float32)

names = ucols + icols + ["hour"] + ["tag"]
hot = [1] * (len(ucols) + len(icols) + 1) + [a.tag_slots]
maxid = [int(cat[:, j].max()) for j in range(cat.shape[1] - a.tag_slots)] + [int(T.max())]
assert max(maxid) < 2 ** 31
n = len(label)
cut_v, cut_t = int(n * 0.8), int(n * 0.9)
for split, sl in [("train", slice(0, cut_v)), ("valid", slice(cut_v, cut_t)), ("test", slice(cut_t, n))]:
    np.save(os.path.join(a.dst, f"{split}_cat.npy"), cat[sl].astype(np.int32))
    np.save(os.path.join(a.dst, f"{split}_dense.npy"), dense[sl])
    np.save(os.path.join(a.dst, f"{split}_label.npy"), label[sl])
    print(f"{split}: {sl.stop - sl.start} rows, pos rates {label[sl].mean(0).round(4).tolist()}", flush=True)

spec = {"dense": ["hour", "weekday"], "labels": tasks, "id_space": "per_field", "n_dense": 2, "n_tasks": len(tasks),
        "pad_id": 0,
        "categorical": [{"name": nm, "hotness": h, "max_id": m} for nm, h, m in zip(names, hot, maxid)]}
json.dump(spec, open(os.path.join(a.dst, "spec.json"), "w"), indent=1)
total_rows = sum(m + 1 for m in maxid)
print(f"spec: {len(names)} fields, {sum(hot)} slots, total rows {total_rows:,} "
      f"(table MB @dim12 {total_rows * 12 * 4 / 1e6:.0f}, @dim16 {total_rows * 16 * 4 / 1e6:.0f}); {time.time() - t0:.0f}s")
