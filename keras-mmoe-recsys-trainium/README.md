# Training a Keras multi-task MoE recommender on Trainium2 (no NxD, JAX backend)

This walkthrough trains a small multi-task Mixture-of-Experts recommender (MMoE) end to end on AWS Trainium2. The
model is written in Keras 3 and runs on the JAX backend. The guide covers:
- how to move a TensorFlow/Keras recommender onto Trainium;
- a trainer with a fast sparse-embedding update path;
- a checker that finds Trainium blockers in your own Keras model before you rent hardware.

It uses only public software: the Neuron SDK 2.34 DLAMI (`jax 0.11.2` + `jax_neuronx`) plus Keras 3 and optax from
pip. No NxD.

There are two paths:
- **Basic** (`run_kuairand.sh`): plain Keras layers and XLA only, no custom kernels. Start here; it is the easiest to
  adapt to your own model.
- **Fast** (`run_kuairand_fast.sh`): the same model and data, with custom [NKI](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/nki/)
  embedding kernels, a sharded embedding table and a C input pipeline. It runs **about 9.9M samples/s on one
  Trainium2 device**, 16x the basic 4-core number. See [The fast path](#the-fast-path-nki-kernels-99m-samplessdevice).

## The model and data
- **Data:** [KuaiRand-1K](https://huggingface.co/datasets/RuihaoZhang/KuaiRand-1k). It holds 11.7M interactions from a
  short-video feed, split by time into 9.37M train, 1.17M valid and 1.17M test.
- **Features:**
  - 26 user fields;
  - 7 item fields (video, author, music and others, up to 4.4M ids);
  - a multi-hot `tag` field (5 slots);
  - hour of day.
  That makes 35 categorical fields, 39 id slots and 8.4M embedding rows.
- **Tasks:** 3, all binary: `is_click`, `long_view`, `is_like`.
- **Model:** MMoE with 8 experts.
  - Bottom MLP 512-256, experts 256-128, one 64-unit tower per task.
  - Embedding dim 12.
  - **408 MB fp32** (403 MB embeddings, 1.2M dense params).

The same code also trains [Criteo_x1](https://huggingface.co/datasets/reczoo/Criteo_x1) (single task, 26 fields,
2.1M ids) via `data/prep_csv.py`; results are below.

## 1. Launch
- **Instance:** `trn2.3xlarge`, which has 1 Trainium2 device with 4 NeuronCores at the default LNC=2.
- **AMI:** *Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0*, multi-framework. The JAX-only 2.34 DLAMI also works.
- **Disk:** 100 GB is plenty for KuaiRand; Criteo needs about 60 GB more.

## 2. Run (one command)
```bash
git clone https://github.com/jimburtoft/NeuronStuff.git && cd NeuronStuff/keras-mmoe-recsys-trainium
./run_kuairand.sh
```
This does four things:
1. activates `/opt/aws_neuronx_venv_jax_0_11_2`;
2. installs Keras 3, optax, pandas and pyarrow;
3. downloads and prepares KuaiRand (about 600 MB of CSV, under a minute);
4. trains one epoch on one NeuronCore, evaluating every 1,000 steps and at the end.

Everything is logged as JSON lines to `runs/kuairand_1core/log.jsonl`.

All four cores, data parallel (global batch 16,384):
```bash
./run_kuairand.sh --out runs/kuairand_4core --batch 16384 --dp 4 --emb-lr 0.1 --eval-every 250
```

Reference run on CPU with identical math, useful as an accuracy baseline on any machine:
```bash
python recsys/train.py --data ~/data/kuairand1k --out runs/cpu --batch 4096 --emb-dim 12 --pad-id 0 --epochs 1 --platform cpu
```

## What to expect (measured on trn2.3xlarge, SDK 2.34)

### Basic path (2026-12-16)
Each row is one epoch. AUC is on the full validation split, compared against the same code on CPU with the same seed
and data order.

| Run | NeuronCores | `is_click` AUC | `long_view` AUC | `is_like` AUC | Train throughput |
|---|---|---|---|---|---|
| KuaiRand MMoE, batch 4,096 | 1 | 0.7339 (CPU 0.7340) | 0.7564 (CPU 0.7564) | 0.9173 (CPU 0.9170) | 23.3 ms/step, **176k samples/s** |
| KuaiRand MMoE, batch 16,384 | 4 | 0.7326 (CPU 0.7323) | 0.7553 (CPU 0.7549) | 0.9104 (CPU 0.9112) | 27.4 ms/step, **598k samples/s** |

### Fast path, batch sweep (2026-12-29, emb 16, one full device = 4 cores)
Production data order: the batch order is reshuffled every epoch. Throughput is the median of the logged
training intervals after step 100.

| Global batch | ms/step | **samples/s** | `is_click` | `long_view` | `is_like` |
|---|---|---|---|---|---|
| 24,576 | 4.48 | 5,490,881 | 0.7347 | 0.7568 | 0.9140 |
| 49,152 | 6.57 | 7,478,710 | 0.7358 | 0.7579 | 0.9156 |
| **98,304** | **11.24** | **8,742,061** | 0.7365 | 0.7584 | 0.9199 |
| 196,608 | 23.07 | 8,521,792 | 0.7369 | 0.7590 | 0.9209 |
| 393,216 | 49.18 | 7,996,039 | 0.7372 | 0.7592 | 0.9236 |

Throughput peaks at batch 98,304 and declines after it. These rows were measured before the segment-sum chunk
default changed (`RECSYS_SEG_MB`, see below); with the current default the 98,304 step is **10.98-11.10 ms,
8.86-8.95M samples/s** over repeated runs, and the AUC is unchanged.

Note that the unique-row cap (`--up-cap`) has to grow
with the batch: above 98,304 the default 262,144 overflows every step, which silently drops rows. The runs above
196,608 use `--up-cap 524288` and `1048576`. Watch the `up_overflow_steps` field in the `done` log record -- a
non-zero value means the throughput number is not trustworthy.

| Run | NeuronCores | AUC (Trainium / CPU) | Train throughput |
|---|---|---|---|
| Criteo_x1, emb 16 (138 MB), batch 4,096 | 1 | 0.79370 / 0.79375 | 15.0 ms/step, **273k samples/s** |
| Criteo_x1, emb 16, batch 16,384 | 4 | 0.79031 / 0.79028 | 18.7 ms/step, **874k samples/s** |
| Criteo_x1, emb 32 (275 MB), batch 4,096 | 1 | 0.79559 / 0.79552 | 18.9 ms/step, 217k samples/s |

Criteo AUC is measured on the first 1M validation rows.

### Fast path on Criteo_x1 (2026-12-29, emb 16, one full device)
Run it with `./run_criteo_fast.sh` (downloads and prepares Criteo on first use).

The same fast path on a differently shaped model: one task instead of three, 26 single-hot fields instead of 39
slots with multi-hot, and no field small enough for the dense small-table kernel.

| Global batch | ms/step | **samples/s** | AUC |
|---|---|---|---|
| 49,152 | 7.84 | 6,270,674 | 0.77804 |
| **98,304** | **14.45** | **6,802,279** | 0.77968 |
| 196,608 | 29.05 | 6,768,722 | - |

Those rows were taken with six input workers. With the pipeline sized for Criteo's field count (see below) the
98,304 step is **12.99 ms, 7,567,667 samples/s**, and the device-bound figure -- the same step with the input
pipeline taken out of the picture -- is **11.55 ms, 8,511,169 samples/s**.

That is **7.8x** the basic path's 4-core Criteo figure, against **14.6x** on KuaiRand. The smaller multiple is
expected and tells you where the speedups come from:
- Criteo's starting point was already better (874k vs 598k samples/s): single-hot fields need no pooling, so
  there was less overhead to remove.
- The dense small-table kernel contributes nothing here, because no Criteo field has a small enough vocabulary.
  On KuaiRand it covers 32 of 35 fields.

Per-lever check at batch 98,304 on Criteo: removing `--head-mode fma5` costs 27 %, removing `--tower fused`
costs 14 %, and `--adam-flat` is neutral (+1 % without it). The tower levers matter *more* on a single-task
model, where the tower is a larger share of the step. Treat `--adam-flat` as a per-model choice, not a default
win.

**Where the remaining Criteo time goes.** Removing one stage at a time from the 14.4 ms step: the row update
costs 0.13 ms, the whole backward other than the segment-sum is essentially free, the scatter 0.71 ms, and the
**segment-sum 2.46 ms (17 %)**. The indirect gather -- which looks like the expensive part, since it carries
all 26 fields -- costs almost nothing.

The reason is structural. The segment-sum's work scales with the number of sorted positions it reduces, which
is (batch x sparse slots) / cores. KuaiRand sends only 3 slots down that path, because the dense small-table
kernel absorbs 32 of its 35 fields; Criteo sends all 26, because every Criteo vocabulary is far too large for
that kernel. That is **8.7x more segment-sum work per step** (638,976 sorted positions per core vs 73,728),
and it is most of why a single-hot, large-vocabulary model does not reach the same throughput. If your model
looks like Criteo, expect the segment-sum to be your largest single cost.

`RECSYS_SEG_MB` tunes it: the scan processes `128 x MB` sorted positions per chunk, so a larger `MB` means
fewer and larger gather descriptors. The default is 32, measured on Criteo against 8 (16.29 ms), 16 (14.50),
48 (14.28) and 64 (14.51); 96 and above fail outright with *"exceeding the maximum allowed execution time
limit"*, so 32 is a real optimum rather than the end of a ramp. On KuaiRand 16 and 32 are equivalent.

Profiling the kernel on its own shows why `MB` is the knob that matters: of 249 us at `MB=32`, **GpSimd
accounts for 196 us** -- that is descriptor generation for the batched gathers, not arithmetic (the vector
engine uses 110 us). The cost is indexing and moving rows, so the useful lever is fewer, larger descriptors
per position.

One thing that does *not* work: skipping positions that are alone in their segment. It sounds appealing, but
the duplication profile rules it out. Per core on a 98,304 batch, Criteo has 551,258 positions over 37,468
unique rows (**14.7 positions per row**), and only **4 %** of positions are the only member of their segment --
the hottest single row appears over 48,000 times in one batch, and the top 1 % of segments hold 70 % of all
positions. A singleton fast path would still scan 96 % of the work. KuaiRand is the opposite (1.24 positions
per row, about 80 % singletons), which is the other half of why the same kernel costs 0.1 ms there and 2.5 ms
here. Measure your own ratio before assuming either shape.

Note also that the host cannot pre-sum the duplicates: it knows which rows are unique and how often they
occur, but the per-position gradient only exists on the device. A related idea -- one unsegmented prefix sum
and then `prefix[end] - prefix[start-1]` per segment -- is implementable but a bad trade here twice over: it
moves work off the vector engine (idle) onto the gather path (the bottleneck), and subtracting two large
prefixes to recover a small difference loses accuracy. At 551k positions an fp32 running prefix reaches about
9.1 while a typical segment sums to 0.038, leaving roughly 0.2 % error against the segmented scan's 1e-7.

### Size the input pipeline to the field shape
`--workers` needs to match how much deduplication work the model creates, and the right value is **not** the
same across models:

| | best `--workers` | ms/step | loader wait at 6 workers |
|---|---|---|---|
| KuaiRand (3 sparse slots) | 6 | 9.82 | 0.21 ms |
| Criteo (26 single-hot slots) | 8-10 | 12.99 | **9.0 ms** |

Criteo asks the host to deduplicate 26 fields per global batch against KuaiRand's 3, so six producer threads
cannot keep up and the device idles 9 ms per step waiting for input. Raising it to 10 removes the wait
entirely (0.3 ms) and takes the step from 13.54 to 12.99 ms. Twelve is slightly worse -- the host has 12 vCPUs.
**Check `loader_wait_ms` in the `host` log record before tuning anything on the device:** a large value means
you are measuring your input pipeline, not the accelerator.

- **Throughput** is steady state: the median of the logged training intervals. Use the `samples_per_s` field of the
  `train` events. The `done` event's whole-run average also counts the one-time graph compilation and the evaluation
  passes.
- **Correctness:** 4-core data parallel matches 1 core. On the same global batch the loss agrees to 1.5e-5 on device.
- **Compiled graphs** are cached per process. A restart compiles again.

## The fast path (NKI kernels, 9.9M samples/s/device)
```bash
./run_kuairand_fast.sh          # 3 epochs, all 4 NeuronCores, global batch 98,304
```
Measured on trn2.3xlarge, SDK 2.34, 2026-12-22. Embedding dim 16, bf16 tower compute, KuaiRand-1K, full validation
split:

| Run | Step | Throughput (steady state) | `is_click` AUC | `long_view` AUC | `is_like` AUC |
|---|---|---|---|---|---|
| Fast path, 3 epochs, 3 seeds | 9.9 ms | **9.9M samples/s** | 0.7306-0.7315 | 0.7532-0.7546 | 0.899-0.906 |
| Same, global batch 131,072 | 14.9 ms | 8.8M samples/s | 0.7290 | 0.7516 | 0.886 |

AUC here is after 3 epochs, so it is not directly comparable with the 1-epoch table above.

What is different from the basic path (flags in parentheses):
1. **Sharded embedding table** (`--table sharded`). Each NeuronCore owns the rows whose id % 4 equals its index. A
   step gathers only the batch's unique rows from their owners (all-gather), and each owner updates its own rows.
2. **Host dedup in C** (`--dedup host2 --own-acc`, `recsys/_native/prep_fast.c`, compiled on first use with `cc`).
   One pass over each batch builds the unique ids grouped by owner and the sorted segment plans. It runs in
   background threads, which also issue the transfers to the device (`--worker-put`).
3. **NKI kernels** (`nki/`):
   - `emb_fwd.py`: gather + weighted-sum pooling for the large fields, split across both physical cores of each
     NeuronCore. Each indirect-DMA gather covers 16 x 128 samples, which keeps the descriptor overhead per row low.
   - `small_pool.py`: the 32 small-vocabulary fields (vocab <= 1,024; `--small-dense 1024`) are pooled with one-hot
     matrix multiplies on the TensorEngine, forward and backward, instead of gathers and scatters.
   - `segsum_scan.py`: the gradient segment-sum, as a sorted scan with no indirect scatter (`--segsum scan`). With
     the sharded table, every core's row gradients are all-gathered and each owner sums only its own rows.
4. **Tower layout** (`--tower fused --head-mode fma5 --tower-dtype bfloat16`). The same MMoE math, written to avoid
   patterns that are slow on Trainium:
   - no `concatenate` before the first Dense; it is applied as a sum of matmuls on slices of its weight;
   - the expert outputs are `unstack`ed into a list, so the backward needs no pad + add;
   - the gate mixture is broadcast multiply-adds and per-task 2-D matmuls instead of batch-dim einsums with an
     8-wide contraction.
5. **Row-wise Adagrad** as before, with each owned row stored next to its accumulator, so one gather and one scatter
   update both. Adam on the flattened dense weights (`--adam-flat`).
6. **Per-epoch reshuffle with streaming input preparation** (the default, as in production). The next epoch's
   order is computed in the background. `--device-resident` is a benchmark mode only: it reuses one shuffle for
   every epoch and keeps those batches in device memory (9.4 ms/step).
7. The trainer sets `NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION=0`, so the runtime's completion threads do
   not busy-poll. This frees host cores for input preparation with no change in device time.

Batch size: 98,304 gave the best throughput *and* the best AUC on this data (it gives more update steps per epoch
than 131,072 at the same learning rate). Above 131,072 the per-sample speed drops. Below 98,304 the step is fast
enough that the host input pipeline (12 vCPUs on this instance) becomes the limit.

Constraints of the fast path:
- trn2 with LNC=2 and `--dp 4` (one Trainium2 device). Tested at embedding dim 16.
- Rows are sharded, so tables can be ~4x larger than in the basic path.
- Changing the model beyond `--cfg` sizes means editing `TowerFused` in `recsys/model.py`, which uses JAX-only
  pieces (`jax.custom_vjp`, `shard_map`). The basic `Tower` stays backend-agnostic Keras.

## PyTorch path (torch-neuronx)
```bash
./run_kuairand_torch.sh          # same model, data and NKI kernels; PyTorch Native on 4 NeuronCores (torchrun)
```
`recsys/train_torch.py` trains the same spec-driven model with PyTorch Native (`torch.compile(backend="neuron")`,
SDK 2.34 `torch_neuronx` venv). It uses the same data pipeline, shuffling, optimizers (row-wise Adagrad + Adam)
and AUC evaluation as the JAX trainer. Measured on trn2.3xlarge, SDK 2.34, 2026-12-22, KuaiRand-1K, global batch
98,304, embedding dim 16:

| Run | Step | Throughput (steady state) | `is_click` AUC | `long_view` AUC | `is_like` AUC |
|---|---|---|---|---|---|
| PyTorch path, 3 epochs | 12.7 ms | **7.8M samples/s** | 0.7311 | 0.7538 | 0.907 |

How it is built:
- **One compiled graph per step.** The whole training step is one `torch.compile` region: gather,
  `torch.autograd.grad`, functional collectives (`torch.distributed._functional_collectives`), Adam and the
  embedding update.
- **The same NKI kernels as the JAX fast path**, registered with `torch_neuronx.nki_op` and wrapped in
  `torch.autograd.Function`s (`emb_fwd`, `small_pool` fwd/bwd, `segsum_scan`).
- **Row-sharded joint [table | Adagrad accumulator]:**
  - every rank owns the rows with `id % 4 == rank`;
  - the batch's unique rows are `all_gather`ed;
  - the per-slot gradients are `all_gather`ed and segment-summed by their owner.
- **A plain torch tower** with Keras-style glorot initialization, so accuracy matches the Keras model. The first
  layer is split into one weight per input part (no concat). The gate mixture is broadcast multiply-adds over a list
  of expert outputs.
- **A C host input pipeline** (`recsys/_native/prep_fast.c`). Rank 0 deduplicates each global batch once, for
  all ranks, and hands each rank its slice through a shared-memory ring. Batches are reshuffled every epoch.
- **4 training steps per compiled call** (`RECSYS_T_KSTEP=4`), which amortizes Python dispatch.
- **Only the tensors the device step reads are transferred.** The host preparation also produces a batch-unique
  id list used to build the owner plan; it is never read on the device when the table is sharded. Not sending it
  (and not copying it through the shared-memory ring) removed 2.1 MB per step per rank: 13.6 to 12.9 ms.
  The owner-row index list is also sent as int32 rather than int64, since the indices are well under 2^31.
  Together these put the step within about 1.2 ms of its device-bound floor, which is the host-to-device
  transfer of the remaining 18 MB per step.
- **The experts stay a list of `[B, U2]` tensors rather than one stacked `[B, E, U2]`.** Stacking puts the
  expert axis between the batch axis and the contraction axis, so every consumer of that tensor has to be
  laid out again on device; mixing with two-dimensional broadcast multiply-adds avoids it. This removed about
  a quarter of the compiled graph's size.
- AUC matches the JAX path (JAX in the same run: 0.7314 / 0.7539 / 0.900).
- The remaining gap to the JAX path (12.8 vs 9.9 ms) is host-side: torch-neuronx's Python dispatch of the step's
  4 kernels plus input preparation on a 12-vCPU host. Device time is about 10 ms on both.
- `NEURON_RT_XU_WORKER_ENABLE_LOW_LATENCY_COMPLETION=0` (set by the trainer) stops the runtime's completion threads
  from busy-polling host cores.
- **The tower in explicit bf16** (weights and inputs cast per Linear, fp32 gate softmax) instead of autocast. Its
  relu uses a backward based on the saved output: the stock relu backward spent about 1 ms per step on mask casts.

Gotchas found on the PyTorch path:
- Write the BCE explicitly (`clamp_min(x,0) - x*y + log1p(exp(-|x|)))`). The compiled
  `F.binary_cross_entropy_with_logits` loses accuracy above |logit| ~50.
- Feeding a `torch.cat` of many pieces into a Linear compiled to a very slow layout conversion (about 8 ms at 24k
  rows per core). Applying the Linear as a sum over weight slices avoids it.
- A 1-D flat parameter buffer makes `torch.optim.Adam` slow (one element per partition). Shape it `[128, N/128]`.
- Under `torchrun`, keep all ranks alive (`dist.barrier()`) until rank 0 has finished compiling its eval graph:
  the compile service is shared between ranks.
- An NKI indirect-DMA gather of more than about 48 rows per partition fails at runtime (sequencer error), although
  the simulator accepts it. `nki/emb_fwd.py` splits larger gathers.

## How it works (and why it is built this way)
The first version kept each Keras `Embedding` table and trained it with Adam, as a TensorFlow model usually does. That
spent **92 % of every step** updating embedding tables: 128 of 139 ms on a 297 MB model. Two things on Trainium cause
this:
- the backward of an embedding lookup is a scatter-add with many repeated ids, which is about 12x slower than the same
  scatter with unique ids;
- a dense optimizer touches every row of every table, every step.

`recsys/train.py` therefore owns the embeddings and does three things differently:
1. **One fused table.** Every field's rows live in one `[total_rows, dim]` table, addressed by global ids, so each step
   has one lookup and one update instead of one per field.
2. **Deduplicate on the host.** For each batch, the input pipeline runs `np.unique` over the ids and builds a sort
   permutation and segment bounds. This runs in background threads and overlaps the device step. On the device,
   per-row gradients are reduced with a sorted cumulative sum and two gathers, then applied with a *unique-index*
   scatter. This cut the embedding backward from 50 ms to 8.7 ms on 221k lookups.
3. **Row-wise Adagrad** for the embeddings, updating only the rows in the batch, the way production recommenders train
   sparse tables. Adam is used for the dense tower.

Data parallelism uses `jax.shard_map`:
- the tables, optimizer state and tower are replicated on every core;
- each core takes a slice of the batch;
- the dense gradients and the reduced embedding-row gradients are `psum`'d;
- every core applies the identical update.

Weights plus Adagrad state must fit in one core's HBM: about 20 GB, roughly 2.5B fp32 embedding parameters. Larger
tables need row sharding, which is not included.

`recsys/model.py` (`Tower`) is everything after the embedding lookup: pooling, bottom MLP, experts, gates and towers.
It is plain Keras 3 with `keras.ops`, so the same class runs on the JAX, TensorFlow and torch backends.

## Moving your own Keras / TensorFlow recommender
### Step 1: check the model on any CPU machine
`tools/check_model.py` does the following on any CPU machine, with no Trainium needed:
1. imports your model;
2. lowers a full training step (forward, backward and Adam) to StableHLO;
3. scans the graph for operations Trainium rejects;
4. compiles it for trn2 with `neuronx-cc` if you pass `--compile`.

For each problem it prints the fix. Copy `tools/example_factory.py`, point `build_model()` and `sample_batch()` at your
model, then:
```bash
pip install "jax[cpu]==0.11.2" keras optax neuronx-cc==2.29.* --extra-index-url https://pip.repos.neuron.amazonaws.com
KERAS_BACKEND=jax python tools/check_model.py --factory my_factory.py --compile
# TF-only model: same, under a TensorFlow venv with jax[cpu] installed alongside
python tools/check_model.py --tf --factory my_factory.py --compile
```

The example factory is a typical as-written model. On it the checker reports:
- a `BLOCK` on `ops.top_k` in the MoE router. The compile fails with `NCC_EVRF001` under JAX and with `NCC_EVRF029`
  (sort) under TensorFlow.
- a warning for each int64 id input.

On the same model with the fixes applied it reports 0 blockers and the compile passes.

### Step 2: the usual changes
| In your TF stack | On Trainium |
|---|---|
| `tf.keras` (Keras 2) | Port to Keras 3 with `keras.ops`. Layers and models mostly carry over. |
| `StringLookup`, `Hashing`, feature columns, `tf.lookup` tables | Move them to the input pipeline (`tf.data` or numpy) and feed int32 ids. String and hash ops cannot run on the device. |
| `RaggedTensor` / `SparseTensor` / `embedding_lookup_sparse` | Pad each field to a fixed number of slots, mark empty slots with a pad id (`--pad-id`), and pool with a weighted sum. Shapes must be static. |
| `top_k` / `argsort` in MoE routing | Use `recsys/model.py:topk_mask`. It is sort-free and exact (identical to `top_k`, ties broken by lower index). |
| int64 ids | Use int32. Out-of-range ids must be clipped; the trainer does this per field. |
| Dense Adam/FTRL on big tables | Use a row-wise optimizer on the touched rows (`train.py`). |
| `tf.distribute` | Use `--dp N` (`shard_map` + `psum`). |
| SavedModel | Use `--save`, which writes the fused table, Adagrad state and tower weights as `.npz`. |

### Step 3: write a data adapter
Write an adapter that emits `<split>_cat.npy` (int32), `<split>_dense.npy` (float32), `<split>_label.npy` (float32,
one column per task) and `spec.json`. `data/prep_kuairand.py` is a worked example. It joins the user, item and
interaction tables, builds a multi-hot field, splits by time and sets up 3 tasks. `data/prep_csv.py` handles a flat
CSV.

### Step 4: port the layers
Move your layers that come after the embedding into `Tower`, or pass `--cfg` to resize it. For example:
`--cfg '{"bottom":[1024,512],"n_experts":16,"expert":[512,256],"tower":[128]}'`. Use `--moe topk` for sparse expert
routing.

## Gotchas found along the way
- **Do not donate a buffer that receives a scatter-add** (`jax.jit(..., donate_argnums=...)`). On Neuron the result
  comes back as zeros plus the updates, so the table is silently wiped. `train.py` leaves the table and the optimizer
  state undonated.
- **`neuronx-cc` cannot read the HLO proto TensorFlow writes** (64-bit instruction ids). Convert it to StableHLO first;
  `check_model.py --tf` does this.
- **JAX 0.11 writes Shardy `sdy.*` sharding attributes** into lowered text, which the `neuronx-cc` command line cannot
  parse (`NCC_EMOD021`). For single-device graphs they can be dropped; `check_model.py` does this. This does not affect
  normal training through `jax_neuronx`.
- **PyTorch Native users:** under `torch.compile(backend="neuron")`, `F.binary_cross_entropy_with_logits` loses accuracy
  above |logit| of about 50 and returns `inf` above 100. Use `x.clamp_min(0) - x*y + log1p(exp(-|x|))`. The JAX path
  in this walkthrough uses optax's stable BCE and is not affected.
- **The `jax` DLAMI venv has no `pyarrow`;** `requirements.txt` installs it (`prep_csv.py` needs it).

## Files
| File | What it is |
|---|---|
| `run_kuairand.sh` | One-shot: install, download, prepare, train, evaluate (basic path) |
| `run_kuairand_fast.sh` | The same, with the fast path (4 cores, NKI kernels, 3 epochs) |
| `run_kuairand_torch.sh` | The PyTorch path (torch-neuronx, 4 NeuronCores via torchrun, NKI kernels via `nki_op`) |
| `run_criteo_fast.sh` | The fast path on Criteo_x1 (single task, 26 large-vocabulary single-hot fields) |
| `recsys/train_torch.py` | PyTorch trainer: same data / model / optimizers / eval as `train.py`; flags not used by the run script are experimental |
| `nki/` | NKI kernels for the fast path (`emb_fwd`, `small_pool`, `segsum_scan`; others are experimental options) |
| `recsys/_native/` | C host prep for the fast path, compiled on first use |
| `recsys/model.py` | Spec-driven Keras 3 `Tower` (any number of fields, slots and tasks; soft MMoE or top-k MoE), `topk_mask`, and the fast-path `TowerFused` |
| `recsys/train.py` | JAX trainer: fused table, host dedup prefetch, row-wise Adagrad + Adam, `--dp` data parallel, AUC/logloss eval, `--platform cpu` reference mode, and the fast-path options. Flags not used by the two run scripts are experimental. |
| `data/prep_kuairand.py` | KuaiRand-1K -> arrays + `spec.json` (multi-table join, multi-hot, time split, 3 tasks) |
| `data/prep_csv.py` | Flat CSV (Criteo layout) -> arrays + `spec.json` |
| `tools/check_model.py` | Trainium readiness checker for your Keras/TF model (JAX or `--tf` route, optional trn2 compile) |
| `tools/example_factory.py` | Example input for the checker: a typical as-written model with the usual problems |
