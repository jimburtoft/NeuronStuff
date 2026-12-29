# Running Mistral-7B-Instruct-v0.3 on Trainium2 with vLLM + vllm-neuron (Neuron SDK 2.34)

Serve [`mistralai/Mistral-7B-Instruct-v0.3`](https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3) on one
`trn2.3xlarge` with vLLM, on the public **Neuron SDK 2.34 DLAMI**
(`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`). No NxD Inference.

Mistral-7B-v0.3 is a contrib model in vllm-neuron 0.32 (`contrib/models/mistral`). This guide installs one public
branch of vllm-neuron that adds four opt-in serving optimizations on top of the 0.32.0.1.3.0 release the DLAMI
ships:

| Branch | What it adds to vllm-neuron 0.32.0.1.3.0 |
|---|---|
| [`jimburtoft/vllm-neuron@mistral-trn2-0.32`](https://github.com/jimburtoft/vllm-neuron/tree/mistral-trn2-0.32) | **Packed prefill**: several short prompts share one prefill step. **Real-peak KV admission**: the scheduler admits requests by their real KV size, not `--max-model-len`. In the Mistral contrib: **fused decode RMSNorms** and an **FP8 MLP** quantized at load from the BF16 checkpoint. |

Every optimization is off by default and turned on with an environment variable (step 4). With none set, the
branch behaves like the released plugin.

The two scheduler features (packed prefill and real-peak admission) are submitted to the plugin and the two model
features are in the open contrib pull request
[vllm-project/vllm-neuron#289](https://github.com/vllm-project/vllm-neuron/pull/289). This page will move to the
released plugin once they ship.

Measured on one Trainium2 device (TP=4), with the step-4 server (10k context):

| Workload | Stock contrib model | All four optimizations |
|---|---:|---:|
| 128 in / 128 out, peak output tok/s | 1,614 | **3,697** (2.29x) |
| 1,024 in / 1,024 out, peak output tok/s | 2,057 | **3,883** (1.89x) |
| 4,096 in / 512 out, peak output tok/s | 868 | **1,083** (1.25x) |
| Requests running at once | 42 | 128 |
| GSM8K, 1,319 questions, zero-shot chain of thought, greedy | 59.3 % | 59.8 % |

---

## 1. Launch the instance

| Setting | Value |
|---|---|
| Instance type | `trn2.3xlarge` (1 Trainium2 device, 4 logical NeuronCores at LNC=2) |
| AMI name | **`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`** |
| Neuron SDK | **2.34** |
| Disk | **300 GB gp3** minimum |

`trn2` instances need a **Capacity Block**.

AMI IDs:

| Region | AMI ID |
|---|---|
| us-east-1 (N. Virginia) | `ami-0eb873e0a67ff2520` |
| us-east-2 (Ohio) | `ami-0b114be441c84875d` |
| sa-east-1 (São Paulo) | `ami-0d7c0026cc97e9528` |
| ap-southeast-4 (Melbourne) | `ami-0574f84ec46def748` |
| ap-south-2 (Hyderabad) | `ami-03bcc406cad04e648` |

Any other region:

```bash
aws ec2 describe-images --owners amazon --region <REGION> \
  --filters "Name=name,Values=Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203" \
  --query 'Images[*].[ImageId,Name]' --output table
```

### Add swap first

The DLAMI ships with **no swap**, and `neuronx-cc` can use a lot of host memory while it compiles. When it runs
out of memory, the error blames the compiler, not memory.

```bash
sudo fallocate -l 64G /swapfile
sudo chmod 600 /swapfile
sudo mkswap --force /swapfile     # --force is REQUIRED on this kernel; without it mkswap silently does nothing
sudo swapon /swapfile
free -g                            # confirm ~63 GB swap
```

---

## 2. Install the branch into the DLAMI's vLLM environment

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate

git clone -b mistral-trn2-0.32 https://github.com/jimburtoft/vllm-neuron.git ~/vllm-neuron-mistral
cd ~/vllm-neuron-mistral
pip install --no-deps --force-reinstall .
pip install -e contrib/models/mistral
cd ~
rm -rf ~/.cache/neuron_libtorch     # start with a clean compile cache
```

Check that it took effect (run it outside the clone, so Python imports the installed package):

```bash
cd ~ && python -c "
import inspect, vllm_neuron.vllm.core.packed_prefill as p, mistral_neuron.factory as f
print('branch plugin:', '_model_class' in inspect.getsource(p))
print('Mistral packs:', f.MistralForCausalLM.supports_packed_prefill)" 2>/dev/null
# branch plugin: True
# Mistral packs: True
```

- **`--force-reinstall` is required.** The branch has the same version number as the DLAMI's plugin
  (`0.32.0.1.3.0`), so a plain `pip install` decides the requirement "is already satisfied" and installs nothing.
- **`--no-deps`** keeps the DLAMI's pinned torch, vllm, transformers and nki versions.
- **`pip install -e contrib/models/mistral`** registers `MistralForCausalLM` in every vLLM process through a
  `vllm.general_plugins` entry point. Without it, engine start fails because the plugin has no Mistral model.
- **Always `source .../activate`.** The plugin starts `neuronx-cc` from `PATH`.

Versions in the environment after the install:

| Component | Version |
|---|---|
| vllm | `0.32.0` |
| vllm-neuron | `0.32.0.1.3.0` (branch `mistral-trn2-0.32` @ `1081723` or later; `3bf56d6` adds two opt-in fused-add switches that measured slower) |
| vllm-neuron-contrib-mistral | `0.1.0` (from the branch's `contrib/models/mistral`) |
| transformers | `5.17.0` |
| nki | `0.8.0` |
| neuronx-cc | `2.29.16866.0` |

---

## 3. Download the model

The model is not gated.

```bash
hf download mistralai/Mistral-7B-Instruct-v0.3 --exclude consolidated.safetensors \
  --local-dir ~/Mistral-7B-Instruct-v0.3
```

`--exclude consolidated.safetensors` skips the Mistral-native copy of the weights (14.5 GB). The contrib loader
rejects a directory that has it, because it would read both copies.

---

## 4. Serve it (10k context, 128 concurrent requests)

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate
export NEURON_SKIP_EFA_AFFINITY=1              # REQUIRED on trn2.3xlarge (no EFA device)
export NEURON_LOGICAL_NC_CONFIG=2              # vllm-neuron 0.32 defaults to LNC=1
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.6

# The four optimizations (each optional):
export VLLM_NEURON_SWA_REAL_ADMISSION=1        # admit requests by their real KV size
export VLLM_NEURON_MAX_PREFILLS_PER_BATCH=8    # pack up to 8 short prompts per prefill step
export MISTRAL_FUSE_DECODE_NORMS=1             # RMSNorms inside the decode kernels
export MISTRAL_FP8_MLP=1                       # FP8 MLP weights, quantized at load

vllm serve ~/Mistral-7B-Instruct-v0.3 --served-model-name Mistral-7B-Instruct-v0.3 \
  --tensor-parallel-size 4 \
  --max-model-len 10240 --max-num-batched-tokens 8192 --max-num-seqs 128 --no-enable-prefix-caching \
  --additional-config '{"neuron_config": {
     "num_batched_tokens_buckets": [128, 256, 512, 1024, 2048, 4096, 8192],
     "num_seqs_buckets": [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128],
     "decode_context_length_buckets": [2048, 4096, 8192]}}'
```

**The first start compiles the model graphs**, which took about **75 minutes** on a trn2.3xlarge. Run it in
`tmux` or `screen`. Later starts reuse the compile cache (`~/.cache/neuron_libtorch`). The server is ready when
the log shows `Application startup complete`. Check that the scheduler features are on:

```bash
grep -E "Packed prefill: up to|Real-peak KV admission enabled" <server log>
# Packed prefill: up to 8 whole prompts per prefill step, 2048 real tokens at most (...)
# Real-peak KV admission enabled: pool 13565 blocks ...
```

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "Mistral-7B-Instruct-v0.3",
  "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
  "max_tokens": 32, "temperature": 0}' | python -m json.tool
```

| Setting | Why |
|---|---|
| `NEURON_SKIP_EFA_AFFINITY=1` | A trn2.3xlarge has no EFA device. Without it every engine start fails with `No EFA device found at /sys/bus/pci/devices/.../infiniband`. |
| `NEURON_LOGICAL_NC_CONFIG=2` | vllm-neuron 0.32 runs at LNC=1 unless told otherwise. At LNC=1 this server fails at load (`Allocation Failure` warming decode at 10,240 tokens) and is slower. |
| `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.6` | The default is 0.30 of the free HBM. 0.6 is the largest value that ran every graph and shape without a run-time allocation failure; higher values passed warmup but failed later. |
| `VLLM_NEURON_SWA_REAL_ADMISSION=1` | Without it the scheduler charges every request the full `--max-model-len`, so at 10k only about 42 requests run at once. With it, admission sums each request's real KV need, and all 128 run. (The name comes from the sliding-window models the feature was first written for; dense models use it unchanged.) |
| `VLLM_NEURON_MAX_PREFILLS_PER_BATCH=8` | Short prompts share one prefill step. It applies to whole, fresh prompts up to 2,048 tokens in total; longer prompts and chunks run alone as before. It turns itself off under speculative decoding, LoRA, structured outputs, or data parallelism. **Greedy output depends on load more than it does without packing.** Repeated one at a time, the server gives the same tokens every time. Under load, the same prompt can run alone or packed with others, in a different token bucket, and near-ties then break differently: 200 chat prompts sent twice at 64 concurrent gave identical output for 119/200 with packing and 193/200 without. Accuracy is the same either way (see [Greedy output and accuracy](#greedy-output-and-accuracy)). No setting makes greedy output independent of load (decode batching changes it too); leaving this variable unset reduces the effect. |
| `MISTRAL_FUSE_DECODE_NORMS=1` | Decode runs both RMSNorms inside the attention and MLP kernels. 3-8 % faster decode, same weights. |
| `MISTRAL_FP8_MLP=1` | MLP weights (about 80 % of the weight bytes) in FP8, one scale per output channel, quantized at load from the BF16 checkpoint. 13-20 % faster decode. Costs about 1-2 GSM8K points (see Results); check it on your task. |
| `decode_context_length_buckets` | Must not include `--max-model-len` (the server rejects it). Without the buckets every decode step reads the whole context window. |

---

## 5. Check it

The scripts are in this folder: [`gsm8k_server.py`](./gsm8k_server.py) and
[`needle_server.py`](./needle_server.py). Run them against the server from step 4.

```bash
pip install datasets    # only for downloading GSM8K
python -c "
from datasets import load_dataset; import json
with open('gsm8k_test.jsonl','w') as f:
    [f.write(json.dumps({'question':r['question'],'answer':r['answer']})+'\n') for r in load_dataset('openai/gsm8k','main',split='test')]"
python gsm8k_server.py run --data gsm8k_test.jsonl --model Mistral-7B-Instruct-v0.3
vllm bench serve --model Mistral-7B-Instruct-v0.3 --tokenizer ~/Mistral-7B-Instruct-v0.3 --dataset-name random \
  --random-input-len 1024 --random-output-len 1024 --ignore-eos --num-prompts 1024 --max-concurrency 128
```

---

## Results

One trn2.3xlarge (one Trainium2 device), TP=4, LNC=2, SDK 2.34 DLAMI, branch `mistral-trn2-0.32` installed as in
step 2, server as in step 4. "Stock" is the same server with none of the four optimization variables set.
`vllm bench serve`, random prompts, EOS ignored. Peak = concurrency doubled from 16 until two steps gain less
than 5 %.

| Peak output tok/s | Stock | Real-peak admission only | Packed prefill only | All four |
|---|---:|---:|---:|---:|
| 128 / 128 | 1,614 | 2,269 | 1,991 | **3,697** |
| 1,024 / 1,024 | 2,057 | 3,155 | 2,085 | **3,883** |
| 4,096 / 512 | 868 | | | 1,083 |
| Requests running at once (peak) | 42 | 128 | 42 | 128 |

The two scheduler changes depend on each other. Stock admission reserves KV cache for every request's worst case, so only 42 requests run at once and packing has little to fill: packing alone adds 23 % at 128 / 128 and 1 % at 1,024 / 1,024. Real-peak admission lets 128 requests run, and packing then removes the prefill queue they create. With both, the decode optimizations add the rest.

| All four, at concurrency | Output tok/s | TTFT p50 | TPOT p50 |
|---|---:|---:|---:|
| 128 / 128, c=16 | 1,453 | 104 ms | 10.4 ms |
| 128 / 128, c=128 | 3,650 | 481 ms | 31.4 ms |
| 1,024 / 1,024, c=32 | 2,320 | 654 ms | 13.2 ms |
| 1,024 / 1,024, c=128 | 3,864 | 2.4 s | 30.8 ms |

Decode time per output token, one engine (4,096-token context, 1,024-token prompts; from the contrib PR):

| Batch | Stock | Fused norms | Fused norms + FP8 MLP |
|---:|---:|---:|---:|
| 1 | 8.85 ms | 8.25 ms (-7 %) | 7.11 ms (-20 %) |
| 8 | 10.95 ms | 10.04 ms (-8 %) | 9.10 ms (-17 %) |
| 32 | 14.72 ms | 14.28 ms (-3 %) | 12.46 ms (-15 %) |
| 64 | 35.47 ms | 33.22 ms (-6 %) | 30.95 ms (-13 %) |

| Accuracy, GSM8K (1,319 questions, zero-shot chain of thought, greedy) | |
|---|---|
| Stock | 59.3 % |
| All four optimizations (this page's server) | 59.8 % |
| Fused norms only / FP8 MLP only / both (4k server, contrib PR) | 59.5 % / 59.3 % / 58.5 % (stock 60.6 %) |

### Greedy output and accuracy

Same SDK 2.34 setup, all four optimizations, 200 ShareGPT first turns and 100 GSM8K questions, chat, greedy, 128
tokens. "Packing off" is the same server without `VLLM_NEURON_MAX_PREFILLS_PER_BATCH`.

| Identical greedy outputs (ShareGPT / GSM8K) | Packing on | Packing off |
|---|---:|---:|
| Same prompts, one at a time, run twice | 200/200, 100/100 | 200/200, 100/100 |
| Same prompts, 64 concurrent, run twice | 119/200, 47/100 | 193/200, 95/100 |
| One at a time vs 64 concurrent | 76/200, 35/100 | 95/200, 52/100 |

The server is deterministic for one request at a time. Under load, decode batching already changes greedy output
without packing (the last row). Packing adds a second source: the same prompt runs in a different prefill step
depending on what else arrives with it, so its first-token logprobs move by a median 0.03 nats. That is the
size of a bf16 rounding difference, enough to flip a near-tie. Most of it comes from the FP8 MLP prefill kernel, whose tiling follows the step size; with `MISTRAL_FP8_MLP` unset the median shift is 0.003 nats, but packed runs at 64 concurrent still matched each other on only 135/200.

These are tie-breaks, not errors. An fp32 Hugging Face reference scored each run's own tokens (a token fails if
the reference rates it more than 1 nat below its own top choice):

| Run | Prompts passing | Mean NLL per token |
|---|---:|---:|
| Packing on, one at a time | 99.0 % | 0.1695 |
| Packing on, 64 concurrent | 98.0 % | 0.1701 |
| Packing off, one at a time | 99.0 % | 0.1711 |
| Packing off, 64 concurrent | 99.5 % | 0.1699 |

Every pairwise NLL difference is within 0.0015, smaller than its standard error (about 0.002), and no failure-count difference is significant.

Packed prefill and real-peak admission do not change the computed tokens. The accuracy difference comes from the
FP8 MLP: about 1 point alone, up to 2 points with fused norms.

## Mistral-Small-3.2-24B (same branch, same contrib model)

The branch also serves `mistralai/Mistral-Small-3.2-24B-Instruct-2506` as a text model. It has the same layer
type as Mistral-7B (GQA 32 Q / 8 KV heads, head_dim 128, no sliding window); it is bigger (40 layers, hidden 5,120,
MLP 32,768) and its checkpoint includes a vision encoder. Keep only the text weights, then serve them with the
same contrib model:

```bash
hf download mistralai/Mistral-Small-3.2-24B-Instruct-2506 --exclude consolidated.safetensors --local-dir ~/small32
python derive_text_only.py ~/small32 ~/Mistral-Small-3.2-24B-text     # 44 GB, MistralForCausalLM

export NEURON_SKIP_EFA_AFFINITY=1 NEURON_LOGICAL_NC_CONFIG=2 VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.25
export VLLM_NEURON_SWA_REAL_ADMISSION=1 VLLM_NEURON_MAX_PREFILLS_PER_BATCH=8 MISTRAL_FUSE_DECODE_NORMS=1 MISTRAL_FP8_MLP=1
# 24B-specific kernels (branch 1081723 or later; each validated for exactly this model at TP4 LNC2, off by default):
export MISTRAL_FP8_MLP_T8_VENDORED=1 MISTRAL_ATTN_TKG_BATCH_SHARD=1 MISTRAL_FP8_MLP_CTE_VENDORED=1
vllm serve ~/Mistral-Small-3.2-24B-text --served-model-name Mistral-Small-3.2-24B --tokenizer-mode mistral \
  --tensor-parallel-size 4 --max-model-len 4096 --max-num-batched-tokens 4096 --max-num-seqs 128 --no-enable-prefix-caching \
  --additional-config '{"neuron_config": {
     "num_batched_tokens_buckets": [128, 256, 384, 512, 768, 1024, 1536, 2048, 4096],
     "num_seqs_buckets": [1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128],
     "decode_context_length_buckets": [1024, 2048]}}'
```

- `--tokenizer-mode mistral`: the checkpoint ships only `tekken.json`.
- `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.25` is the largest KV budget that ran every test without a run-time
  allocation failure, both stock (BF16 weights take 11 GB per core) and with the four options.

Results on one trn2.3xlarge for a short-request workload: input p50 269 / p99 1,190 tokens, output p50 23 / p99 91
(random prompts drawn from a log-normal fit, the same requests for every configuration, concurrency doubled until two
steps gain less than 5 %):

| | Stock | Real-peak admission | + packed prefill | All four | + the three 24B kernels below |
|---|---:|---:|---:|---:|---:|
| Peak output tok/s | 273 | 332 | 438 | 605 | **666** (2.4x) |
| Requests/s at peak | 9.6 | 12.1 | 15.9 | 22.0 | **24.2** |
| Time per output token, one request | 22.2 ms | 22.2 ms | 22.2 ms | 14.4 ms | **11.8 ms** |
| Time per output token, 8 concurrent | | | | 27.7 ms | **23.0 ms** |
| TTFT p50 / p99 at 64 concurrent | 3.1 s / 5.2 s | 345 ms / 4.4 s | 328 ms / 3.1 s | 226 ms / 2.0 s | **212 ms / 1.8 s** |
| GSM8K (1,319, greedy) | 95.9 % | | | 95.2 % | 95.5 % |

Packed prefill matters more here than for the long 7B shapes above (+40 % at peak) because the prompts are short
and the answers tiny, so prefill dominates. An fp32 Hugging Face reference accepted 100 % of 200 greedy answers with
all four options, both one at a time and at 64 concurrent.

### 24B-specific kernels

The three kernels are also proposed upstream for the contrib model in [vllm-project/vllm-neuron#345](https://github.com/vllm-project/vllm-neuron/pull/345). Without this branch's scheduler options (packed prefill, real-peak admission) they still cut TPOT (29.7 -> 23.9 ms at 8 concurrent), but peak throughput then stays near 430 tok/s.

Three NKI kernels on the branch are tuned for this model's exact shapes (TP4, LNC2; each is a vendored copy of the
nkilib kernel reached only through an exact-config guard, so every other shape keeps the stock kernel). Same
workload, 9 prefill buckets (adds 384/768/1536):

| Step (cumulative) | kernel per call | TPOT p50, 1 / 8 / 64 concurrent | TTFT p50, 1 / 8 concurrent | output tok/s at 64 |
|---|---|---:|---:|---:|
| All four options + 384/768/1536 prefill buckets | | 14.5 / 27.7 / 105.5 ms | 46.5 / 93.7 ms | 542 |
| + decode MLP kernel (`MISTRAL_FP8_MLP_T8_VENDORED`): gate/up epilogue on 128 partitions, non-overlapping down-weight prefetch, deeper weight ring | 284 -> 237 us | 12.3 / 25.5 / 106.9 ms | 47.4 / 92.6 ms | 539 |
| + decode attention (`MISTRAL_ATTN_TKG_BATCH_SHARD`): split the batch, not the KV context, across the two cores, so cache blocks stay 8 tokens and DMA transposes work | 139 -> 104 us | 12.3 / 24.7 / 107.2 ms | 47.6 / 92.1 ms | 538 |
| + prefill MLP (`MISTRAL_FP8_MLP_CTE_VENDORED`): hardware DMA for down weights, 8-deep weight rings, overlapped cross-core tail, RMSNorm + FP8 quantization inside the kernel | 535 -> 477 us at 384 tokens | 12.3 / **24.2** / **103.6** ms | 47.0 / **79.4** ms | **555** |
| + decode MLP down-weight loads grouped and placed over the freed gate/up ring, continuous ring index (branch `803d7c8`) | 237 -> 221 us | **11.8** / **23.3** / 102.9 ms | 46.4 / 78.5 ms | 559 |
| + prefill MLP pipelining: one norm buffer per 128-token subtile, gate/up and down projections start on the first ready subtile, transpose copies on the Activation engine (branch `1081723`) | 476 -> 445 us at 384 tokens | 11.8 / **23.0** / 101.2 ms | **43.4** / **76.4** ms | **569** |

- The decode MLP and prefill MLP kernels give bitwise-identical output to the stock nkilib kernels at every validated
  shape. The batch-sharded attention changes the softmax accumulation order: its output stays within the stock kernel's
  own error against an fp32 reference, and the KV cache it writes is bitwise identical.
- An fp32 Hugging Face reference accepted 100 % of 200 greedy answers at 1 and 64 concurrent after each step; GSM8K
  stayed at 95.1-95.4 %.
- The decode kernels apply at batch 1-8 (MLP) and batch 8 with a 1,024-token context bucket (attention), which is
  why 64 concurrent barely moves until the prefill kernel lands; the prefill kernel helps every concurrency.

**Needs `40c649c` or later on the branch.** Earlier commits turn off the FP8 decode MLP's column tiling at this
model's size (8,192 MLP columns per core). That gave wrong logprobs at 32-64 concurrent decodes: the fp32 reference
rejected 76 % of answers at 64 concurrent. GSM8K (94.8 %) did not show it.

---

## Optional: EAGLE3 speculative decoding (lower latency at low concurrency)

An open EAGLE3 draft for this model:
[`jburtoft/Mistral-7B-Instruct-v0.3-EAGLE3`](https://huggingface.co/jburtoft/Mistral-7B-Instruct-v0.3-EAGLE3)
(training code: <https://github.com/jimburtoft/mistral-7b-eagle3>). It roughly halves the time per token at
concurrency 1 to 4 and loses to plain decode from about 16 concurrent requests. Packed prefill turns itself off
with speculative decoding; fused decode norms do not help it. See the
[SDK 2.33 page's EAGLE3 section](https://github.com/jimburtoft/NeuronStuff/blob/main/mistral-7b-vllm-neuron/README-sdk2.33.md#optional-eagle3-speculative-decoding-lower-latency-at-low-concurrency)
for the measured numbers; that path was not re-run on SDK 2.34.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `No EFA device found at /sys/bus/pci/devices/.../infiniband` | `export NEURON_SKIP_EFA_AFFINITY=1`. |
| `Could not load the model status=4 message=Allocation Failure` while warming decode | `export NEURON_LOGICAL_NC_CONFIG=2`, and keep `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` at 0.6 or lower. |
| `decode_context_length_buckets[...] must be strictly less than max_model_len` | Drop `--max-model-len` from the bucket list. |
| Engine start fails because `MistralForCausalLM` is not a Neuron model | `pip install -e contrib/models/mistral` from the branch clone (step 2). |
| No `Packed prefill: up to ...` line in the server log | The stock plugin is still installed: reinstall with `--force-reinstall` (step 2). Or packing is off for this configuration; the log then says `... ignored (<reason>)`. |
| `NCC_INKI016 Stack out of memory` with `MISTRAL_FP8_MLP=1` | The contrib model patches the NKI prefill MLP kernel's tile sizing at load. Make sure the contrib from this branch is the one installed (`pip show vllm-neuron-contrib-mistral`). |
| Compiler error with `Killed` / `F137` | Add swap (step 1). |
| Engine start is very slow the first time | Expected: the cold compile. Later starts use `~/.cache/neuron_libtorch`. |

## References

- Model: <https://huggingface.co/mistralai/Mistral-7B-Instruct-v0.3>
- vllm-neuron branch: <https://github.com/jimburtoft/vllm-neuron/tree/mistral-trn2-0.32>
- Contrib model README (tests, per-option results): <https://github.com/jimburtoft/vllm-neuron/blob/mistral-trn2-0.32/contrib/models/mistral/README.md>
- Contrib pull request: <https://github.com/vllm-project/vllm-neuron/pull/289>
- Previous version of this page (SDK 2.33, vllm-neuron 0.29, 32k context): [README-sdk2.33.md](./README-sdk2.33.md)
- vLLM Neuron documentation: <https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/>
