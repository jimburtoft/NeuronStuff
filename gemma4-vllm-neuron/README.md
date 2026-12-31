# Running Gemma 4 (31B, 26B-A4B, E4B, E2B) on Trainium2 with vLLM + vllm-neuron (Neuron SDK 2.34)

Serve Google's Gemma 4 text decoders with vLLM on Trainium2, on the public **Neuron SDK 2.34 DLAMI**
(`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`), BF16 weights, no NxD Inference, no container:

| Checkpoint | What it is | Instance in this guide |
|---|---|---|
| [`google/gemma-4-31B-it`](https://huggingface.co/google/gemma-4-31B-it) (main model) | dense 31B, 60 layers (5 sliding-window : 1 global), 262k vocabulary | `trn2.3xlarge` (TP=4, one device); `trn2.48xlarge` (TP=8 / 16 / 32) |
| [`google/gemma-4-26B-A4B-it`](https://huggingface.co/google/gemma-4-26B-A4B-it) | mixture of experts, 128 experts (top-8) plus a dense MLP per layer | `trn2.3xlarge` (TP=4) |
| [`google/gemma-4-E4B-it`](https://huggingface.co/google/gemma-4-E4B-it), [`google/gemma-4-E2B-it`](https://huggingface.co/google/gemma-4-E2B-it) | small models with KV sharing and per-layer input embeddings | `trn2.3xlarge` (TP=4) |

The same package also serves **Gemma 3** text checkpoints (`gemma-3-4b-it`, `gemma-3-12b-it`, `gemma-3-27b-it`, and
`gemma-3-1b-it`), see [Gemma 3](#gemma-3).

The model code is the vllm-neuron **contrib model `contrib/models/gemma4`**. The Gemma 4 31B contrib is on vllm-neuron
`main`; the E2B / E4B / 26B-A4B support, the NKI prefill attention and the TP=16 / TP=32 work used here are in
**[vllm-project/vllm-neuron#306](https://github.com/vllm-project/vllm-neuron/pull/306)**, an open pull request to the
upstream repository. This guide installs it from the PR branch,
[`jimburtoft/vllm-neuron@gemma4-e-variants-pr`](https://github.com/jimburtoft/vllm-neuron/tree/gemma4-e-variants-pr),
**pinned to commit `ac31711`** (the PR head on 2026-12-31; the model code is the same as at `b546fc2`, the later commits change only the contrib README and `pyproject.toml` description), on top of the DLAMI's stock vllm-neuron
`0.32.0.1.3.0`. The contrib README there has every setting, the accuracy method and the full measurements:
**[contrib/models/gemma4/README.md](https://github.com/jimburtoft/vllm-neuron/blob/ac31711/contrib/models/gemma4/README.md)**.
Vision and audio inputs are not implemented (text in, text out).

The commands below were run as written on a fresh `trn2.3xlarge` and a fresh `trn2.48xlarge` from that DLAMI on
2026-12-31, by copying each command block out of this page unchanged; the exceptions are listed under
[Verbatim run](#verbatim-run-2026-12-31). That run found an issue in the sliding-window prefill kernel on E2B / E4B /
Gemma 3 1B; it is fixed at `b546fc2`, and the install and E4B steps were run again at that commit (same section).

Measured on 2026-12-31 in that run (single request, chat endpoint, BF16, contrib at `d7ea951`; details in
[Performance](#performance)):

| Gemma 4 31B, time to first token | 4K tokens | 8K | 16K | 32K | 63K |
|---|---:|---:|---:|---:|---:|
| TP=4, 1 device (`trn2.3xlarge`) | 0.77 s | 1.56 s | 3.26 s | 7.09 s | 16.0 s |
| TP=16, 4 devices (`trn2.48xlarge`) | 0.29 s | 0.54 s | 1.10 s | 2.34 s | 5.32 s |
| TP=32, 8 devices (`trn2.48xlarge`) | 0.24 s | 0.42 s | 0.80 s | 1.63 s | 3.48 s |

| Throughput (peak output tok/s, 128 output tokens, chat endpoint) | Result |
|---|---:|
| Gemma 4 31B, TP=8 (2 devices), 1k-token prompts | **347** (174 per device) |
| Gemma 4 31B, TP=8 (2 devices), 4k-token prompts | 180 |
| Gemma 4 E2B / E4B / 26B-A4B, TP=4 (1 device), 1k-token prompts (2026-12-20) | 374 / 276 / 149 |

---

## 1. Launch the instance

| Setting | Value |
|---|---|
| Instance type | `trn2.3xlarge` (1 Trainium2 device, 4 logical NeuronCores at LNC=2) for TP=4; `trn2.48xlarge` (16 devices, 64 logical cores) for TP=8 / 16 / 32 |
| AMI name | **`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`** |
| Neuron SDK | **2.34** |
| Disk | **300 GB gp3** root volume minimum; the guide puts weights and compile caches on the local NVMe |

`trn2.3xlarge` needs a **Capacity Block**.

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

### Add swap and mount the local NVMe

The DLAMI ships with **no swap**, and `neuronx-cc` can use a lot of host memory while it compiles. When it runs
out of memory, the error blames the compiler, not memory.

<!-- run: swap -->
```bash
sudo dd if=/dev/zero of=/swapfile bs=1M count=65536 status=none
sudo chmod 600 /swapfile
sudo mkswap --force /swapfile     # --force is REQUIRED on this kernel; without it mkswap silently does nothing
sudo swapon /swapfile
free -g                            # confirm ~63 GB swap
```

The instance-store NVMe (1 disk on a `trn2.3xlarge`, 4 on a `trn2.48xlarge`, striped together here) is faster than
the root volume for loading the weights. It is erased when the instance stops.

<!-- run: nvme -->
```bash
DISKS=$(lsblk -dpno NAME,MODEL | awk '/Instance Storage/ {print $1}')
N=$(echo $DISKS | wc -w)
if [ "$N" -gt 1 ]; then sudo mdadm --create /dev/md0 --level=0 --raid-devices=$N $DISKS --run; DEV=/dev/md0; else DEV=$DISKS; fi
sudo mkfs.ext4 -q -F $DEV && sudo mkdir -p /data && sudo mount $DEV /data && sudo chown ubuntu:ubuntu /data
df -h /data
```

---

## 2. Install the contrib model

<!-- run: install -->
```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate
git clone -b gemma4-e-variants-pr https://github.com/jimburtoft/vllm-neuron.git ~/vllm-neuron-gemma4
cd ~/vllm-neuron-gemma4 && git checkout ac31711
pip install -e contrib/models/gemma4
cd ~
```

The contrib folder only registers the model: `pip install -e` adds no dependencies, so the DLAMI's pinned torch,
vllm, vllm-neuron, transformers and nki stay as they are. It adds a `vllm.general_plugins` entry point that
registers Gemma 4 and Gemma 3 in the API server, the engine core and every Neuron worker. Check that the plugin
sees it:

<!-- run: check_install -->
```bash
cd ~ && python -c "
from vllm.plugins import load_general_plugins; load_general_plugins()   # what vllm serve does at start
from vllm_neuron.model import registry
print('Gemma 4 plugin:', 'Gemma4ForConditionalGeneration' in dict(registry.get_models()))" 2>/dev/null
# Gemma 4 plugin: True
```

Versions in the environment (unchanged DLAMI packages):

| Component | Version |
|---|---|
| vllm | `0.32.0` |
| vllm-neuron | `0.32.0.1.3.0` + `contrib/models/gemma4` (`gemma4-neuron` 0.1.0) from `jimburtoft/vllm-neuron` @ `ac31711` (model code as at `b546fc2`) |
| transformers | `5.17.0` |
| huggingface_hub | `1.33.0` (do not upgrade it: 2.x breaks transformers 5.17) |
| nki | `0.8.0` |
| neuronx-cc | `2.29.16866.0` |

### Environment (every new shell)

<!-- run: env -->
```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate
export HF_HOME=/data/hf                  # weights on the local NVMe
export NEURON_LOGICAL_NC_CONFIG=2        # 4 logical cores per device (vllm-neuron 0.32 defaults to LNC=1)
export NEURON_SKIP_EFA_AFFINITY=1        # REQUIRED on trn2.3xlarge (no EFA device)
export TORCH_CACHING_PRECOMPILE=1        # these two make a restart reuse the traced graphs (faster warm start)
export TORCHINDUCTOR_AUTOGRAD_CACHE=1
```

---

## 3. Download the models

The Gemma 4 checkpoints are Apache-2.0 and **not gated**; no Hugging Face token is needed. (The Gemma 3 checkpoints
are gated: accept the terms on the model page, then `hf auth login` or `export HF_TOKEN=...`.)

<!-- run: download -->
```bash
hf download google/gemma-4-31B-it            # 62 GB
hf download google/gemma-4-E4B-it            # 16 GB (E2B: google/gemma-4-E2B-it)
hf download google/gemma-4-26B-A4B-it        # 52 GB
```

Download only the ones you will serve. On the `trn2.48xlarge`, only `google/gemma-4-31B-it` is needed.

---

## 4. Serve Gemma 4 31B on one `trn2.3xlarge` (TP=4)

Each `vllm serve` below runs in the foreground; use `tmux` or `screen`, or append `&`. The server is ready when
the log shows `Application startup complete`. **The first start compiles the model graphs** (one per prefill
bucket and per decode batch size), see [Start times](#start-times); later starts reuse the compile cache.

### Short prompts (up to 16k tokens), one request at a time: lowest time to first token

<!-- run: serve_tp4_short -->
```bash
VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.15 \
vllm serve google/gemma-4-31B-it --served-model-name gemma4 --tensor-parallel-size 4 \
  --max-model-len 16384 --max-num-seqs 1 --max-num-batched-tokens 4096 \
  --no-enable-prefix-caching --async-scheduling --limit-mm-per-prompt '{"image":0,"audio":0}' \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [1024, 2048, 4096], "num_seqs_buckets": [1],
     "on_device_sampling_config": {"all_greedy": true}}}'
```

Send a request:

<!-- run: smoke -->
```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "gemma4",
  "messages": [{"role": "user", "content": "What is the capital of France? Answer in one word."}],
  "max_tokens": 16}' | python -m json.tool | grep '"content"'
```

```
            "content": "Paris",
```

### Long prompts (up to 63k tokens) on one `trn2.3xlarge`

Same command with a 63,488-token context and a larger KV cap:

<!-- run: serve_tp4_long -->
```bash
VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.22 \
vllm serve google/gemma-4-31B-it --served-model-name gemma4 --tensor-parallel-size 4 \
  --max-model-len 63488 --max-num-seqs 1 --max-num-batched-tokens 4096 \
  --no-enable-prefix-caching --async-scheduling --limit-mm-per-prompt '{"image":0,"audio":0}' \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [1024, 2048, 4096], "num_seqs_buckets": [1],
     "on_device_sampling_config": {"all_greedy": true}}}'
```

### What the settings do

| Setting | Why |
|---|---|
| `--tensor-parallel-size 4` | The BF16 weights are about 62 GB; at TP=4 each logical core holds about 15.5 GB of its 24 GB. |
| `--max-num-batched-tokens 4096`, `num_batched_tokens_buckets` | Prompts are prefilled in 4096-token chunks. Each bucket is a compiled graph, and a prompt (or the last, partial chunk of a long prompt) runs in the smallest bucket that holds it. The 1024 / 2048 **remainder buckets** keep a 4,152-token prompt from paying for two full 4096 chunks (1.04 s instead of 1.60 s). A 16384 bucket does not fit at TP=4 (`NCC_EOOM001`); an 8192 bucket at 63k context fails to load (`Allocation Failure`). |
| `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` | The share of device memory given to the KV cache. Larger values compile and start, then fail at run time with `Allocation Failure`, because the start-up memory check does not reserve the scratch space of every compiled graph (see [Troubleshooting](#troubleshooting)). |
| `--max-num-seqs 1`, `num_seqs_buckets [1]` | One request at a time: these two recipes are for latency. For several requests on one device, see the contrib README ("Several sequences, TP=4"). |
| `--async-scheduling` | Overlaps host scheduling with device execution. |
| `--no-enable-prefix-caching` | The time-to-first-token numbers here are measured without prefix reuse. Prefix caching works with this model. |
| `--limit-mm-per-prompt '{"image":0,"audio":0}'` | The checkpoints carry vision and audio towers, which are not loaded; this turns multimodal inputs off. |
| `"all_greedy": true` | On-device greedy sampling (every request is greedy, whatever its `temperature`). |
| `--served-model-name gemma4` | Clients send `"model": "gemma4"`. |

---

## 5. Serve Gemma 4 31B on a `trn2.48xlarge` (TP=8 / 16 / 32)

The three recipes use disjoint NeuronCores (`NEURON_VISIBLE_DEVICES` counts logical cores, 4 per device), their own
port and their own compile cache, so they can run at the same time on one instance. Two more environment variables
matter at TP=16 / 32: `VLLM_CACHE_ROOT` (a compile cache per server) and
`NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE` (a larger buffer for the long-prompt all-gather at TP=16 / 32).

### Throughput: TP=8 on 2 devices, prompts up to ~4k tokens

<!-- run: serve_tp8 -->
```bash
NEURON_VISIBLE_DEVICES=0-7 VLLM_CACHE_ROOT=/data/cache/tp8 VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.60 \
vllm serve google/gemma-4-31B-it --served-model-name gemma4 --tensor-parallel-size 8 --port 8008 \
  --max-model-len 4352 --max-num-seqs 28 --max-num-batched-tokens 4096 --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching --async-scheduling --limit-mm-per-prompt '{"image":0,"audio":0}' \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [1152, 4096],
     "num_seqs_buckets": [1, 4, 8, 13, 16, 24, 28], "on_device_sampling_config": {"all_greedy": true}}}'
```

- **Admission.** The plugin runs at most floor(KV tokens / `--max-model-len`) requests at a time, whatever
  `--max-num-seqs` says. Here the KV cache holds about 122,700 tokens (log: `Maximum concurrency for 4,352 tokens per
  request: 28.20x`), so all 28 run. A larger `--max-model-len` admits fewer.
- **Size the prefill buckets to the prompt as the server counts it, chat template included.** A 1,024-token user
  message is 1,037 tokens through the Gemma 4 chat template; with a `[1024, 4096]` server it runs in the 4096 graph
  and the 1k chat throughput halves (179 vs 342 tok/s). Use `[1024, 4096]` only for raw-token `/v1/completions`
  prompts of exactly 1,024 tokens.
- Prompt plus output must fit `--max-model-len` (4,352 holds a 4,000-token prompt with up to 352 output tokens).
- 8 such servers fill a `trn2.48xlarge` (2,825 output tok/s at 1k / 128 measured with 8 servers on `/v1/completions`,
  contrib README).

### Long prompts, lowest latency: TP=16 on 4 devices (up to 63k tokens)

<!-- run: serve_tp16 -->
```bash
NEURON_VISIBLE_DEVICES=16-31 VLLM_CACHE_ROOT=/data/cache/tp16 VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.10 \
NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE=704643072 \
vllm serve google/gemma-4-31B-it --served-model-name gemma4 --tensor-parallel-size 16 --port 8016 \
  --max-model-len 63488 --max-num-seqs 1 --max-num-batched-tokens 8192 \
  --no-enable-prefix-caching --async-scheduling --limit-mm-per-prompt '{"image":0,"audio":0}' \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [2048, 4096, 6144, 8192], "num_seqs_buckets": [1],
     "on_device_sampling_config": {"all_greedy": true}}}'
```

### Long prompts, lowest latency: TP=32 on 8 devices (up to 65k tokens)

<!-- run: serve_tp32 -->
```bash
NEURON_VISIBLE_DEVICES=32-63 VLLM_CACHE_ROOT=/data/cache/tp32 VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.10 \
NEURON_RT_DBG_INTRA_RDH_CHANNEL_BUFFER_SIZE=704643072 \
vllm serve google/gemma-4-31B-it --served-model-name gemma4 --tensor-parallel-size 32 --port 8032 \
  --max-model-len 65536 --max-num-seqs 1 --max-num-batched-tokens 16384 \
  --no-enable-prefix-caching --async-scheduling --limit-mm-per-prompt '{"image":0,"audio":0}' \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [2048, 4096, 6144, 8192, 12288, 16384],
     "kv_segment_size_buckets": [8192], "num_seqs_buckets": [1], "on_device_sampling_config": {"all_greedy": true}}}'
```

- The intermediate buckets (4096, 6144, and 12288 at TP=32) cut the time to first token of prompts, or last chunks,
  of 3-7k tokens (and 9-15k at TP=32) by 15-45 %, at the cost of compile time. `[2048, 8192]` (TP=16) and
  `[2048, 8192, 16384]` (TP=32) are the smaller options: two or three graphs, same latency when the prompt or its
  last chunk is under 2048 or close to a bucket.
- At TP=32, `"kv_segment_size_buckets": [8192]` is required with 16384-token chunks (16384 is not a supported KV
  segment size).
- At TP >= 8 the model turns on, by default, decode context parallelism for the global layers (each rank stores a
  share of the sequence instead of a full copy: more KV tokens), a fused prefill QKV projection, and KV-cache kernels
  split across the two cores of a logical core. The startup log names each one.

---

## 6. Serve Gemma 4 26B-A4B, E4B and E2B on one `trn2.3xlarge` (TP=4)

E4B (for E2B, replace the checkpoint name):

<!-- run: serve_e4b -->
```bash
vllm serve google/gemma-4-E4B-it --served-model-name gemma4 --tensor-parallel-size 4 \
  --max-model-len 16384 --max-num-seqs 8 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.85 \
  --no-enable-prefix-caching --async-scheduling --limit-mm-per-prompt '{"image":0,"audio":0}' \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [512, 2048], "num_seqs_buckets": [1, 4, 8],
     "on_device_sampling_config": {"all_greedy": true}}}'
```

26B-A4B (mixture of experts):

<!-- run: serve_a4b -->
```bash
VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.30 \
vllm serve google/gemma-4-26B-A4B-it --served-model-name gemma4 --tensor-parallel-size 4 \
  --max-model-len 16384 --max-num-seqs 8 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.90 \
  --no-enable-prefix-caching --async-scheduling --limit-mm-per-prompt '{"image":0,"audio":0}' \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [512, 2048], "num_seqs_buckets": [1, 4, 8],
     "on_device_sampling_config": {"all_greedy": true}}}'
```

- E2B / E4B (and Gemma 3 1B) have a 512-token sliding window. At `d7ea951`, the commit this page pinned first, the
  contrib's default sliding-window prefill kernel lost part of every prefill chunk after the first one on these models,
  so the serving check of step 7 missed the passcode at 3k to 16k tokens; the first version of this page therefore set
  `GEMMA4_SWA_PREFILL_KERNEL=stock`. Fixed at `b546fc2`: with the default kernel E4B, E2B and Gemma 3 1B pass 7/7 at
  3k, 5k, 8k, 12k and 16k tokens, with the same time to first token as `stock`. If you installed `d7ea951`, check out
  `b546fc2`, reinstall (step 2) and start with an empty `VLLM_CACHE_ROOT`.
- **Use a new `VLLM_CACHE_ROOT` when you change a `GEMMA4_*` switch.** The compile cache does not key on them: a server
  started with a different switch after a default run reuses the default graphs (the log names the new setting, the
  graphs are the old ones).
- 26B-A4B needs `NEURON_LOGICAL_NC_CONFIG=2` (in the [environment](#environment-every-new-shell)): its MoE prefill
  kernel runs at LNC=2 only. The startup log prints one line such as `Gemma 4 MoE: 128 experts, top-8, ...
  prefill=auto decode=auto router=fp32`.
- E2B / E4B only cache K/V for the layers that compute it (KV sharing), so the KV cache is large for its memory:
  E4B holds about 0.5 million tokens.
- An opt-in selective decode MoE kernel (`GEMMA4_MOE_DECODE=sel`) lowers 26B-A4B decode time at 16-32 sequences by
  15-17 %; see the contrib README.

---

## 7. Check it

The contrib ships a serving check (standard library only): `/health`, the model listed, the capital of France,
2 + 2, and a passcode at 5 / 50 / 95 % of a long prompt, all greedy through `/v1/chat/completions`:

<!-- run: check_serving -->
```bash
python ~/vllm-neuron-gemma4/contrib/models/gemma4/test/integration/check_serving.py \
  --url http://127.0.0.1:8000 --model gemma4 --context 16000
```

```
PASS  health: HTTP 200
PASS  model listed: models ['gemma4']
PASS  capital: 'Paris'
PASS  arithmetic: '4'
PASS  needle at 5 %: 16029 prompt tokens -> 'KESTREL-4412'
PASS  needle at 50 %: 16029 prompt tokens -> 'KESTREL-4412'
PASS  needle at 95 %: 16029 prompt tokens -> 'KESTREL-4412'
RESULT 7/7 passed
```

Keep `--context` below the server's `--max-model-len`. For the `trn2.48xlarge` servers of step 5:

<!-- run: check_serving_48 -->
```bash
C=~/vllm-neuron-gemma4/contrib/models/gemma4/test/integration/check_serving.py
python $C --url http://127.0.0.1:8008 --model gemma4 --context 3500     # TP=8
python $C --url http://127.0.0.1:8016 --model gemma4 --context 60000    # TP=16
python $C --url http://127.0.0.1:8032 --model gemma4 --context 60000    # TP=32
```

---

## 8. Benchmark it

**Time to first token, one request at a time.** [`ttft.py`](./ttft.py) (standard library only) builds chat prompts
of the requested length as the server counts it (chat template included, through the server's `/tokenize`), sends
them one at a time with streaming, and prints the median:

<!-- run: get_ttft -->
```bash
cd ~ && curl -fsSLO https://raw.githubusercontent.com/jimburtoft/NeuronStuff/main/gemma4-vllm-neuron/ttft.py
```

On the `trn2.3xlarge` (step 4 server):

<!-- run: ttft -->
```bash
python ~/ttft.py --port 8000 --lengths 4000 8000 16000 --warmups 3 --runs 10
```

```
  target  prompt tokens  TTFT p50 (s)  p90 (s)  runs
    4000   3993-3994            0.774    0.776  10
    8000   7998-7998            1.560    1.562  10
   16000  15992-15992           3.256    3.265  10
```

On the `trn2.48xlarge` (step 5), the long-prompt servers:

<!-- run: ttft_48 -->
```bash
python ~/ttft.py --port 8016 --lengths 4000 8000 16000 32000 63000 --warmups 3 --runs 10
python ~/ttft.py --port 8032 --lengths 4000 8000 16000 32000 63000 --warmups 3 --runs 10
```

**Throughput.** `vllm bench serve` against the chat endpoint, random prompts, 128 output tokens, doubling the
concurrency until the output rate stops rising:

<!-- run: bench_tp8 -->
```bash
for c in 16 32 64 128; do
  vllm bench serve --backend openai-chat --endpoint /v1/chat/completions --port 8008 \
    --model gemma4 --tokenizer google/gemma-4-31B-it \
    --dataset-name random --random-input-len 1024 --random-output-len 128 --ignore-eos \
    --num-prompts $((4 * c)) --max-concurrency $c 2>/dev/null | grep "^Output token throughput" | sed "s/^/c=$c  /"
done
```

```
c=16  Output token throughput (tok/s):         290.45
c=32  Output token throughput (tok/s):         342.18
c=64  Output token throughput (tok/s):         342.29
c=128  Output token throughput (tok/s):         347.05
```

- `--model` is the served name and `--tokenizer` the checkpoint (the tokenizer comes from the local Hugging Face
  cache).
- A random 1,024-token message is 1,037 prompt tokens through the chat template.
- For the TP=4 servers use `--port 8000` and the checkpoint the server runs.

---

## Performance

All numbers: Trainium2, BF16 weights and KV cache, LNC=2, vllm 0.32.0 / vllm-neuron 0.32.0.1.3.0 on the SDK 2.34 DLAMI,
the recipes of this guide, greedy decoding, no prefix reuse. "Prompt tokens" are counted by the server (chat template
included).

**Gemma 4 31B, time to first token, one request** (chat endpoint, streaming, 8 output tokens, median of 30 requests
after 5 warm-ups; same configuration and contrib code as `d7ea951`: the commits after the measurement only add a log
line and fix packaging). TP=4 on a `trn2.3xlarge` (4K-16K: short-prompt recipe; 32K-63K: long-prompt recipe), TP=16 /
TP=32 on a `trn2.48xlarge` (the long-prompt recipes), 2026-12-29:

| Prompt tokens | TP=4 (1 device) | TP=16 (4 devices) | TP=32 (8 devices) |
|---:|---:|---:|---:|
| 3,996 | 0.800 s | 0.293 s | 0.240 s |
| 5,998 | 1.226 s | 0.416 s | 0.335 s |
| 8,000 | 1.609 s | 0.541 s | 0.421 s |
| 11,991 | | 0.839 s | 0.623 s |
| 15,995 | 3.342 s | 1.100 s | 0.801 s |
| 31,998 | 7.738 s | 2.326 s | 1.643 s |
| 62,990 | 19.34 s | 5.460 s | 3.482 s |

**Gemma 4 31B, TP=8 throughput recipe** (`trn2.48xlarge`, 2 devices, 28 sequences admitted, `vllm bench serve` chat
endpoint, 128 output tokens, concurrency doubled until the output rate stopped rising):

| Prompt | Peak output tok/s (per device), 2026-12-29 | 2026-12-31 (verbatim run) | Single request: time to first token |
|---|---:|---:|---:|
| 1,024-token message (1,037 tokens) | **342** (171) | 347 (174) | 0.167 s |
| 4,000-token message (4,013 tokens) | 189 (94) | 180 (90) | |

**Gemma 4 E2B, E4B, 26B-A4B** (`trn2.3xlarge`, TP=4, the recipes of step 6; time to first token: chat endpoint,
one request, median of 20; peak: `vllm bench serve` random 1,024 / 128, concurrency doubled until the plateau at the
8-sequence limit; 2026-12-20, before the contrib's sliding-window prefill kernel existed, so with the kernel that step 6
now selects for E2B / E4B; the 2026-12-31 times to first token above agree within 15 %):

| Model | Time to first token, 1k / 4k / 8k tokens | Peak output tok/s, 1,024 / 128 |
|---|---|---:|
| Gemma 4 E2B | 0.057 / 0.111 / 0.208 s | 374 |
| Gemma 4 E4B | 0.087 / 0.175 / 0.337 s | 276 |
| Gemma 4 26B-A4B | 0.221 / 0.443 / 0.871 s | 149 |

More (decode time per token, other batch sizes and context lengths, Gemma 3, Trainium3): contrib README,
"Performance".

### Verbatim run (2026-12-31)

One fresh `trn2.3xlarge` (ap-southeast-4) and one fresh `trn2.48xlarge` (ap-south-2), the DLAMI above, contrib at
`d7ea951` (`git rev-parse HEAD` on both hosts), the versions of step 2. Each command block of this page was copied
out of the page byte for byte and run with bash, in a shell that had run the [environment](#environment-every-new-shell)
block. Time to first token: [`ttft.py`](./ttft.py), 3 warm-ups and 10 requests per length (the tables above used 30).

| Server (step) | Ready after (cold) | Serving check (step 7) | Time to first token, p50 |
|---|---:|---|---|
| 31B TP=4 short prompts (4) | 621 s; warm restart 140 s | 7/7 at 16,029 tokens | 3,993 / 7,998 / 15,992 tokens: 0.774 / 1.560 / 3.256 s |
| 31B TP=4 long prompts (4) | 600 s | 7/7 at 60,031 tokens | 31,993 / 62,990 tokens: 7.090 / 16.005 s |
| 31B TP=8 throughput (5) | 721 s; warm restart 171 s | 7/7 at 3,535 tokens | 997 tokens: 0.159 s |
| 31B TP=16 long prompts (5) | 521 s | 7/7 at 60,031 tokens | 4K / 8K / 16K / 32K / 63K: 0.293 / 0.539 / 1.095 / 2.339 / 5.320 s |
| 31B TP=32 long prompts (5) | 641 s | 7/7 at 60,031 tokens | 4K / 8K / 16K / 32K / 63K: 0.237 / 0.421 / 0.798 / 1.633 / 3.475 s |
| E4B (6) | 430 s | 7/7 at 3k, 8k and 16k tokens | 993 / 3,990 / 7,994 tokens: 0.087 / 0.170 / 0.336 s |
| E2B (6, checkpoint name replaced) | 381 s | 7/7 at 3k, 8k and 16k tokens | 0.049 / 0.098 / 0.193 s |
| 26B-A4B (6) | 571 s | 7/7 at 16,029 tokens | 997 / 3,994 / 7,998 tokens: 0.208 / 0.420 / 0.838 s |

TP=8 throughput, the `bench_tp8` command of step 8: 290 / 342 / 342 / 347 output tok/s at 16 / 32 / 64 / 128
concurrent 1k-token requests (+1.4 % from 64 to 128: the plateau); with 4,000-token messages 170 / 180 / 179 at
16 / 32 / 64. The TP=8, TP=16 and TP=32 servers ran at the same time on one `trn2.48xlarge`, and compiled together
(their cold start times overlap).

- The TP=4 63K median (16.0 s) is lower than the 19.3 s of the 30-request series in the table above: that series
  drifted upward over its run; both used the same recipe.
- **What the run changed in this page:** with the contrib's defaults at `d7ea951`, E2B and E4B failed the serving check
  on prompts longer than one prefill chunk (4/7 at 3k tokens, 5/7 at 16k). The E2B / E4B rows above were measured with
  `GEMMA4_SWA_PREFILL_KERNEL=stock`. The kernel was fixed at `b546fc2` and this page re-pinned there (below). Two edits after the run, not re-run: the `ttft.py`
  download line got `curl -f` and an absolute path, and the `bench_tp8` loop prints one `c=...` line per level instead
  of two lines (same `vllm bench serve` command).
- **Not run as written:** the swap block (the instances were started with a tool that had already made the same
  64 GB swap file; the block was run on a second 1 GB file instead, and worked); the `ttft.py` download (`ttft.py` was
  not published yet; the same file was copied to `~/ttft.py`); the Gemma 3 12B command (Gemma 3 1B was checked
  instead, see [Gemma 3](#gemma-3)); the `aws ec2 describe-images` lookup.

**Re-run at `b546fc2` (2026-12-31, a fresh `trn2.3xlarge`, ap-southeast-4).** The install block (pin `b546fc2`), the
E4B block of step 6 (default kernel, no `stock` line) and the check of step 7, copied out of this page as above:
ready after 430 s cold, 7/7 at 16,029 tokens, and 7/7 at 3k, 5k, 8k and 12k as well; time to first token 0.086 /
0.169 / 0.332 s at 1K / 4K / 8K. On the same host at `b546fc2` (default kernel): E2B, Gemma 3 1B, Gemma 4 31B (TP=4
short-prompt recipe) and 26B-A4B 7/7 at 3k, 5k, 8k, 12k and 16k. Time to first token with the fixed kernel vs `stock`,
same host: E4B equal (0.678 vs 0.681 s at 16K); Gemma 4 31B TP=4 0.771 / 1.576 / 3.467 s vs 0.791 / 1.615 / 3.553 s
at 3K / 8K / 16K (-2.5 %). Greedy tokens identical to `stock` on all 11 accuracy-gate prompts for E4B and 31B; Hugging
Face BF16 argmax agreement 526/528 on both (largest margin 0.125 / 0.25, near-ties).

**Re-pinned to `ac31711` (2026-12-31), documentation only.** The commits after `b546fc2` change only the contrib README
(test list, compatibility matrix, integration results) and the `pyproject.toml` description; no model or kernel file
changed, so the runs above apply unchanged and the guide was not re-run. At `ade7f76` (same code) the contrib's
integration files all pass on a `trn2.48xlarge`: Gemma 4 31B (TP=4, 16, 32), E4B, E2B, 26B-A4B (default and
`GEMMA4_MOE_DECODE=sel`) and Gemma 3 12B, 63 tests (contrib README, "Integration tests").

### Start times

Time from `vllm serve` to a ready server (`Application startup complete`), measured in the verbatim run. Cold = empty
compile cache; warm = a restart with the cache and the `TORCH_CACHING_PRECOMPILE=1 TORCHINDUCTOR_AUTOGRAD_CACHE=1`
variables of the [environment](#environment-every-new-shell). The weights were on the local NVMe and in the page cache:

| Server | Cold | Warm restart |
|---|---:|---:|
| 31B TP=4, short prompts (3 prefill buckets) | 621 s | 140 s |
| 31B TP=4, long prompts | 600 s | |
| 31B TP=8 throughput (2 prefill buckets, 7 decode batch sizes) | 721 s | 171 s |
| 31B TP=16, long prompts (4 prefill buckets) | 521 s | |
| 31B TP=32, long prompts (6 prefill buckets) | 641 s | |
| E4B / E2B | 430 s / 381 s | |
| 26B-A4B | 571 s | |

Each prefill bucket and each decode batch size is a compiled graph (about 1.5 to 3 minutes each at TP=4), so a
recipe with fewer buckets starts faster.

---

## Accuracy

The contrib checks every model against the Hugging Face reference (transformers 5.17 on CPU, BF16): Neuron's greedy
tokens are fed back through the reference, and at each position the margin is the reference's best logit minus its
logit for the Neuron token. 9 to 11 chat-templated prompts of 23 to 8,506 tokens (most of them longer than the
sliding window and prefilled in several chunks), 48 generated tokens each:

| Model / recipe | Agreement with the reference's argmax | Largest margin (logits) |
|---|---|---|
| Gemma 4 31B, TP=4 | 426-431 / 432 | 0.25-0.50 |
| Gemma 4 31B, TP=8 throughput recipe (7 prompts that fit 4,352 tokens) | 333 / 336 | 0.50 |
| Gemma 4 31B, TP=16 / TP=32 long-prompt recipes | 522 / 528, 523 / 528 | 0.75, 0.50 |
| Gemma 4 E4B, E2B | 430 / 432 each | 0.125 |
| Gemma 4 26B-A4B | 426 / 432 | 0.875 |

Every disagreement is a near-tie of the BF16 model (margin below one logit). The same near-ties are why greedy outputs
can differ between two recipes of the same model: a different prefill bucket or batch size changes the rounding of a
step, and the two outputs part where two tokens score almost the same. Hugging Face BF16 itself moves on these
positions with the number of CPU threads. Method and per-configuration tables: contrib README, "Accuracy".

---

## Gemma 3

The same package serves the Gemma 3 text decoders (`Gemma3ForConditionalGeneration` checkpoints; the vision tower is
not loaded): `google/gemma-3-4b-it`, `google/gemma-3-12b-it`, `google/gemma-3-27b-it`, and `google/gemma-3-1b-it` with
`--hf-overrides '{"architectures": ["Gemma3ForConditionalGeneration"]}'`. The checkpoints are gated (see step 3). For
`gemma-3-1b-it` (512-token window), the E2B / E4B note of step 6 applies: use `b546fc2` or later (verified on
2026-12-31 with the step 6 command and the 1B checkpoint: 7/7 at 3k-16k; 4/7 at `d7ea951`). The tested configuration,
TP=4 on a `trn2.3xlarge`:

```bash
vllm serve google/gemma-3-12b-it --served-model-name gemma3 --tensor-parallel-size 4 \
  --max-model-len 16384 --max-num-seqs 8 --max-num-batched-tokens 2048 --gpu-memory-utilization 0.85 \
  --no-enable-prefix-caching --async-scheduling \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [512, 2048], "num_seqs_buckets": [1, 4, 8],
     "on_device_sampling_config": {"all_greedy": true}}}'
```

Peak output tok/s at 1,024 / 128 with that configuration (2026-12-20, contrib README): Gemma 3 1B 1,003, 4B 510,
12B 226, 27B 50 (27B: `--gpu-memory-utilization 0.90` and `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.30`).
`google/gemma-3-1b-it` with the `--hf-overrides` above. Not re-run for this guide.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `Failed to schedule neff execution. status=4 Allocation Failure` during serving (the server started) | The KV cache leaves too little device memory for the compiled graphs' run-time scratch space. Lower `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` (for example 0.22 -> 0.15), or use fewer prefill buckets / decode batch sizes. |
| `NCC_EOOM001` while compiling | The prefill bucket is too large for the TP degree (for example 16384 at TP=4). Use the buckets of this guide. |
| E2B / E4B (or Gemma 3 1B) answer the long-prompt checks of step 7 with filler text or "I cannot provide a passcode" | The contrib is older than `b546fc2` (`git -C ~/vllm-neuron-gemma4 log -1`): check out `ac31711` (or any commit from `b546fc2` on), reinstall (step 2), and start with a new `VLLM_CACHE_ROOT` (see step 6). |
| The first start takes 10-20 minutes | Expected: the cold compile (see [Start times](#start-times)). Run the server in `tmux`. Later starts use the compile cache. |
| Compiler error with `Killed` / `F137` | Add swap (step 1). |
| `No EFA device found at /sys/bus/pci/devices/...` | `export NEURON_SKIP_EFA_AFFINITY=1`. |
| `Mismatch detected between Runtime configuration and NEFF`, or TP=4 does not fit | `export NEURON_LOGICAL_NC_CONFIG=2` before `vllm serve`; clear the compile cache if the first start ran without it. |
| The engine rejects the `Gemma4ForConditionalGeneration` architecture, or the check in step 2 prints `False` | `pip install -e contrib/models/gemma4` in this venv (step 2). |
| A `GEMMA4_*` switch from the contrib README seems to have no effect | The compile cache does not key on these switches. Point `VLLM_CACHE_ROOT` at a new directory when you change one. |
| `ImportError` from transformers after a `pip install` | Something upgraded `huggingface_hub` to 2.x; reinstall `huggingface_hub==1.33.0`. |
| 1k-token chat prompts are slower than expected on the TP=8 server | Check the prefill buckets: the chat template adds 13 tokens, so the small bucket must be at least 1,037 (the recipe uses 1152). |

---

## Credits

- The Gemma 4 31B contrib was first contributed to vllm-neuron by Matheus Oliveira
  ([`matheus-1618`](https://github.com/matheus-1618),
  [vllm-project/vllm-neuron#100](https://github.com/vllm-project/vllm-neuron/pull/100)), adapted from Gemma 4 work by
  **Armin Agha-Ebrahim** ([`arminagha1234-aws`](https://github.com/arminagha1234-aws)).
- **Armin Agha-Ebrahim** also designed the long-prompt prefill used here: calling the NKI Library `attention_cte`
  kernel at head_dim 256 and 512 and reading only the sliding window of earlier chunks, the fused QKV prefill
  projection at TP >= 8, and the NKI Library 2.31 CTE MLP kernel at TP=32. He has given permission to use his code and
  designs in the contrib.
- **Shreyans Dhankhar** ([`aws-sdhankhar`](https://github.com/aws-sdhankhar)) wrote the opt-in selective decode MoE
  kernel for 26B-A4B (`GEMMA4_MOE_DECODE=sel`). Its static slot loop with out-of-range-skipped expert DMAs follows the
  pattern of TrnRT ([RunanywhereAI/trnrt](https://github.com/RunanywhereAI/trnrt), Apache-2.0).
- Provenance of every vendored NKI Library kernel copy:
  [src/kernels/README.md](https://github.com/jimburtoft/vllm-neuron/blob/ac31711/contrib/models/gemma4/src/kernels/README.md).

## References

- Models: <https://huggingface.co/google/gemma-4-31B-it>, <https://huggingface.co/google/gemma-4-26B-A4B-it>,
  <https://huggingface.co/google/gemma-4-E4B-it>, <https://huggingface.co/google/gemma-4-E2B-it>
- Contrib model (open PR): <https://github.com/vllm-project/vllm-neuron/pull/306>; code at the pinned commit:
  <https://github.com/jimburtoft/vllm-neuron/tree/ac31711/contrib/models/gemma4>
- vLLM Neuron documentation: <https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/>
