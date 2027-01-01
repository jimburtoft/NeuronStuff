# Muse-Glimmer-30B on Trainium2 with vLLM-Neuron

Serve [`meta-models/Muse-Glimmer-30B`](https://huggingface.co/meta-models/Muse-Glimmer-30B), a dense 30B vision-language model (text, image and video in; text out), on one `trn2.3xlarge` with vLLM. There are two install paths:

| | **A. Recommended: Neuron SDK 2.34** | **B. Neuron SDK 2.33** |
|---|---|---|
| DLAMI | *Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0* | *Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.33.x* |
| vLLM / vllm-neuron | 0.32.0 / 0.32.0.1.4.0 (Model Runner V2) | 0.29.0 / 0.29.0.1.2.0 |
| Install | [`jimburtoft/vllm-neuron@muse-glimmer-0.32.1.4-v2`](https://github.com/jimburtoft/vllm-neuron/tree/muse-glimmer-0.32.1.4-v2): vllm-neuron 0.32.0.1.4.0 plus scheduler and runner changes (Model Runner V2), plus the model as a contrib package | [`jimburtoft/vllm-neuron@contrib/muse-glimmer-0.29`](https://github.com/jimburtoft/vllm-neuron/tree/contrib/muse-glimmer-0.29): vllm-neuron 0.29.0.1.2.0 plus the model and the same kinds of changes |
| 128 / 128 peak output | **2,376 tok/s** | 1,919 tok/s |
| 1024 / 1024 peak output | **2,416 tok/s** | not measured |
| Single request, time per output token | **18.9 ms** | 18.9 ms |
| GSM8K, chat, greedy | 96.1 % (all 1,319) | 93.0 % (200) |
| Long context (32k, FP8 KV), DFlash | not yet | yes |

Both branches add the same scheduler features to vllm-neuron, all opt-in through environment variables:
- sliding-window KV admission by the KV each request will actually use, and early free of out-of-window blocks;
- a fixed ring buffer per sliding-window layer group;
- packing several short prompts into one prefill step.

They also carry the model with FP8 MLP weights, an FP8 KV cache and NKI decode kernels. Path A adds two newer decode kernels: an FP8 `double_row` MLP with per-token FP8 activations, and the decode attention core from nki-library `main`. Use path A unless you need 32k prompts or DFlash, which so far are validated on path B only.

Steps 1, 2 and 4 are the same for both paths.

## 1. Launch an instance

- **Instance:** `trn2.3xlarge` (1 Trainium2 device, 4 logical NeuronCores at LNC=2).
- **AMI:** the DLAMI for your path (table above). To find its ID:
  ```bash
  aws ec2 describe-images --region <region> --owners amazon \
    --filters "Name=name,Values=Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34*" \
    --query 'sort_by(Images,&CreationDate)[-1].[ImageId,Name]' --output text
  # path B: use "...SDK 2.33*"
  ```
- **Disk:** 300 GB or more. The BF16 checkpoint is 56 GB.

## 2. Add swap (once per instance)

The DLAMI ships with no swap, and `neuronx-cc` can use a lot of host memory while it builds the TP=4 graphs. When it runs out, the error blames the compiler.

```bash
sudo dd if=/dev/zero of=/swapfile bs=1M count=65536 status=none
sudo chmod 600 /swapfile
sudo mkswap --force /swapfile     # --force is required on this kernel
sudo swapon /swapfile
free -g                            # about 63 GB swap
```

## 3. Install (pick one path)

### Path A: SDK 2.34

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate   # vllm 0.32.0 (the branch replaces vllm-neuron)

git clone -b muse-glimmer-0.32.1.4-v2 https://github.com/jimburtoft/vllm-neuron.git ~/vllm-neuron-muse
pip install --no-deps --force-reinstall ~/vllm-neuron-muse                          # vllm-neuron 0.32.0.1.4.0 + changes
pip install --no-deps --no-build-isolation -e ~/vllm-neuron-muse/contrib/models/muse_glimmer
rm -rf ~/.cache/neuron_libtorch     # the compile cache does not notice code changes; start clean

python -c "import vllm_neuron, muse_glimmer_neuron, os; from vllm_neuron import envs; print(os.path.dirname(muse_glimmer_neuron.__file__), hasattr(envs, 'VLLM_NEURON_SWA_RING'))"   # must print True
```

- **`--force-reinstall`** makes sure the branch replaces the DLAMI's vllm-neuron 0.32.0.1.3.0. The branch is based on the vllm-neuron `v0.32.0.1.4.0` tag, which uses the same vLLM 0.32.0.
- **`--no-deps`** keeps the DLAMI's pinned torch, vllm and nki.
- The previous path A branch, [`muse-glimmer-0.32-full`](https://github.com/jimburtoft/vllm-neuron/tree/muse-glimmer-0.32-full) (vllm-neuron 0.32.0.1.3.0, Model Runner V1), still works with the same serve command minus `VLLM_USE_V2_MODEL_RUNNER`; it is 4-5 % faster on 128-token prompts and equal elsewhere.
- The second `pip install` adds the model as a vLLM plugin (`muse_glimmer_neuron`). It is the contrib folder of [vllm-project/vllm-neuron#292](https://github.com/vllm-project/vllm-neuron/pull/292).

### Path B: SDK 2.33

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_29_0_1_2_0/bin/activate   # vllm 0.29.0, vllm-neuron 0.29.0.1.2.0

pip install --no-deps --force-reinstall "git+https://github.com/jimburtoft/vllm-neuron.git@contrib/muse-glimmer-0.29"
rm -rf ~/.cache/neuron_libtorch     # the compile cache does not notice code changes; start clean

python -c "import vllm_neuron.model.muse_glimmer as m, os; print(os.path.dirname(m.__file__))"
```

- **`--force-reinstall`** is required. The branch has the same version number as the DLAMI's plugin, so a plain `pip install` decides the requirement is satisfied and installs nothing.
- **`--no-deps`** keeps the DLAMI's pinned torch, vllm and nki.
- **Always `source .../activate`.** The plugin starts `neuronx-cc` from `PATH`.
- Optional: [`jimburtoft/nki-library@contrib/muse-glimmer-2.33`](https://github.com/jimburtoft/nki-library/tree/contrib/muse-glimmer-2.33) has the upstream form of the kernel fixes found during the port. The model runs on the stock nkilib without it. To use it, clone it and put its `src/nkilib_src` first on `PYTHONPATH` in every shell that runs `vllm serve`.

## 4. Download the model

The model is gated. Accept the license on its Hugging Face page first.

```bash
hf auth login
hf download meta-models/Muse-Glimmer-30B --local-dir ~/models/Muse-Glimmer-30B
# for DFlash (path B, section 6):
hf download meta-models/Muse-Glimmer-30B-assistant --local-dir ~/models/Muse-Glimmer-30B-assistant
curl -sLO https://raw.githubusercontent.com/jimburtoft/NeuronStuff/main/muse-glimmer-vllm-neuron/kv_scales.json
```

`kv_scales.json` holds per-layer V scales for the FP8 KV cache. They were calibrated on the HF BF16 model over 28 natural text prompts and 4 images. The K scale needs no calibration: K is stored after the model's weightless QK-norm, so it is bounded by sqrt(head_dim).

## 5A. Serve (path A, SDK 2.34)

**Recommended config: FP8 MLP weights, FP8 KV cache, 128 concurrent requests.**

```bash
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_SKIP_EFA_AFFINITY=1 MUSE_GLIMMER_IMPL=optimized
export MUSE_GLIMMER_FP8=mlp MUSE_GLIMMER_KV_SCALES=$PWD/kv_scales.json
export MUSE_GLIMMER_VIS_SMALL_BLOCK=1 MUSE_GLIMMER_VIS_MLP=nki MUSE_GLIMMER_VIS_LN=fused
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.21
export VLLM_NEURON_BARRIER_TIMEOUT=28800            # FP8 prefill graphs take long to compile
export VLLM_NEURON_SWA_REAL_ADMISSION=1 VLLM_NEURON_SWA_EARLY_FREE=1 VLLM_NEURON_SWA_RING=1
export VLLM_NEURON_MAX_PREFILLS_PER_BATCH=8
export MUSE_GLIMMER_ATTN_TKG=main MUSE_GLIMMER_MLP_TKG=dr   # the newer decode attention and FP8 double_row MLP kernels
export VLLM_USE_V2_MODEL_RUNNER=1                          # Model Runner V2

vllm serve ~/models/Muse-Glimmer-30B --served-model-name muse --tensor-parallel-size 4 \
  --max-model-len 8192 --max-num-batched-tokens 8192 --max-num-seqs 128 \
  --kv-cache-dtype fp8 --max-logprobs 0 --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' --mm-processor-kwargs '{"max_image_tokens": 1024}' \
  --reasoning-parser muse_glimmer \
  --additional-config '{
    "neuron_config": {"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048, 4096, 8192],
                      "num_seqs_buckets": [1, 2, 4, 8, 16, 32, 48, 64, 96, 128],
                      "decode_context_length_buckets": [1024, 2048, 4096],
                      "on_device_sampling_config": {"all_greedy": true}},
    "encoder_neuron_config": {"encoder_attention_block_size": 4096,
                              "num_encoder_input_buckets": [1024, 2048, 3072, 4096],
                              "encoder_cache_num_blocks": 8193, "tp_size": 4}}' \
  --port 8000
```

The first start compiles for about 100 minutes; later starts reuse `~/.cache/neuron_libtorch`.

- **Set the variables in the shell that runs `vllm serve`.** The API server and the engine processes both need `MUSE_GLIMMER_IMPL`. Without it, the package serves its plain-PyTorch reference implementation, validated only at `--max-model-len 2048` and one sequence.
- **`VLLM_USE_V2_MODEL_RUNNER=1`** selects Model Runner V2. The server log prints `standalone V2 Neuron model runner` and `SWA ring enabled on 3`; if either line is missing, the env var did not reach the server.
- **`NEURON_SKIP_EFA_AFFINITY=1`** is required on trn2.3xlarge, which has no EFA device. Without it vllm-neuron 0.32 stops at startup with `No EFA device found`.
- **Keep the hybrid KV cache manager on** (the vLLM default). With the sliding-window ring, `--disable-hybrid-kv-cache-manager` is 18 % slower.
- **Packed prefill and reproducibility.** With `VLLM_NEURON_MAX_PREFILLS_PER_BATCH=8`, a prompt's prefill runs in a step it shares with other prompts, so its numerics depend on what else is in that step. Greedy output is the same from run to run at a fixed request order, but under concurrent load it can differ between runs: measured with Mistral-7B on the same stack, 119/200 chat prompts gave identical 128-token outputs across two concurrency-64 runs (193/200 with packing off). The differences are bf16-rounding size, and accuracy is unchanged (98-99 % of tokens within 1 nat of an fp32 reference, either way). If you need bit-reproducible greedy output, unset `VLLM_NEURON_MAX_PREFILLS_PER_BATCH`. It costs throughput on short prompts.
- **KV cap 0.21.** The default (0.30) leaves no device memory for the compiled graphs.
- **`encoder_neuron_config`** replaces 0.29's `vision_neuron_config`. With `encoder_cache_num_blocks` 8193, the encoder cache holds 8192 merged image tokens, one token per block, which vllm-neuron 0.32 needs for 144-token video frames.

Measured on trn2.3xlarge with this config (`vllm bench serve`, random dataset, `--ignore-eos`, concurrency raised until throughput stopped growing; no failed requests):

| Workload (in / out tokens) | Output tok/s at concurrency 32 / 64 / 128 / 256 |
|---|---|
| 128 / 128 | 1,079 / 1,648 / 2,258 / **2,287** |
| 128 / 512 | 1,216 / 1,976 / 2,925 / **2,935** |
| 1024 / 256 | 802 / 1,079 / 1,307 / **1,308** |
| 1024 / 1024 | 1,097 / 1,691 / 2,324 / **2,329** |
| 2048 / 128 | 383 / 436 / 468 / **469** |
| 2048 / 512 | 793 / 1,056 / 1,272 / **1,274** |

- This table was measured before the branch raised the decode attention K-gather batch (`MUSE_GLIMMER_K_DMA_CAP`, default now 64; set 32 for the old behaviour). With 64 and the two later decode-attention changes now on by default (`MUSE_GLIMMER_ATTN_VACT_GROUP`, `MUSE_GLIMMER_ATTN_VIDX_EARLY`), 128 / 128 peaks at 2,376 tok/s, 1024 / 1024 at 2,416 and 2048 / 512 at 1,301 (TPOT at concurrency 128: 45.8 ms instead of 47.7); GSM8K-1319 96.1 %.
- Time per output token at concurrency 1 / 16 / 32 (128 / 512): 18.9 / 22.5 / 25.7 ms.
- GSM8K (all 1,319 test questions, chat, greedy, at 64 concurrent): 96.1 %.
- **`MUSE_GLIMMER_MLP_TKG=dr`** quantizes the decode MLP activations to FP8 per token. On GSM8K-1319 it scored 96.1 % against 96.4 % without it (no significant difference, paired test). Unset it for the closest match to the BF16-activation MLP; peak throughput is about 9 % lower.
- **`decode_context_length_buckets` [1024, 2048, 4096]** lets short contexts skip the full 4096-token KV read in the full-attention layers (+8 % peak). A longer list does not fit device memory at this KV cap.

The model's switches are environment variables; the full list is in the [contrib model README](https://github.com/jimburtoft/vllm-neuron/blob/muse-glimmer-0.32.1.4-v2/contrib/models/muse_glimmer/README.md). Keep `MUSE_GLIMMER_KV_PACKED` off: the packed FP8 K layout makes single-request decode 4x slower at this sliding-window size.

### Without the fork: the released vLLM-Neuron 0.32 plugin

To keep the DLAMI's vllm-neuron 0.32.0.1.3.0 unchanged, install only the model package. It is the contrib folder of [vllm-project/vllm-neuron#292](https://github.com/vllm-project/vllm-neuron/pull/292) (branch [`jimburtoft/vllm-neuron@muse-glimmer-optimized-032`](https://github.com/jimburtoft/vllm-neuron/tree/muse-glimmer-optimized-032)). It has no scheduler changes, so concurrency is lower:

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate
git clone -b muse-glimmer-optimized-032 https://github.com/jimburtoft/vllm-neuron.git ~/vllm-neuron-contrib
pip install --no-deps --no-build-isolation -e ~/vllm-neuron-contrib/contrib/models/muse_glimmer
```

Serve with the recipe in that folder's [README](https://github.com/jimburtoft/vllm-neuron/blob/muse-glimmer-optimized-032/contrib/models/muse_glimmer/README.md). Measured on trn2.3xlarge with that recipe:

| | Released plugin + model package | Path A |
|---|---|---|
| 128 / 128 peak output | 796 tok/s (concurrency 64) | 2,389 tok/s |
| 1024 / 1024 peak output | 994 tok/s (concurrency 64) | 2,334 tok/s |
| Single request, time per output token | 18.8 ms | 18.4 ms |
| GSM8K (chat, greedy) | 93.5 % (200) | 96.1 % (1,319) |

The recipe differs from path A in three ways:
- `--max-num-seqs 64`.
- `--disable-hybrid-kv-cache-manager`. Without the ring, the hybrid manager costs about 10 % per decode step.
- `MUSE_GLIMMER_SWA_MODEL_TRIM=3072`. With the hybrid manager off, the runner no longer trims the sliding-window layers' decode block table to the window, so the model does it. This adds 3-5 % throughput, and it has no effect in path A.

## 5B. Serve (path B, SDK 2.33)

**Recommended config: FP8 MLP weights, FP8 KV cache, 128 concurrent requests.**
- MLP weights are quantized from the BF16 checkpoint at load time, per output channel.
- The three `VLLM_NEURON_SWA_*` settings admit requests by the KV they will actually use, free out-of-window sliding-window blocks after prefill, and keep a fixed ring per sliding-window layer group. KV memory then no longer limits concurrency.
- `VLLM_NEURON_MAX_PREFILLS_PER_BATCH=8` packs up to 8 short prompts into one prefill step.

```bash
export NEURON_SKIP_EFA_AFFINITY=1 VLLM_NEURON_SWA_ALIGN_TOKENS=4096
export MUSE_GLIMMER_FP8=mlp MUSE_GLIMMER_KV_SCALES=$PWD/kv_scales.json
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.21
export VLLM_NEURON_BARRIER_TIMEOUT=14400            # FP8 prefill graphs take long to compile
export VLLM_NEURON_SWA_REAL_ADMISSION=1 VLLM_NEURON_SWA_EARLY_FREE=1 VLLM_NEURON_SWA_RING=1
export VLLM_NEURON_MAX_PREFILLS_PER_BATCH=8
export MUSE_GLIMMER_VIS_SMALL_BLOCK=1 MUSE_GLIMMER_VIS_MLP=nki MUSE_GLIMMER_VIS_LN=fused

vllm serve ~/models/Muse-Glimmer-30B --served-model-name muse --tensor-parallel-size 4 \
  --max-model-len 8192 --max-num-seqs 128 --max-num-batched-tokens 8192 \
  --kv-cache-dtype fp8 --max-logprobs 0 --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' --mm-processor-kwargs '{"max_image_tokens": 1024}' \
  --reasoning-parser muse_glimmer \
  --additional-config '{
    "neuron_config": {"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048, 4096, 8192],
                      "num_seqs_buckets": [1, 2, 4, 8, 16, 32, 48, 64, 96, 128],
                      "decode_context_length_buckets": [4096],
                      "on_device_sampling_config": {"all_greedy": true}},
    "vision_neuron_config": {"vision_attention_block_size": 4096,
                             "num_vision_tokens_buckets": [1024, 2048, 3072, 4096],
                             "encoder_cache_num_blocks": 129, "tp_size": 4}}' \
  --port 8000
```

The first start compiles every graph and takes a while; later starts reuse `~/.cache/neuron_libtorch`.

Measured on trn2.3xlarge with this config (`vllm bench serve`, random dataset, `--ignore-eos`, concurrency raised until throughput stopped growing; no failed requests):

| Workload (in / out tokens) | Peak output tok/s (concurrency) |
|---|---|
| 128 / 128 | 1,919 (256) |
| 128 / 512 | 2,300 (256) |
| 1024 / 256 | 1,207 (256) |
| 2048 / 128 | 477 (256) |
| 2048 / 512 | 1,208 (256) |
| 896x672 image + 256 / 128 | 366 (256) |

- Time per output token at a decode batch of 1 / 32 / 64 / 128: 18.9-19.1 / 27-29 / 34.8 / 52.5 ms.
- TTFT at 1k / 4k / 8k prompt tokens: 118 / 419 / 826 ms.
- GSM8K (200 questions, chat, greedy, at 128 concurrent): 93.0 %.

**Settings that matter:**
- **KV cap.** The default `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION` (0.30) leaves no device memory for the compiled graphs, and the server fails to load. At `--max-num-seqs 128`, 0.27 runs out of runtime DMA memory on 6000-token prompts late in a full load test; 0.21 is clean and has the same peak throughput.
- **Encoder cache.** 129 blocks of 128 tokens hold the encoder output of 128 concurrent small images. Too few gives `Encoder cache full` and the engine stops.
- **Validate before changing caps or buckets.** Runtime DMA buffers are allocated the first time each graph runs, so a short test can pass while full load fails with `status=4`. After changing the KV cap, `--max-num-seqs` or the bucket lists, run a load test that touches every bucket.
- **`VLLM_NEURON_SWA_ALIGN_TOKENS=4096`** makes sliding-window decode move larger KV chunks (+12-14 % throughput under load). Keep it below `--max-model-len`.
- **Videos** can use up to 96 frames at `--max-model-len 8192`. They need `"video": 1` in `--limit-mm-per-prompt` and a vision bucket large enough for the frame count. See the [model README](https://github.com/jimburtoft/vllm-neuron/blob/contrib/muse-glimmer-0.29/vllm_neuron/model/muse_glimmer/README.md).
- **BF16 instead of FP8** (output closest to the HF reference):
  - remove `MUSE_GLIMMER_FP8`, `MUSE_GLIMMER_KV_SCALES`, `--kv-cache-dtype fp8` and the three `VLLM_NEURON_SWA_*` settings;
  - set `VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.15` and `--max-num-seqs 16`;
  - use `"num_seqs_buckets": [1, 2, 4, 8, 16]`;
  - this gives 27 ms per output token and 184-455 peak output tok/s.

### Long context (path B): 32k prompts

Prefill runs in 8192-token chunks; the model reads the earlier chunks from the FP8 cache. Change these flags in the command above:

```bash
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.10
unset VLLM_NEURON_SWA_RING VLLM_NEURON_MAX_PREFILLS_PER_BATCH   # the ring needs single-shot prefill
#   --max-model-len 32768 --max-num-batched-tokens 8192 --max-num-seqs 32
#   "decode_context_length_buckets": [4096, 8192, 16384]
#   "num_seqs_buckets": [1, 2, 4, 8, 16, 32]
```

- Passkey retrieval at 4k / 8k / 16k / 32k: 24 / 24.
- TTFT at 4k / 8k / 16k / 32k prompt tokens: 548 / 1,072 / 2,129 / 4,245 ms.
- Time per output token at a decode batch of 1, at 4k to 32k context: 19.2-20.1 ms.
- Peak output tok/s: 316 (4096 / 256), 192 (8192 / 256), 102 (16384 / 256), 51 (32000 / 256).
- A BF16 KV cache does not fit the long-prompt load at 8k and above.

## Test the server

```bash
python - <<'PY'
import base64, io, json, urllib.request
from PIL import Image, ImageDraw
img = Image.new("RGB", (896, 672), "white"); d = ImageDraw.Draw(img)
d.ellipse((100, 100, 400, 400), fill="red"); d.rectangle((500, 200, 800, 550), fill="blue")
buf = io.BytesIO(); img.save(buf, format="PNG")
url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
body = {"model": "muse", "max_tokens": 256, "messages": [{"role": "user", "content": [
    {"type": "image_url", "image_url": {"url": url}}, {"type": "text", "text": "Describe this image."}]}]}
req = urllib.request.Request("http://localhost:8000/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
msg = json.load(urllib.request.urlopen(req))["choices"][0]["message"]
print(msg.get("content") or msg.get("reasoning_content"))
PY
```

## 6. Optional: DFlash speculative decoding (path B, lower latency at low concurrency)

DFlash was validated with vLLM's offline engine. This is the configuration that was measured:

```python
import os
os.environ.update(MUSE_GLIMMER_FP8="mlp", VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION="0.10",
                  VLLM_NEURON_SWA_REAL_ADMISSION="1", VLLM_NEURON_SWA_EARLY_FREE="1",
                  VLLM_NEURON_SWA_ALIGN_TOKENS="4096", VLLM_NEURON_BARRIER_TIMEOUT="14400",
                  NEURON_SKIP_EFA_AFFINITY="1")
from vllm import LLM, SamplingParams

llm = LLM(model=os.path.expanduser("~/models/Muse-Glimmer-30B"), tensor_parallel_size=4,
          max_model_len=8192, max_num_batched_tokens=2048, max_num_seqs=16, enable_prefix_caching=False,
          speculative_config={"method": "dflash", "num_speculative_tokens": 15,
                              "model": os.path.expanduser("~/models/Muse-Glimmer-30B-assistant")},
          additional_config={"mm_language_model_only": True,
                             "neuron_config": {"num_batched_tokens_buckets": [512, 2048],
                                               "num_seqs_buckets": [1, 4, 8, 16],
                                               "on_device_sampling_config": {"all_greedy": True}}},
          limit_mm_per_prompt={"image": 0, "video": 0})
out = llm.generate(["Explain how a heat pump works."], SamplingParams(max_tokens=256, temperature=0))
print(out[0].outputs[0].text)
```

On natural text the drafter averages about 4.1 accepted tokens per step (256 output tokens):

| Concurrency | Recommended server (no DFlash) | DFlash |
|---|---|---|
| 1 | 52 tok/s | 133 tok/s |
| 4 | 133 tok/s | 294 tok/s |
| 8 | 337 tok/s | 377 tok/s |
| 16 | 631 tok/s | 459 tok/s |

**Scope:**
- **Latency, not maximum throughput.** DFlash runs with a smaller KV cap and stops helping above about 8 concurrent requests. For mixed traffic, run both servers and route by load.
- **DFlash with the FP8 KV cache does not fit** in device memory on trn2.3xlarge. Keep the KV cache BF16 for DFlash. The admission and early-free settings work with it; the ring does not.
- **Text only:** images with DFlash have not been tested.
- **Offline engine only:** `vllm serve` with DFlash was not separately validated.
- **Path A:** DFlash with this model has not been validated on vllm-neuron 0.32 yet.

## Accuracy

Greedy output was compared with Hugging Face transformers in BF16 on 66 prompts (43 text, 17 image, 6 video), 16 tokens each:

| Config | Prompts with all 16 tokens equal to HF |
|---|---|
| FP8 MLP + FP8 KV + FP8 decode-MLP activations (path A, recommended) | 60/66 (57/66 on the Model Runner V1 branch) |
| FP8 MLP + FP8 KV (released plugin + model package) | 58/66 |
| BF16 (path B) | 66/66 |
| FP8 MLP (path B) | 61-63/66 |
| FP8 MLP + FP8 KV (path B) | 58-59/66 |

- The prompt token ids and the first generated token matched HF on every prompt in every config.
- Every divergence was a near-tie: HF's top two tokens were within the FP8 noise. The path A recommended config quantizes the decode MLP activations to FP8 too (`MUSE_GLIMMER_MLP_TKG=dr`); its 6 divergences are all near-ties, and its GSM8K (1,319 questions) is within 0.3 points of the BF16-activation MLP.
- FP8 is close to BF16 but not identical, so run a task-level eval on your data before relying on it.
- With packed prefill on (path A recommended config, path B as well), greedy output under concurrent load is not bit-reproducible between runs; see "Packed prefill and reproducibility" in 5A.

## Limitations

- Tested only on trn2.3xlarge at TP=4 with prefix caching off. Context lengths tested: 8192 (paths A and B) and 32768 (path B).
- DFlash has not been tested together with the FP8 KV cache or with images.
- Changing the KV cap, `--max-num-seqs` or the bucket lists recompiles every graph.
