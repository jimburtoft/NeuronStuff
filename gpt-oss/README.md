# Running GPT-OSS-20B on Trainium2 with vLLM + vllm-neuron (Neuron SDK 2.34)

Tested on Trainium2 with the public **Neuron SDK 2.34 DLAMI**
(`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`): vllm 0.32.0, vllm-neuron 0.32.0.1.3.0,
driver 2.32.6.0, runtime 2.36.8.0, neuronx-cc 2.29.16866.0, nki 0.8.0. Every command below was re-run as written
on a fresh `trn2.3xlarge` from that DLAMI on 2026-12-05. The detailed measurements in this guide are from
2026-12-04, on the same 2.34 packages installed on an older DLAMI.

For SDK 2.33 (vllm-neuron 0.29), use the
[2.33 version of this guide](https://github.com/jimburtoft/NeuronStuff/blob/3607426/gpt-oss/README.md).

The DLAMI's stock vllm-neuron runs GPT-OSS on Trainium2 in BF16 only, and needs `--hf-overrides`. This guide
installs two public branches on top of the DLAMI's vLLM environment:

| Branch | What it is |
|---|---|
| [`jimburtoft/vllm-neuron@gptoss-trn2-perf-0.32`](https://github.com/jimburtoft/vllm-neuron/tree/gptoss-trn2-perf-0.32) | vllm-neuron 0.32.0.1.3.0 (the DLAMI's version) plus the GPT-OSS changes: FP8 expert weights, packed prefill, EAGLE3 and FP8 KV cache fixes, and start-up fixes |
| [`jimburtoft/nki-library@gptoss-trn2-perf-2.34`](https://github.com/jimburtoft/nki-library/tree/gptoss-trn2-perf-2.34) | NKI Library 2.34 plus changes to the MoE decode, MoE prefill and attention kernels. See [`GPT_OSS_TRN2_PATCHES.md`](https://github.com/jimburtoft/nki-library/blob/gptoss-trn2-perf-2.34/GPT_OSS_TRN2_PATCHES.md) |

**Install both.** With `"quantization": "fp8"`, the DLAMI's own NKI Library gives wrong output when 33-64
requests decode at once (see [Notes](#notes)).

Compared with the DLAMI's stock plugin (BF16), same instance:

- **Served throughput 1.6-2.0x** with FP8 (1,317 vs 664 tokens/s at 64 concurrent requests and 128-token prompts).
- **Packed prefill**: 2,140 tokens/s at 64 concurrent requests with 64-token prompts.
- **EAGLE3 speculative decoding works.** On the stock 2.34 plugin it fails to compile for GPT-OSS on Trainium2.
- **FP8 KV cache**: 1.51M tokens of KV cache, twice the BF16 cache, at the same speed.
- **No `--hf-overrides` and no `NEURON_SKIP_EFA_AFFINITY`** needed. The published checkpoint starts as is.
- **GSM8K accuracy**: 0.896 with FP8 (stock BF16 plugin: 0.876).
- **16K context** works with the same branches (needle retrieval to 15K tokens, GSM8K 0.884). See [16K context](#optional-16k-context---max-model-len-16384).

### Why a branch, and for how long

The two branches carry fixes that are not in the SDK 2.34 release yet. Keep using them until the fixes ship in a
Neuron SDK release. This guide will say when you can switch back to the stock DLAMI plugin.

| Change | Where it is going |
|---|---|
| Load the published checkpoint without `--hf-overrides` | Upstream vllm-neuron [PR #293](https://github.com/vllm-project/vllm-neuron/pull/293) |
| EAGLE3 compiles for GPT-OSS on Trainium2 (`NCC_INKI016` fix) | Upstream vllm-neuron [PR #294](https://github.com/vllm-project/vllm-neuron/pull/294) |
| FP8 expert weights, FP8 prefill, packed prefill, the FP8 KV cache and EAGLE3 + packed prefill | Submitted to the Neuron team's vllm-neuron for a future release |
| NKI Library kernel changes, including the fix for wrong FP8 output at 33-64 concurrent requests | Submitted to the Neuron team's NKI Library for a future release |

---

## 1. Launch the instance

| Setting | Value |
|---|---|
| Instance type | `trn2.3xlarge` (1 Trainium2 device, 4 logical NeuronCores at LNC=2) |
| AMI name | **`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`** |
| Neuron SDK | **2.34** |
| Disk | **300 GB gp3** minimum (600 GB if you keep several compile caches) |

`trn2` instances need a **Capacity Block** (or Spot, where it is offered).

AMI IDs (verified 2026-12-05):

| Region | AMI ID |
|---|---|
| us-east-1 (N. Virginia) | `ami-0eb873e0a67ff2520` |
| us-east-2 (Ohio) | `ami-0b114be441c84875d` |
| us-west-2 (Oregon) | `ami-00e8f7fb2071b6851` |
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

The DLAMI ships with **no swap**, and `neuronx-cc` can use 40+ GB of host RAM per graph. When it runs
out of memory, the error blames the compiler, not memory.

```bash
sudo dd if=/dev/zero of=/swapfile bs=1M count=65536 status=none
sudo chmod 600 /swapfile
sudo mkswap --force /swapfile     # --force is REQUIRED on this kernel; without it mkswap silently does nothing
sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab   # keep it after a reboot
free -g                            # confirm ~63 GB swap
```

On a fresh gp3 volume this takes 5-15 minutes. `mkswap` waits for the 64 GB file to reach disk. It is not hung.

---

## 2. Install the two branches into the DLAMI's vLLM environment

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate

pip install --no-deps --force-reinstall "git+https://github.com/jimburtoft/vllm-neuron.git@gptoss-trn2-perf-0.32"
pip install --no-deps --force-reinstall "git+https://github.com/jimburtoft/nki-library.git@gptoss-trn2-perf-2.34"
rm -rf ~/.cache/neuron_libtorch     # the compile cache does not notice kernel changes; start clean
```

Check that both took effect:

```bash
python -c "
from nkilib.core.moe.moe_tkg import selective_expert_impl as m
import vllm_neuron.vllm.platform as p
from nkilib.core.moe.moe_cte import bwmm_shard_on_I as c
from nkilib.core.moe.moe_tkg import mlp_tkg_down_projection_lhs_rhs_swap as d
import inspect
print('patched kernels:', getattr(m, 'SUPPORTS_GATE_UP_MAJOR', False) and getattr(c, 'SUPPORTS_GATE_UP_MAJOR', False))
print('FP8 decode fix: ', 'psum_tiles.start_offset' in inspect.getsource(d))
import nkilib.experimental.transformer.attention_block_tkg as a
print('EAGLE3 fix:     ', 'if S_tkg == 1:' in inspect.getsource(a))
print('patched plugin: ', hasattr(p.NeuronPlatform, '_cap_memory_for_gpt_oss_fp8'))"
# patched kernels: True
# FP8 decode fix:  True
# EAGLE3 fix:      True
# patched plugin:  True
```

Why the flags matter:

- **`--force-reinstall` is required for vllm-neuron.** The branch has the same version number as the
  DLAMI's plugin (`0.32.0.1.3.0`). A plain `pip install git+...` builds the branch, decides the
  requirement "is already satisfied", and **installs nothing**. You would run the stock plugin
  without knowing.
- **`--no-deps`** keeps the DLAMI's pinned torch, vllm and nki versions.
- **Always `source .../activate`.** Calling `/opt/.../bin/python` directly fails at the first compile
  (`posix_spawn failed: No such file or directory`), because the plugin starts `neuronx-cc` from `PATH`.

Versions in the environment after the install:

| Component | Version |
|---|---|
| vllm | `0.32.0` |
| vllm-neuron | `0.32.0.1.3.0` (branch `gptoss-trn2-perf-0.32`) |
| nki | `0.8.0` |
| NKI Library | branch `gptoss-trn2-perf-2.34` |
| neuronx-cc | `2.29.16866.0` |
| torch | `2.13.0+cpu` |
| Neuron driver / runtime | `2.32.6.0` / `2.36.8.0` |

---

## 3. Download the model

```bash
hf download openai/gpt-oss-20b --local-dir ~/models/gpt-oss-20b --exclude "original/*" --exclude "metal/*"
```

`original/` and `metal/` are other formats and are not used.

---

## 4. Serve it

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate
export NEURON_LOGICAL_NC_CONFIG=2

vllm serve ~/models/gpt-oss-20b \
  --tensor-parallel-size 4 \
  --max-model-len 8192 \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 64 \
  --block-size 128 \
  --no-enable-prefix-caching \
  --additional-config '{"neuron_config": {
      "quantization": "fp8",
      "num_batched_tokens_buckets": [128, 256, 512, 1024, 2048],
      "decode_context_length_buckets": [1024, 2048, 4096, 7168],
      "on_device_sampling_config": {"all_greedy": true}}}'
```

**`NEURON_LOGICAL_NC_CONFIG=2` is required.** vllm-neuron 0.32 defaults to LNC=1 (8 logical cores, two per
HBM bank). There, the TP=4 FP8 model does not fit and the server fails at load with `nrt_tensor_allocate status=4`.

**The first start compiles for about 35-60 minutes** (53 minutes on a fresh trn2.3xlarge from the 2.34 DLAMI). Run it in
`tmux` or `screen`. Later starts reuse the compile cache (`~/.cache/neuron_libtorch`). The server is ready
when the log shows `Application startup complete`.

What the settings do:

| Setting | Why |
|---|---|
| `--tensor-parallel-size 4` | Uses all 4 cores of the device. This is the fastest layout we measured. |
| `"quantization": "fp8"` | Stores the expert weights as FP8 (converted exactly from the MXFP4 checkpoint), so decode reads half as many bytes. With the NKI Library branch, prefill also runs from the FP8 weights, so the full memory budget goes to the KV cache (755,920 tokens, about 92 full-length 8K requests). The log line `GPT-OSS FP8 prefill: FP8 experts (no BF16 copy)` confirms it. |
| `--max-num-batched-tokens 2048` + `num_batched_tokens_buckets` | Prompts are processed in chunks of up to 2048 tokens, and the buckets compile smaller prefill graphs so a short prompt does not pay for a 2048-token chunk. Each bucket must be a multiple of 128, and the last must equal `--max-num-batched-tokens`. |
| `decode_context_length_buckets` | Compiles decode at several context lengths, so short requests do not pay for `max_model_len` on every step. |
| `"all_greedy": true` | Skips the general sampler. Remove it if you need temperature or top-p sampling. |
| `--no-enable-prefix-caching` | Our main numbers are without prefix caching. It works, also together with packed prefill (below). |
| `--max-num-seqs 64` | Throughput peaks at about 64 concurrent requests with the BF16 KV cache. With the FP8 KV cache (below) use 128. |

Query it:

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "'$HOME'/models/gpt-oss-20b",
  "messages": [{"role": "user", "content": "Explain in two sentences why the sky appears blue."}],
  "max_tokens": 256}' | python -m json.tool
```

For offline (Python) use, see [`gpt_oss_run.py`](./gpt_oss_run.py). It uses the same settings, sets
`NEURON_LOGICAL_NC_CONFIG=2` itself, checks that both branches are installed, and sends three chat prompts
through `llm.chat()`. Use `llm.chat()` (or the OpenAI server) for questions. `llm.generate()` on a raw string
skips the chat template, so the model continues the text instead of answering it.

On a trn2.48xlarge, pin a server to one device with `NEURON_VISIBLE_DEVICES=0-3` (logical cores 0-3).

---

### Optional: packed prefill for short prompts

With many short prompts arriving together, set `VLLM_NEURON_MAX_PREFILLS_PER_BATCH=16` before `vllm serve`
(same command as above). One prefill step then processes several whole prompts instead of one, up to 2,048
tokens in total. Each prompt still attends only to itself. Longer prompts are split into chunks and run on their
own as before. It is off unless you set the variable. The first start compiles a second prefill graph per bucket.

Random prompts, 128 output tokens, output tokens/s (time to first token, p50):

| Prompt tokens, concurrent requests | Without packing | **With packing** |
|---|---:|---:|
| 64, 16 | 679 (371 ms) | **828 (141 ms)** |
| 64, 64 | 1,349 (1,399 ms) | **2,140 (351 ms)** |
| 512, 16 | 616 (536 ms) | **703 (342 ms)** |
| 512, 64 | 1,133 (1,987 ms) | **1,488 (1,137 ms)** |

- GSM8K-CoT (250 questions) scored 0.880 with packing and 0.896 without. Prompts that share a step can change
  greedy output in the last bits, so outputs are not always identical to an unpacked run.
- It also works with prefix caching (`--enable-prefix-caching`): steps of fresh prompts are packed, and a
  prompt with a prefix-cache hit runs on its own. With `--enable-prefix-caching` and packing on, the same
  random-prompt runs gave 828 / 2,148 tokens/s at 64-token prompts and 705 / 1,430 at 512-token prompts (16 / 64
  concurrent requests), GSM8K 0.892.
- It also helps up to 2,048-token prompts at 64 concurrent requests: +16 % at 1,024 tokens (1,082 vs 932) and +4 % at
  2,048 (697 vs 670). It changes nothing at 4,000 tokens or with one request at a time.
- It turns itself off (with a log line) with LoRA or structured outputs.

---

### Optional: EAGLE3 speculative decoding

A small public draft model,
[`RedHatAI/gpt-oss-20b-speculator.eagle3`](https://huggingface.co/RedHatAI/gpt-oss-20b-speculator.eagle3), proposes
one token ahead and the target model checks it in the same step. Greedy output is unchanged.

```bash
vllm serve ~/models/gpt-oss-20b \
  --tensor-parallel-size 4 \
  --max-model-len 4096 \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 16 \
  --block-size 128 \
  --no-enable-prefix-caching \
  --additional-config '{"neuron_config": {
      "quantization": "fp8",
      "num_batched_tokens_buckets": [128, 256, 512, 1024, 2048],
      "decode_context_length_buckets": [1024, 2048],
      "num_seqs_buckets": [1, 4, 16],
      "on_device_sampling_config": {"all_greedy": true}}}' \
  --speculative-config '{"method": "eagle3", "model": "RedHatAI/gpt-oss-20b-speculator.eagle3", "num_speculative_tokens": 1}'
```

(With `NEURON_LOGICAL_NC_CONFIG=2` set, as in step 4.) Chat prompts, 256 output tokens, output tokens/s:

| Concurrent requests | 1 | 4 | 16 |
|---|---:|---:|---:|
| **EAGLE3** | **225** | **420** | **959** |
| EAGLE3 + packed prefill (`VLLM_NEURON_MAX_PREFILLS_PER_BATCH=8`) | 227 | 372 | **1,045** |

- About 69 % of the drafted tokens were accepted. GSM8K-CoT (250 questions) scored 0.896 with EAGLE3.
- `"num_speculative_tokens": 3` is a little faster on 2.34 with prompts that end naturally (chat and math, about
  380 output tokens, 2026-12-11): 243 / 474 / 1,064 tokens/s at 1 / 4 / 16 requests against 246 / 440 / 946 with 1,
  and 220 / 428 / 1,025 with 2. On SDK 2.33 with forced 256-token outputs, 2 was slower than 1. Both are safe choices.
- Above 16 concurrent requests the gain shrinks. With `--max-num-seqs 64` and `"num_seqs_buckets": [1, 4, 16, 32, 64]`
  (no packing), EAGLE3 gave 932 / 1,358 / 1,525 tokens/s at 16 / 32 / 64 requests against 714 / 1,159 / 1,588 without it
  (+31 % / +17 % / -4 %). Use EAGLE3 up to about 32 concurrent requests. Not measured with `max_model_len` above 4096.
- **The stock 2.34 plugin does not compile EAGLE3 for GPT-OSS** on Trainium2: the verify graph fails with
  `NCC_INKI016 Cannot resize cache blocks for block KV`. The branch sizes the sliding-window block table for the
  speculative-decoding row buckets.
- EAGLE3 + packed prefill: the branch waits for each packed prefill step to finish before the next step is
  dispatched. Without that wait, the engine could hang (`RPC call to sample_tokens timed out`) on the first
  packed step after start. With the branch: 0 hangs in 11 starts on SDK 2.34 (0 in 34 on SDK 2.33). Throughput is the
  same after a restart: 1,039-1,054 tokens/s at 16 requests on a cold start and on three warm restarts. The first
  benchmark run after any start is about 7 % lower, so warm up before you measure.

**`HarmonyError` / HTTP 500 in fixed-length chat benchmarks.** If a benchmark forces the output length on
`/v1/chat/completions` (`ignore_eos: true` past the model's natural end), gpt-oss repeats `<|return|>` and the chat
parser fails with `Unexpected token 200002 while expecting start token 200006`. This is vLLM / Harmony behaviour, not
a Neuron fault, and normal requests do not hit it. For fixed-length runs use `vllm bench serve --dataset-name random`
or `/v1/completions`.

---

### Optional: FP8 KV cache for long requests

Add `--kv-cache-dtype fp8` to the step 4 command and `"fp8_packed_kv": true,` inside `neuron_config`. The KV cache
then holds twice as many tokens (1,511,925 instead of 755,920 on trn2.3xlarge), at the same speed.

Random prompts, 128 output tokens, output tokens/s:

| Prompt tokens, concurrent requests | BF16 KV cache | FP8 KV cache |
|---|---:|---:|
| 512, 16 | 616 | 620 |
| 512, 64 | 1,133 | 1,155 (+2 %) |
| 4,000, 16 | 300 | 306 (+2 %) |
| 4,000, 64 | 384 | 394 (+3 %) |

- It helps most when the BF16 cache cannot hold all running requests: long prompts, long outputs, many requests.
  With `--max-num-seqs 128`, 6,000-token prompts and 1,024 output tokens:

  | Concurrent requests | BF16 KV cache | FP8 KV cache |
  |---|---:|---:|
  | 32 | 789 | 882 (+12 %) |
  | 64 | 966 | 1,122 (+16 %) |
  | 128 | 789 | **1,196 (+51 %)** |

- **With the FP8 KV cache, 128 concurrent requests beats 64.** At 128-token prompts it gave 1,426 tokens/s at 128
  requests against 1,323 at 64. With the BF16 cache, 128 is slower than 64 (1,172 vs 1,296). So use
  `--max-num-seqs 128` together with the FP8 KV cache, and 64 without it. GSM8K-CoT at 128 concurrent requests: 0.884.
- GSM8K-CoT (250 questions) scored 0.864. Greedy output starts to differ from the BF16 cache after a few dozen
  tokens, as expected for an 8-bit cache.
- It works with EAGLE3 and packed prefill together: 219 / 420 / 1,022 tokens/s at 1 / 4 / 16 concurrent requests
  (chat prompts, 256 output tokens), GSM8K 0.892.

---

### Optional: 16K context (`--max-model-len 16384`)

The same branches serve 16K-token requests with no code changes. Recommended command (FP8 KV cache, see the
notes below the table for why):

```bash
vllm serve ~/models/gpt-oss-20b \
  --tensor-parallel-size 4 \
  --max-model-len 16384 \
  --max-num-batched-tokens 2048 \
  --max-num-seqs 128 \
  --block-size 128 \
  --no-enable-prefix-caching \
  --kv-cache-dtype fp8 \
  --additional-config '{"neuron_config": {
      "quantization": "fp8",
      "fp8_packed_kv": true,
      "num_batched_tokens_buckets": [128, 256, 512, 1024, 2048],
      "decode_context_length_buckets": [1024, 2048, 4096, 8192, 12288],
      "on_device_sampling_config": {"all_greedy": true}}}'
```

(With `NEURON_LOGICAL_NC_CONFIG=2` set, as in step 4.) Compared with step 4, this sets `--max-model-len 16384`, a
decode bucket list for 16K, and the FP8 KV cache. For the BF16 KV cache, drop `--kv-cache-dtype fp8` and
`"fp8_packed_kv": true` and use `--max-num-seqs 64`. Every value in `decode_context_length_buckets` must be below
`--max-model-len`. The full 16K context is always compiled as the last bucket. EAGLE3 also works at 16K (below).

Checked on a fresh trn2.3xlarge from the 2.34 DLAMI (2026-12-09):

- **Correct to 15K tokens.** A fact was hidden at 2-98 % depth in prompts of about 7K, 13K, 15K and 15.4K tokens,
  and the model was asked for it. It found the fact every time: 21 of 21, across the BF16 KV cache, the FP8 KV cache and EAGLE3.
- **GSM8K-CoT (250 questions):** 0.880 with the BF16 KV cache, 0.884 with the FP8 KV cache, 0.872 with EAGLE3.
  The 8K numbers are 0.864-0.896, so accuracy is the same.
- **KV cache:** 914,571 tokens (55 full-length 16K requests at once). With the FP8 KV cache it is 1,829,243 tokens (111).
- **First start:** 63 minutes (82 minutes with the FP8 KV cache), against about 53 minutes at 8K. There are more decode graphs to compile.
- No out-of-bounds errors, hangs or tracebacks.

Random prompts, output tokens/s (time to first token p50, decode step p50):

| Prompt / output tokens, concurrent requests | 16K, BF16 KV | 16K, FP8 KV | 8K guide config |
|---|---:|---:|---:|
| 15,000 / 256, 1 | 97.5 (1.2 s, 5.6 ms) | 97.6 | - |
| 15,000 / 256, 16 | 171 (9.8 s) | 174 | - |
| 15,000 / 256, 64 | 190 (38 s) | 199 | - |
| 8,000 / 256, 1 | 127 (0.6 s, 5.6 ms) | 128 | - |
| 8,000 / 256, 16 | 291 | 295 | - |
| 8,000 / 256, 64 | 352 | 375 | - |
| 128 / 128, 64 | 1,145-1,157 | 1,334 | 1,298 |
| 512 / 128, 64 | 939-1,003 | 1,138 | 1,119 |

- **A 16K server decodes as fast as the 8K one.** One request decodes at 5.5-5.6 ms per token with an 8K or a
  15K-token prompt, the same as on the 8K guide config. (8,000 + 256 tokens does not fit an 8K server, so that
  column is empty.)
- **15K prompts are limited by prefill** once more than one request runs: about 13,500 prompt tokens/s, with
  prompts processed in 2,048-token chunks. Expect seconds of waiting before the first token under load.
- **Short prompts are ~11 % slower at 64 concurrent requests with the BF16 KV cache** (1,145 vs 1,298 tokens/s at
  128-token prompts). The scheduler admits only as many requests as fit at full length, and 16K with the BF16
  cache fits 55. The log says `max_num_seqs (64) exceeds worst-case KV cache capacity (55 ...)`. With the FP8 KV
  cache, 111 fit and short prompts run at full speed. So for 16K, use the FP8 KV cache. If
  most requests are short and you don't need 16K, keep the 8K config.
- EAGLE3 at 16K (`--max-num-seqs 16`, `"num_seqs_buckets": [1, 4, 16]`) gives 226 / 418 / 961 tokens/s on chat prompts
  at 1 / 4 / 16 requests, the same as at 4K. It does not help on random 15K-token prompts (87 vs 98 tokens/s at 1
  request).

---

## Results

trn2.3xlarge, public SDK 2.34 packages, TP=4, LNC=2, Model Runner V2 (the default), `max_model_len` 8192,
greedy, prefix caching off. `vllm bench serve --dataset-name random`, 128 output tokens per request.

Output tokens/s (decode step p50):

| Prompt tokens, concurrent requests | stock plugin, BF16\* | **these branches, FP8** | |
|---|---:|---:|---:|
| 64, 16 | | **679 (20.8 ms)** | |
| 64, 64 | | **1,349 (36.8 ms)** | |
| 128, 16 | 345 (39.5 ms) | **668 (21.0 ms)** | 1.93x |
| 128, 64 | 664 (69.9 ms) | **1,317 (37.4 ms)** | 1.98x |
| 512, 16 | 325 (40.9 ms) | **616 (21.9 ms)** | 1.90x |
| 512, 64 | 593 (75.6 ms) | **1,133 (41.3 ms)** | 1.91x |
| 4,000, 16 | 181 (60.0 ms) | **300 (35.5 ms)** | 1.66x |
| 4,000, 64 | 241 (156.5 ms) | **384 (98.6 ms)** | 1.59x |
| GSM8K-CoT, 250 questions, 64 concurrent | 0.876 | **0.896** | |

\* Stock 0.32.0.1.3.0 plugin on the same package set (2026-12-02), with `--hf-overrides '{"quantization_config": {}}'`
and the same buckets. It has no FP8 path for GPT-OSS on Trainium2.

Every run in this guide: no out-of-bounds errors, no engine hangs, no tracebacks in the server log.

Re-run on a fresh trn2.3xlarge from the 2.34 DLAMI (2026-12-05), following steps 1-4 as written: 663 / 1,293 tokens/s
at 128-token prompts, 612 / 1,114 at 512 and 299 / 382 at 4,000 (16 / 64 concurrent requests), all within 2 % of
the table above; GSM8K-CoT 0.884; `gpt_oss_run.py` ran cleanly.

Model Runner V1 (`VLLM_USE_V2_MODEL_RUNNER=0`) gives the same speed: 673 / 1,331 tokens/s at 128-token prompts
and 619 / 1,142 at 512-token prompts (16 / 64 concurrent requests), GSM8K 0.896.

---

## Notes

- **FP8 with the stock NKI Library gives wrong output at 33-64 concurrent requests.** The DLAMI's NKI Library
  applies the per-channel FP8 down-projection scales to the wrong columns in the decode MoE kernel when the batch
  rounds up to the 64-request decode graph. Output is incoherent: GSM8K scored 0.008 at 64 concurrent requests.
  The branch has the fix. BF16 is not affected. To use FP8 without the branch, keep `--max-num-seqs 32` or lower.
- **Stock vllm-neuron without the branches.** The DLAMI's own plugin rejects the checkpoint with
  `gpt_oss_mxfp4 quantization is currently not supported in neuron` unless you pass
  `--hf-overrides '{"quantization_config": {}}'`, and on Trainium2 it runs BF16 only. The branches remove that
  requirement.
- **FP8 is supported at TP=4 (and TP=2), not TP=8.** At TP=8 the per-core slice of each expert is too small for the
  FP8 prefill kernel. With these branches, `"gpt_oss_fp8_prefill": "auto"` keeps a BF16 copy of the experts for
  prefill at TP=8, so it still runs, more slowly and with a smaller KV cache.
- **FP8 prefill and the KV cache.** By default (`"gpt_oss_fp8_prefill": "auto"` in `neuron_config`) prefill runs
  from the FP8 expert weights when the installed NKI Library supports it, as the branch does. With the DLAMI's
  own NKI Library, `"auto"` keeps a BF16 copy of the experts for prefill instead, halves the KV cache, and lowers
  `gpu_memory_utilization` to 0.80 with a warning. To keep the copy anyway, add `"gpt_oss_fp8_prefill": "bf16_copy"`.
- **Every change can be switched off** with an environment variable (`GPTOSS_*`) or a `neuron_config` key. See
  the top of `vllm_neuron/model/gpt_oss/model_bf16.py` on the branch, and the
  [GPT-OSS recipe on the branch](https://github.com/jimburtoft/vllm-neuron/blob/gptoss-trn2-perf-0.32/docs/model-recipes/gpt-oss.md).
- **Greedy output can vary between runs under load.** The scheduler batches requests differently from run to
  run. Use `--max-num-seqs 1` if you need bit-identical output for comparisons.
- **The compile cache does not track kernel source.** After you change the NKI Library install, run
  `rm -rf ~/.cache/neuron_libtorch`, or you keep running the old kernels.
- **DFlash speculative decoding works.** It needs the branch
  [`jimburtoft/vllm-neuron@dflash-general-0.32`](https://github.com/jimburtoft/vllm-neuron/tree/dflash-general-0.32)
  (install it in step 2 instead of `gptoss-trn2-perf-0.32`; it contains that branch). The step 2 kernel branch
  `gptoss-trn2-perf-2.34` already lets the decode-attention kernel run the draft's 64-wide heads (also published alone
  on the `2.34` tag as
  [`jimburtoft/nki-library@attention-block-tkg-qk-norm-small-d-head`](https://github.com/jimburtoft/nki-library/tree/attention-block-tkg-qk-norm-small-d-head)).
  Use the step 4 command with
  `--max-model-len 4096 --max-num-seqs 16`, `"num_seqs_buckets": [1, 4, 16]`, `"decode_context_length_buckets": [1024, 2048]` and
  `--speculative-config '{"method": "dflash", "model": "z-lab/gpt-oss-20b-DFlash", "num_speculative_tokens": 7}'`.
  Prompts that end naturally (about 380 output tokens), trn2.3xlarge, output tokens/s (2026-12-11):

  | Concurrent requests | 1 | 4 | 16 |
  |---|---:|---:|---:|
  | No speculation | 183 | 416 | 685 |
  | EAGLE3, 3 tokens | **243** | 474 | **1,064** |
  | DFlash, 3 tokens | 241 | 470 | 1,043 |
  | DFlash, 7 tokens | 218 | **538** | 864 |

  The DFlash draft is accepted more often than EAGLE3 at the same number of tokens (2.8 vs 2.6 tokens per step at 3), but
  it is an 8-layer model, so each draft step costs more. Use DFlash with 5-7 tokens around 4 concurrent requests
  (+13-14 % over EAGLE3); otherwise EAGLE3 with 3 tokens. With an nki-library that lacks this kernel change, DFlash at 16
  requests is about half as fast. GSM8K-CoT (250 questions): 0.872.
- **No EFA warning to worry about.** trn2.3xlarge has no EFA. The branch logs a warning and continues.

## Troubleshooting

| Symptom | Fix |
|---|---|
| No speed-up, and the check in step 2 prints `False` for the plugin | Reinstall vllm-neuron with `--no-deps --force-reinstall` |
| Check prints `False` for the kernels or the FP8 decode fix | Reinstall the NKI Library branch, then `rm -rf ~/.cache/neuron_libtorch` |
| `nrt_tensor_allocate status=4` / out of device memory at load | Set `NEURON_LOGICAL_NC_CONFIG=2` (vllm-neuron 0.32 defaults to LNC=1) |
| FP8 answers turn to gibberish at high concurrency | The NKI Library branch is not installed. Install it and clear the cache, or use `--max-num-seqs 32` |
| `posix_spawn failed: No such file or directory` at the first compile | `source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate` instead of calling its `python` directly |
| `gpt_oss_mxfp4 quantization is currently not supported in neuron` | You are on the stock plugin. Install the branch (step 2) |
| `NCC_INKI016 Cannot resize cache blocks for block KV` with `--speculative-config` | You are on the stock plugin. Install the branch (step 2) |
| `gpu_memory_utilization is reduced from 0.92 to 0.80` warning | The BF16 prefill copy is in use: the NKI Library branch is not installed (check step 2), or you set `"gpt_oss_fp8_prefill": "bf16_copy"` |
| `neuronx-cc was forcibly killed` / compile dies | Add the swap file |

## Trainium3

On Trainium3, GPT-OSS runs the published MXFP4 checkpoint natively at `tensor_parallel_size=8`. **On SDK 2.34 the
stock plugin is as fast as our Trainium3 branch.** On one Trn3 instance (2 devices, TP=8, LNC=2), both gave a time
to first token of 22 / 33-34 / 74 / 145-147 ms at 128 / 512 / 2,048 / 4,096 tokens and a decode step of
3.0 / 11.7 / 12.0 ms at batch 1 / 8 / 32. Greedy output was identical. So on Trainium3:

- use the stock plugin with `--hf-overrides '{"quantization_config": {}}'` (until
  [PR #293](https://github.com/vllm-project/vllm-neuron/pull/293) ships), or
- install [`jimburtoft/vllm-neuron@gptoss-trn3-mx-0.32`](https://github.com/jimburtoft/vllm-neuron/tree/gptoss-trn3-mx-0.32)
  (step 2, without the NKI Library branch) to skip the override. See its
  [Trn3 recipe](https://github.com/jimburtoft/vllm-neuron/blob/gptoss-trn3-mx-0.32/docs/model-recipes/gpt-oss.md#trn3-performance-options).

Set `NEURON_LOGICAL_NC_CONFIG=2`. Don't use `quantization="fp8"` on Trainium3: MXFP4 is faster, and FP8 at TP=8 keeps a
BF16 prefill copy. Leave `VLLM_NEURON_BACKEND` and `--optimization-level` unset.

## References

- GPT-OSS: <https://huggingface.co/openai/gpt-oss-20b>
- vllm-neuron branch: <https://github.com/jimburtoft/vllm-neuron/tree/gptoss-trn2-perf-0.32>
- NKI Library branch: <https://github.com/jimburtoft/nki-library/tree/gptoss-trn2-perf-2.34>
- Trainium3 branch: <https://github.com/jimburtoft/vllm-neuron/tree/gptoss-trn3-mx-0.32>
- Upstream vllm-neuron: <https://github.com/vllm-project/vllm-neuron>
- Neuron SDK 2.34 release notes: <https://awsdocs-neuron.readthedocs-hosted.com/en/latest/release-notes/2.34.0.html>
