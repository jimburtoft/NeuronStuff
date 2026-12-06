# Running Phi-4 and Phi-4-mini on Trainium2 with vLLM + vllm-neuron (Neuron SDK 2.34)

Serve [`microsoft/phi-4`](https://huggingface.co/microsoft/phi-4) (14B) and
[`microsoft/Phi-4-mini-instruct`](https://huggingface.co/microsoft/Phi-4-mini-instruct) (3.8B) on one `trn2.3xlarge`
with vLLM, on the public **Neuron SDK 2.34 DLAMI** (`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`):
vllm 0.32.0, vllm-neuron 0.32.0.1.3.0, neuronx-cc 2.29.16866.0, nki 0.8.0. No NxD Inference, no container.
Every command below was run as written on a fresh `trn2.3xlarge` from that DLAMI on 2026-12-05.

vllm-neuron 0.32.0.1.3.0 ships a `contrib/models/phi3` for Phi-4-mini only (TP 1/2/4/8, BF16 KV cache). This guide
installs two public branches that extend it:

| Branch | What it is |
|---|---|
| [`jimburtoft/vllm-neuron@phi3-trn2-perf-0.32`](https://github.com/jimburtoft/vllm-neuron/tree/phi3-trn2-perf-0.32) | vllm-neuron 0.32.0.1.3.0 (the DLAMI's version). Its `contrib/models/phi3` gains **Phi-4** (10 KV heads at TP 4), a Llama 3-backed implementation with the **packed FP8 KV cache**, **shared KV heads** for Phi-4, opt-in **LongRoPE scaling**, and a fix for Phi-4-mini **retrieval past 4k tokens**. The plugin gains **packed prefill**, **real-peak KV admission**, **fused decode norms**, **FP8 MLP weights** quantized at load, and **decode context buckets from 256** |
| [`jimburtoft/nki-library@phi3-trn2-2.34`](https://github.com/jimburtoft/nki-library/tree/phi3-trn2-2.34) | NKI Library 2.34 plus one change: the prefill QKV kernel's SBUF budget for the packed FP8 KV write. Needed for **Phi-4 with a packed FP8 KV cache**. See [`PHI3_TRN2_PATCHES.md`](https://github.com/jimburtoft/nki-library/blob/phi3-trn2-2.34/PHI3_TRN2_PATCHES.md) |

[`phi3-trn2-0.32`](https://github.com/jimburtoft/vllm-neuron/tree/phi3-trn2-0.32) is the same contrib without the
plugin changes (the "contrib only" rows below).

The contrib README on the branch has every option and the full validation report:
**[contrib/models/phi3/README.md](https://github.com/jimburtoft/vllm-neuron/blob/phi3-trn2-perf-0.32/contrib/models/phi3/README.md)**.

Measured on one Trainium2 device (TP 4, LNC 2) on the public DLAMI:

| Model | Setup | GSM8K-400 | Peak output tok/s, 128 in / 128 out | 1,024 in / 1,024 out | Per-token latency, 1 request |
|---|---|---|---|---|---|
| Phi-4 | **all options** (step 4), 10k context | 96.5 % | **2,148** | **2,501** | **11.0 ms** |
| Phi-4 | contrib only: packed FP8 KV + shared KV heads, 4k | 97.0 % | 1,389 | 1,868 | 14.4 ms |
| Phi-4 | contrib only: BF16, 4k | 96.5 % | 801 | 842 | 15.5 ms |
| Phi-4-mini | **all options** except FP8 MLP (step 4), 4k | 93.0 % | **4,321** | **4,776** | **5.5 ms** |
| Phi-4-mini | contrib only: native, BF16, 4k | 94.25 % | 2,783 | 3,131 | 6.2 ms |
| Phi-4-mini | 16k context, packed FP8 KV, LongRoPE scaling | 93.0 % | | | |

Needle retrieval (a 6-digit code in filler text) passes at 1k, 8k and 15.5k tokens in every 16k run. Phi-4 at 10k
context: 521 tok/s at 8,192 in / 1,024 out.

---

## 1. Launch the instance

| Setting | Value |
|---|---|
| Instance type | `trn2.3xlarge` (1 Trainium2 device, 4 logical NeuronCores at LNC=2) |
| AMI name | **`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`** |
| Neuron SDK | **2.34** |
| Disk | **300 GB gp3** minimum (Phi-4 is 28 GB, and each compile cache is several GB) |

`trn2` instances need a **Capacity Block** (or Spot, where it is offered).

AMI IDs:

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

The DLAMI ships with **no swap**, and `neuronx-cc` can use 40+ GB of host RAM per graph. When it runs out of memory,
the error blames the compiler, not memory.

```bash
sudo dd if=/dev/zero of=/swapfile bs=1M count=65536 status=none
sudo chmod 600 /swapfile
sudo mkswap --force /swapfile
sudo swapon /swapfile
```

---

## 2. Install the branches into the DLAMI's vLLM environment

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate

git clone --branch phi3-trn2-perf-0.32 https://github.com/jimburtoft/vllm-neuron.git ~/vllm-neuron
pip install --no-deps --force-reinstall ~/vllm-neuron
pip install --no-deps -e ~/vllm-neuron/contrib/models/phi3

# For Phi-4 with a packed FP8 KV cache:
pip install --no-deps --force-reinstall "git+https://github.com/jimburtoft/nki-library.git@phi3-trn2-2.34"
rm -rf ~/.cache/neuron_libtorch     # the compile cache does not notice kernel changes
```

Check:

```bash
python -c "
import inspect, phi3_neuron.factory as f, nkilib.core.qkv.qkv_cte as q
print('phi3 contrib:   ', f.__file__)
print('Phi-4 support:  ', hasattr(f, '_use_llama3_backed'))
print('NKI qkv fix:    ', 'Packed FP8 KV write scratch' in inspect.getsource(q))"
# phi3 contrib:    /home/ubuntu/vllm-neuron/contrib/models/phi3/src/factory.py
# Phi-4 support:   True
# NKI qkv fix:     True     (False if you skipped the NKI Library install)
```

- **`--force-reinstall` is required.** The branch has the same version number as the DLAMI's plugin
  (`0.32.0.1.3.0`), so a plain install decides it "is already satisfied" and installs nothing.
- **`--no-deps`** keeps the DLAMI's pinned torch, vllm and nki.
- **`pip install -e contrib/models/phi3`** registers `Phi3ForCausalLM` with vLLM through a plugin entry point.
  Without it vLLM picks its own GPU Phi-3 class and model load fails.
- **Always `source .../activate`.** The plugin starts `neuronx-cc` from `PATH`.

---

## 3. Download the models

```bash
hf download microsoft/Phi-4-mini-instruct --local-dir ~/models/Phi-4-mini-instruct
hf download microsoft/phi-4 --local-dir ~/models/phi-4
```

---

## 4. Serve

Common settings for all commands:

```bash
export NEURON_LOGICAL_NC_CONFIG=2                 # LNC 2: 4 logical cores of 24 GB each. vllm-neuron 0.32 defaults to LNC 1
export NEURON_SKIP_EFA_AFFINITY=1                 # trn2.3xlarge has no EFA; without this the workers stop at start-up
export VLLM_NEURON_KV_GMU_BUDGET_CAP_FRACTION=0.5 # use half of the free device memory for the KV cache
```

**`NEURON_LOGICAL_NC_CONFIG=2` is required for these commands.** vllm-neuron 0.32 runs at LNC 1 by default (8 logical
cores of 12 GB each), and TP 4 at LNC 1 uses half the device: Phi-4 then fails warmup with
`Allocation Failure`.

### Phi-4, all options (fastest Phi-4 setup, 10k context)

Needs the NKI Library branch.

```bash
PHI3_SHARED_KV=1 VLLM_NEURON_SWA_REAL_ADMISSION=1 VLLM_NEURON_FUSE_DECODE_NORMS=1 VLLM_NEURON_FP8_ROW_MLP=1 \
VLLM_NEURON_MAX_PREFILLS_PER_BATCH=16 VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS=512 \
vllm serve ~/models/phi-4 --served-model-name phi --tensor-parallel-size 4 \
    --max-model-len 10240 --max-num-batched-tokens 2048 --max-num-seqs 128 --no-enable-prefix-caching \
    --kv-cache-dtype fp8_e4m3 \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048],
        "num_seqs_buckets": [1, 4, 16, 32, 64, 128], "decode_context_length_buckets": [256, 512, 1024, 2048, 4096],
        "decode_context_min_batch": {"256": 4}, "fp8_packed_kv": true,
        "on_device_sampling_config": {"max_top_k": 32}}}'
```

First start compiles 35 decode graphs: about 100 minutes.

### Phi-4-mini, all options (4k context)

```bash
VLLM_NEURON_SWA_REAL_ADMISSION=1 VLLM_NEURON_FUSE_DECODE_NORMS=1 \
VLLM_NEURON_MAX_PREFILLS_PER_BATCH=16 VLLM_NEURON_PACKED_PREFILL_MAX_TOKENS=512 \
vllm serve ~/models/Phi-4-mini-instruct --served-model-name phi --tensor-parallel-size 4 \
    --max-model-len 4096 --max-num-batched-tokens 2048 --max-num-seqs 128 --no-enable-prefix-caching \
    --kv-cache-dtype fp8_e4m3 \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048],
        "num_seqs_buckets": [1, 4, 16, 32, 64, 128], "decode_context_length_buckets": [256, 512, 1024, 2048],
        "decode_context_min_batch": {"256": 4}, "fp8_packed_kv": true,
        "on_device_sampling_config": {"max_top_k": 32}}}'
```

Adding `VLLM_NEURON_FP8_ROW_MLP=1` gives 4,511 / 5,094 tok/s at 91.75 % GSM8K.

### Phi-4-mini, 4k context, native implementation (BF16 KV)

```bash
vllm serve ~/models/Phi-4-mini-instruct --served-model-name phi --tensor-parallel-size 4 \
    --max-model-len 4096 --max-num-batched-tokens 2048 --max-num-seqs 128 --no-enable-prefix-caching \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048],
        "num_seqs_buckets": [1, 4, 16, 32, 64, 128], "decode_context_length_buckets": [1024, 2048],
        "on_device_sampling_config": {"max_top_k": 32}}}'
```

### Phi-4, packed FP8 KV cache and shared KV heads (fastest Phi-4 setup)

Needs the NKI Library branch.

```bash
PHI3_SHARED_KV=1 \
vllm serve ~/models/phi-4 --served-model-name phi --tensor-parallel-size 4 \
    --max-model-len 4096 --max-num-batched-tokens 2048 --max-num-seqs 128 --no-enable-prefix-caching \
    --kv-cache-dtype fp8_e4m3 \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [128, 256, 512, 1024, 2048],
        "num_seqs_buckets": [1, 4, 16, 32, 64, 128], "decode_context_length_buckets": [1024, 2048],
        "fp8_packed_kv": true, "on_device_sampling_config": {"max_top_k": 32}}}'
```

For a BF16 KV cache, drop `PHI3_SHARED_KV=1`, `--kv-cache-dtype` and `"fp8_packed_kv"`. That works with the DLAMI's
own NKI Library.

### Phi-4-mini, 16k context

```bash
PHI3_LONGROPE_SCALE_TO_MAX_MODEL_LEN=1 \
vllm serve ~/models/Phi-4-mini-instruct --served-model-name phi --tensor-parallel-size 4 \
    --max-model-len 16384 --max-num-batched-tokens 8192 --max-num-seqs 32 --no-enable-prefix-caching \
    --kv-cache-dtype fp8_e4m3 \
    --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [512, 2048, 8192],
        "num_seqs_buckets": [1, 4, 16, 32], "decode_context_length_buckets": [4096, 8192],
        "kv_segment_size_buckets": [8192], "fp8_packed_kv": true,
        "on_device_sampling_config": {"max_top_k": 32}}}'
```

The first start compiles every graph: about 15-25 minutes for Phi-4-mini, 35 minutes for Phi-4. Later starts with the
same settings reuse the compile cache and take a few minutes.

Check it:

```bash
curl -s http://127.0.0.1:8000/v1/chat/completions -H "Content-Type: application/json" \
    -d '{"model": "phi", "messages": [{"role": "user", "content": "What is 17 * 23?"}], "max_tokens": 64, "temperature": 0}'
```

---

## Results

### All options (`phi3-trn2-perf-0.32`)

| Model | Context | GSM8K-400 | 128/128 | 1k/1k | 4k/512 | 8k/1k | TPOT, 1 request |
|---|---|---|---|---|---|---|---|
| Phi-4 | 10k | 96.5 % | 2,148 | 2,501 | 618 | 521 | 11.0 ms |
| Phi-4-mini, FP8 MLP off | 4k | 93.0 % | 4,321 | 4,776 | | | 5.5 ms |
| Phi-4-mini, FP8 MLP on | 4k | 91.75 % | 4,511 | 5,094 | | | 5.2 ms |

At 128/128 both models were still rising at `--max-num-seqs 128` (the largest compiled batch).

### Contrib only

All on one trn2.3xlarge (TP 4, LNC 2), public SDK 2.34 DLAMI, its vLLM environment plus the two branches.
- **GSM8K:** first 400 test questions, chat template, greedy, 768 max new tokens, 64 concurrent requests.
- **Throughput:** `vllm bench serve`, random data, `--ignore-eos`, concurrency doubled until output tokens/s stops
  rising.
- **Needle:** a 6-digit code at a random depth in filler text, 3 prompts each at about 1k / 8k / 15.5k tokens.

| Model | Implementation | Context | KV cache | Options | GSM8K-400 | Needle | 128/128 peak | 1k/1k peak | TPOT, 1 request |
|---|---|---|---|---|---|---|---|---|---|
| Phi-4-mini | native | 4k | BF16 | | 94.25 % | | 2,783 | 3,131 | 6.2 ms |
| Phi-4-mini | native | 16k | BF16 | | 87.75 % | 9/9 | | | |
| Phi-4-mini | native | 16k | BF16 | LongRoPE scaling | 91.25 % | 9/9 | | | |
| Phi-4-mini | Llama 3-backed | 16k | packed FP8 | LongRoPE scaling, 8k prefill segment | **93.0 %** | 9/9 | | | |
| Phi-4 | Llama 3-backed | 4k | BF16 | | 96.5 % | | 801 | 842 | 15.5 ms |
| Phi-4 | Llama 3-backed | 4k | packed FP8 | shared KV heads | **97.0 %** | | **1,389** | **1,868** | 14.4 ms |

The contrib's 24 CPU unit tests pass on the DLAMI (`VLLM_NEURON_CPU_MODE=1 pytest contrib/models/phi3/test/unit/`).

## Notes

- **Phi-4-mini and long context.** Phi-4-mini uses LongRoPE: one RoPE factor set for its 4k pretraining range and
  another for 128k. A paged KV cache cannot mix them, so above `--max-model-len 4096` every request runs on the long
  set, which costs about 6 points of GSM8K on short prompts (94.25 % at 4k, 87.75 % at 16k). Upstream vLLM and
  Hugging Face transformers show the same drop. `PHI3_LONGROPE_SCALE_TO_MAX_MODEL_LEN=1` scales the long factors to
  the context you serve, `f = 1 + a (long - 1)` with `a = (max_model_len / 4096 - 1) / 31`, and recovers most of
  it. Use `--max-model-len 4096` if you do not need longer context. The same change is proposed for vLLM in
  [vllm-project/vllm#72029](https://github.com/vllm-project/vllm/pull/72029).
- **Phi-4-mini retrieval past 4k is fixed on the branch.** The stock contrib chose the LongRoPE factor set per
  forward pass, which mixes the two sets in the KV cache in a served engine. At 16k context it scored needle 3/9
  (garbled output at 8k and 15.5k) while GSM8K looked normal. The branch chooses the set once from
  `max_model_len`, as upstream vLLM does: 9/9.
- **Two implementations, one factory.** The native implementation serves Phi-4-mini with a BF16 KV cache. The
  Llama 3-backed one runs on the plugin's Llama 3 model and kernels, and the factory uses it automatically for
  Phi-4 (10 KV heads do not divide TP 4) and for any FP8 KV cache. `PHI3_IMPL=native` or `PHI3_IMPL=llama3` forces
  one.
- **Shared KV heads (Phi-4).** Phi-4 has 40 Q heads and 10 KV heads. At TP 4 the default replicates the KV heads
  (10 -> 20). `PHI3_SHARED_KV=1` gives each rank only the 3 KV heads its 10 Q heads use (adjacent ranks share
  one): same weight bytes, 40 % less KV cache per token.
- **Phi-4 with a packed FP8 KV cache needs the NKI Library branch.** With the DLAMI's own NKI Library, compilation
  fails with `NCC_IBIR229 State buffer allocation failed`. Phi-4-mini's packed FP8 KV cache works with either.
- **No EFA on trn2.3xlarge.** Without `NEURON_SKIP_EFA_AFFINITY=1` the workers stop with
  `No EFA device found at /sys/bus/pci/devices/.../infiniband`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `RuntimeError: No EFA device found` at start-up | `export NEURON_SKIP_EFA_AFFINITY=1` |
| `Could not load the model status=4 message=Allocation Failure` during warmup | `export NEURON_LOGICAL_NC_CONFIG=2` (0.32 defaults to LNC 1) |
| `NCC_IBIR229 State buffer allocation failed` with Phi-4 and `--kv-cache-dtype fp8_e4m3` | Install the NKI Library branch, then `rm -rf ~/.cache/neuron_libtorch` |
| `type object 'Phi3ForCausalLM' has no attribute 'from_configs'` | `pip install --no-deps -e ~/vllm-neuron/contrib/models/phi3` before starting vLLM |
| `neuronx-cc was forcibly killed` / compile errors that name no cause | Add swap (step 1) |
| Old behavior after reinstalling a branch | `rm -rf ~/.cache/neuron_libtorch` |

## References

- Phi-4: <https://huggingface.co/microsoft/phi-4>; Phi-4-mini: <https://huggingface.co/microsoft/Phi-4-mini-instruct>
- vllm-neuron branch: <https://github.com/jimburtoft/vllm-neuron/tree/phi3-trn2-perf-0.32> (contrib only: `phi3-trn2-0.32`)
- NKI Library branch: <https://github.com/jimburtoft/nki-library/tree/phi3-trn2-2.34>
- Upstream vllm-neuron: <https://github.com/vllm-project/vllm-neuron>
- vLLM LongRoPE scaling PR: <https://github.com/vllm-project/vllm/pull/72029>
- Neuron SDK 2.34 release notes: <https://awsdocs-neuron.readthedocs-hosted.com/en/latest/release-notes/2.34.0.html>
