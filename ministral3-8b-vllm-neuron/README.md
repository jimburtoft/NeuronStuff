# Running Ministral-3-8B-Instruct-2512 on Trainium2 with vLLM + vllm-neuron (Neuron SDK 2.34)

Serve [`mistralai/Ministral-3-8B-Instruct-2512-BF16`](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16)
on one `trn2.3xlarge` with vLLM, on the public **Neuron SDK 2.34 DLAMI**
(`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`). Text and images (Pixtral vision tower), BF16 or
the FP8 checkpoint, up to 256k context, optional EAGLE-3 speculative decoding. No NxD Inference.

Ministral 3 support is the upstream **vllm-neuron contrib model**
[`contrib/models/ministral3`](https://github.com/vllm-project/vllm-neuron/tree/main/contrib/models/ministral3)
(merged in [vllm-project/vllm-neuron#290](https://github.com/vllm-project/vllm-neuron/pull/290)). It installs on
top of the DLAMI's stock vllm-neuron `0.32.0.1.3.0` with `pip install -e`, and uses the DLAMI's stock NKI Library.

**The contrib README has the details** (every setting, the accuracy checks, long context, images, FP8 conversion):
**[contrib/models/ministral3/README.md](https://github.com/vllm-project/vllm-neuron/blob/main/contrib/models/ministral3/README.md)**.
This page covers the instance, the install and one end-to-end run. Every command below was run as written on a
fresh `trn2.3xlarge` on 2026-12-16.

Measured on one Trainium2 device (TP=4) with the step-4 server (BF16 weights, packed FP8 KV cache, 2k context):

| Workload | Result (one device) |
|---|---:|
| One request, 1,024 in / 1,024 out | **105** output tok/s, time to first token **61 ms**, 9.5 ms per token |
| 64 concurrent, 1,024 in / 1,024 out | **2,882** output tok/s (TPOT 20.5 ms) |
| One request with EAGLE-3 (step 6), GSM8K prompts, 256 out | **221** output tok/s, **4.3 ms** per token (2.65 tokens per step) |
| GSM8K, 1,319 questions, zero-shot CoT, greedy | 89.4 % (BF16 + packed FP8 KV) |

TP=2 x DP=2 reaches 3,574 output tok/s (1,024 / 1,024, concurrency 128); see the contrib README.

Older guide: the SDK 2.33 version (fork branches of vllm-neuron 0.29 and the NKI Library) is at
[revision c47a0b1](https://github.com/jimburtoft/NeuronStuff/tree/c47a0b1/ministral3-8b-vllm-neuron).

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
sudo dd if=/dev/zero of=/swapfile bs=1M count=65536 status=none
sudo chmod 600 /swapfile
sudo mkswap --force /swapfile     # --force is REQUIRED on this kernel; without it mkswap silently does nothing
sudo swapon /swapfile
free -g                            # confirm ~63 GB swap
```

---

## 2. Get the code and set up the environment

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate
cd ~
git clone https://github.com/vllm-project/vllm-neuron.git
cd ~/vllm-neuron && git checkout 31403d8     # main with the Ministral 3 contrib (or any later main)
pip install -e contrib/models/ministral3
```

The contrib folder only registers the model: `pip install -e` adds no dependencies, so the DLAMI's pinned torch,
vllm, vllm-neuron, transformers and nki stay as they are. The entry point registers Ministral 3 in the API server,
the engine core and every Neuron worker. Check that the plugin sees it:

```bash
python -c "
from vllm.plugins import load_general_plugins; load_general_plugins()   # what vllm serve does at start
from vllm_neuron.model import registry
print('Ministral 3 plugin:', 'Mistral3ForConditionalGeneration' in dict(registry.get_models()))" 2>/dev/null
# Ministral 3 plugin: True
```

Versions in the environment (unchanged DLAMI packages):

| Component | Version |
|---|---|
| vllm | `0.32.0` |
| vllm-neuron | `0.32.0.1.3.0` + `contrib/models/ministral3` from main @ `31403d8` |
| transformers | `5.17.0` |
| mistral_common | `1.13.1` |
| nki | `0.8.0` |
| neuronx-cc | `2.29.16866.0` |

---

## 3. Download the model

The model is not gated.

```bash
hf download mistralai/Ministral-3-8B-Instruct-2512-BF16 --exclude consolidated.safetensors
```

`--exclude consolidated.safetensors` skips the Mistral-native copy of the weights that vLLM does not use here.

---

## 4. Serve it

BF16 weights with the packed FP8 KV cache (FP8 KV keeps BF16 accuracy here and halves KV memory and traffic):

```bash
export NEURON_LOGICAL_NC_CONFIG=2    # 4 logical cores (vllm-neuron 0.32 defaults to LNC=1)
export NEURON_SKIP_EFA_AFFINITY=1    # REQUIRED on trn2.3xlarge (no EFA device)
export UNSAFE_FP8FNCAST=1            # REQUIRED for the packed FP8 KV cache

vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --tensor-parallel-size 4 \
  --tokenizer-mode mistral --language-model-only \
  --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 64 --no-enable-prefix-caching \
  --kv-cache-dtype fp8_e4m3 \
  --additional-config '{"neuron_config": {"fp8_packed_kv": true,
     "num_batched_tokens_buckets": [128, 256, 512, 1024, 2048],
     "num_seqs_buckets": [1, 2, 4, 8, 16, 32, 64],
     "decode_context_length_buckets": [512, 1024],
     "on_device_sampling_config": {"max_top_k": 32}}}'
```

**The first start compiles the model graphs**, which took **29 minutes** on a trn2.3xlarge. Run it in
`tmux` or `screen`. Later starts reuse the compile cache. The server is ready when the log shows
`Application startup complete`.

```bash
curl -s localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "mistralai/Ministral-3-8B-Instruct-2512-BF16",
  "messages": [{"role": "user", "content": "What is the capital of France? Answer in one sentence."}],
  "max_tokens": 32, "temperature": 0}' | python -m json.tool
```

```
"content": "The capital of France is **Paris**."
```

Notes for this command:

| Setting | Why |
|---|---|
| `NEURON_LOGICAL_NC_CONFIG=2` | vllm-neuron 0.32 defaults to LNC=1 (8 cores); this guide's settings are for 4 cores at LNC=2. |
| `--tokenizer-mode mistral` | The repository has no Jinja chat template for the Hugging Face tokenizer; the tekken tokenizer gives the same chat token ids as transformers' `apply_chat_template`. |
| `--language-model-only` | Text decoder only. For images, see "Serve (text + images)" in the contrib README. |
| `NEURON_SKIP_EFA_AFFINITY=1` | A trn2.3xlarge has no EFA device; without it the engine fails at start with `No EFA device found`. |
| `--kv-cache-dtype fp8_e4m3` + `"fp8_packed_kv": true` | The packed FP8 layout is the fastest KV layout from 1k contexts up. GSM8K stays at the BF16 level. Without `fp8_packed_kv` (unpacked FP8 KV), segmented prefill is off and `--max-num-batched-tokens` must be at least `--max-model-len`. |
| `decode_context_length_buckets` | Must stay below `--max-model-len`. |
| `"max_top_k": 32` | Sampling supports `top_k` <= 32; faster than the default 256 with the 131k vocabulary. |

`--config-format` can stay at `auto`: for this repository the contrib resolves it to the HF `config.json`.

Other recipes (TP=2 x DP=2, 32k+ context, images, the FP8 checkpoint) are in the
[contrib README](https://github.com/vllm-project/vllm-neuron/blob/main/contrib/models/ministral3/README.md).

---

## 5. Check it

[`gsm8k_server.py`](./gsm8k_server.py) runs GSM8K against the server from step 4:

```bash
pip install datasets    # only for downloading GSM8K
python -c "
from datasets import load_dataset; import json
with open('gsm8k_test.jsonl','w') as f:
    [f.write(json.dumps({'question':r['question'],'answer':r['answer']})+'\n') for r in load_dataset('openai/gsm8k','main',split='test')]"
python gsm8k_server.py run --data gsm8k_test.jsonl
vllm bench serve --model mistralai/Ministral-3-8B-Instruct-2512-BF16 --tokenizer-mode mistral --dataset-name random \
  --random-input-len 1024 --random-output-len 1024 --ignore-eos --num-prompts 128 --max-concurrency 64
```

Output on the run above:

```
GSM8K run n=1319 acc=0.8939
Output token throughput (tok/s):         2882.45
Median TTFT (ms):                        1758.47
Median TPOT (ms):                        20.50
```

With `--num-prompts 4 --max-concurrency 1`: 104.9 tok/s, TTFT 61 ms, TPOT 9.5 ms.

---

## 6. Optional: EAGLE-3 speculative decoding (lower latency at low concurrency)

A public EAGLE-3 draft head for this model,
[`flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512`](https://huggingface.co/flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512)
(Apache-2.0), is published in the economize format. Convert it once to the vLLM EAGLE-3 layout with
[`convert_economize_eagle3.py`](./convert_economize_eagle3.py). The plugin's draft loader reads the token embedding
from the draft folder, so the converter copies it from the target:

```bash
hf download flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512 --local-dir ~/economize-draft
BF16_DIR=$(hf download mistralai/Ministral-3-8B-Instruct-2512-BF16 --exclude consolidated.safetensors --quiet)
python convert_economize_eagle3.py ~/economize-draft $BF16_DIR/config.json ~/m3-eagle3 $BF16_DIR
# aux [2, 17, 31] heads 32 8 128 draft_vocab 32768 tensors 16

vllm serve mistralai/Ministral-3-8B-Instruct-2512-BF16 --tensor-parallel-size 4 \
  --tokenizer-mode mistral --language-model-only \
  --max-model-len 2048 --max-num-batched-tokens 2048 --max-num-seqs 8 --no-enable-prefix-caching \
  --additional-config '{"neuron_config": {"num_batched_tokens_buckets": [128, 512, 2048], "num_seqs_buckets": [1, 2, 4, 8],
     "decode_context_length_buckets": [1024], "on_device_sampling_config": {"all_greedy": "true"}}}' \
  --speculative-config '{"method": "eagle3", "model": "/home/ubuntu/m3-eagle3", "num_speculative_tokens": 3}'
```

The first start compiled in 18 minutes. One request on 32 GSM8K prompts (256 output tokens, greedy)
on this run: **221 output tok/s, 4.3 ms per token, 2.65 tokens per step**. GSM8K with the draft:
89.8 % (contrib README). Speculation helps latency at low concurrency; keep `--max-num-seqs` at 8 or less, and serve
without it for maximum throughput.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Engine start rejects the `Mistral3ForConditionalGeneration` architecture, or the plugin check in step 2 prints `False` | `pip install -e contrib/models/ministral3` in this venv (step 2). |
| `ChatTemplateResolutionError` | Add `--tokenizer-mode mistral`. |
| `No EFA device found at /sys/bus/pci/devices/...` | `export NEURON_SKIP_EFA_AFFINITY=1`. |
| `Mismatch detected between Runtime configuration and NEFF`, or the TP=4 recipe fails to fit | `export NEURON_LOGICAL_NC_CONFIG=2` before `vllm serve`, and clear the compile cache if the first start ran without it. |
| `decode_context_length_buckets[...] must be strictly less than max_model_len` | Drop `--max-model-len` from the bucket list. |
| `Chunked prefill ... requires segmented prefill ... cannot read a non-packed FP8` | Unpacked FP8 KV: add `"fp8_packed_kv": true`, or set `--max-num-batched-tokens` >= `--max-model-len`. |
| Compiler error with `Killed` / `F137` | Add swap (step 1). |
| Engine start is very slow the first time | Expected: the cold compile. Later starts use the compile cache. |

## References

- Model: <https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16> (FP8: <https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512>)
- Contrib model (code, settings, accuracy, images, FP8, long context): <https://github.com/vllm-project/vllm-neuron/tree/main/contrib/models/ministral3>
- EAGLE-3 draft: <https://huggingface.co/flaitenberger/economize-eagle3-Ministral-3-8B-Instruct-2512>
- vLLM Neuron documentation: <https://awsdocs-neuron.readthedocs-hosted.com/en/latest/vllm-neuron/>
