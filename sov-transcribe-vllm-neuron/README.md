# Serving SOV-Transcribe-1 on Trainium2 with vLLM + vllm-neuron (Neuron SDK 2.34)

Serve [`salesforce-sovereign-intelligence/SOV-Transcribe-1`](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Transcribe-1)
with its [DFlash draft](https://huggingface.co/salesforce-sovereign-intelligence/SOV-Transcribe-1-DFlash) for
speculative decoding, on one `trn2.3xlarge`, from the public **Neuron SDK 2.34 DLAMI**
(`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`: vllm 0.32.0, vllm-neuron 0.32.0.1.3.0,
neuronx-cc 2.29.16866.0, nki 0.8.0). No container, no NxD Inference. Every command below was run as written on a
fresh `trn2.3xlarge` from that DLAMI on 2026-12-08.

SOV-Transcribe-1 is an audio transcription model: a Whisper large-v3 audio encoder, a 2-layer projector (375 audio
tokens per 30-second window), and a Gemma 4 26B-A4B mixture-of-experts text decoder (128 experts, top-8). The DFlash
draft is a 5-layer block-diffusion model that proposes up to 15 tokens per step.

The model is not in the released vllm-neuron. One public branch adds it:

| Branch | What it is |
|---|---|
| [`jimburtoft/vllm-neuron@sov-transcribe/0.32.0.1.3.0`](https://github.com/jimburtoft/vllm-neuron/tree/sov-transcribe/0.32.0.1.3.0) | vllm-neuron 0.32.0.1.3.0 plus the model (Whisper encoder, projector, Gemma 4 MoE decoder, DFlash draft) and its NKI kernels: an expert-deduplicating MoE decode kernel, an item-loop MoE prefill kernel, a vendored attention decode kernel, and fused epilogue kernels. Includes `serve.sh` with the two configurations below |

The branch README has every switch and the full validation report:
**[vllm_neuron/model/sov_transcribe/README.md](https://github.com/jimburtoft/vllm-neuron/blob/sov-transcribe/0.32.0.1.3.0/vllm_neuron/model/sov_transcribe/README.md)**.

There are two configurations, because the best settings for one request at a time and for many at once differ:

| Configuration | Use it for | Settings |
|---|---|---|
| `serve.sh latency` | one request at a time, lowest time per file | `max_num_seqs 1`, 16k context, BF16 KV cache, 15 drafts per step (7 above 3 minutes of audio) |
| `serve.sh throughput` | many concurrent requests, most audio per second | `max_num_seqs 64`, 8k context (about 8 minutes of audio), FP8 KV cache, 7 drafts per step, FP8 x FP8 expert matmuls, packed prefill |

## Results

One `trn2.3xlarge` (one Trainium2 device, TP 4, LNC 2), public SDK 2.34 DLAMI, on a public 48-clip set: 3 clips per
length bucket. The 0-30 s clips are from LibriSpeech test-clean / test-other and Earnings-22 chunks; the 1-10 min clips
are cuts of Earnings-22 calls. Chat completions endpoint, greedy decoding.

### Single request (`serve.sh latency`)

Median of 3 warm runs per clip, median over the bucket's 3 clips, measured at the client:

| Audio length | Latency (s) | Audio length | Latency (s) |
|---|---|---|---|
| 0-5 s | 0.108 | 2 min | 0.794 |
| 5-10 s | 0.126 | 3 min | 1.896 |
| 10-15 s | 0.163 | 4 min | 2.681 |
| 15-20 s | 0.149 | 5 min | 4.316 |
| 20-25 s | 0.182 | 6 min | 5.756 |
| 25-30 s | 0.280 | 7 min | 8.851 |
| 1 min | 0.457 | 8 min | 7.953 |
| | | 9 min | 14.199 |
| | | 10 min | 10.888 |

Latency follows the number of output tokens, so it varies with how fast the speaker talks. The 9-minute bucket includes
two clips on which greedy decoding repeats a passage (see Accuracy).

### Throughput (`serve.sh throughput`)

All 0-8 minute clips of the same set, sent with a fixed number of requests in flight:

| Requests in flight | RTFx (audio seconds per wall second) | Errors |
|---|---|---|
| 128 | 296 | 0 |
| 256 | 304 | 0 |

RTFx counts the audio of completed requests over the wall time from the first request to the last completion.

### Accuracy

Word error rate, Open ASR Leaderboard English normalizer:

| Set | `latency` | `throughput` |
|---|---|---|
| LibriSpeech, 12 clips 0-30 s | 2.84 % | 2.84 % |
| Earnings-22 cuts 1-8 min, 24 clips (same clips for both) | 18.4 % | 18.3 % |
| Earnings-22 cuts 1-10 min, 27 clips without decoding loops | 12.5 % | |

The long-cut references are aligned-segment text, so words at the cut edges count as errors; use these numbers to
compare configurations, not as an absolute quality number. On a few long cuts (here one 8-minute and two 9-minute
clips) greedy decoding falls into a loop and repeats a passage until it recovers or reaches `max_tokens`. It happens
with and without speculative decoding and with BF16 or FP8 expert weights.

**Precision.** Both configurations store the expert weights in FP8 (per-channel scales, quantized at load), and the
throughput configuration also runs FP8 x FP8 expert matmuls. A few kernels in the latency configuration sum in a
different order than the BF16 reference. Transcripts are therefore not token-identical to a BF16 run where two tokens
are nearly tied; WER is unchanged within run-to-run noise.

---

## 1. Launch the instance

| Setting | Value |
|---|---|
| Instance type | `trn2.3xlarge` (1 Trainium2 device, 4 logical NeuronCores at LNC=2, 96 GB device memory) |
| AMI name | **`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`** |
| Neuron SDK | **2.34** |
| Disk | **300 GB gp3** minimum (the two checkpoints are about 55 GB; each compile cache is several GB) |

`trn2` instances need a **Capacity Block** (or Spot, where it is offered).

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

The DLAMI ships with **no swap**, and `neuronx-cc` can use 40+ GB of host RAM on the large prefill graphs. When it runs
out of memory, the error blames the compiler, not memory.

```bash
sudo dd if=/dev/zero of=/swapfile bs=1M count=65536 status=none
sudo chmod 600 /swapfile
sudo mkswap --force /swapfile
sudo swapon /swapfile
```

---

## 2. Install the branch into the DLAMI's vLLM environment

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate

git clone -b sov-transcribe/0.32.0.1.3.0 https://github.com/jimburtoft/vllm-neuron.git ~/vllm-neuron
pip install --no-deps -e ~/vllm-neuron
pip install soundfile librosa
```

- **`--no-deps`** keeps the DLAMI's pinned torch, vllm and nki.
- **`-e`** (editable) replaces the DLAMI's vllm-neuron with the branch. Check it:

```bash
python -c "import vllm_neuron; print(vllm_neuron.__file__)"
# /home/ubuntu/vllm-neuron/vllm_neuron/__init__.py
```

- **Always `source .../activate`.** The plugin starts `neuronx-cc` from `PATH`.

## 3. Download the models

```bash
hf download salesforce-sovereign-intelligence/SOV-Transcribe-1
hf download salesforce-sovereign-intelligence/SOV-Transcribe-1-DFlash
```

`serve.sh` refers to the models by their Hub IDs, so they load from the Hugging Face cache. To use local copies, set
`MODEL=<path>` and `DRAFT=<path>`.

## 4. Serve

Pick one configuration. `serve.sh` sets every switch; extra arguments are passed to `vllm serve`.

```bash
export VLLM_CACHE_ROOT=~/cache_latency            # compiled graphs; one directory per configuration
export VLLM_ENGINE_READY_TIMEOUT_S=10800          # the first start compiles for about an hour
bash ~/vllm-neuron/examples/vllm_neuron/models/sov_transcribe/serve.sh latency \
    --allowed-local-media-path $HOME
```

or

```bash
export VLLM_CACHE_ROOT=~/cache_throughput
export VLLM_ENGINE_READY_TIMEOUT_S=10800
bash ~/vllm-neuron/examples/vllm_neuron/models/sov_transcribe/serve.sh throughput \
    --allowed-local-media-path $HOME
```

| | `latency` | `throughput` |
|---|---|---|
| First start (compiles every graph) | 65 min | 61 min |
| Later starts (same `VLLM_CACHE_ROOT`) | 28 min | |

The server listens on port 8000 (`PORT=` to change it) under the model name `sov`.
`--allowed-local-media-path` is only needed to send `file://` audio URLs.

`serve.sh` sets `NEURON_LOGICAL_NC_CONFIG=2` (LNC 2: 4 logical cores of 24 GB each) and `NEURON_SKIP_EFA_AFFINITY=1`
(trn2.3xlarge has no EFA). vllm-neuron 0.32 defaults to LNC 1; if you write your own launch command, set both.

## 5. Transcribe

OpenAI transcriptions endpoint:

```bash
curl -s localhost:8000/v1/audio/transcriptions -F model=sov -F file=@clip.wav
# {"text":"I give my consent.","usage":{"type":"duration","seconds":3}}
```

Chat completions with the audio inline (this is what the numbers above use):

```python
import base64, json, urllib.request

b64 = base64.b64encode(open("clip.wav", "rb").read()).decode()
body = {"model": "sov", "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": [
            {"type": "text", "text": "Transcribe the audio verbatim, outputting only spoken words in sequence."},
            {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}}]}]}
req = urllib.request.Request("http://localhost:8000/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req))["choices"][0]["message"]["content"])
# I give my consent.
```

or with a file the server can read (needs `--allowed-local-media-path`):

```bash
curl -s localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d '{"model": "sov", "temperature": 0,
  "chat_template_kwargs": {"enable_thinking": false},
  "messages": [{"role": "user", "content": [
    {"type": "text", "text": "Transcribe the audio verbatim, outputting only spoken words in sequence."},
    {"type": "audio_url", "audio_url": {"url": "file:///home/ubuntu/clip.wav"}}]}]}'
```

The prompt is 29 tokens plus 375 per 30 s of audio, and the transcript must fit in the same context. The latency
configuration (16,384 tokens) takes audio up to about 15 minutes; the throughput configuration (8,192 tokens) up to
about 8 minutes (the numbers above include 8-minute clips). Raise `--max-model-len` for longer audio (more
compile time and less KV cache).

---

## Notes

- **Why two configurations.** At one request in flight the device is bound by reading expert weights for each decode
  step, so the latency configuration uses wide verify steps (15 drafts), a large prefill graph set, and kernels tuned
  for 1-16 rows. Under load the throughput configuration batches up to 64 requests, shrinks the KV cache with FP8 and
  real-peak admission (sliding-window layers give back their memory after prefill), and packs up to 4 short prompts
  into one prefill step.
- **One server per device.** A `trn2.48xlarge` runs 16 servers, one per device. Give each its own `VLLM_CACHE_ROOT`,
  `PORT`, `TMPDIR` and `NEURON_VISIBLE_DEVICES=<first core>-<last core>` (a core range, e.g. `4-7` for device 1), and
  pin each server's host threads to its device's NUMA node with `taskset`; otherwise single-request latency varies by
  tens of percent under load.
- **The compile cache does not notice kernel changes.** After switching branches or editing a kernel, delete
  `VLLM_CACHE_ROOT` before the next start.
- **Greedy decoding.** Both configurations are compiled for greedy decoding with no logprobs output
  (`"on_device_sampling_config": {"all_greedy": true}`, `"max_logprobs": 0`), which lets the vocabulary argmax stay
  sharded across the 4 cores. Send `temperature: 0`.

## Troubleshooting

| Symptom | Fix |
|---|---|
| `RuntimeError: No EFA device found` at start-up | `export NEURON_SKIP_EFA_AFFINITY=1` (set by `serve.sh`) |
| `Allocation Failure` during warmup | `export NEURON_LOGICAL_NC_CONFIG=2` (set by `serve.sh`; 0.32 defaults to LNC 1) |
| Start-up gives up after 10 minutes on the first start | `export VLLM_ENGINE_READY_TIMEOUT_S=10800` (the first compile takes about an hour) |
| `neuronx-cc was forcibly killed` / compile errors that name no cause | Add swap (step 1) |
| Old behavior after changing branches | Delete `VLLM_CACHE_ROOT` |

## References

- Model: <https://huggingface.co/salesforce-sovereign-intelligence/SOV-Transcribe-1>; draft:
  <https://huggingface.co/salesforce-sovereign-intelligence/SOV-Transcribe-1-DFlash>
- vllm-neuron branch: <https://github.com/jimburtoft/vllm-neuron/tree/sov-transcribe/0.32.0.1.3.0>
- Upstream vllm-neuron: <https://github.com/vllm-project/vllm-neuron>
- Neuron SDK 2.34 release notes: <https://awsdocs-neuron.readthedocs-hosted.com/en/latest/release-notes/2.34.0.html>
