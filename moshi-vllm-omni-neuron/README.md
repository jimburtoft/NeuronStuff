# Moshi / PersonaPlex full-duplex speech on Trainium2 with vLLM-Omni (Neuron SDK 2.34)

Serve kyutai's [Moshi](https://github.com/kyutai-labs/moshi) and NVIDIA's
[PersonaPlex](https://huggingface.co/nvidia/personaplex-7b-v1) (`nvidia/personaplex-7b-v1`: the same architecture with a
voice prompt and a text persona) on a single `trn2.3xlarge` as a **full-duplex, real-time voice model** behind
vLLM-Omni's OpenAI-Realtime-style WebSocket API (`/v1/realtime?duplex=1`). The model listens and talks at the same
time in 80 ms frames: there is no turn detection and no ASR -> LLM -> TTS cascade.

- **Environment:** the public Neuron SDK 2.34 DLAMI, its vLLM-Omni venv
  (`/opt/aws_neuronx_venv_pytorch_inference_vllm_omni_0_32_0_0_3_0`, vllm-omni 0.32), plus this `contrib/moshi`
  directory installed into that venv (`install.sh`). One instance = 1 Trainium2 device (4 NeuronCores at LNC=2), 12 vCPUs.
- **Model:** 7.7B (Helium-7B temporal transformer + depth transformer) + the Mimi codec. Moshi weights CC-BY 4.0;
  PersonaPlex under NVIDIA's license (gated on Hugging Face).
- **Endpoint:** `ws://<host>:8000/v1/realtime?duplex=1` (24 kHz float32 PCM in, 24 kHz 16-bit PCM out).

## Results (one trn2.3xlarge, 4-minute conversations, sessions arriving 1 s apart)

**PersonaPlex, throughput layout** (TP4 over the device's 4 NeuronCores, FP8 KV cache, 1500-frame attention window as
in the PersonaPlex reference; voice + persona prompt per session):

| Concurrent sessions | Every frame on time | Per-frame response latency, p50 / p99 |
|---|---|---|
| **72** | **yes** | **~150 / ~250 ms** *(+80 ms audio latency, see below)* |
| 80 | no (falls behind) | — |

**~72 real-time sessions per device** is the reproducible ceiling on the public SDK 2.34 DLAMI with the default
configuration (`scripts/serve_public.sh`: the fused + LNC2-split depth transformer and per-physical-core TP-worker
pinning; see below). Some instances reach 80-84 depending on host-CPU state. For 10-minute conversations the sustained
ceiling is similar. Set the admission limit with `MOSHI_MAX_SESSIONS`; sessions beyond it are rejected cleanly, and
admitting more than the real-time capacity degrades *every* session.

> **TP-worker pinning is required for real time (default on).** The ceiling is set by the per-frame **host** cycle
> (orchestrator + engine core + 4 TP workers + API), not by the device (steady LM step ~53 ms). On trn2.3xlarge
> (6 physical cores / 12 vCPUs) the 4 TP workers must each get their own physical core; sharing one set makes them
> contend and the host cycle stalls (p50 ~150 ms pinned vs >1 s shared at the same session count, plus a warm-up run).
> `serve_public.sh` sets `MOSHI_PIN_PERCORE=1` (worker k -> core {2,3,4,5} + its SMT sibling). Set it to 0 for the old
> shared set. The exact ceiling still varies a few sessions by instance CPU state -- measure on your own instance.

> **Depth-transformer core split (default on).** `serve_public.sh` sets `MOSHI_DEP_FUSED_SPLIT=1`: the fused depth
> transformer is split across the two physical NeuronCores of each LNC=2 logical core. It takes ~1 ms off the device LM
> step (54 -> 53 ms). The output is bitwise-identical to the unsplit kernel. Set `MOSHI_DEP_FUSED_SPLIT=0` to disable.

> **Trn3.** The same code runs unchanged on a Trainium3 device (one trn3 device = TP4 at LNC=2). The LM step is ~1.5x
> faster than on trn2 (bucket 96: ~35 vs ~54 ms, the step is KV-read/HBM-bandwidth bound), and the device handles 128+
> rows per step with headroom; the host cycle then becomes the limit, around 112 real-time sessions per device.

> **Latency trade-off.** The headline result uses `MOSHI_DEFER_DEC=1`, which decodes each frame's audio on the
> accelerator while the host prepares the next step, adding one frame (80 ms) of output latency. Without it the ceiling
> is a few sessions lower at lower latency. Speech quality is unchanged (Whisper WER median ~0.10 either way).

## Reliability (same instance and configuration)
- Long 10-minute conversations run back to back for an hour: no errors, frames on time, latency and memory flat over the
  hour. Same with 4-minute conversations and with random 5 s - 10 min conversations including abrupt client disconnects.
- Output after 2000+ churned sessions is bit-identical to a fresh server (no state carried between sessions).
- Killing any server process fails fast (health check unhealthy within 1 s, every client notified). Warm restart is
  ~2 minutes with a populated compile cache. Run under a supervisor (`scripts/serve_public.sh` + a readiness check, or
  a container restart policy); for zero downtime run two servers.

## 1. Launch an instance

- **Instance:** `trn2.3xlarge` (1 Trainium2 device, 4 logical NeuronCores at the default LNC=2).
- **AMI:** *Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34* (multi-framework). Find the ID in your region:
  ```bash
  aws ssm get-parameter --region <region> \
    --name /aws/service/neuron/dlami/multi-framework/ubuntu-24.04/latest/image_id \
    --query Parameter.Value --output text
  ```
- **Disk:** 300 GB or more.

## 2. Prepare the instance (once)

```bash
# 64 GB swap (the compiler needs host RAM on the first compile)
sudo fallocate -l 64G /swapfile && sudo chmod 600 /swapfile
sudo mkswap --force /swapfile && sudo swapon /swapfile
# keep Ubuntu's background upgrades from stealing a CPU mid-run
sudo systemctl disable --now unattended-upgrades apt-daily.timer apt-daily-upgrade.timer

# gated model: log in to Hugging Face with a token that has access to nvidia/personaplex-7b-v1
huggingface-cli login   # or: export HF_TOKEN=...
```

## 3. Install the plugin

```bash
git clone -b contrib/moshi https://github.com/jimburtoft/vllm-omni-neuron.git && cd vllm-omni-neuron/contrib/moshi
bash install.sh          # pip-installs the plugin, drops a .pth, and applies the two vendored patches
```

`install.sh` does four things in the SDK 2.34 vLLM-Omni venv:
1. `pip install -e .` — registers the `moshi_neuron` pipeline via a vLLM-Omni plugin entry point.
2. installs `moshi_neuron_bootstrap.pth` so the pipeline registers in every worker process (including the spawned
   duplex-engine child).
3. applies `patches/vllm_omni_032_perf.patch` — backports of upstream vLLM-Omni duplex CPU-path PRs not yet in the
   0.32.0.0.3.0 release.
4. applies `patches/nkilib08_attention_tkg_va_batch.patch` — an opt-in attention-kernel change (`NKILIB_VA_BATCH`);
   pending upstream in the NKI kernel library.

## 4. Serve

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_omni_0_32_0_0_3_0/bin/activate
bash scripts/serve_public.sh moshi          # starts the server (record config, B=96), pins the orchestrator loop
# first start compiles the graphs (~1-2 h, cached afterwards); serves on ws://<host>:8000/v1/realtime?duplex=1
```

Then drive it with the bundled load client, or your own OpenAI-Realtime WebSocket client:

```bash
bash scripts/serve_public.sh moshi 72        # same, plus 72 concurrent 4-min sessions from the bundled client
python scripts/rel_analyze.py ~/runs/moshi   # per-window delivery / latency summary
```

## How it works

vLLM-Omni runs Moshi-architecture models as a duplex pipeline. `contrib/moshi` adds the Neuron worker for the stage-0
graph and the host-side integration. In the throughput layout one stage-0 worker owns the whole device:

| Stage | Where | Work per 80 ms frame, for every live session |
|---|---|---|
| 0 | 4 NeuronCores (TP4) | Mimi-encode the user's 1920 samples, one compiled graph (Helium step + depth-transformer steps + sampling), Mimi-decode the reply |
| 1 | host | pass the PCM through to the vLLM-Omni duplex front end |

Every session's streaming state (Mimi convolution buffers, transformer KV caches) stays in device memory, so only
audio and a few tokens cross the host per frame. The attention runs on the fused decode kernel from the Neuron Kernel
Library over a block-paged ring KV cache; everything else is PyTorch compiled by the Neuron compiler.

## Key environment variables (set by `serve_public.sh`)

| Variable | Default | Purpose |
|---|---|---|
| `NEURON_LOGICAL_NC_CONFIG=2` | — | LNC=2 (4 logical cores). The public vllm-neuron defaults to LNC=1, which does not fit this model. |
| `MOSHI_KV_SLOTS=1536` | — | KV ring size. The internal default (3072) does not fit at B=96+. |
| `MOSHI_MAX_SESSIONS` | = row count | admission limit; set to your real-time capacity (e.g. 72). |
| `MOSHI_DEFER_DEC=1` | on | deferred Mimi decode (+80 ms audio latency, +sessions). |
| `MOSHI_DEP_FUSED_SPLIT=1` | on | split the fused depth transformer across the LNC=2 core pair (~1 ms off the LM step, bitwise-equal). |
| `MOSHI_PIN_PERCORE=1` | on | pin each TP worker to its own physical core (required for real time on trn2.3xlarge). |
| `NKILIB_VA_BATCH=1` | on | the vendored attention-kernel change. |
| `B` / `BUCKETS` | 96 / 96,100,104 | compiled batch size and buckets (admission is capped by `MOSHI_MAX_SESSIONS`). |
