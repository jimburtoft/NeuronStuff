# Laya typed decisions on Trainium2 with TorchNeuron (Neuron SDK 2.34)

Run [`convaiinnovations/laya`](https://huggingface.co/convaiinnovations/laya), a calibrated, non-autoregressive
decision model, on one `trn2.3xlarge` with PyTorch Native (`torch.compile(backend="neuron")`). You give it a
**state** (an email, a ticket, a document) and **typed questions** (choice / score / yes-no). It reads the state
once and returns a calibrated probability for every answer.

The model is a 28-layer ModernBERT-large encoder (395M parameters, up to 8,192 tokens, alternating global and
128-token sliding-window attention) plus Laya's typed decision head. This guide uses the public **Neuron SDK 2.34
DLAMI** (`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`) and its torch-neuronx venv: torch 2.14.0,
torch-neuronx 2.14.3.1, neuronx-cc 2.29.16866.0, nki 0.8.0. There is no container and no extra Neuron packages.
Every command below was run as written on a fresh `trn2.3xlarge` from that DLAMI on 2026-12-06.

`laya_neuron.NeuronAgent` is a drop-in for `laya.Agent.predict`. It uses laya's own tokenizer, prompt building and
answer decoding, and runs the encoder and decision head on a NeuronCore:

- **bf16 weights with an fp32 residual stream** (LayerNorm, residual adds and the GeGLU product in fp32);
- **static shape buckets** (sequence length x questions x options), compiled once per bucket;
- **per-layer compile**: one graph per layer type and bucket instead of one whole-model graph;
- **only the rows the head needs**: the last head layer computes the [CLS] and option-marker rows only;
- **sequence packing** (throughput path): several questions share one row with block-diagonal attention, so short
  questions are not padded to the bucket length;
- **long context (1k-8k tokens)**: NKI Library `attention_cte` with per-query bounds for the global layers, and a
  fused banded-attention NKI kernel (`laya_neuron/nki_swa.py`) for the sliding-window layers.

## Results

Measured on one Trainium2 device (`trn2.3xlarge`) on the public DLAMI, with the scripts in this directory.

**Accuracy** (three-way gate against the CPU FP32 model and CPU bf16 autocast, see [Accuracy](#5-accuracy-gate)):

| Set | Questions | Error vs FP32, relative to CPU bf16 (R) | Max probability difference | Answers that differ from FP32 | Gate |
|---|---|---|---|---|---|
| AG News, Emotion, SST-5, long multi-question, model-card email | 614 | 1.00 | 0.064 | 2 | **PASS** |
| Long documents, 1k-8k tokens | 80 | 1.19 | 0.011 | 0 | **PASS** |

Task accuracy and calibration (ECE) on the labeled sets match FP32 within the gate's limits (1 case in 100, 0.01).

**Throughput**, one process per NeuronCore (LNC=1, 8 processes), packed, including host-device copies:

| Sequence length (tokens) | 128 | 256 | 512 | 1,024 | 2,048 | 4,096 | 8,192 |
|---|---|---|---|---|---|---|---|
| Questions/s per device | 3,649 | 1,564 | 618 | 365 | 162 | 71 | 22 |

**Request latency**, one NeuronCore (LNC=2), real inputs (AG News article + N questions), end to end (tokenize,
bucket, device, decode):

| Questions per request | 1 | 5 | 10 | 50 |
|---|---|---|---|---|
| p50 latency (ms) | 6.4 | 15.6 | 68.1 | 271.4 |
| p99 latency (ms) | 8.9 | 33.4 | 153.4 | 544.2 |

---

## 1. Launch the instance

| Setting | Value |
|---|---|
| Instance type | `trn2.3xlarge` (1 Trainium2 device: 8 physical NeuronCores, 4 logical cores at LNC=2 or 8 at LNC=1) |
| AMI name | **`Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203`** |
| Neuron SDK | **2.34** |
| Disk | 100 GB gp3 is enough (checkpoint 0.8 GB, compile cache well under 1 GB) |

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

The DLAMI ships with **no swap**, and `neuronx-cc` can use a lot of host RAM. When it runs out of memory, the error
blames the compiler, not memory. The throughput script runs eight processes; they compile one at a time, but swap is
still the safe default.

```bash
sudo dd if=/dev/zero of=/swapfile bs=1M count=65536 status=none
sudo chmod 600 /swapfile
sudo mkswap --force /swapfile
sudo swapon /swapfile
```

---

## 2. Install

```bash
git clone https://github.com/jimburtoft/NeuronStuff.git
cd NeuronStuff/laya-torch-neuronx
bash scripts/bootstrap.sh
source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate
source ~/laya_env.sh
```

`scripts/bootstrap.sh`:

- installs `laya==0.5.10` and `transformers==5.24.1` (with `--no-deps`) into `~/xpkgs`, a side directory on
  `PYTHONPATH`, so the DLAMI venv and its torch / torch-neuronx stay exactly as shipped;
- downloads the checkpoint into `./laya_ckpt`, pinned to the Hub revision this guide was validated on
  (`44240c3b`). Newer Laya releases change the model; re-run the accuracy gate before using one.

---

## 3. Run it

```python
from laya_neuron import NeuronAgent

agent = NeuronAgent("laya_ckpt")       # one NeuronCore; LNC=2 unless NEURON_LOGICAL_NC_CONFIG says otherwise

state = "Hi, we were billed twice for March. Please refund the duplicate today or we will cancel our plan."
questions = {
    "department": {"type": "choice", "instructions": "Which department should handle this?",
                   "criteria": {"billing": "invoices, payments, refunds",
                                "technical": "bugs, outages, system errors",
                                "other": "everything else"}},
    "urgency": {"type": "score", "instructions": "How urgent is this?",
                "criteria": ["not urgent", "soon", "blocking"]},
    "churn": {"type": "noul", "instructions": "Does the user threaten to cancel or leave?"},
}
print(agent.predict(state, questions))
```

```text
{'answers': {'department': {'type': 'choice', 'choice': 'billing',
                            'probabilities': {'billing': 0.9867, 'technical': 0.0078, 'other': 0.0055}, ...},
             'urgency': {'type': 'score', 'score': 1.7796, 'probabilities': {'0': 0.0379, '1': 0.1446, '2': 0.8175}, ...},
             'churn': {'type': 'noul', 'noul': 0.8809, ...}}}
```

The output has the same keys and structure as `laya.Agent.predict`.

- **The first call for each new shape compiles** (sequence length, number of questions and number of options are
  rounded up to a bucket). Later calls with the same bucket reuse it. Call `agent.warmup()` once at start-up to
  compile every bucket before serving, and set `TORCH_NEURONX_NEFF_CACHE_DIR` to a persistent directory so the next
  process loads the compiled graphs from disk instead of compiling.
- **Long inputs**: by default the agent uses the checkpoint's `max_len` (512). Pass `NeuronAgent("laya_ckpt",
  max_len=8192)` to accept documents up to 8,192 tokens; buckets of 1,024 tokens and above use the NKI attention
  kernels.
- **One agent runs on one NeuronCore.** For full-device throughput run one process per core with
  `NEURON_RT_VISIBLE_CORES`, as `scripts/dp_bench.py` does.
- **LNC**: `NEURON_LOGICAL_NC_CONFIG=2` (the trn2 default) gives 4 cores of 2 physical cores each; `=1` gives 8. LNC=2
  has lower single-request latency; LNC=1 with 8 processes has the higher device throughput. Set it before the
  process starts; it applies to compile and runtime.
- `precision="bf16_resid32"` is the default. `precision="bf16"` (plain bf16) and `precision="fp32_matmult"` (fp32
  weights, compiler bf16 matmuls) are also available.

---

## 4. Throughput

```bash
python scripts/dp_bench.py --root laya_ckpt --lnc 1 --L 128 --n 64 --packed
python scripts/dp_bench.py --root laya_ckpt --lnc 1 --L 256 --n 32 --packed
python scripts/dp_bench.py --root laya_ckpt --lnc 1 --L 512 --n 16 --packed
python scripts/dp_bench.py --root laya_ckpt --lnc 1 --L 2048 --n 8 --packed --long
```

```text
{"L": 128, "n": 64, "packed": true, "lnc": 1, "dp": 8, "questions_per_s": 3649.2, "per_rank_spread_pct": 0.38, "overlap_frac": 0.997, "step_ms_p50": 140.371}
```

Each of the 8 processes takes one NeuronCore, compiles (one at a time), waits for the others, then all of them time
the same 30 s window. A step is a synthetic batch of `n` questions at bucket length `L`, half of them half-length,
including the copy of the inputs to the device and of the logits back. `--packed` packs those questions into rows
of `L` tokens. `--long` turns on the NKI attention kernels (use it for `L` >= 1,024).

`n` per length in the results table: 64 / 32 / 16 / 16 / 8 / 4 / 2 for 128 ... 8,192 tokens.

## Request latency

```bash
NEURON_LOGICAL_NC_CONFIG=2 python scripts/e2e_latency.py --root laya_ckpt --qpc 1,5,10,50 --iters 200 \
    --row-cap 512:16 --head-select --resid-fp32
```

Each request is one AG News article with 1, 5, 10 or 50 questions, through the full `predict` path on one core.
The p99 spread comes from the articles' different lengths: a request that crosses a sequence-length or
question-count bucket runs the next bigger shape.

---

## 5. Accuracy gate

Build the CPU references once (on the instance's CPU), then gate the Neuron run against them:

```bash
python harness/validate.py ref --root laya_ckpt --out refs/fp32.npz --mode fp32
python harness/validate.py ref --root laya_ckpt --out refs/bf16_autocast.npz --mode bf16_autocast
NEURON_LOGICAL_NC_CONFIG=1 python -m laya_neuron.test_gate --root laya_ckpt \
    --gold refs/fp32.npz --floor refs/bf16_autocast.npz
```

```text
 "R": 1.0006117299212403,
...
edge: max-length state, mixed OK ...
NEURON GATE PASS
```

Long documents (1k-8k tokens). The CPU references for this set take a while (FP32 on the instance's CPU runs
about 20 minutes):

```bash
export LAYA_CASES=harness/data/cases_long_sweep.json LAYA_MAX_LEN=8192
python harness/validate.py ref --root laya_ckpt --out refs/long_fp32.npz --mode fp32
python harness/validate.py ref --root laya_ckpt --out refs/long_bf16_autocast.npz --mode bf16_autocast
NEURON_LOGICAL_NC_CONFIG=1 python -m laya_neuron.test_gate --root laya_ckpt --max-len 8192 \
    --gold refs/long_fp32.npz --floor refs/long_bf16_autocast.npz
```

The gate compares, for every question, the probabilities users read (after Laya's temperature scaling):

- **R** = mean |p_neuron - p_fp32| divided by mean |p_bf16 - p_fp32|, where bf16 is CPU `torch.autocast(bfloat16)`
  of the same model. R <= 2 passes: the Neuron run is no further from FP32 than about twice what bf16 alone costs.
- the largest probability difference must stay within twice the bf16 one (or 0.02);
- answers that differ from FP32 (argmax) at most one more than bf16 has;
- accuracy and calibration (ECE) on the labeled sets within 1 case in 100 and 0.01 of FP32.

`test_gate` also checks an empty state, a single question, a 20-option choice and a maximum-length state through
the public API. The validation set (`harness/data/cases.json`) is frozen rows of public datasets (AG News, Emotion,
SST-5); `harness/build_cases.py` rebuilds it (needs `pip install datasets`).

---

## Files

| Path | What it is |
|---|---|
| `laya_neuron/__init__.py` | `NeuronAgent`: the drop-in `predict` API |
| `laya_neuron/model.py` | Neuron forward for the ModernBERT encoder and Laya's head; per-layer compile; packed forward |
| `laya_neuron/nki_attn.py` | NKI Library `attention_cte` with per-query bounds (global layers, L >= 1,024) |
| `laya_neuron/nki_swa.py` | Fused banded (sliding-window) attention NKI kernel (sliding layers, L >= 1,024) |
| `laya_neuron/runtime.py` | Bucketing, padding and sequence packing |
| `laya_neuron/test_gate.py` | Accuracy gate through the public API |
| `harness/` | CPU references, gate metrics, frozen validation sets |
| `scripts/dp_bench.py` | Full-device throughput (one process per core) |
| `scripts/e2e_latency.py` | One-core request latency |
| `scripts/run_neuron.py` | Accuracy cases and single-core benchmarks with every model option exposed |
| `scripts/bootstrap.sh` | Install laya into a side directory and download the checkpoint |

## Notes and limits

- Validated on the root (English) `convaiinnovations/laya` text checkpoint at the pinned revision. The
  `multilingual/` sub-checkpoint loads the same way (`NeuronAgent("laya_ckpt/multilingual")`) but is not covered by
  the gate here. To gate it, build `cases_multilingual.json` with `python harness/build_cases.py --multilingual`
  (needs `pip install datasets`) and run section 5 with `LAYA_CASES` set to it. Laya's image, audio and video inputs
  and the frozen-LLM reader are not covered.
- `NeuronAgent.predict` covers the plain path of `laya.Agent.predict` (state + questions). Hooks and per-language
  temperatures are not applied.
- The checkpoint ships a few temperatures outside laya's valid range; laya clamps them and prints a warning on
  load. That is laya's behavior on CPU too.
- Licenses: Laya is Apache 2.0 (model and `laya` package). This directory is under the repository's Apache 2.0
  license.
