# Cross-HBM-bank weight placement on Trainium2, from Rust

A trn2 device has four HBM banks, two on each die. Starting with **Neuron SDK 2.34** (runtime library
2.36), the stock runtime lets you move model weights between those banks and run models against
weights in a neighbouring bank. Earlier releases rejected both. You don't need any runtime patches,
driver ioctls or framework, just the documented `libnrt` C API, called from Rust.

These examples show what that enables for serving many models that share one architecture (for
example a fleet of fine-tuned variants):

| Example | What it shows |
|---|---|
| `bank_map` | Which HBM bank and die backs each logical core, read from the tensor's physical address |
| `bank_matrix` | `nrt_tensor_copy` between all 16 ordered bank pairs, byte-exact, with bandwidth |
| `shared_neff` | Load the NEFF once and switch models by switching the tensor set (no cross-bank needed) |
| `replicate` | Write a model to one bank from the host, copy it device-to-device to the other three, then run all four cores |
| `striped_gather` | Store a model once across the device (25 % per bank) and gather it into one bank on demand |
| `peer_read` | Run a core with its weights in the other bank on the same die (no copy), with the cross-die refusal |
| `one_copy_per_die` | Serve every core from two weight copies, one per die, while the other two banks hold nothing |

Every example checks its output bit-for-bit against a reference and exits non-zero on a mismatch.

## What changed in SDK 2.34

![Cross-bank copy and execute before and after SDK 2.34](images/overview.svg)

| | SDK 2.33 and earlier (runtime 2.35) | **SDK 2.34 (runtime 2.36)** |
|---|---|---|
| `nrt_tensor_copy` between two banks | refused: `Tensors must be allocated on same HBM` | **works for any two banks on one device, including across dies** |
| NEFF input in another bank on the **same die** | refused at execute (`NRT_INVALID`) | **works** |
| NEFF input in a bank on the **other die** | DMA abort during execute | refused **at execute, before any DMA**, with `NRT_INVALID`: `... whose DMA engines cannot reach that HBM` |

So data can move anywhere on the device, and a core can read weights in place from both banks on
its own die. To use weights stored on the other die, copy them first (`replicate`,
`one_copy_per_die`).

## Requirements

- trn2 instance (tested on trn2.3xlarge, one device, 4 HBM banks).
- Neuron SDK 2.34: driver 2.32.6, `aws-neuronx-runtime-lib` 2.36.8; `neuronx-cc` 2.29 (only to
  build the test NEFFs). Tested on *Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0 20261203*,
  which has all of these preinstalled.
- Rust 1.80 or newer (`curl https://sh.rustup.rs -sSf | sh -s -- -y`). The only dependency is
  `libc`. `libnrt` is opened with `dlopen` at run time.

Check the runtime:

```bash
ls /opt/aws/neuron/lib/libnrt.so.2.36*      # must exist
cat /sys/module/neuron/version               # 2.32.6.0
```

## Build

```bash
git clone https://github.com/jimburtoft/NeuronStuff.git
cd NeuronStuff/trn2-cross-bank-rust
cargo build --release
```

## Build the test models

The examples use a small synthetic NEFF: a chain of matmuls where **every weight is a graph
input**. Because the weights are inputs, the NEFF is a ~100 KB program and the weights are
ordinary device tensors that you can place, copy and swap. A model with weights folded in as
constants can't do any of this.

```bash
source /opt/aws_neuronx_venv_pytorch_inference_vllm_0_32_0_1_3_0/bin/activate   # any 2.34 venv with neuronx-cc
python3 scripts/make_neff.py --out neffs/small.neff                                   # 32 x [1024,1024] bf16 = 64 MiB
python3 scripts/make_neff.py --out neffs/skew.neff --layers 48 --dim 2048 --skew      # 448 MiB, uneven tensor sizes
deactivate
```

Each compile takes a minute or two and doesn't need the device. Inputs are named `input0..inputN`
by signature position. `input0` is the activation and the rest are weights. Never sort input
names as strings (`input10` sorts before `input2`). The runtime doesn't check which tensor you
bind to which name, so two same-sized weights bound to the wrong names run without error and
return the wrong answer. `Model::query_io` parses the position from each name and refuses a
signature with gaps.

## Run

```bash
B=target/release
$B/bank_map
$B/bank_matrix
$B/shared_neff     --neff neffs/small.neff
$B/replicate       --neff neffs/small.neff
$B/striped_gather  --neff neffs/skew.neff
$B/peer_read       --neff neffs/small.neff
$B/one_copy_per_die --neff neffs/small.neff                               # LNC=2: 4 cores
NEURON_LOGICAL_NC_CONFIG=1 $B/one_copy_per_die --neff neffs/small.neff    # LNC=1: 8 cores
```

`nrt_init` claims every visible NeuronCore. Run one example at a time and make sure nothing else
holds the device.

## Results (trn2.3xlarge, SDK 2.34 DLAMI 20261203: runtime 2.36.8.0, driver 2.32.6.0, LNC=2 unless noted)

### `bank_map`

![Logical core to HBM bank mapping on trn2 at LNC=2](images/bank_map.svg)

At LNC=2 the mapping is a permutation, not identity. Always decide "same bank" and "same die" from
`nrt_tensor_get_device_allocation_info` (bank index, and bit 47 of the physical address for the
die), never from the core number.

```
 vnc   bank   die
   0  hbm2   die1
   1  hbm3   die1
   2  hbm1   die0
   3  hbm0   die0
```

At LNC=1 there are 8 cores, two per bank (vnc 0,1 -> hbm2; 2,3 -> hbm3; 4,5 -> hbm1; 6,7 -> hbm0).

### `bank_matrix`: every pair copies, at the same speed

![Copy bandwidth between every pair of HBM banks](images/bank_matrix.svg)

64 MiB per copy, median of 5:

```
hbm0 -> hbm1   cross-bank           2.526     26.57  MATCH
hbm0 -> hbm2   cross-DIE            2.522     26.61  MATCH
...
16/16 pairs copied and verified byte-exact
```

All 16 pairs run at 26.5-26.8 GB/s. Crossing the die costs nothing measurable on a copy.

### `shared_neff`: switching models without reloading

![One loaded NEFF serving eight resident models](images/shared_neff.svg)

8 models, 64 MiB of weights each, one loaded NEFF:

| per request (switch + execute), median | ms |
|---|---|
| resident: select a pre-built tensor set | **0.27** |
| reload the NEFF and write the weights from host | 12.9 |

That is **48.6x** faster. The cost is HBM, since every resident model's weights stay on the device.
If a model is used once and evicted, reloading is the right choice.

### `replicate`: host once, then device-to-device

![Host write to one bank, then device-to-device copies to the other three](images/replicate.svg)

| step | | |
|---|---|---|
| host -> one bank | 64 MiB | 12.5 GB/s (PCIe) |
| that bank -> the other 3 banks | 192 MiB in 8.6 ms | **23.5 GB/s** (device to device) |
| 4 cores, each from its own bank | bit-identical | 15,210 executes/s aggregate |

### `striped_gather`: one copy per device instead of one per bank

![A model striped across four banks and gathered into one](images/striped_gather.svg)

A 448 MiB model with uneven tensor sizes, striped largest-first so that each bank holds exactly
25.0 % of the bytes:

```
gather into hbm2 (vnc 0): 448.0 MiB in 18.1 ms = 25.89 GB/s  (336.0 MiB crossed banks)
gathered model output == directly written model output: IDENTICAL
HBM per model: striped 448.0 MiB vs 1792.0 MiB for a copy in every bank
```

The device holds about 4x more distinct models, and a model is ready after an 18 ms gather.
Assign tensors to banks by **bytes**, not round-robin by index. When one tensor is much larger
than the rest, round-robin leaves one bank holding far more than its share, and that bank sets the
gather time.

### `peer_read`: read weights in place from the die-mate bank

![Executing with weights in the local, die-mate and other-die banks](images/peer_read.svg)

Model on vnc 0 (hbm2, die1), 64 MiB of weights:

```
bank   relation      exec ms  vs local  output
hbm2   local          0.2614    1.000x  reference
hbm3   same die       0.3740    1.431x  IDENTICAL
hbm1   other die           -         -  REFUSED (nrt_execute on vnc 0: rc=2 NRT_INVALID)
hbm0   other die           -         -  REFUSED (nrt_execute on vnc 0: rc=2 NRT_INVALID)
```

Reading from the die-mate bank saves both the copy and the HBM for a second copy. It costs some
execute time, and how much depends on the model. Measure it for your model: few large
sequentially-read weights pay more than many moderate ones. The cross-die refusal is
fast and clean, and the runtime logs `Tensor inputN allocated on HBM 0 was passed to a model loaded on
lnc 0 (HBM 2), whose DMA engines cannot reach that HBM` for each tensor.

### `one_copy_per_die`: every core served from two copies

![Eight cores served from two weight copies, one per die](images/one_copy_per_die.svg)

One host write to die 1, one 64 MiB device-to-device copy to die 0 (2.9 ms, 23.4 GB/s), then every
core binds the copy on its own die:

| LNC | cores served | copies | banks with no weights | aggregate |
|---|---|---|---|---|
| 2 | 4/4 bit-identical | 2 | hbm0, hbm3 | 8,645 executes/s |
| 1 | 8/8 bit-identical | 2 | hbm0, hbm3 | 14,964 executes/s |

That's half the weight memory of a copy per bank (4x less than a copy per core at LNC=1). At LNC=1
the cores reading from the die-mate bank run slower than the cores reading their own bank, because
four cores share one bank's bandwidth. Copy per bank or read from the die-mate is a
memory-versus-throughput trade, so measure it on your model.

## Using the API

The whole cross-bank surface is two ordinary calls:

```rust
// Allocate in the bank behind core `vnc` (the bank is a property of where you allocate).
let dst = Tensor::alloc(&rt, "w0", size, vnc)?;
// Device-to-device copy from ANY bank on the device (SDK 2.34+).
dst.copy_from(&src)?;            // nrt_tensor_copy

// Bind weights that live in the die-mate bank directly as NEFF inputs (SDK 2.34+).
model.execute(&[&act, &w_in_peer_bank, ...], &out)?;   // nrt_execute
```

`src/lib.rs` is about 500 lines of `dlopen` bindings and RAII wrappers. Copy it into your project
if you like.

## Notes and limits

- **Cross-die execute is a hardware limit, not a policy.** A core's DMA engines can't all reach
  the other die's banks, so cross-die reads stay unsupported. Cross-die **copies** work at full
  speed, so copy first and then execute.
- **Single device, single process.** Banks on different trn2 devices, or memory owned by another
  process, are out of scope. `nrt_tensor_copy` requires both tensors on the same device.
- **Synthetic models.** The NEFFs are matmul chains sized to look like real weight sets. The
  numbers describe weight movement and binding, not any particular model's inference speed.
- **SDK 2.33 and earlier** refuse every cross-bank call above. `bank_matrix` exits non-zero there,
  so it works as a quick check of which runtime you have.
- `peer_read` prints runtime `ERROR` lines for the refused cross-die binds
  (one per tensor). They are expected; the example's own verdict line follows them.

## Files

```
Cargo.toml
src/lib.rs                     libnrt bindings, Tensor / TensorSet / Model wrappers, test data
src/bin/bank_map.rs
src/bin/bank_matrix.rs
src/bin/shared_neff.rs
src/bin/replicate.rs
src/bin/striped_gather.rs
src/bin/peer_read.rs
src/bin/one_copy_per_die.rs
scripts/make_neff.py           StableHLO matmul chain -> NEFF via neuronx-cc
images/*.svg                   README diagrams (regenerate with python3 images/make_diagrams.py)
```
