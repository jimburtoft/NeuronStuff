# Triangle attention and triangle multiplication on Trainium: how efficiently they run

[`jburtoft/triangle-attention-neuron-kernels`](https://huggingface.co/kernels/jburtoft/triangle-attention-neuron-kernels) (HF Kernel Hub, version 1.4.2) provides NKI kernels for the
two pair-stack operations of AlphaFold-family structure models (Boltz-2, AlphaFold 3, OpenFold):

- **Triangle attention** (Algorithms 13 / 14): a packed forward kernel that puts 4 pair rows on the Tensor Engine at
  once (up to 1,152 tokens), a modified NKI Library flash-attention kernel above that, and a backward kernel that also
  returns the gradient of the bias shared by all rows of a head.
- **Triangle multiplication** (Algorithms 11 / 12): a channel-major forward (batched matmul between compiled
  prologue and epilogue) and a backward kernel that computes both input gradients in one launch.
- **LayerNorm + projections backward**, for the attention module's input block in training.

Install and use: see the [package README](https://huggingface.co/kernels/jburtoft/triangle-attention-neuron-kernels). This page summarises how close the kernels get to the hardware.

## Results

One kernel call at the shapes Boltz-2 uses (64 pair rows x 4 heads of size 32; 128 channels), bf16, one logical
NeuronCore (LNC=2), Neuron SDK 2.34. trn2 = trn2.3xlarge, trn3 = trn3 (Trn3 UltraServer node). Peak = 157.3 TFLOPS
bf16 per logical NeuronCore on both.

| kernel | tokens | trn2 latency | trn2 useful MFU | trn3 latency | trn3 useful MFU | bound by |
|---|---:|---:|---:|---:|---:|---|
| Triangle attention, forward | 384 | 0.53 ms | 7.7% | 0.40 ms | 7.6% * | Tensor engine (small 32-row matmuls) + Vector engine |
| Triangle attention, forward | 704 | 1.64 ms | 6.8% | 1.37 ms | 8.4% | Tensor engine (small 32-row matmuls) + Vector engine |
| Triangle attention, forward | 1024 | 2.70 ms | 8.9% | 1.96 ms | 12.1% | Tensor engine (small 32-row matmuls) + Vector engine |
| Triangle attention, backward | 384 | 0.74 ms | 13.8% | 0.64 ms | 16.8% | Vector engine (dS, bias gradient) |
| Triangle attention, backward | 704 | 1.90 ms | 15.0% | 1.58 ms | 18.7% | Vector engine (dS, bias gradient) |
| Triangle attention, backward | 1024 | 2.91 ms | 20.6% | 2.80 ms | 20.8% | Vector engine (dS, bias gradient) |
| Triangle multiplication, backward | 384 | 0.45 ms | 53.8% | 0.38 ms | 48.0% * | Tensor engine |
| Triangle multiplication, backward | 704 | 1.71 ms | 71.9% | 1.78 ms | 63.6% * | Tensor engine |
| Triangle multiplication, backward | 1024 | 4.01 ms | 90.3% | 4.17 ms | 83.7% * | Tensor engine |
| LayerNorm + projections, backward | 384 | 1.76 ms | 15.3% | 1.26 ms | 19.6% * | Tensor + Scalar engines |
| LayerNorm + projections, backward | 704 | 5.59 ms | 15.5% | 3.85 ms | 22.5% | Tensor + Scalar engines |

\* On trn3 the single profiled execution for these rows ran slower than the timed median; the figure shown is from
the wall-clock median (a lower bound). Full tables (192-1,024 tokens, HFU, per-engine utilisation): [BENCHMARKS.md](https://huggingface.co/kernels/jburtoft/triangle-attention-neuron-kernels/blob/main/BENCHMARKS.md).

## Reading the numbers

- **Triangle multiplication is near the hardware limit.** Its backward runs a stream of full-size 128 x 128 x 512
  bf16 matmuls and reaches 72% (704 tokens) to 90% (1,024 tokens) of the Tensor Engine's peak in useful work.
- **Triangle attention cannot get close to the Tensor Engine's peak, by construction.** With head size 32 each score
  element carries only 64 (forward) to 160 (backward) multiply-adds of matrix work, but several elementwise
  operations: exponent, max, normalisation, the masked bias and, in the backward, the shared-bias gradient summed
  over every row. Those run on the Vector and Scalar Engines, which are 70-95% busy and set the kernel's time. The
  kernels push that elementwise work down (4 rows packed per Tensor Engine pass, the bias added by matmul instead of
  the Vector Engine, bf16 pre-sums for the bias gradient). The useful-MFU figure is low because the operation itself
  has little matrix work, not because the matrix units sit idle without reason.
- **trn3 helps the attention kernels most.** Its Vector Engine clock is 25% higher than trn2's: the attention forward
  is 1.2-1.4x faster at 704-1,024 tokens, the backward 1.2x at 704. The Tensor-Engine-bound triangle-multiplication
  backward runs about the same (within 4%), as the Tensor Engine peak is unchanged.
- **1.4.0** made the attention kernels 1.1-1.5x faster than 1.3.x on trn2 (forward 2.47 -> 1.64 ms and backward
  2.11 -> 1.90 ms at 704 tokens) with identical outputs, by removing per-block DMA transposes that serialised the
  output matmuls, folding small Vector operations into larger ones, and moving a Vector-only accumulation to the idle
  GpSimd engine.

At the module level (Boltz-2 weights, trn2, SDK 2.34, package 1.4.2, each module compiled as one graph against the
stock module compiled the same way), triangle-attention modules are 1.8-2.9x faster for inference at 384-1,024 tokens
(the triangle-multiplication split is 1.2-150x faster than the stock one-graph compilation, which lowers the
contraction badly up to 704 tokens). For training forward + backward the attention modules are 2.0-3.0x faster than
stock eager autograd and triangle multiplication 1.3-1.4x. In a full Boltz-2 prediction on one logical NeuronCore,
8EIL (192 tokens) takes 24 s instead of 35 s and 8CPK (384 tokens) 41 s instead of 66 s, with unchanged accuracy
against crystal structures. Details: the package README.

## Re-run it

On a trn2 or trn3 instance with the Neuron SDK 2.34 DLAMI (PyTorch Native environment
`/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1`):

```bash
source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate
pip install kernels pyarrow pandas
git clone https://huggingface.co/kernels/jburtoft/triangle-attention-neuron-kernels
cd triangle-attention-neuron-kernels/examples
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_RT_VISIBLE_CORES=0
python benchmark_efficiency.py --sizes 384 704 1024 --out results.json
```

`benchmark_efficiency.py` loads the package with `kernels.get_kernel` (add `--local ../build/torch-neuron` to use the
clone), runs each kernel alone on the device, times it, captures one execution with `neuron-explorer` and reads the
profiler's tables. It prints a markdown table and writes `results.json`. `--no-profile` skips the profiler (latency
only); `--kernels attn_bwd trimul_bwd` restricts the set.
