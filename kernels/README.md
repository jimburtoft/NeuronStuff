# Kernels

NKI kernels for AWS Trainium and Inferentia, published as reusable packages, with how efficiently they run.
Each entry links to the kernel package (code, install, correctness checks) and to a benchmark you can re-run on your
own instance.

| kernel | what it does | package | efficiency |
|---|---|---|---|
| [Triangle attention and triangle multiplication](./triangle-attention/) | The Pairformer's pair-stack operations (AlphaFold 2 / 3, Boltz-2): inference forward and training backward | [HF Kernel Hub](https://huggingface.co/kernels/jburtoft/triangle-attention-neuron-kernels) | [summary](./triangle-attention/README.md), [full tables](https://huggingface.co/kernels/jburtoft/triangle-attention-neuron-kernels/blob/main/BENCHMARKS.md) |

How efficiency is reported on these pages:

- **Useful MFU**: the FLOPs the math needs (counted from the shapes) divided by the time on the NeuronCore and the
  Tensor Engine's bf16 peak. This is the number to compare between kernels.
- **HFU**: every Tensor Engine instruction the kernel issues, including transposes and other data-movement matmuls,
  as the Neuron profiler (`neuron-explorer`) reports it.
- **Engine utilisation**: how busy each engine (Tensor, Vector, Scalar, DMA) is, from the same profile. It shows which
  engine limits the kernel.
- Latency is device-synced wall time per call. Every number is a hardware measurement with the Neuron SDK version
  stated on the page.
