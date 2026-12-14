# Qwen3-4B pretraining on AWS Trainium2 with TorchTitan Neuron

This example pretrains Qwen3-4B from random initialization on one `trn2.48xlarge` instance. That instance has 16 Trainium2 devices, which give 64 NeuronCores at the default LNC=2, and training runs one rank per core. It uses only public software:
- [TorchTitan Neuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/training/torchtitan/index.html), the PyTorch-native pretraining library for Trainium. It is built on the TorchNeuron backend (`torch.device("neuron")`, `torch.compile(backend="neuron")`).
- The Qwen3-4B recipes that already ship in [aws-neuron/torchtitan-neuron](https://github.com/aws-neuron/torchtitan-neuron) (branch `release_2.34.0`).

There is no model code, patch or custom kernel. `run_qwen3_4b_pretrain.sh` selects a recipe and sets the parallel layout that measured fastest.

## 1. Launch an instance
- **Instance:** `trn2.48xlarge`.
- **AMI:** *Deep Learning AMI Neuron (Ubuntu 24.04) SDK 2.34.0* (multi-framework). Find the latest ID with SSM:
  ```bash
  aws ssm get-parameter --region <region> \
    --name /aws/service/neuron/dlami/multi-framework/ubuntu-24.04/latest/image_id \
    --query Parameter.Value --output text
  ```
- **Disk:** a 500 GB root volume. Write checkpoints to instance-store NVMe (section 4), not to the root volume.

Tested versions, already installed in the DLAMI's torch-neuronx venv:

| Component | Version |
|---|---|
| venv | `/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1` |
| torch / torch-neuronx | 2.14.0 / 2.14.3.1 |
| torchtitan-neuron | 0.2.2+neuron.2, commit `42818009` |
| neuronx-cc / nki | 2.29.16866.0 / 0.8.0 |
| Neuron runtime / collectives / driver | 2.36.8.0 / 2.36.0.0 / 2.32.6.0 |

**Nothing needs to be installed.** The DLAMI already has a torchtitan-neuron checkout at `/source-repos/aws_neuronx_venv_torch_neuronx_2_14_3_1/torchtitan-neuron`, installed in the venv. To use your own checkout instead, follow [How to set up TorchTitan Neuron](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/training/torchtitan/get-started/setup-torchtitan-neuron.html) and set `TT_DIR=/path/to/torchtitan-neuron`.

Recommended once per instance: the DLAMI has no swap, and 64 compiler processes can use a lot of host memory.
```bash
sudo dd if=/dev/zero of=/swapfile bs=1M count=65536 status=none && sudo chmod 600 /swapfile \
  && sudo mkswap --force /swapfile && sudo swapon /swapfile
```

## 2. Train
```bash
chmod +x run_qwen3_4b_pretrain.sh
./run_qwen3_4b_pretrain.sh                                     # 100 steps, streaming C4, SimpleFSDP + torch.compile
STEPS=1000 OUT=/mnt/nvme/run1 ./run_qwen3_4b_pretrain.sh \
    --checkpoint.enable --checkpoint.interval 500              # with checkpoints (see section 4)
RECIPE=eager DATASET=c4_test ./run_qwen3_4b_pretrain.sh        # simplest bring-up, no network needed for data
```

The script performs these steps:
1. It downloads the Qwen3-4B tokenizer into `assets/hf/Qwen3-4B`. Only the tokenizer is fetched, because training starts from random weights.
2. It calls TorchTitan's `run_train.sh` (a `torchrun` wrapper) with `NGPU=64`.
3. Extra arguments go straight to `torchtitan.train`, so every TorchTitan option works, for example `--training.seq_len`, `--optimizer.lr`, `--dataloader.dataset` and `--checkpoint.*`.

| `RECIPE=` | TorchTitan module / config | Layout the script sets |
|---|---|---|
| `simplefsdp_compile` (default) | `torchtitan_neuron.experiments.graph_trainer.qwen3` / `simple_fsdp_qwen3_4b_tp4_fsdp16_sac` | TP1 x FSDP64, global batch 64 |
| `fsdp2_compile` | `torchtitan_neuron.models.qwen3` / `qwen3_4b_tp4_fsdp16_sac_compile` | TP1 x FSDP64, global batch 64 |
| `eager` | `torchtitan_neuron.models.qwen3` / `qwen3_4b_tp4_fsdp16_sac_eager` | recipe default TP4 x FSDP16, global batch 16 |

Other environment overrides:
- `STEPS` (default 100). LR warmup is set to `STEPS/5`.
- `DATASET`: `c4` (default) streams `allenai/c4` from Hugging Face. `c4_test` is the small split bundled in the repository.
- `OUT`: the output and checkpoint directory.
- `TT_DIR`, `VENV`: the torchtitan-neuron checkout and venv to use.

With many ranks, streaming C4 anonymously can hit HTTP 429 rate limits; set `HF_TOKEN` to avoid them. To train on your own data, register a dataset as described in `docs/datasets.md` in the torchtitan-neuron repository.

## 3. What to expect (measured on trn2.48xlarge, 2026-12-08)

All runs used seq 4096, local batch 1, bf16, selective activation checkpointing and random initialization. Each number is the median of steps 5-20 as TorchTitan reports it on rank 0. MFU is TorchTitan's own calculation.

| Recipe | Layout | Global batch | tok/s per rank | tok/s per instance | MFU | Peak device memory per rank | Loss, step 1 -> 20 |
|---|---|---|---|---|---|---|---|
| Eager (shipped recipe) | TP4 x FSDP16 | 16 | 560 | ~35.8k | 11.1 % | 6.7 GiB | 12.39 -> 7.99 |
| FSDP2 + compile (shipped recipe) | TP4 x FSDP16 | 16 | 1,195 | ~76.5k | 23.7 % | 5.5 GiB | 12.48 -> 8.15 |
| SimpleFSDP + compile (shipped recipe) | TP4 x FSDP16 | 16 | 1,310 | ~83.8k | 26.0 % | 4.1 GiB | 12.41 -> 8.00 |
| FSDP2 + compile | TP1 x FSDP64 | 64 | 1,772 | ~113k | 35.2 % | 16.1 GiB | 12.37 -> 7.98 |
| **SimpleFSDP + compile (script default)** | **TP1 x FSDP64** | **64** | **1,878** | **~120k** | **37.3 %** | 13.1 GiB | 12.45 -> 7.91 |

**200 steps with the script default** (streaming C4, warmup 40, a checkpoint every 100 steps):
- Loss fell from 12.35 to 7.24 at step 50, 6.50 at step 100 and 6.09 at step 200.
- Throughput was steady at 1,850-1,866 tok/s per rank, 36.7-37.1 % MFU.
- The first step, which compiles the graphs, took about 60 s. The whole run took about 9 minutes.

**Why TP1 is faster than the recipes' TP4 for a 4B model.** With FSDP sharding the parameters, gradients and optimizer state across 64 ranks, Qwen3-4B fits in device memory without tensor parallelism. TP1 avoids the per-layer TP collectives. Switch back to TP4 (`--parallelism.tensor_parallel_degree 4`) if you raise the sequence length or batch size and run out of device memory.

**The first step is slow.** It compiles every graph, which takes about 1-2 minutes. Compiled graphs are cached on disk, so later runs with the same configuration start quickly. Changing the sequence length, batch size, parallel layout or LNC triggers a recompile. Only static shapes are supported, so keep `seq_len` and `local_batch_size` fixed for a run.

**Faster loss: `--loss.num_chunks 1` (or apply PR #20).** TorchTitan computes the output layer and the loss in 8 sequence chunks to save memory. With SimpleFSDP in torchtitan-neuron 2.34, each chunk re-gathers the output-layer weight and reduce-scatters its full fp32 gradient (1.56 GB for Qwen3-4B), so a step does 8 of each instead of 1. You can work around it either way:
- Pass `--loss.num_chunks 1`. This measured 2,084 tok/s per rank (41.4 % MFU, +10.5 %) and uses 17.0 GiB of device memory instead of 13.1 GiB.
- Apply [aws-neuron/torchtitan-neuron#20](https://github.com/aws-neuron/torchtitan-neuron/pull/20), which gathers the weight once and reduces the gradient once at any chunk count. Measured with that PR, the default 8 chunks give 2,001 tok/s per rank (39.7 %, 13.7 GiB), 4 chunks give 2,048 (40.7 %, 14.9 GiB), and 1 chunk gives 2,092 (41.6 %, 15.1 GiB).

These are 30-step numbers. Run at least 150 steps and quote the steady-state median before comparing configurations.

## 4. Checkpoints

TorchTitan saves with `torch.distributed.checkpoint`. A full checkpoint (model plus optimizer state) is about 47 GB.

| Checkpoint location | Save time |
|---|---|
| 500 GB gp3 root volume | 385 s |
| Instance-store NVMe, RAID0 | **10 s** |

Resuming is automatic: rerun with the same `OUT` and `--checkpoint.enable` and a larger `STEPS`. The test resume from step 20 loaded in 7.6 s, and loss continued from 7.97 to 7.81 by step 30.

To set up the instance-store NVMe drives as one RAID0 volume:
```bash
D=$(lsblk -dn -o NAME,MODEL | grep "Instance Storage" | awk '{print "/dev/"$1}')
sudo mdadm --create /dev/md0 --level=0 --raid-devices=$(echo $D | wc -w) $D --run
sudo mkfs.xfs -f /dev/md0 && sudo mkdir -p /mnt/nvme && sudo mount /dev/md0 /mnt/nvme && sudo chown $USER /mnt/nvme
```
Instance storage is erased when the instance stops, so copy checkpoints you want to keep to S3 or FSx for Lustre.

## 5. Multi-node

Set `NNODES` and `RDZV_ENDPOINT`, and start the script once on each node, for example with `mpirun`. Because the configs set `data_parallel_shard_degree=-1`, FSDP spreads across all ranks. See "Scale to multiple nodes" in the [TorchTitan Neuron basic training tutorial](https://awsdocs-neuron.readthedocs-hosted.com/en/latest/training/torchtitan/tutorials/tutorial-basic-training.html). Multi-node was not tested for this example.
