#!/bin/bash
# Qwen3-4B pretraining on one trn2.48xlarge (64 logical NeuronCores, LNC=2) with TorchTitan Neuron.
# Tested on the AWS Neuron SDK 2.34 DLAMI (torch-neuronx 2.14.3.1, torchtitan-neuron 0.2.2+neuron.2).
#
# Usage:
#   ./run_qwen3_4b_pretrain.sh                 # recommended: SimpleFSDP + torch.compile, TP1 x FSDP64
#   RECIPE=fsdp2_compile ./run_qwen3_4b_pretrain.sh
#   RECIPE=eager         ./run_qwen3_4b_pretrain.sh
#   ./run_qwen3_4b_pretrain.sh --training.steps 1000 --checkpoint.interval 500   # extra args go to torchtitan
#
# Environment overrides: RECIPE, STEPS, DATASET (c4 | c4_test), OUT (output dir), TT_DIR (torchtitan-neuron checkout).
set -euo pipefail

VENV=${VENV:-/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1}
TT_DIR=${TT_DIR:-/source-repos/aws_neuronx_venv_torch_neuronx_2_14_3_1/torchtitan-neuron}
RECIPE=${RECIPE:-simplefsdp_compile}
STEPS=${STEPS:-100}
DATASET=${DATASET:-c4}
OUT=${OUT:-/tmp/qwen3_4b_pretrain}

source "$VENV/bin/activate"
cd "$TT_DIR"

# Tokenizer (the 4B recipes read ./assets/hf/Qwen3-4B).
[ -f assets/hf/Qwen3-4B/tokenizer.json ] || \
    python scripts/download_hf_assets.py --repo_id Qwen/Qwen3-4B --assets tokenizer

case "$RECIPE" in
  simplefsdp_compile)   # SimpleFSDP: whole model in one compiled graph, FSDP collectives inside it
    MODULE=torchtitan_neuron.experiments.graph_trainer.qwen3
    CONFIG=simple_fsdp_qwen3_4b_tp4_fsdp16_sac
    LAYOUT=(--parallelism.tensor_parallel_degree 1 --training.global_batch_size 64) ;;
  fsdp2_compile)        # FSDP2 (fully_shard) + per-block torch.compile
    MODULE=torchtitan_neuron.models.qwen3
    CONFIG=qwen3_4b_tp4_fsdp16_sac_compile
    LAYOUT=(--parallelism.tensor_parallel_degree 1 --training.global_batch_size 64) ;;
  eager)                # no torch.compile; simplest bring-up path (recipe default TP4 x FSDP16)
    MODULE=torchtitan_neuron.models.qwen3
    CONFIG=qwen3_4b_tp4_fsdp16_sac_eager
    LAYOUT=() ;;
  *) echo "unknown RECIPE=$RECIPE" >&2; exit 1 ;;
esac

export NEURON_RT_NUM_CORES=64
export NEURON_LOGICAL_NC_CONFIG=2

NGPU=64 MODULE=$MODULE CONFIG=$CONFIG ./run_train.sh \
    "${LAYOUT[@]}" \
    --training.steps "$STEPS" \
    --training.seq_len 4096 \
    --lr_scheduler.warmup_steps $(( STEPS / 5 > 1 ? STEPS / 5 : 1 )) \
    --dataloader.dataset "$DATASET" \
    --hf_assets_path ./assets/hf/Qwen3-4B \
    --metrics.log_freq 1 \
    --dump_folder "$OUT" \
    "$@"
