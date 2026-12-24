#!/usr/bin/env bash
# PyTorch path (PyTorch Native / torch-neuronx): the same model, data and NKI kernels as run_kuairand_fast.sh, on
# 4 NeuronCores with torchrun. Run on a trn2.3xlarge with the Neuron SDK 2.34 multi-framework DLAMI. Needs cc.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=${DATA:-$HOME/data}
source /opt/aws_neuronx_venv_torch_neuronx_2_14_3_1/bin/activate
pip install -q -r "$HERE/requirements.txt"
export NEURON_LOGICAL_NC_CONFIG=2 NEURON_RT_NUM_CORES=4 RECSYS_T_PROC=0 RECSYS_T_KSTEP=4   # 4 steps per compiled call

if [ ! -f "$DATA/kuairand1k/spec.json" ]; then
  mkdir -p "$DATA/kuairand_raw"
  for f in standard_interactions.csv user_features_mapped.csv item_features_mapped.csv; do
    curl -sfL -o "$DATA/kuairand_raw/$f" "https://huggingface.co/datasets/RuihaoZhang/KuaiRand-1k/resolve/main/$f" &
  done
  wait
  python "$HERE/data/prep_kuairand.py" --src "$DATA/kuairand_raw" --dst "$DATA/kuairand1k"
fi

cd "$HERE/recsys"
torchrun --nproc_per_node 4 --master_port 29531 train_torch.py --data "$DATA/kuairand1k" --out "$HERE/runs/kuairand_torch" \
  --batch 98304 --emb-dim 16 --pad-id 0 --epochs 3 --log-every 20 \
  --impl torch --emb rowwise --table sharded --emb-fwd nki --segsum nki --small-dense 1024 \
  --tower-dtype bfloat16 --workers 5 "$@"
