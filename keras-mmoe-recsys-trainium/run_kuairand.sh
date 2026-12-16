#!/usr/bin/env bash
# One-shot: download KuaiRand-1K (public, Hugging Face), prepare it, train one epoch on one NeuronCore, evaluate.
# Run on a trn2.3xlarge with the Neuron SDK 2.34 multi-framework DLAMI (or the JAX 0.11.2 DLAMI).
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=${DATA:-$HOME/data}
source /opt/aws_neuronx_venv_jax_0_11_2/bin/activate
pip install -q -r "$HERE/requirements.txt"
export NEURON_LOGICAL_NC_CONFIG=2 KERAS_BACKEND=jax

if [ ! -f "$DATA/kuairand1k/spec.json" ]; then
  mkdir -p "$DATA/kuairand_raw"
  for f in standard_interactions.csv user_features_mapped.csv item_features_mapped.csv; do
    curl -sfL -o "$DATA/kuairand_raw/$f" "https://huggingface.co/datasets/RuihaoZhang/KuaiRand-1k/resolve/main/$f" &
  done
  wait
  python "$HERE/data/prep_kuairand.py" --src "$DATA/kuairand_raw" --dst "$DATA/kuairand1k"
fi

python "$HERE/recsys/train.py" --data "$DATA/kuairand1k" --out runs/kuairand_1core \
  --batch 4096 --emb-dim 12 --pad-id 0 --epochs 1 --log-every 200 --eval-every 1000 "$@"
