#!/usr/bin/env bash
# Fast path: all 4 NeuronCores, custom NKI embedding kernels, C host prep. Same data prep as run_kuairand.sh.
# Run on a trn2.3xlarge with the Neuron SDK 2.34 multi-framework DLAMI (or the JAX 0.11.2 DLAMI). Needs a C compiler (cc).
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

python "$HERE/recsys/train.py" --data "$DATA/kuairand1k" --out runs/kuairand_fast \
  --batch 98304 --up-cap 262144 --emb-dim 16 --pad-id 0 --epochs 3 --log-every 10 \
  --dp 4 --table sharded --emb nki --dedup host2 --own-acc --shard-update --segsum scan \
  --small-dense 1024 --tower fused --head-mode fma5 --tower-dtype bfloat16 --adam-flat \
  --workers 6 --prefetch-device 0 --prefetch 16 --device-resident "$@"
