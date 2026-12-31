#!/usr/bin/env bash
# Fast path on Criteo_x1: single task, 26 single-hot fields, ~30M embedding rows. Same code as
# run_kuairand_fast.sh; the differences are the ones a large-vocabulary, single-hot model needs.
# Run on a trn2.3xlarge with the Neuron SDK 2.34 multi-framework DLAMI (or the JAX 0.11.2 DLAMI). Needs cc.
#
# Two settings differ from the KuaiRand script and both matter (see "Fast path on Criteo_x1" in README.md):
#   --small-dense is omitted: every Criteo vocabulary is far larger than the dense-table kernel's threshold,
#     so that kernel cannot apply and asking for it only adds one-hot rows.
#   --workers 10 instead of 6: Criteo makes the host deduplicate 26 fields per global batch against
#     KuaiRand's 3, and 6 producer threads leave the device idle about 9 ms per step. Check the
#     loader_wait_ms field in the `host` log record if you change the batch or the host size.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
DATA=${DATA:-$HOME/data}
source /opt/aws_neuronx_venv_jax_0_11_2/bin/activate
pip install -q -r "$HERE/requirements.txt"
export NEURON_LOGICAL_NC_CONFIG=2 KERAS_BACKEND=jax

if [ ! -f "$DATA/criteo_x1/spec.json" ]; then
  mkdir -p "$DATA/criteo_raw"
  curl -sfL -o "$DATA/criteo_raw/Criteo_x1.zip" \
    "https://huggingface.co/datasets/reczoo/Criteo_x1/resolve/main/Criteo_x1.zip"
  (cd "$DATA/criteo_raw" && unzip -q -o Criteo_x1.zip && rm Criteo_x1.zip)
  python "$HERE/data/prep_csv.py" --src "$DATA/criteo_raw" --dst "$DATA/criteo_x1" --splits train,valid
  rm -f "$DATA/criteo_raw"/*.csv
fi

python "$HERE/recsys/train.py" --data "$DATA/criteo_x1" --out runs/criteo_fast \
  --batch 98304 --up-cap 262144 --emb-dim 16 --epochs 3 --log-every 10 \
  --dp 4 --table sharded --emb nki --dedup host2 --own-acc --shard-update --segsum scan \
  --tower fused --head-mode fma5 --tower-dtype bfloat16 --adam-flat \
  --workers 10 --worker-put --prefetch-device 0 --prefetch 16 "$@"
