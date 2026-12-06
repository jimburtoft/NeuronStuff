#!/bin/bash
# Install laya and its pinned dependencies into ~/xpkgs (a side directory), leaving the DLAMI venv unchanged,
# and download the checkpoint into ./laya_ckpt.
set -e
VENV=${LAYA_VENV:-/opt/aws_neuronx_venv_torch_neuronx_2_14_3_1}
source $VENV/bin/activate
python -c "import torch, torch_neuronx; print('torch', torch.__version__, 'torch_neuronx', torch_neuronx.__version__)"
pip install -q --target ~/xpkgs --no-deps "transformers==5.24.1" "laya==0.5.10" "tokenizers>=0.23.1,<0.24" regex
export PYTHONPATH=~/xpkgs
python -c "import huggingface_hub" 2>/dev/null || pip install -q --target ~/xpkgs "huggingface_hub>=1.0"
python -c "import safetensors" 2>/dev/null || pip install -q --target ~/xpkgs safetensors
for m in yaml filelock packaging tqdm requests cryptography; do
  python -c "import $m" 2>/dev/null || pip install -q --target ~/xpkgs $( [ $m = yaml ] && echo pyyaml || echo $m )
done
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("convaiinnovations/laya", local_dir="laya_ckpt", revision="44240c3b14f06c5559c20adeb61eb6aa89fa2007",
                  allow_patterns=["*.json", "*.py", "model.safetensors", "tokenizer/*", "encoder/*",
                                  "multilingual/*", "multilingual/**/*"])
PY
python -c "import transformers, laya; print('transformers', transformers.__version__, 'laya', laya.__version__)"
echo "export PYTHONPATH=~/xpkgs USE_TF=0" > ~/laya_env.sh
echo "OK. Next: source $VENV/bin/activate && source ~/laya_env.sh"
