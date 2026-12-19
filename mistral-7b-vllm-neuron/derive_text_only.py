"""Text-only checkpoint from Mistral-Small-3.1/3.2-24B-Instruct (Mistral3ForConditionalGeneration).
Keeps language_model.* renamed to the MistralForCausalLM layout, drops the vision tower and projector,
config = text_config + architectures MistralForCausalLM. Usage: derive_text_only.py <src dir> <dst dir>"""
import json, os, shutil, sys
from safetensors import safe_open
from safetensors.torch import save_file
src, dst = sys.argv[1:3]
os.makedirs(dst, exist_ok=True)
cfg = json.load(open(f"{src}/config.json"))
t = dict(cfg["text_config"]); t["architectures"] = ["MistralForCausalLM"]; t["torch_dtype"] = cfg.get("torch_dtype", "bfloat16")
t.setdefault("tie_word_embeddings", False); t["model_type"] = "mistral"
json.dump(t, open(f"{dst}/config.json", "w"), indent=2)
idx = json.load(open(f"{src}/model.safetensors.index.json"))["weight_map"]
files = sorted(set(idx.values())); new_map = {}
def rename(k):
    if k.startswith("language_model.model."): return "model." + k[len("language_model.model."):]
    if k.startswith("language_model.lm_head."): return "lm_head." + k[len("language_model.lm_head."):]
    return None
for f in files:
    out = {}
    with safe_open(f"{src}/{f}", "pt") as g:
        for k in g.keys():
            n = rename(k)
            if n: out[n] = g.get_tensor(k)
    if out:
        save_file(out, f"{dst}/{f}", metadata={"format": "pt"})
        new_map.update({k: f for k in out})
    print(f, len(out), flush=True)
json.dump({"metadata": {}, "weight_map": new_map}, open(f"{dst}/model.safetensors.index.json", "w"), indent=2)
for f in ("generation_config.json", "tekken.json", "SYSTEM_PROMPT.txt", "params.json"):
    if os.path.exists(f"{src}/{f}"): shutil.copy(f"{src}/{f}", dst)
n = len(new_map); print("tensors", n, "expected", 40 * 9 + 3)
assert n == 40 * 9 + 3
