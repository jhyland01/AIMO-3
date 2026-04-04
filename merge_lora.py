"""
merge_lora.py — Merge LoRA adapters into GPT-OSS 120B base model.

Processes one safetensors shard at a time on CPU.
Peak RAM ≈ one shard (~5-10 GB) + LoRA weights (~500 MB).

Streams each merged shard to HuggingFace Hub so Kaggle disk limits
are irrelevant — you never need 240 GB of free disk.

Setup on Kaggle:
  1. Create a new notebook with GPU (any — merge is CPU-only)
  2. Attach the base model: gpt-oss-120b
  3. Attach the training output: notebooks/johnnyhyland/aimo3-finetune-gpt-oss
  4. Add HF_TOKEN to Kaggle Secrets (Settings > Secrets)
  5. Paste this file into a code cell and run

After merge, update the inference notebook:
  - Import the HF repo as a Kaggle Model
  - Point model_path at the merged model
  - Remove --enable-lora, --lora-modules, --max-lora-rank from server cmd
  - Use model=cfg.served_model_name (not lora_name) in completions.create
"""

import json, os, shutil, sys, gc
from pathlib import Path
from kaggle_secrets import UserSecretsClient
user_secrets = UserSecretsClient()

# ════════════════════════════════════════════════════════════════════════
# CONFIG — edit these to match your paths and HF repo
# ════════════════════════════════════════════════════════════════════════
BASE_MODEL_DIR = "/kaggle/input/gpt-oss-120b/transformers/default/1"
ADAPTER_DIR    = "/kaggle/input/notebooks/johnnyhyland/aimo3-finetune-gpt-oss/gptoss-harmony-sft"

PUSH_TO_HUB = True                          # False = save locally instead
HF_REPO     = "jhy01/gptoss-120b-aimo3-merged"
HF_TOKEN    = user_secrets.get_secret("HF_TOKEN")
LOCAL_DIR   = "/kaggle/working/gptoss-120b-merged"  # only used if PUSH_TO_HUB=False
# ════════════════════════════════════════════════════════════════════════

import torch
from safetensors.torch import load_file, save_file

if PUSH_TO_HUB:
    from huggingface_hub import HfApi

# ── 1. Load LoRA adapter config & weights ─────────────────────────────
print("=" * 60)
print("Step 1: Loading LoRA adapter weights")
print("=" * 60)

with open(os.path.join(ADAPTER_DIR, "adapter_config.json")) as f:
    adapter_cfg = json.load(f)

lora_r     = adapter_cfg["r"]
lora_alpha = adapter_cfg["lora_alpha"]
scaling    = lora_alpha / lora_r
print(f"  r={lora_r}  alpha={lora_alpha}  scaling={scaling:.4f}")
print(f"  target_modules={adapter_cfg.get('target_modules', [])}")

# Load weights (safetensors preferred, fall back to .bin)
safetensors_path = os.path.join(ADAPTER_DIR, "adapter_model.safetensors")
bin_path         = os.path.join(ADAPTER_DIR, "adapter_model.bin")

if os.path.exists(safetensors_path):
    raw_weights = load_file(safetensors_path, device="cpu")
elif os.path.exists(bin_path):
    raw_weights = torch.load(bin_path, map_location="cpu", weights_only=True)
else:
    raise FileNotFoundError(f"No adapter weights in {ADAPTER_DIR}")

# Map base-model weight name → (lora_A, lora_B)
lora_map: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
for key in raw_weights:
    if ".lora_A." not in key:
        continue
    b_key = key.replace(".lora_A.", ".lora_B.")
    if b_key not in raw_weights:
        continue
    # PEFT naming: base_model.model.<base_key_without_weight>.lora_A.weight
    base_key = key.split("base_model.model.", 1)[-1].replace(".lora_A.weight", ".weight")
    lora_map[base_key] = (raw_weights[key], raw_weights[b_key])

print(f"  {len(lora_map)} weight matrices to merge")
for k in sorted(lora_map)[:3]:
    a, b = lora_map[k]
    print(f"    {k}:  A{tuple(a.shape)}  B{tuple(b.shape)}")
if len(lora_map) > 3:
    print(f"    … and {len(lora_map) - 3} more")

# ── 2. Discover base model shards ─────────────────────────────────────
print(f"\n{'=' * 60}")
print("Step 2: Discovering base model shards")
print("=" * 60)

index_path = os.path.join(BASE_MODEL_DIR, "model.safetensors.index.json")
if os.path.exists(index_path):
    with open(index_path) as f:
        index_data = json.load(f)
    weight_map = index_data["weight_map"]
    shard_to_weights: dict[str, list[str]] = {}
    for wname, sname in weight_map.items():
        shard_to_weights.setdefault(sname, []).append(wname)
    shard_names = sorted(shard_to_weights)
else:
    single = os.path.join(BASE_MODEL_DIR, "model.safetensors")
    if not os.path.exists(single):
        raise FileNotFoundError(f"No safetensors in {BASE_MODEL_DIR}")
    shard_names = ["model.safetensors"]
    shard_to_weights = None

total_gb = sum(
    os.path.getsize(os.path.join(BASE_MODEL_DIR, s))
    for s in shard_names if os.path.exists(os.path.join(BASE_MODEL_DIR, s))
) / 1e9
print(f"  {len(shard_names)} shards, {total_gb:.1f} GB total")

# ── 3. Prepare output destination ─────────────────────────────────────
print(f"\n{'=' * 60}")
print("Step 3: Preparing output")
print("=" * 60)

tmp_dir = "/kaggle/working/_merge_tmp"
os.makedirs(tmp_dir, exist_ok=True)

if PUSH_TO_HUB:
    assert HF_TOKEN, (
        "HF_TOKEN is empty!  Go to Kaggle Settings > Secrets and add HF_TOKEN "
        "with a HuggingFace write token from https://huggingface.co/settings/tokens"
    )
    api = HfApi()
    try:
        api.create_repo(HF_REPO, private=True, exist_ok=True, token=HF_TOKEN)
    except Exception as e:
        print(f"  Note: create_repo skipped ({e}). Assuming repo already exists.")
    print(f"  Uploading to: https://huggingface.co/{HF_REPO}")
else:
    os.makedirs(LOCAL_DIR, exist_ok=True)
    print(f"  Saving to: {LOCAL_DIR}")

# ── 4. Copy config / tokenizer files ──────────────────────────────────
print(f"\n{'=' * 60}")
print("Step 4: Copying config & tokenizer files")
print("=" * 60)

skip_exts = {".safetensors", ".bin"}
for fname in sorted(os.listdir(BASE_MODEL_DIR)):
    src = os.path.join(BASE_MODEL_DIR, fname)
    if not os.path.isfile(src):
        continue
    if any(fname.endswith(ext) for ext in skip_exts):
        continue
    if fname == ".gitattributes":
        continue
    if PUSH_TO_HUB:
        api.upload_file(path_or_fileobj=src, path_in_repo=fname,
                        repo_id=HF_REPO, token=HF_TOKEN)
    else:
        shutil.copy2(src, os.path.join(LOCAL_DIR, fname))
    print(f"  {fname}")

# Upload the shard index (unchanged — shard names stay the same)
if os.path.exists(index_path):
    dst_name = "model.safetensors.index.json"
    if PUSH_TO_HUB:
        api.upload_file(path_or_fileobj=index_path, path_in_repo=dst_name,
                        repo_id=HF_REPO, token=HF_TOKEN)
    else:
        shutil.copy2(index_path, os.path.join(LOCAL_DIR, dst_name))

# ── 5. Shard-by-shard merge ───────────────────────────────────────────
print(f"\n{'=' * 60}")
print("Step 5: Merging LoRA weights (shard by shard)")
print("=" * 60)

total_merged = 0
for i, shard_name in enumerate(shard_names):
    shard_path = os.path.join(BASE_MODEL_DIR, shard_name)
    shard_gb = os.path.getsize(shard_path) / 1e9
    print(f"\n  [{i+1}/{len(shard_names)}] {shard_name}  ({shard_gb:.2f} GB)")

    tensors = load_file(shard_path, device="cpu")

    merged_in_shard = 0
    for tname in list(tensors.keys()):
        if tname not in lora_map:
            continue
        lora_A, lora_B = lora_map[tname]
        base = tensors[tname]
        orig_dtype = base.dtype
        # W_merged = W_base + (alpha / r) * B @ A
        delta = scaling * (lora_B.float() @ lora_A.float())
        tensors[tname] = (base.float() + delta).to(orig_dtype)
        merged_in_shard += 1
        del delta

    total_merged += merged_in_shard

    # Save / upload
    out_path = os.path.join(tmp_dir, shard_name)
    save_file(tensors, out_path)
    del tensors
    gc.collect()

    if PUSH_TO_HUB:
        api.upload_file(path_or_fileobj=out_path, path_in_repo=shard_name,
                        repo_id=HF_REPO, token=HF_TOKEN)
        os.remove(out_path)
        print(f"    {merged_in_shard} layers merged → uploaded")
    else:
        final_path = os.path.join(LOCAL_DIR, shard_name)
        shutil.move(out_path, final_path)
        print(f"    {merged_in_shard} layers merged → saved")

# ── 6. Summary ────────────────────────────────────────────────────────
print(f"\n{'=' * 60}")
print("DONE")
print("=" * 60)
print(f"  Layers merged: {total_merged} / {len(lora_map)} expected")

if total_merged < len(lora_map):
    merged_set = set()
    for sn in shard_names:
        sp = os.path.join(BASE_MODEL_DIR, sn)
        ts = load_file(sp, device="cpu")
        merged_set.update(k for k in ts if k in lora_map)
        del ts
    missing = sorted(set(lora_map) - merged_set)
    print(f"  WARNING: {len(missing)} LoRA layers not found in base model!")
    for m in missing[:10]:
        print(f"    {m}")

if PUSH_TO_HUB:
    print(f"\n  Model: https://huggingface.co/{HF_REPO}")
    print(f"\n  Next steps for inference notebook:")
    print(f"    1. Import as Kaggle Model:  kaggle.com > Models > New Model > HuggingFace")
    print(f"    2. Update CFG class:")
    print(f"         model_path = '/kaggle/input/<your-model-slug>/transformers/default/1'")
    print(f"         # delete lora_adapter_path and lora_name")
    print(f"    3. Remove from _start_server cmd:")
    print(f"         '--enable-lora', '--lora-modules', '--max-lora-rank'")
    print(f"    4. Change completions.create to:")
    print(f"         model=self.cfg.served_model_name")
else:
    out_size = sum(f.stat().st_size for f in Path(LOCAL_DIR).rglob("*") if f.is_file())
    print(f"\n  Output: {LOCAL_DIR}  ({out_size / 1e9:.1f} GB)")

# Cleanup
shutil.rmtree(tmp_dir, ignore_errors=True)
