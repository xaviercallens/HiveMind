<!-- Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0. -->
# JEPA-X Reusable Training & Inference Templates (`templates/jepa_x/`)

> **Open-Science Starter Kit (FR / EN)** for HiveMind contributors, École Polytechnique (`l'X`) students, robotics makers, and independent researchers who want to **train a new `~40 MB` `ker(V_0)` specialist adapter** or **run verified 2-turn inference** on CPU, consumer 8 GB GPUs, Ollama, or ephemeral GCP Spot T4/L4 VMs.

---

## Included Templates

| File | Purpose | Hardware Mode |
| :--- | :--- | :--- |
| [`training_config_template.yaml`](training_config_template.yaml) | Pre-registered training & 5-gate promotion contract (`train/val/test`, `ker(V_0)` projection, pre-norm `SIGReg`, SocrateAI GCS datalake URI) | CPU / 8 GB GPU / Spot T4 & L4 |
| [`train_p0_specialist_template.py`](train_p0_specialist_template.py) | Standalone runnable PyTorch template training a `P_0 = I - V_0^T V_0` projected specialist brick with pre-norm `SIGReg`, validation-only checkpoint selection, `||BAV0^T|| < 1e-5` gate & SHA-256 receipt | CPU (`0 MiB` VRAM) or CUDA (`FP16`/`BF16`) |
| [`inference_ollama_and_api_template.py`](inference_ollama_and_api_template.py) | Zero-dependency Python client template covering: (1) Ollama raw tactic/code completion (`raw: true`), (2) OpenAI `/v1/chat/completions` (`:8094` or Cloud Run HTTPS), (3) 2-turn verifier-in-the-loop repair (`/v2/jepa-x/route` → oracle → `/v2/jepa-x/repair-prompt`) | CPU / Local Ollama / Cloud Run |
| [`Modelfile.jepa_specialist.template`](Modelfile.jepa_specialist.template) | Portable Ollama `Modelfile` template (`Qwen2.5-Coder` ChatML + FIM stop tokens) to publish new community GGUF specialists on Hugging Face (`hf.co/<user>/<model>-gguf`) | Ollama CPU / GPU |
| [`gcp_spot_job_template.env`](gcp_spot_job_template.env) | Zero-secret configuration template for ephemeral self-destructing GCP Spot T4/L4 post-training syncing to the SocrateAI GCS Datalake | GCP Spot T4 (`~$0.14/h`) / L4 (`~$0.28/h`) |

---

## Quickstart (3 Steps)

### 1. Run the Standalone `ker(V_0)` Training Template (CPU, `< 5 seconds`)
```bash
CUDA_VISIBLE_DEVICES="" python3 templates/jepa_x/train_p0_specialist_template.py \
  --domain my_custom_domain \
  --steps 48 \
  --out-receipt /tmp/my_specialist_receipt.json
```

### 2. Run Verified 2-Turn Inference (Local Ollama CPU or Cloud Run HTTPS)
```bash
# Direct Ollama CPU raw Lean 4 tactic completion:
python3 templates/jepa_x/inference_ollama_and_api_template.py \
  --mode ollama-raw \
  --model jepa-leanlm-7b:v3 \
  --prompt "theorem demo (n : Nat) : n + 0 = n"

# 2-Turn Verifier-in-the-Loop Repair via HiveMind Gateway / Local :8094:
python3 templates/jepa_x/inference_ollama_and_api_template.py \
  --mode repair-demo \
  --api-base http://127.0.0.1:8094
```

### 3. Prepare Large Local Corpus on CPU (`/mnt/data`) → Launch Ephemeral Self-Destructing Spot GPU
```bash
# Step A (CPU, $0): Content-deduplicate .lean files & run Trap v3 CPU prep
CUDA_VISIBLE_DEVICES="" python3 scripts/dedup_lean4_and_train_trap_v3_cpu.py \
  --lean-roots /mnt/data \
  --export-dir /tmp/hivemind_jepa_x_cpu_prep

# Step B (GCP Spot T4 ~$0.14/h or L4 ~$0.28/h — auto-deletes VM on exit & stores outputs in SocrateAI Datalake)
./scripts/run_ephemeral_gcp_spot_posttrain.sh --dry-run --gpu t4 --domain lean4 --scale 7b
# Remove --dry-run once `gcloud auth login` is active:
# ./scripts/run_ephemeral_gcp_spot_posttrain.sh --gpu l4 --domain lean4 --scale 7b --max-hours 3
```
