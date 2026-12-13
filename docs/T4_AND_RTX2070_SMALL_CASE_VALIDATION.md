# Small-Case Validation Runbook: Consumer RTX 2070 (`8 GB`) & Tesla T4 (`16 GB`)

> **Hardware Policy:** Turing `SM 7.5` (`GeForce RTX 2070` 8 GB & `Tesla T4` 16 GB) uses **`FP16` autocast + `FP32` master $\ker(V_0)$ adapters** (never `bfloat16`).  
> **Tesla T4 Embargo:** Reserved for external workloads until **`2026-12-10T00:00:00Z`** (`--unlock-t4` + zero external PIDs + `>= 11,500 MiB` free VRAM required).

---

## 1. Today (`0 MiB` GPU VRAM — CPU Dry-Run Smoke Verification)
Runs end-to-end training of two small `P_0` + pre-normalization `SIGReg` bricks (`rtx2070_controllm_reachy` + `t4_lean4_monge`) and verifies Theorem-$T_{23}$ + `TSV-M` + Sparse Top-1 fusion with zero CUDA calls:

```bash
CUDA_VISIBLE_DEVICES="" uv run python scripts/validate_challenge_x_t4_and_rtx2070_small_case.py --role cpu-dry-run
```

## 2. Immediate Consumer GPU Run on RTX 2070 (`8 GB` — Windows / `XAVGAMSRV`)
Validates `8 GB` WDDM budget (`<= 6,144 MiB` cap) with real CUDA peak memory telemetry:

```bash
python scripts/validate_challenge_x_t4_and_rtx2070_small_case.py --role rtx2070-8gb --steps 64
```

## 3. Tesla T4 (`16 GB`) Validation Run (In 2–4 Days, Once T4 Is Free)
Once `nvidia-smi` reports `0` external compute PIDs and `>= 11,500 MiB` free VRAM after `2026-12-10`:

```bash
python scripts/validate_challenge_x_t4_and_rtx2070_small_case.py --role t4-16gb --unlock-t4 --steps 64
```
