# Rented A100 GPUs: templates and a benchmark (Runpod, Vast.ai, OpenRelay)

This folder answers one question with a measurement: **how much does one Crowd-v1 MoE training round cost on a rented A100,
compared with the GCP T4?**

- The same benchmark runs on each provider: `bench_moe_round.py`, started by `bootstrap.sh`.
- It runs the real worker on the full 1 B Crowd-v1 base, using the E-MOE-C3 recipe: seq 128, 16 inner steps, 2 learners.
- It writes a JSON receipt: GPU, torch, the dtype the worker chose, seconds per round, the speed-up against the T4
  (3.0 min per round, measured 24 Nov), and the cost per round and per 30-round arm.

Nothing here is rented automatically. The owner creates the account, starts the pod, and stops it.

## Rules for any rented host

- **No secrets on a rented machine.** The repo, the Crowd-v1 base and the datasets are public, so the benchmark needs
  no key and no token: not HF, not the gateway, not GCP. Community hosts can read the disk.
- Stop the pod as soon as the receipt is copied. Billing runs until you stop it.
- Prices change daily. Check the console price and put it in `HM_PRICE`.

## Test 1: Runpod Community Cloud (A100 80GB, about $1.19/h)

**Template** (Runpod console → Templates → New Template):

| Field | Value |
|---|---|
| Template name | `hivemind-a100-bench` |
| Type | Pod |
| Container image | `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` |
| Container disk | 40 GB |
| Volume disk | 30 GB, mount path `/workspace` |
| Expose TCP ports | `22` (SSH, optional) |
| Container start command | `bash -c "curl -fsSL https://raw.githubusercontent.com/xaviercallens/HiveMind/main/deploy/cloud_gpu/bootstrap.sh \| bash"` |
| Environment variables | `HM_PRICE=1.19` · `HM_PROVIDER=runpod-community` · `HM_REF=main` · `HM_REAL_DATA=1` |

- The image only provides the CUDA 12.x driver stack. `uv sync --frozen` installs the locked torch 2.6.0 cu124.
- Use the tag above or newer, and always a pinned tag, never `latest`.

**Run it:**
1. Deploy → GPU **A100 PCIe 80GB** → **Community Cloud** → template `hivemind-a100-bench` → On-Demand.
2. Watch the logs. Expected durations:
   - install and download: about 5–10 min (uv environment, Crowd-v1 base of about 2 GB);
   - synthetic benchmark: about 6 rounds;
   - real-data benchmark: the same again, plus the dataset fetch.
3. When the log prints `receipts:`, copy `/workspace/bench_*.json`, using the web terminal or `runpodctl receive`.
   Then **stop and terminate the pod**.

Expected cost: under 1 hour, so about $1–1.50.

## Test 2: Vast.ai (A100 80GB, on-demand about $0.87/h, interruptible cheaper)

Vast.ai → Templates → Create:

| Field | Value |
|---|---|
| Image | `pytorch/pytorch:2.6.0-cuda12.4-cudnn9-runtime` |
| Launch mode | SSH or Jupyter (for copying the receipt) |
| Disk | 60 GB |
| On-start script | `export HM_PRICE=<price shown> HM_PROVIDER=vast-ondemand HM_REAL_DATA=1; curl -fsSL https://raw.githubusercontent.com/xaviercallens/HiveMind/main/deploy/cloud_gpu/bootstrap.sh \| WORKSPACE=/workspace bash` |

Choosing the host:
- filter on **Verified**, **reliability ≥ 98 %**, **≥ 500 Mbps down** and **A100 80GB**;
- check the bandwidth price, which is charged on top: about 3 GB are downloaded.

For an **interruptible** test, set `HM_PROVIDER=vast-interruptible`. If the instance is evicted, relaunch it. The worker
starts again from zero for this benchmark; a real campaign resumes from its last saved round.

## Test 3: OpenRelay (A100 80GB, $1.10/h, egress included)

Use the same `bootstrap.sh` on an Ubuntu VM or container with an NVIDIA driver:

```bash
export HM_PRICE=1.10 HM_PROVIDER=openrelay HM_REAL_DATA=1 WORKSPACE=$HOME/workspace
curl -fsSL https://raw.githubusercontent.com/xaviercallens/HiveMind/main/deploy/cloud_gpu/bootstrap.sh | bash
```

## Reading the receipts

`bench_<provider>_{synthetic,real}_<time>.json` holds `seconds_per_round`, `speedup_vs_t4`, `usd_per_round`,
`usd_per_arm` (30 rounds) and `gpu.worker_dtype`: bf16 on an A100, fp16 on the T4.

- The **real-data** receipt is the one to compare with the T4. The synthetic one measures compute only.
- One pod, one run: treat it as a first estimate, not a benchmark result.

**Before a router campaign on rented GPUs:** the next pre-registration must also run the judge on the same device class
as training (see `LL.md`, lesson 18).
