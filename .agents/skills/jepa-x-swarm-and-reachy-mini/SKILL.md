---
name: jepa-x-swarm-and-reachy-mini
description: >-
  Use this skill whenever routing queries across JEPA-X v2.0.0 specialists
  (Lean 4, cybersecurity/CWE, Rust/Verus, genomics/TDA, rusty-SUNDIALS physics,
  Qiskit/Stim quantum, and ControlLM), scanning public local repositories with
  `hivemind jepa-x`, running the 2-turn verifier-in-the-loop repair cycle, or
  training and controlling Pollen Robotics Reachy Mini (`JEPA-ReachyMini-v1`,
  MuJoCo daemon, SDK, LeRobotDataset, pre-norm SIGReg, non-clamping CBF MPC).
---

# JEPA-X Swarm & Reachy Mini Skill (`jepa-x-swarm-and-reachy-mini`)

This skill equips **Claude Code** and **Google Antigravity (`agy`)** sessions with the multi-domain **JEPA-X v2.0.0** swarm (Zenodo DOI [`10.5281/zenodo.24868986`](https://doi.org/10.5281/zenodo.24868986)) and **Pollen Robotics Reachy Mini (`JEPA-ReachyMini-v1`)** integration shipped in HiveMind `v3.6.0`.

---

## 1. JEPA-X v2 Specialist Routing & 2-Turn Verifier Loop

- **Public Models & Endpoints (`0 MiB` steady-state GPU):**
  - **Router CLI:** `hivemind jepa-x --scorecard --json`, `hivemind jepa-x --route "<prompt>" --json`, and `hivemind jepa-x --scan --workspace ~ --json`.
  - **Local Loopback Server (`127.0.0.1:8094`):** `POST /v2/jepa-x/route` and `POST /v2/jepa-x/repair-prompt` (`build_jepa_x_turn2_repair_messages`).
  - **Hugging Face / Ollama Zero-Content GGUF:** `ollama run hf.co/callensxavier/jepa-x-swarm-v2-gguf` (always pass `"keep_alive": "2m"` on T4 GPU, or `num_gpu: 0` for CPU-only inference).
- **Mandatory 2-Turn Execution Discipline (`HM-S36-01`):**
  1. Generate Turn 1 candidate via the specialist selected by `src/hivemind/jepa/jepa_x_specialist_router.py`.
  2. Run the deterministic domain oracle (`lake env lean`, `scripts/seclm_cve_oracle_verifier.py`, `scripts/rustlm_verus_oracle_verifier.py`, `scripts/physlm_sundials_oracle_verifier.py`, `scripts/quantumlm_oracle_verifier.py`, `scripts/controllm_dynamics_oracle_verifier.py`).
  3. On failure, call `POST /v2/jepa-x/repair-prompt` with the exact compiler/solver/CBF trace to execute Turn 2 self-repair.
- **Scaling Beyond `N = 6` Specialists (`E_CPU_4` Finding):** Uniform $T_{23}$ linear averaging dilutes past `N = 6` on real `7.62B` weights (`0.1387` cosine at `N = 24`); always use **Sparse Top-$k$ centroid routing + `TSV-M` whitening** (`0.9610` cosine at `N = 24`).

---

## 2. Pollen Robotics Reachy Mini (`JEPA-ReachyMini-v1`) & `LeRobot` Protocol

- **Setup Simulation / Hardware:**
  ```bash
  uv pip install "reachy-mini[mujoco]" lerobot
  reachy-mini-daemon --sim   # REST/WebSocket daemon at http://127.0.0.1:8000
  ```
- **Module (`src/hivemind/jepa/reachy_mini_jepa.py`) & Non-Clamping Safety:**
  - Enforces exact 9-DoF kinematics: 6-DOF Stewart–Gough parallel head (`±40°` tilt, `±180°` yaw, `[36 mm, 76 mm]` leg stroke), torso `body_yaw` (`±160°`), 2 antennas (`±90°`), and coupled neck safety `|head_yaw - body_yaw| <= 65°`.
  - **Refuse silent daemon clamping:** `compute_reachy_cbf_margins(q)` must report `min_margin >= 0.0` before calling `goto_target(..., method="minjerk")` or `50 Hz` `set_target(...)`.
  - **Pre-Normalization `SIGReg` + Lie-Tangent MPC:** Train world models using `sigreg_prenorm_epps_pulley_loss` *before* any latent normalization (`RankMe = 24.433`, `0.0%` dead dims on `latent_dim = 64`), and parametrize actions as local tangent steps `q_des = q_t + a_t * _STEP_SCALE`.
  - **Turnkey `ReachyMiniBridge` Backends:** `"dop853_twin"` (deterministic SciPy `DOP853` with automatic pure-NumPy Dormand–Prince RK45 fallback), `"sdk"` (`ReachyMini`), and `"daemon_http"` (loopback-only SSRF-guarded `127.0.0.1:8000`). Export episodes with `to_lerobot_episode_frames(...)` and personalize sim-to-real friction via `P0NullSpaceAdapter` (`||delta_W @ V0.T|| < 1e-5`, zero raw home videos uploaded).

---

## 3. Mandatory Verification & HiveMind CI / T4 Rules

1. **Zero Unintended GPU Touch:** Run CPU pilots and tests with `CUDA_VISIBLE_DEVICES=""` (`>= 4,300 MiB` free VRAM on Tesla T4). NEVER assign `os.environ["CUDA_VISIBLE_DEVICES"]` at module import time (`test_collection_has_no_env_side_effects.py` will fail).
2. **PR Governance & CI Cleanliness:** Never modify `ROADMAP.md` or `_PROTECTED_ORDER_PATHS` in a PR (put roadmap updates in `docs/roadmap/`), avoid `pass` stubs in `src/hivemind/` (`ZeroStubAudit`), provide pure-NumPy fallbacks if importing `scipy`, keep coverage `>= 95%`, never commit `.coverage` or `.pt` binaries, and verify zero `PRIVATE_TOKEN_RE` hits.
