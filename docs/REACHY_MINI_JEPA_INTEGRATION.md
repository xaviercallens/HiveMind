# Pollen Robotics Reachy Mini × `JEPA-ReachyMini-v1` Integration Guide

> **Bilingual Practical Manual (EN / FR)** for **Xavier Callens**, **Hugging Face `LeRobot` Makers**, and **École Polytechnique (`l'X`) Open-Science Collaborators**  
> **Module:** [`src/hivemind/jepa/reachy_mini_jepa.py`](../src/hivemind/jepa/reachy_mini_jepa.py) | **CPU Trainer:** [`scripts/train_reachy_mini_jepa_v1_cpu.py`](../scripts/train_reachy_mini_jepa_v1_cpu.py) | **Verified Receipt (`0 MiB` VRAM):** [`JEPA_REACHY_MINI_V1_CPU_RECEIPT.json`](../artifacts/experiments/JEPA_REACHY_MINI_V1_CPU_RECEIPT.json)

---

## 1. Quickstart: Simulation (`MuJoCo` / Headless) & Real Reachy Mini Hardware

Once your **Reachy Mini** order arrives (or today in MuJoCo simulation), install the official Pollen Robotics simulation extras and run the local daemon:

```bash
# 1. Install Pollen Robotics Reachy Mini SDK + MuJoCo bindings + Hugging Face LeRobot
uv pip install "reachy-mini[mujoco]" lerobot

# 2. Launch the local MuJoCo simulation daemon (REST & WebSocket telemetry on localhost:8000)
reachy-mini-daemon --sim
# (macOS users with OpenGL/GUI rendering: mjpython -m reachy_mini.daemon.app.main --sim)
```

For fast headless SDK verification without launching MuJoCo GUI rendering:
```python
from reachy_mini import ReachyMini
with ReachyMini(media_backend="no_media") as mini:
    ...
```

---

## 2. Why `JEPA-ReachyMini-v1` Matters (Eliminating Silent Daemon Clamping)

Reachy Mini provides **9 degrees of freedom** (`9 DoF`):
- **6-DOF Stewart–Gough parallel head** (`x, y, z, roll, pitch, head_yaw`), bounded by `±40°` tilt and `±180°` yaw. The twin adds a leg stroke `[36 mm, 76 mm]`: this is a **simplified proxy**. The real neck has 6 rotary motors (40 mm arms, fixed 85 mm rods), so only the official kinematics can decide what the robot can reach.
- **1-DOF torso base (`body_yaw`)**, bounded by `[-160°, +160°]`.
- **2-DOF expressive antennas (`ant_right, ant_left`)**, bounded by `[-90°, +90°]`.
- **Coupled Neck Safety Envelope:** `|head_yaw - body_yaw| <= 65°`.

When naive Vision-Language-Action (`VLA`) policies rotate only `head_yaw` toward targets beyond `±65°`, `reachy-mini-daemon` **silently clamps** the neck differential at `±65°`. On our 36 wide-azimuth held-out targets (`±75°` to `±145°`), a head-only clamped baseline suffers **`46.69°` mean final gaze error** (`1.12 s` rollout).

**`JEPA-ReachyMini-v1`** solves this using:
1. **Pre-Normalization $\mathcal{O}(D)$ `SIGReg` (`latent_dim = 64`):** Cramér–Wold 1D Epps–Pulley + unit slice-variance regularization directly in representation space (`RankMe = 24.433` across `22` input DoFs, `0.0%` dead dims).
2. **Lie-Tangent System-2 MPC:** Co-rotates `body_yaw` + 6-DOF Stewart head + antennas at **`6.84 ms`–`13.38 ms` per cycle on CPU** (`0 MiB` GPU VRAM), achieving **`88.89%` non-clamping safe rate** (`21.40°` mean gaze error) purely from learned JEPA predictions, and **`100.0%` (`36/36`) safe rate** (`16.09°` gaze error, `min_cbf_margin = +0.1967`) with our analytical Lagrange–Stewart CBF shield.
3. **Zero-Drift $\ker(V_0)$ Sim-to-Real Personalization:** Trains a tiny `P_0 = I - V_0^T V_0` adapter on your physical robot's servo friction (`max_p0_annihilation_norm = 3.817e-07 < 1e-6`) without erasing core calibration.

---

## 3. Turnkey Usage (`ReachyMiniBridge` — Digital Twin, Live SDK & Local Daemon)

### A. Deterministic CPU `DOP853` Twin + `LeRobotDataset` Recording (`0 MiB` VRAM)
```python
import numpy as np
import torch
from hivemind.jepa.reachy_mini_jepa import (
    ReachyMiniBridge,
    ReachyMiniJEPAWorldModel,
    plan_reachy_action_mpc,
    to_lerobot_episode_frames,
)

ckpt = torch.load(
    "/mnt/disks/disk-socrateai-local-1/hivemind_lean4_jepa/jepa_reachy_mini_v1_p0_cpu.pt",
    map_location="cpu",
    weights_only=True,
)
model = ReachyMiniJEPAWorldModel()
# Note: checkpoint includes P0NullSpaceAdapter weights if attached during calibration
model.load_state_dict(ckpt["model_state_dict"], strict=False)
model.eval()

target_xyz = np.array([-0.5, 0.85, 0.12])  # ~120 deg left, slight upward gaze
with ReachyMiniBridge(mode="dop853_twin") as bridge:
    for step in range(8):
        plan = plan_reachy_action_mpc(
            model,
            bridge.twin_state.q,
            bridge.twin_state.dq,
            target_xyz,
            exact_cbf_shield=True,
            seed=42 + step,
        )
        bridge.dispatch_target(plan["q_des"], dt=0.14, target_gaze_xyz=target_xyz)

frames = to_lerobot_episode_frames(bridge.history, episode_index=0, fps=25.0)
print(f"Recorded {len(frames)} LeRobotDataset frames; min CBF = {frames[-1]['cbf_min_margin']:.3f}")
```

### B. Live Hardware / MuJoCo Daemon (`goto_target` Gestures & `50 Hz` `set_target` MPC)
Switch `mode="sdk"` (or `mode="daemon_http"` targeting strictly loopback `http://127.0.0.1:8000`) to run the exact same planner against `reachy-mini-daemon --sim` or your physical robot:
```python
with ReachyMiniBridge(mode="sdk", media_backend="default") as bridge:
    plan = plan_reachy_action_mpc(model, q_cur, dq_cur, target_xyz, exact_cbf_shield=True)
    # High-frequency tracking (~50 Hz): method="set_target"
    bridge.dispatch_target(plan["q_des"], method="set_target")
    # Expressive smooth greeting: method="goto_target", duration=0.8
```

---

### C. Checked against the official daemon (simulation only)

`q[4]` is the camera **elevation** (positive looks up), while the official SDK pitch is positive **downwards**. `ReachyMiniBridge` converts at the robot boundary, so the checkpoint and its receipt do not change. `read_robot_q()` returns the measured pose in the same convention.

```bash
reachy-mini-daemon --sim --headless --no-media
python scripts/verify_reachy_mini_official_sim.py jepa_reachy_mini_v1_p0_cpu.pt
```

Measured on 2026-12-31 with `reachy-mini` 1.16.0, 6 targets, 12 steps, one run per row, gaze read from the daemon:

| Bridge | Mean final gaze error |
| --- | --- |
| Previous sign convention, `sdk` mode | `25.6°` |
| Current, `sdk` mode | `10.6°` |
| Current, `daemon_http` mode | `11.9°` |

Before this change `daemon_http` did not move the robot at all: the daemon answered `200` but ignored the unknown field names. Errors remain uneven (from `0.3°` to `29.3°`), mostly for low targets, and nothing has been tried on a physical robot.

---

## 4. Guide Rapide en Français (Installation, Vie Privée & `LeRobot`)

1. **Démarrer immédiatement avant la livraison du robot :** installez `"reachy-mini[mujoco]"` puis lancez `reachy-mini-daemon --sim` (interface locale sur `http://127.0.0.1:8000/docs`).
2. **Respect total de la vie privée à la maison (`0` vidéo envoyée) :** aucun flux webcam domestique ne quitte votre machine. Seul l'état articulaire `9-DoF`, la direction cible calculée localement et l'adaptateur `P_0` (~quelques Ko/Mo dans $\ker(V_0)$) calibré sur les frottements réels de vos servomoteurs sont partagés pour la fusion fédérée HiveMind (`0,00 EUR / 0,00 USD`).
3. **Défis ouverts pour les étudiants de l'École Polytechnique (`l'X`), Hugging Face `LeRobot` et `Mistral Crash Dynamics` (`1.5B`) :** voir la Section 11 de [`JEPAXatacaleplan.md`](../JEPAXatacaleplan.md) (`CHALLENGE-X1` preuves Lean 4 $\ker(V_0)$, `CHALLENGE-X2` contrôle de Stewart `Reachy Mini`, `CHALLENGE-X3` pont physique avec `Mistral Crash Dynamics` en janvier 2027, et `CHALLENGE-X4` fédération `8 Go`).
