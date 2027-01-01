#!/usr/bin/env python3
# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Drive the OFFICIAL Reachy Mini daemon (simulation) with JEPA-ReachyMini-v1 and measure the gaze.

    reachy-mini-daemon --sim --headless --no-media          # terminal 1
    python scripts/verify_reachy_mini_official_sim.py CKPT   # terminal 2

The gaze is read from the daemon's own head pose (forward axis of the 4x4 matrix), not from
HiveMind's twin, so a wrong sign or an ignored command shows up as an error. Refuses to run
unless the daemon reports a simulation: no physical robot is moved.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from hivemind.jepa.reachy_mini_jepa import (  # noqa: E402
    ReachyMiniBridge,
    ReachyMiniJEPAWorldModel,
    plan_reachy_action_mpc,
)

DAEMON = "http://127.0.0.1:8000"
# (azimuth, elevation) in degrees: left/right, up/down, inside and beyond the 65 deg neck limit.
TARGETS = [(0, 15), (0, -15), (40, 12), (-40, -12), (100, 10), (-100, -10)]


def _get(path: str) -> dict:
    with urlopen(f"{DAEMON}{path}", timeout=3.0) as resp:  # noqa: S310 - constant loopback URL
        return json.loads(resp.read())


def official_gaze() -> np.ndarray:
    pose = np.asarray(_get("/api/state/full?use_pose_matrix=true")["head_pose"]["m"]).reshape(4, 4)
    return pose[:3, 0]


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1.0, 1.0))))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--mode", choices=("sdk", "daemon_http"), default="daemon_http")
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()

    status = _get("/api/daemon/status")
    if status.get("simulation_enabled") is not True:
        raise SystemExit("Refused: the daemon does not report a simulation.")

    model = ReachyMiniJEPAWorldModel()
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    model.eval()

    rows = []
    with ReachyMiniBridge(mode=args.mode) as bridge:
        for az, el in TARGETS:
            a, e = np.radians([az, el])
            target = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
            bridge.dispatch_target(np.zeros(9), method="goto_target", duration=1.0)
            time.sleep(1.3)
            start = angle_deg(official_gaze(), target)
            q = bridge.read_robot_q()
            for step in range(args.steps):
                plan = plan_reachy_action_mpc(model, q, np.zeros(9), target, exact_cbf_shield=True, seed=42 + step)
                bridge.dispatch_target(plan["q_des"], method="set_target")
                time.sleep(0.25)
                q = bridge.read_robot_q()
            rows.append(
                {
                    "azimuth_deg": az,
                    "elevation_deg": el,
                    "start_error_deg": round(start, 1),
                    "final_error_deg": round(angle_deg(official_gaze(), target), 1),
                    "final_elevation_deg": round(float(np.degrees(np.arcsin(official_gaze()[2]))), 1),
                }
            )
            print(rows[-1], flush=True)
    result = {"daemon_version": status["version"], "mode": args.mode, "steps": args.steps, "targets": rows}
    result["mean_final_error_deg"] = round(float(np.mean([r["final_error_deg"] for r in rows])), 1)
    print("mean", result["mean_final_error_deg"])
    if args.out:
        args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
