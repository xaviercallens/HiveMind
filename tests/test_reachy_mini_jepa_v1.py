# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for Pollen Robotics Reachy Mini JEPA-v1, DOP853 twin & X/Mistral/LeRobot docs."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import hashlib
import importlib.util
import json
import math
import re
import sys
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from hivemind.jepa.reachy_mini_jepa import (  # noqa: E402
    LATENT_DIM,
    OBS_DIM,
    STEWART_L_MAX_M,
    STEWART_L_MIN_M,
    ReachyMiniBridge,
    ReachyMiniJEPAWorldModel,
    ReachyMiniState,
    compute_reachy_cbf_margins,
    camera_gaze_unit_vector,
    create_reachy_head_pose,
    official_head_pose_from_q,
    plan_reachy_action_mpc,
    q_from_official_state,
    sigreg_prenorm_epps_pulley_loss,
    step_reachy_dop853_dynamics,
    stewart_platform_leg_lengths,
    to_lerobot_episode_frames,
)

TRAIN_SCRIPT_PATH = REPO_ROOT / "scripts" / "train_reachy_mini_jepa_v1_cpu.py"
MODULE_PATH = REPO_ROOT / "src" / "hivemind" / "jepa" / "reachy_mini_jepa.py"
RECEIPT_PATH = REPO_ROOT / "artifacts" / "experiments" / "JEPA_REACHY_MINI_V1_CPU_RECEIPT.json"
GUIDE_PATH = REPO_ROOT / "docs" / "REACHY_MINI_JEPA_INTEGRATION.md"
PLAN_PATH = REPO_ROOT / "JEPAXatacaleplan.md"
TEX_PATH = REPO_ROOT / "paper" / "jepa_x_foundation_suite" / "jepa_x_at_scale_lecun_proposal.tex"
PDF_PATH = REPO_ROOT / "paper" / "jepa_x_foundation_suite" / "jepa_x_at_scale_lecun_proposal.pdf"
PUBLISHER_PATH = REPO_ROOT / "scripts" / "publish_jepa_x_model_bundle_hf.py"


def _load_publisher():
    spec = importlib.util.spec_from_file_location("publish_jepa_x_model_bundle_hf", PUBLISHER_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["publish_jepa_x_model_bundle_hf"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_reachy_mini_kinematics_se3_and_non_clamping_cbf() -> None:
    pose = create_reachy_head_pose(x=4.0, y=-2.0, z=5.0, roll=10.0, pitch=-12.0, yaw=25.0)
    assert pose.shape == (4, 4)
    rot = pose[:3, :3]
    assert abs(float(np.linalg.det(rot)) - 1.0) < 1e-6
    assert float(np.linalg.norm(rot @ rot.T - np.eye(3))) < 1e-6
    assert abs(float(pose[2, 3]) - 0.005) < 1e-9

    neutral = np.zeros(9, dtype=np.float64)
    legs_neutral = stewart_platform_leg_lengths(neutral)
    assert legs_neutral.shape == (6,)
    assert np.all(legs_neutral > STEWART_L_MIN_M)
    assert np.all(legs_neutral < STEWART_L_MAX_M)
    assert float(np.std(legs_neutral)) < 1e-9

    # Reject neck yaw diff > 65 deg
    bad_neck = np.array([0, 0, 0, 0, 0, math.radians(80.0), 0.0, 0, 0], dtype=np.float64)
    assert compute_reachy_cbf_margins(bad_neck)["min_margin"] < 0.0

    # Reject head tilt > 40 deg
    bad_pitch = np.array([0, 0, 0, 0, math.radians(45.0), 0, 0, 0, 0], dtype=np.float64)
    assert compute_reachy_cbf_margins(bad_pitch)["min_margin"] < 0.0

    # Reject body yaw > 160 deg
    bad_body = np.array([0, 0, 0, 0, 0, math.radians(170.0), math.radians(168.0), 0, 0], dtype=np.float64)
    assert compute_reachy_cbf_margins(bad_body)["min_margin"] < 0.0

    # Accept coordinated 100 deg target with 60 deg body_yaw (diff = 40 deg <= 65 deg)
    coord = np.array([0, 0, 0, 0, 0, math.radians(100.0), math.radians(60.0), 0, 0], dtype=np.float64)
    assert compute_reachy_cbf_margins(coord)["min_margin"] > 0.0


def test_reachy_jepa_world_model_p0_mpc_bridge_and_ssrf_guard() -> None:
    torch.manual_seed(7)
    model = ReachyMiniJEPAWorldModel(latent_dim=LATENT_DIM, hidden_dim=96)
    v0_obs = torch.randn(8, OBS_DIM)
    v0_dyn = torch.randn(10, LATENT_DIM + 9)
    model.attach_p0_adapters(v0_obs=v0_obs, v0_dyn=v0_dyn, rank=4)
    with torch.no_grad():
        model.p0_encoder_adapter.lora_B.normal_(0.0, 0.1)  # type: ignore[union-attr]
        model.p0_predictor_adapter.lora_B.normal_(0.0, 0.1)  # type: ignore[union-attr]
    assert model.p0_encoder_adapter.annihilation_norm() < 1e-5  # type: ignore[union-attr]
    assert model.p0_predictor_adapter.annihilation_norm() < 1e-5  # type: ignore[union-attr]

    with pytest.raises(ValueError, match="SSRF guard"):
        ReachyMiniBridge(mode="daemon_http", daemon_url="http://169.254.169.254:8000")

    target_xyz = np.array([-0.4, 0.9, 0.1], dtype=np.float64)
    with ReachyMiniBridge(mode="dop853_twin") as bridge:
        mpc = plan_reachy_action_mpc(
            model,
            bridge.twin_state.q,
            bridge.twin_state.dq,
            target_xyz,
            num_candidates=24,
            horizon=2,
            exact_cbf_shield=True,
            seed=42,
        )
        rec = bridge.dispatch_target(mpc["q_des"], dt=0.14, target_gaze_xyz=target_xyz)
        assert rec["is_safe"] is True
        frames = to_lerobot_episode_frames(bridge.history, episode_index=0, fps=25.0)
        assert len(frames) == 1
        assert len(frames[0]["observation.state"]) == 9
        assert frames[0]["next.done"] is True


def test_reachy_mini_cpu_receipt_integrity_and_metrics() -> None:
    receipt = json.loads(RECEIPT_PATH.read_text(encoding="utf-8"))
    assert receipt["schema"] == "hivemind.jepa_x.reachy_mini_v1_cpu_receipt/1"
    assert receipt["gpu_vram_mib"] == 0

    recorded_sha = receipt["receipt_sha256"]
    payload_no_sha = {k: v for k, v in receipt.items() if k != "receipt_sha256"}
    recomputed = hashlib.sha256(json.dumps(payload_no_sha, sort_keys=True).encode("utf-8")).hexdigest()
    assert recomputed == recorded_sha

    hm = receipt["heldout_world_model_metrics"]
    assert hm["collapsed_dims_pct"] == 0.0
    assert hm["rankme_effective_dim"] >= 20.0
    assert hm["max_p0_annihilation_norm"] < 1e-5
    assert hm["unsafe_breach_auroc"] > 0.90

    strats = receipt["wide_azimuth_active_perception_benchmark"]["strategies"]
    assert strats["naive_head_only_unclamped"]["non_clamping_safe_rate_pct"] == 0.0
    assert strats["daemon_silent_clamp_baseline"]["mean_final_gaze_deg_error"] > 30.0
    assert strats["jepa_reachy_mini_v1_learned_mpc"]["non_clamping_safe_rate_pct"] >= 85.0
    assert strats["jepa_reachy_mini_v1_learned_mpc"]["mean_final_gaze_deg_error"] < 25.0
    assert strats["jepa_reachy_mini_v1_cbf_shielded"]["non_clamping_safe_rate_pct"] == 100.0
    assert strats["jepa_reachy_mini_v1_cbf_shielded"]["mean_final_gaze_deg_error"] < 20.0


def test_reachy_polytechnique_mistral_lerobot_docs_and_zero_private_tokens() -> None:
    assert PDF_PATH.exists()
    assert PDF_PATH.read_bytes().startswith(b"%PDF-")

    plan_txt = PLAN_PATH.read_text(encoding="utf-8")
    guide_txt = GUIDE_PATH.read_text(encoding="utf-8")
    tex_txt = TEX_PATH.read_text(encoding="utf-8").replace(r"\'{E}", "É")

    for doc in (plan_txt, guide_txt, tex_txt):
        for required in (
            "Reachy Mini",
            "Mistral Crash Dynamics",
            "Polytechnique",
            "CHALLENGE-X1",
            "CHALLENGE-X2",
            "CHALLENGE-X3",
            "CHALLENGE-X4",
        ):
            assert required in doc

    pub = _load_publisher()
    private_repo_tokens = (
        "Elen" + "chus",
        "Lean" + "Flow",
        "nSymbo" + "Coder",
        "attention" + "matter",
        "Optimal" + "Energy",
        "Numer" + "ica",
        "runux-" + "ai-runtime",
    )
    private_repo_re = re.compile("|".join(private_repo_tokens), re.IGNORECASE)

    for target in (
        MODULE_PATH,
        TRAIN_SCRIPT_PATH,
        RECEIPT_PATH,
        GUIDE_PATH,
        PLAN_PATH,
        TEX_PATH,
        Path(__file__),
    ):
        txt = target.read_text(encoding="utf-8")
        assert pub.PRIVATE_TOKEN_RE.findall(txt) == []
        assert private_repo_re.findall(txt) == []


def test_reachy_sigreg_fallback_solver_and_loopback_daemon_bridge(monkeypatch) -> None:
    torch.manual_seed(11)
    loss_g = float(sigreg_prenorm_epps_pulley_loss(torch.randn(64, LATENT_DIM)).item())
    loss_z = float(sigreg_prenorm_epps_pulley_loss(torch.zeros(64, LATENT_DIM)).item())
    assert loss_g < loss_z

    st = ReachyMiniState.neutral()
    st_copy = st.copy()
    st_copy.q[0] = 0.005
    assert st.q[0] == 0.0

    # Pure-NumPy Dormand-Prince fallback when SciPy is absent in minimal environments
    monkeypatch.setitem(sys.modules, "scipy", None)
    monkeypatch.setitem(sys.modules, "scipy.integrate", None)
    q_safe = np.array([0.0, 0.0, 0.0, 0.05, -0.05, 0.25, 0.15, 0.1, -0.1], dtype=np.float64)
    st_next, dyn = step_reachy_dop853_dynamics(st, q_safe, dt=0.14)
    assert dyn["is_safe"] is True
    assert float(st_next.q[5]) > 0.0

    with pytest.raises(ValueError, match="Unsupported bridge mode"):
        ReachyMiniBridge(mode="unknown")

    model = ReachyMiniJEPAWorldModel(latent_dim=LATENT_DIM, hidden_dim=64)
    target_xyz = np.array([-0.5, 0.85, 0.1], dtype=np.float64)
    # Learned-only branch + unreachable safety floor fallback paths
    mpc_learned = plan_reachy_action_mpc(model, st.q, st.dq, target_xyz, num_candidates=16, horizon=2, safety_floor=10.0)
    assert len(mpc_learned["q_des"]) == 9
    mpc_shield_fb = plan_reachy_action_mpc(
        model, st.q, st.dq, target_xyz, num_candidates=16, horizon=2, safety_floor=10.0, exact_cbf_shield=True
    )
    assert len(mpc_shield_fb["q_des"]) == 9

    with ReachyMiniBridge(mode="dop853_twin") as b_twin:
        bad_q = np.array([0.0, 0.0, 0.0, 0.0, 0.0, math.radians(85.0), 0.0, 0.0, 0.0], dtype=np.float64)
        with pytest.raises(ValueError, match="non-clamping CBF shield"):
            b_twin.dispatch_target(bad_q, enforce_cbf=True)

    posted: list[dict[str, object]] = []

    class _Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            posted.append({"path": self.path, **json.loads(raw)})
            self.send_response(200)
            self.end_headers()
            busy = b'{"status": "ignored", "reason": "move_running"}'
            self.wfile.write(busy if len(posted) == 3 else b'{"status": "ok"}')

        def do_GET(self) -> None:
            state = {
                "head_pose": {"m": official_head_pose_from_q(q_safe).flatten().tolist()},
                "body_yaw": float(q_safe[6]),
                "antennas_position": q_safe[7:].tolist(),
            }
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps(state).encode("utf-8"))

        def log_message(self, format: str, *args: object) -> None:
            return

    server = HTTPServer(("127.0.0.1", 0), _Handler)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        with ReachyMiniBridge(mode="daemon_http", daemon_url=f"http://127.0.0.1:{port}") as b_http:
            r1 = b_http.dispatch_target(q_safe, method="set_target")
            r2 = b_http.dispatch_target(q_safe, method="goto_target", duration=0.4)
            r3 = b_http.dispatch_target(q_safe, method="set_target")
            assert r1["status"] == 200 and r2["status"] == 200
            assert r1["dispatched"] and r2["dispatched"]
            assert r3["status"] == 200 and r3["dispatched"] is False  # another move is running
            # Field names of the official daemon (reachy-mini 1.16.0): unknown ones are ignored with a 200.
            assert posted[0]["path"] == "/api/move/set_target"
            assert {"target_head_pose", "target_antennas", "target_body_yaw"} <= set(posted[0])
            assert posted[1]["path"] == "/api/move/goto"
            assert {"head_pose", "antennas", "body_yaw"} <= set(posted[1])
            assert posted[1]["duration"] == 0.4
            sent = np.asarray(posted[0]["target_head_pose"]["m"]).reshape(4, 4)
            assert np.allclose(sent, official_head_pose_from_q(q_safe))
            assert np.allclose(b_http.read_robot_q(), q_safe)
    finally:
        server.shutdown()
        server.server_close()


def test_official_head_pose_looks_where_the_twin_looks() -> None:
    """The robot's forward axis must match the twin's gaze: up stays up on the official SDK."""
    rng = np.random.default_rng(3)
    for _ in range(50):
        q = rng.uniform(-0.6, 0.6, size=9)
        pose = official_head_pose_from_q(q)
        assert np.allclose(pose[:3, 0], camera_gaze_unit_vector(q), atol=1e-12)
        assert np.allclose(q_from_official_state(pose, q[6], q[7:]), q, atol=1e-12)
    looking_up = np.zeros(9)
    looking_up[4] = math.radians(20.0)
    assert official_head_pose_from_q(looking_up)[2, 0] > 0.3
    with pytest.raises(ValueError, match="4x4"):
        q_from_official_state(np.eye(3), 0.0, np.zeros(2))
