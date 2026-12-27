# Copyright (c) 2024-2026 Xavier Callens / Project HiveMind. Licensed under the AGPL-3.0.
"""Unit tests for camera_gaze_unit_vector in Reachy Mini JEPA."""

from __future__ import annotations

import math
import numpy as np
import pytest

from hivemind.jepa.reachy_mini_jepa import camera_gaze_unit_vector


def test_camera_gaze_zero_pose():
    """Head looks straight ahead (+X) when all joints are zero."""
    q = np.zeros(9, dtype=np.float64)
    vec = camera_gaze_unit_vector(q)
    assert len(vec) == 3
    assert pytest.approx(vec[0], 1e-9) == 1.0
    assert pytest.approx(vec[1], 1e-9) == 0.0
    assert pytest.approx(vec[2], 1e-9) == 0.0


def test_camera_gaze_yaw_quarter_turn():
    """Head looks along +Y when yaw is pi/2 and pitch is zero."""
    q = np.zeros(9, dtype=np.float64)
    q[5] = math.pi / 2  # head yaw
    vec = camera_gaze_unit_vector(q)
    assert len(vec) == 3
    assert pytest.approx(vec[0], 1e-9) == 0.0
    assert pytest.approx(vec[1], 1e-9) == 1.0
    assert pytest.approx(vec[2], 1e-9) == 0.0


def test_camera_gaze_pitch_quarter_turn():
    """Head looks along +Z when pitch is pi/2 and yaw is zero."""
    q = np.zeros(9, dtype=np.float64)
    q[4] = math.pi / 2  # pitch
    vec = camera_gaze_unit_vector(q)
    assert len(vec) == 3
    assert pytest.approx(vec[0], 1e-9) == 0.0
    assert pytest.approx(vec[1], 1e-9) == 0.0
    assert pytest.approx(vec[2], 1e-9) == 1.0


def test_camera_gaze_combined_angles():
    """Verify components match formula for non-zero pitch and yaw."""
    q = np.zeros(9, dtype=np.float64)
    pitch = math.pi / 6
    yaw = math.pi / 4
    q[4] = pitch
    q[5] = yaw
    vec = camera_gaze_unit_vector(q)
    cp = math.cos(pitch)
    expected_x = cp * math.cos(yaw)
    expected_y = cp * math.sin(yaw)
    expected_z = math.sin(pitch)
    assert pytest.approx(vec[0], 1e-9) == expected_x
    assert pytest.approx(vec[1], 1e-9) == expected_y
    assert pytest.approx(vec[2], 1e-9) == expected_z


def test_camera_gaze_unit_length():
    """Result vector has unit length for several poses."""
    for pitch, yaw in [(0.0, math.pi / 3), (math.pi / 6, -math.pi / 4), (-0.4, 2.0), (1.2, 3.0)]:
        q = np.zeros(9, dtype=np.float64)
        q[4] = pitch
        q[5] = yaw
        norm = np.linalg.norm(camera_gaze_unit_vector(q))
        assert pytest.approx(norm, 1e-9) == 1.0


def test_camera_gaze_unused_indices():
    """Position, roll, body yaw, and antennas do not affect result."""
    q = np.zeros(9, dtype=np.float64)
    q[5] = math.pi / 2  # set yaw
    vec1 = camera_gaze_unit_vector(q)

    # Modify unused indices
    q[0] = 1.0   # head x
    q[1] = 2.0   # head y
    q[2] = 3.0   # head z
    q[3] = 4.0   # roll
    q[6] = 5.0   # body yaw
    q[7] = 6.0   # right antenna
    q[8] = 7.0   # left antenna

    vec2 = camera_gaze_unit_vector(q)

    assert np.allclose(vec1, vec2)
