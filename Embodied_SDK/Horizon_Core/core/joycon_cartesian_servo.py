#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Fixed-budget Cartesian velocity servo for the basic Joy-Con controller.

The input is a base-frame TCP twist.  Position and speed drive modes consume
the same joint-space servo result; only their motor output adapters differ.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Iterable, Optional, Sequence

import numpy as np


def _rotation_vector(rotation: np.ndarray) -> np.ndarray:
    """Return the shortest axis-angle vector for a 3x3 rotation matrix."""
    matrix = np.asarray(rotation, dtype=float).reshape(3, 3)
    cosine = float(np.clip((np.trace(matrix) - 1.0) * 0.5, -1.0, 1.0))
    angle = math.acos(cosine)
    if angle < 1e-9:
        return np.array(
            [
                (matrix[2, 1] - matrix[1, 2]) * 0.5,
                (matrix[0, 2] - matrix[2, 0]) * 0.5,
                (matrix[1, 0] - matrix[0, 1]) * 0.5,
            ],
            dtype=float,
        )
    sine = math.sin(angle)
    if abs(sine) < 1e-7:
        values, vectors = np.linalg.eig(matrix)
        axis = np.real(vectors[:, int(np.argmin(np.abs(values - 1.0)))])
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        return axis * angle
    axis = np.array(
        [
            matrix[2, 1] - matrix[1, 2],
            matrix[0, 2] - matrix[2, 0],
            matrix[1, 0] - matrix[0, 1],
        ],
        dtype=float,
    ) / (2.0 * sine)
    return axis * angle


def _axis_angle_matrix(vector_rad: Sequence[float]) -> np.ndarray:
    vector = np.asarray(vector_rad, dtype=float).reshape(3)
    angle = float(np.linalg.norm(vector))
    if angle < 1e-12:
        return np.eye(3, dtype=float)
    axis = vector / angle
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=float)
    return np.eye(3, dtype=float) + math.sin(angle) * skew + (1.0 - math.cos(angle)) * (skew @ skew)


@dataclass
class CartesianServoResult:
    joints_deg: np.ndarray
    joint_velocity_deg_s: np.ndarray
    requested_transform: np.ndarray
    achieved_transform: np.ndarray
    translation_error_mm: np.ndarray
    rotation_error_deg: np.ndarray
    condition_number: float
    damping: float
    speed_scale: float
    limit_scale: float
    iterations: int
    elapsed_ms: float


class JoyconCartesianServo:
    """MoveIt-Servo-style local differential IK with a bounded iteration count."""

    ROTATION_LENGTH_MM = 100.0
    JACOBIAN_EPS_RAD = 1e-5
    MAX_ITERATIONS = 3
    MAX_ITERATION_STEP_RAD = 0.08

    def __init__(self, kinematics):
        self.kinematics = kinematics
        self.command_joints_deg: Optional[np.ndarray] = None
        # Persistent Cartesian path anchor. Feedback may correct the joint seed,
        # but must never move this path anchor sideways.
        self.command_transform: Optional[np.ndarray] = None

    def reset(self, joints_deg: Iterable[float]) -> None:
        joints = np.asarray(list(joints_deg), dtype=float).reshape(6)
        if not np.all(np.isfinite(joints)):
            raise ValueError("Servo reset joints must be finite")
        self.command_joints_deg = joints.copy()
        self.command_transform = self._fk_rad(np.deg2rad(joints))

    def correct_feedback(self, joints_deg: Iterable[float], *, hard_reset: bool = False) -> None:
        feedback = np.asarray(list(joints_deg), dtype=float).reshape(6)
        if not np.all(np.isfinite(feedback)):
            return
        if hard_reset or self.command_joints_deg is None:
            self.command_joints_deg = feedback.copy()
            self.command_transform = self._fk_rad(np.deg2rad(feedback))
            return
        # Feedback correction is deliberately bounded.  A delayed 40 Hz sample
        # must not pull an 80 Hz command state backwards in one frame.
        error = feedback - self.command_joints_deg
        self.command_joints_deg += np.clip(error, -0.25, 0.25) * 0.2

    def _fk_rad(self, joints_rad: np.ndarray) -> np.ndarray:
        if str(getattr(self.kinematics, "angle_unit", "deg")).strip().lower() == "rad":
            return np.asarray(self.kinematics.forward_kinematics(joints_rad), dtype=float)
        return np.asarray(self.kinematics.forward_kinematics(np.rad2deg(joints_rad)), dtype=float)

    @staticmethod
    def _rotation_x(angle: float) -> np.ndarray:
        cosine, sine = math.cos(angle), math.sin(angle)
        return np.array(
            [
                [1.0, 0.0, 0.0],
                [0.0, cosine, -sine],
                [0.0, sine, cosine],
            ],
            dtype=float,
        )

    @staticmethod
    def _rotation_z(angle: float) -> np.ndarray:
        cosine, sine = math.cos(angle), math.sin(angle)
        return np.array(
            [
                [cosine, -sine, 0.0],
                [sine, cosine, 0.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=float,
        )

    @staticmethod
    def _transform(rotation: np.ndarray, translation: Sequence[float]) -> np.ndarray:
        transform = np.eye(4, dtype=float)
        transform[:3, :3] = np.asarray(rotation, dtype=float).reshape(3, 3)
        transform[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
        return transform

    def _mdh_geometric_jacobian(self, joints_rad: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Return the configured robot TCP transform and geometric Jacobian."""
        if str(getattr(self.kinematics, "model_type", "")).strip().lower() != "mdh_craig":
            return None
        mdh = getattr(self.kinematics, "mdh", None)
        config = getattr(self.kinematics, "config", None)
        if not isinstance(mdh, dict) or not isinstance(config, dict):
            return None
        try:
            d = np.asarray(mdh["d_mm"], dtype=float).reshape(6)
            a = np.asarray(mdh["a_mm"], dtype=float).reshape(6)
            alpha = np.deg2rad(np.asarray(mdh["alpha_deg"], dtype=float).reshape(6))
            offsets = np.deg2rad(
                np.asarray(mdh.get("offset_deg", [0.0] * 6), dtype=float).reshape(6)
            )
            tcp_xyz = np.asarray(config.get("tcp_xyz_mm", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
            tcp_rpy = np.asarray(config.get("tcp_rpy_rad", [0.0, 0.0, 0.0]), dtype=float).reshape(3)
        except (KeyError, TypeError, ValueError):
            return None

        total = np.eye(4, dtype=float)
        origins = []
        axes = []
        for index in range(6):
            total = total @ self._transform(self._rotation_x(float(alpha[index])), [0.0, 0.0, 0.0])
            total = total @ self._transform(np.eye(3), [float(a[index]), 0.0, 0.0])
            origins.append(total[:3, 3].copy())
            axes.append(total[:3, 2].copy())
            total = total @ self._transform(
                self._rotation_z(float(joints_rad[index] + offsets[index])),
                [0.0, 0.0, 0.0],
            )
            total = total @ self._transform(np.eye(3), [0.0, 0.0, float(d[index])])

        roll, pitch, yaw = [float(value) for value in tcp_rpy]
        tcp_rotation = (
            self._rotation_z(yaw)
            @ np.array(
                [
                    [math.cos(pitch), 0.0, math.sin(pitch)],
                    [0.0, 1.0, 0.0],
                    [-math.sin(pitch), 0.0, math.cos(pitch)],
                ],
                dtype=float,
            )
            @ self._rotation_x(roll)
        )
        total = total @ self._transform(tcp_rotation, tcp_xyz)
        tcp_position = total[:3, 3]
        jacobian = np.zeros((6, 6), dtype=float)
        for index, (origin, axis) in enumerate(zip(origins, axes)):
            jacobian[:3, index] = np.cross(axis, tcp_position - origin)
            jacobian[3:, index] = axis * self.ROTATION_LENGTH_MM
        return total, jacobian

    def _jacobian(self, joints_rad: np.ndarray, current: np.ndarray) -> np.ndarray:
        mdh_result = self._mdh_geometric_jacobian(joints_rad)
        if mdh_result is not None:
            return mdh_result[1]
        jacobian = np.zeros((6, 6), dtype=float)
        eps = self.JACOBIAN_EPS_RAD
        for index in range(6):
            shifted = joints_rad.copy()
            shifted[index] += eps
            transform = self._fk_rad(shifted)
            jacobian[:3, index] = (transform[:3, 3] - current[:3, 3]) / eps
            delta_rotation = transform[:3, :3] @ current[:3, :3].T
            jacobian[3:, index] = _rotation_vector(delta_rotation) / eps * self.ROTATION_LENGTH_MM
        return jacobian

    @staticmethod
    def _uniform_speed_scale(delta_deg: np.ndarray, caps_deg_s: np.ndarray, dt_s: float) -> float:
        scale = 1.0
        for delta, cap in zip(delta_deg, caps_deg_s):
            allowed = max(0.0, float(cap)) * dt_s
            if abs(float(delta)) > allowed + 1e-12:
                scale = min(scale, allowed / abs(float(delta)))
        return max(0.0, min(1.0, scale))

    @staticmethod
    def _uniform_limit_scale(
        start_deg: np.ndarray,
        delta_deg: np.ndarray,
        limits_deg: Sequence[Sequence[float]],
    ) -> float:
        scale = 1.0
        for index, delta in enumerate(delta_deg):
            if index >= len(limits_deg) or abs(float(delta)) < 1e-12:
                continue
            lower, upper = [float(value) for value in limits_deg[index]]
            start = float(start_deg[index])
            candidate = start + float(delta)
            if lower <= candidate <= upper:
                continue
            # Already outside the window: motion that reduces the violation is
            # allowed; motion farther outward is stopped.
            if start < lower:
                if delta <= 0.0:
                    return 0.0
                continue
            if start > upper:
                if delta >= 0.0:
                    return 0.0
                continue
            boundary = upper if delta > 0.0 else lower
            scale = min(scale, max(0.0, (boundary - start) / float(delta)))
        return max(0.0, min(1.0, scale))

    def step(
        self,
        *,
        linear_velocity_mm_s: Sequence[float],
        angular_velocity_deg_s: Sequence[float],
        dt_s: float,
        joint_speed_caps_deg_s: Sequence[float],
        joint_limits_deg: Sequence[Sequence[float]],
    ) -> CartesianServoResult:
        started = time.perf_counter()
        if self.command_joints_deg is None:
            raise RuntimeError("Cartesian servo must be reset before step()")

        dt = max(0.005, min(0.05, float(dt_s)))
        linear_velocity = np.asarray(linear_velocity_mm_s, dtype=float).reshape(3)
        angular_velocity = np.asarray(angular_velocity_deg_s, dtype=float).reshape(3)
        if not np.all(np.isfinite(linear_velocity)) or not np.all(np.isfinite(angular_velocity)):
            raise ValueError("Cartesian servo twist must be finite")

        start_deg = self.command_joints_deg.copy()
        q = np.deg2rad(start_deg)
        if self.command_transform is None:
            self.command_transform = self._fk_rad(q)
        start_transform = np.asarray(self.command_transform, dtype=float).copy()
        requested = start_transform.copy()
        requested_translation = linear_velocity * dt
        requested[:3, 3] = start_transform[:3, 3] + requested_translation
        requested_rotation_vector = np.deg2rad(angular_velocity) * dt
        world_rotation = _axis_angle_matrix(requested_rotation_vector)
        requested[:3, :3] = world_rotation @ start_transform[:3, :3]

        damping = 0.08
        condition_number = 1.0
        iterations = 0
        for iterations in range(1, self.MAX_ITERATIONS + 1):
            mdh_result = self._mdh_geometric_jacobian(q)
            current = mdh_result[0] if mdh_result is not None else self._fk_rad(q)
            error = np.concatenate(
                [
                    requested[:3, 3] - current[:3, 3],
                    _rotation_vector(requested[:3, :3] @ current[:3, :3].T) * self.ROTATION_LENGTH_MM,
                ]
            )
            if np.linalg.norm(error[:3]) < 1e-4 and np.linalg.norm(error[3:]) < 1e-4:
                break
            jacobian = mdh_result[1] if mdh_result is not None else self._jacobian(q, current)
            singular_values = np.linalg.svd(jacobian, compute_uv=False)
            smallest = max(float(singular_values[-1]), 1e-9)
            condition_number = float(singular_values[0]) / smallest
            damping = 0.08 + 0.32 * max(0.0, min(1.0, (condition_number - 20.0) / 80.0))
            lhs = jacobian @ jacobian.T + (damping ** 2) * np.eye(6)
            delta = jacobian.T @ np.linalg.solve(lhs, error)
            norm = float(np.linalg.norm(delta))
            if norm > self.MAX_ITERATION_STEP_RAD:
                delta *= self.MAX_ITERATION_STEP_RAD / norm
            q += delta

        raw_target_deg = np.rad2deg(q)
        delta_deg = raw_target_deg - start_deg
        caps = np.asarray(joint_speed_caps_deg_s, dtype=float).reshape(6)
        speed_scale = self._uniform_speed_scale(delta_deg, caps, dt)
        delta_deg *= speed_scale
        limit_scale = self._uniform_limit_scale(start_deg, delta_deg, joint_limits_deg)
        delta_deg *= limit_scale
        target_deg = start_deg + delta_deg

        self.command_joints_deg = target_deg.copy()
        achieved = np.asarray(self.kinematics.forward_kinematics(target_deg), dtype=float)
        # Advance the persistent path only along the Cartesian direction that
        # the controller requested. This keeps a pure-X command on its original
        # Y/Z line while still advancing only as far as the bounded IK solution
        # actually managed, so no unbounded target backlog is accumulated.
        next_path = start_transform.copy()
        translation_length = float(np.linalg.norm(requested_translation))
        if translation_length > 1e-12:
            translation_axis = requested_translation / translation_length
            achieved_progress = float(
                np.dot(
                    achieved[:3, 3] - start_transform[:3, 3],
                    translation_axis,
                )
            )
            achieved_progress = max(
                0.0,
                min(translation_length, achieved_progress),
            )
            next_path[:3, 3] = (
                start_transform[:3, 3]
                + translation_axis * achieved_progress
            )

        requested_rotation_length = float(np.linalg.norm(requested_rotation_vector))
        if requested_rotation_length > 1e-12:
            rotation_axis = (
                requested_rotation_vector / requested_rotation_length
            )
            achieved_rotation_delta = _rotation_vector(
                achieved[:3, :3] @ start_transform[:3, :3].T
            )
            achieved_rotation_progress = float(
                np.dot(achieved_rotation_delta, rotation_axis)
            )
            achieved_rotation_progress = max(
                0.0,
                min(requested_rotation_length, achieved_rotation_progress),
            )
            next_path[:3, :3] = (
                _axis_angle_matrix(rotation_axis * achieved_rotation_progress)
                @ start_transform[:3, :3]
            )

        self.command_transform = next_path
        translation_error = requested[:3, 3] - achieved[:3, 3]
        rotation_error = np.rad2deg(_rotation_vector(requested[:3, :3] @ achieved[:3, :3].T))
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return CartesianServoResult(
            joints_deg=target_deg,
            joint_velocity_deg_s=delta_deg / dt,
            requested_transform=requested,
            achieved_transform=achieved,
            translation_error_mm=translation_error,
            rotation_error_deg=rotation_error,
            condition_number=condition_number,
            damping=damping,
            speed_scale=speed_scale,
            limit_scale=limit_scale,
            iterations=iterations,
            elapsed_ms=elapsed_ms,
        )
