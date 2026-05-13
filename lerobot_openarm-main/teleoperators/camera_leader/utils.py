"""Utility functions for camera-based teleoperation.

Combines functionality from:
- constants.py: initial wrist pose constants
- mat_tool.py: matrix utilities
- open_television/utils.py: keypoint parsing, depth estimation, Kalman filter
- filter.py: LowPassFilter
- weighted_moving_filter.py: WeightedMovingFilter
- hand_rot_smooth.py: quaternion smoothing
"""

import math
import time
import numpy as np
import quaternion
from collections import deque


# ── Constants ────────────────────────────────────────────────────────────────

# Initial wrist poses (OpenXR convention): arms raised, forearm perpendicular to upper arm
const_left_wrist_vuer_mat = np.array([
    [0, -1, 0, -0.14],
    [0, 0, -1, 0.3],
    [1, 0, 0, -0.23],
    [0, 0, 0, 1],
])

const_right_wrist_vuer_mat = np.array([
    [0, -1, 0, 0.14],
    [0, 0, -1, 0.3],
    [1, 0, 0, -0.23],
    [0, 0, 0, 1],
])

MEDIAPIPE_POSE_KEYPOINTS = [
    'nose', 'left_eye_inner', 'left_eye', 'left_eye_outer', 'right_eye_inner',
    'right_eye', 'right_eye_outer', 'left_ear', 'right_ear', 'mouth_left',
    'mouth_right', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
    'left_wrist', 'right_wrist', 'left_pinky', 'right_pinky', 'left_index',
    'right_index', 'left_thumb', 'right_thumb', 'left_hip', 'right_hip',
    'left_knee', 'right_knee', 'left_ankle', 'right_ankle', 'left_heel',
    'right_heel', 'left_foot_index', 'right_foot_index',
]

MEDIAPIPE_HAND_KEYPOINTS = [
    "wrist", "thumb1", "thumb2", "thumb3", "thumb4",
    "index1", "index2", "index3", "index4",
    "middle1", "middle2", "middle3", "middle4",
    "ring1", "ring2", "ring3", "ring4",
    "pinky1", "pinky2", "pinky3", "pinky4",
]


# ── Matrix utilities ─────────────────────────────────────────────────────────

def mat_update(prev_mat, mat):
    if np.linalg.det(mat) == 0:
        return prev_mat, False
    else:
        return mat, True


def fast_mat_inv(mat):
    ret = np.eye(4)
    ret[:3, :3] = mat[:3, :3].T
    ret[:3, 3] = -mat[:3, :3].T @ mat[:3, 3]
    return ret


# ── Keypoint parsing ─────────────────────────────────────────────────────────

def parse_keypoint_3d(keypoint_3d) -> np.ndarray:
    keypoint = np.empty([21, 3])
    for i in range(21):
        keypoint[i][0] = keypoint_3d.landmark[i].x
        keypoint[i][1] = keypoint_3d.landmark[i].y
        keypoint[i][2] = keypoint_3d.landmark[i].z
    return keypoint


def parse_keypoint_2d(keypoint_2d, img_size) -> np.ndarray:
    keypoint = np.empty([21, 2])
    for i in range(21):
        keypoint[i][0] = keypoint_2d.landmark[i].x
        keypoint[i][1] = keypoint_2d.landmark[i].y
    keypoint = keypoint * np.array([img_size[1], img_size[0]])[None, :]
    return keypoint


# ── Hand rotation estimation ─────────────────────────────────────────────────

def estimate_frame_from_hand_points(keypoint_3d_array: np.ndarray) -> np.ndarray:
    assert keypoint_3d_array.shape == (21, 3)
    points = keypoint_3d_array[[0, 5, 9], :]

    x_vector = points[0] - points[2]
    points = points - np.mean(points, axis=0, keepdims=True)
    u, s, v = np.linalg.svd(points)
    normal = v[2, :]

    x = x_vector - np.sum(x_vector * normal) * normal
    x = x / np.linalg.norm(x)
    z = np.cross(x, normal)

    if np.sum(z * (points[1] - points[2])) < 0:
        normal *= -1
        z *= -1
    frame = np.stack([x, normal, z], axis=1)
    return frame


def calculate_hand_rot(keypoint_3d_array):
    keypoint_3d_array = keypoint_3d_array - keypoint_3d_array[0:1, :]
    mediapipe_wrist_rot = estimate_frame_from_hand_points(keypoint_3d_array)
    return mediapipe_wrist_rot


# ── Depth estimation ─────────────────────────────────────────────────────────

def robust_depth_m(depth_image, depth_scale, u, v, patch=15,
                   min_valid_ratio=0.3, max_depth=5.0):
    h, w = depth_image.shape
    x0 = max(0, int(u - patch // 2))
    x1 = min(w, int(u + patch // 2))
    y0 = max(0, int(v - patch // 2))
    y1 = min(h, int(v + patch // 2))

    if x0 >= x1 or y0 >= y1:
        return None
    roi = depth_image[y0:y1, x0:x1]
    valid_depth = roi[(roi > 0) & (roi * depth_scale < max_depth)]

    if valid_depth.size == 0:
        return None

    valid_ratio = valid_depth.size / roi.size
    if valid_ratio < min_valid_ratio:
        return None

    median_depth = np.median(valid_depth)
    std_depth = np.std(valid_depth)

    filtered_depth = valid_depth[
        np.abs(valid_depth - median_depth) < 2 * std_depth
    ]

    if filtered_depth.size == 0:
        return float(median_depth) * depth_scale

    center_x, center_y = (x1 - x0) // 2, (y1 - y0) // 2
    weights = np.zeros((y1 - y0, x1 - x0))
    for i in range(y1 - y0):
        for j in range(x1 - x0):
            dist = np.sqrt((i - center_y) ** 2 + (j - center_x) ** 2)
            weights[i, j] = np.exp(-(dist ** 2) / (2 * (patch / 4) ** 2))

    valid_mask = (
        (roi > 0) & (roi * depth_scale < max_depth)
        & (np.abs(roi - median_depth) < 2 * std_depth)
    )
    if np.sum(valid_mask) > 0:
        weighted_depth = (
            np.sum(roi[valid_mask] * weights[valid_mask])
            / np.sum(weights[valid_mask])
        )
        return float(weighted_depth) * depth_scale
    else:
        return float(median_depth) * depth_scale


def center_uv(pose_kpts2d, visib, idxs):
    if pose_kpts2d is None:
        return None
    pts = [(pose_kpts2d[i][0], pose_kpts2d[i][1]) for i in idxs if visib[i]]
    if not pts:
        return None
    xs, ys = zip(*pts)
    return float(np.mean(xs)), float(np.mean(ys))


# ── Kalman filter for depth ──────────────────────────────────────────────────

class KalmanFilterDepth:
    def __init__(self, process_noise=0.01, measurement_noise=0.1,
                 error_estimate=0.1, initial_depth=0.0, acceleration_noise=0.001):
        self.Q = process_noise
        self.R = measurement_noise
        self.P = error_estimate
        self.K = 0
        self.x = initial_depth
        self.v = 0
        self.A = np.array([[1, 1], [0, 1]])
        self.B = np.array([[0.5], [1]])
        self.C = np.array([1, 0])
        self.Q_matrix = np.array([[self.Q, 0], [0, acceleration_noise]])
        self.is_initialized = False if initial_depth == 0.0 else True
        self.last_time = None

    def update(self, measurement, timestamp=None):
        if not self.is_initialized and measurement is not None:
            self.x = measurement
            self.is_initialized = True
            self.last_time = timestamp if timestamp is not None else time.time()
            return self.x

        if measurement is None:
            return self.x

        current_time = timestamp if timestamp is not None else time.time()
        if self.last_time is not None:
            dt = current_time - self.last_time
            self.A = np.array([[1, dt], [0, 1]])
            self.B = np.array([[0.5 * dt * dt], [dt]])
        else:
            dt = 0.033
        self.last_time = current_time

        state = np.array([self.x, self.v])
        state_pred = self.A @ state

        P_pred = (
            self.A @ np.array([[self.P, 0], [0, self.P]]) @ self.A.T
            + self.Q_matrix
        )

        denominator = self.C @ P_pred @ self.C.T + self.R
        if denominator == 0:
            K = 0
        else:
            K = P_pred @ self.C.T / denominator

        innovation = measurement - self.C @ state_pred
        state_updated = state_pred + K * innovation

        I = np.eye(2)
        P_updated = (I - np.outer(K, self.C)) @ P_pred

        self.x = state_updated[0]
        self.v = state_updated[1]
        self.P = P_updated[0, 0]

        return self.x


# ── Landmark smoother ────────────────────────────────────────────────────────

class LandmarkSmoother:
    def __init__(self):
        self.frame_sets = []
        self.frame_size = 8
        self.smooth_frame = [[] for _ in range(33)]
        self.is_3d = False

    def smooth_landmarks(self, results):
        self.frame_sets.append(results)
        if len(results[0]) == 3:
            self.is_3d = True
        else:
            self.is_3d = False

        if len(self.frame_sets) < self.frame_size:
            return results

        if len(self.frame_sets) > self.frame_size:
            self.frame_sets.pop(0)

        if len(self.frame_sets) == self.frame_size:
            for i in range(33):
                x = [frame[i][0] for frame in self.frame_sets]
                y = [frame[i][1] for frame in self.frame_sets]
                x.sort()
                y.sort()
                x = x[2:6]
                y = y[2:6]

                if self.is_3d:
                    z = [frame[i][2] for frame in self.frame_sets]
                    z.sort()
                    z = z[2:6]
                    self.smooth_frame[i] = [
                        sum(x) / len(x),
                        sum(y) / len(y),
                        sum(z) / len(z),
                    ]
                else:
                    self.smooth_frame[i] = [
                        sum(x) / len(x),
                        sum(y) / len(y),
                    ]

        return np.array(self.smooth_frame)


# ── Low-pass filter ──────────────────────────────────────────────────────────

class LowPassFilter:
    def __init__(self, alpha):
        self.alpha = alpha
        self.y = None
        self.is_init = False

    def next(self, x):
        if not self.is_init:
            self.y = x
            self.is_init = True
            return self.y.copy()
        self.y = self.y + self.alpha * (x - self.y)
        return self.y.copy()

    def reset(self):
        self.y = None
        self.is_init = False


# ── Weighted moving filter ───────────────────────────────────────────────────

class WeightedMovingFilter:
    def __init__(self, weights, data_size=14):
        self._window_size = len(weights)
        self._weights = np.array(weights)
        assert np.isclose(np.sum(self._weights), 1.0), \
            "[WeightedMovingFilter] the sum of weights list must be 1.0!"
        self._data_size = data_size
        self._filtered_data = np.zeros(self._data_size)
        self._data_queue = []

    def _apply_filter(self):
        if len(self._data_queue) < self._window_size:
            return self._data_queue[-1]
        data_array = np.array(self._data_queue)
        temp_filtered_data = np.zeros(self._data_size)
        for i in range(self._data_size):
            temp_filtered_data[i] = np.convolve(
                data_array[:, i], self._weights, mode='valid'
            )[-1]
        return temp_filtered_data

    def add_data(self, new_data):
        assert len(new_data) == self._data_size
        if len(self._data_queue) > 0 and np.array_equal(
            new_data, self._data_queue[-1]
        ):
            return
        if len(self._data_queue) >= self._window_size:
            self._data_queue.pop(0)
        self._data_queue.append(new_data)
        self._filtered_data = self._apply_filter()

    @property
    def filtered_data(self):
        return self._filtered_data


# ── Quaternion / rotation utilities ──────────────────────────────────────────

def rotation_matrix_to_quaternion_stable(R):
    U, S, Vt = np.linalg.svd(R)
    R = np.dot(U, Vt)

    trace = R[0, 0] + R[1, 1] + R[2, 2]

    if trace > 0:
        S = math.sqrt(trace + 1.0) * 2
        w = 0.25 * S
        x = (R[2, 1] - R[1, 2]) / S
        y = (R[0, 2] - R[2, 0]) / S
        z = (R[1, 0] - R[0, 1]) / S
    elif (R[0, 0] > R[1, 1]) and (R[0, 0] > R[2, 2]):
        S = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w = (R[2, 1] - R[1, 2]) / S
        x = 0.25 * S
        y = (R[0, 1] + R[1, 0]) / S
        z = (R[0, 2] + R[2, 0]) / S
    elif R[1, 1] > R[2, 2]:
        S = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w = (R[0, 2] - R[2, 0]) / S
        x = (R[0, 1] + R[1, 0]) / S
        y = 0.25 * S
        z = (R[1, 2] + R[2, 1]) / S
    else:
        S = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w = (R[1, 0] - R[0, 1]) / S
        x = (R[0, 2] + R[2, 0]) / S
        y = (R[1, 2] + R[2, 1]) / S
        z = 0.25 * S

    np_quat = np.quaternion(w, x, y, z)
    np_quat = np_quat.normalized()
    if np_quat.components[0] < 0:
        np_quat = -np_quat
    return np_quat


class SmoothRotator:
    def __init__(self, alpha=0.3):
        self.smoothed_rotation = None
        self.rotation_history = []
        self.history_size = 5
        self.smoothing_factor = alpha

    def smooth_rotation(self, new_rotation):
        if self.smoothed_rotation is None:
            self.smoothed_rotation = new_rotation
            self.rotation_history = [new_rotation] * self.history_size
            return new_rotation

        if not self._is_valid_quaternion(new_rotation):
            return self.smoothed_rotation

        self.rotation_history.append(new_rotation)
        if len(self.rotation_history) > self.history_size:
            self.rotation_history.pop(0)

        if len(self.rotation_history) >= 2:
            smoothed_quat = self._weighted_quaternion_average(
                self.rotation_history
            )

            current_q = np.array([
                self.smoothed_rotation.w, self.smoothed_rotation.x,
                self.smoothed_rotation.y, self.smoothed_rotation.z,
            ])
            target_q = np.array([
                smoothed_quat[0], smoothed_quat[1],
                smoothed_quat[2], smoothed_quat[3],
            ])

            final_quat = self._slerp(current_q, target_q, self.smoothing_factor)
            self.smoothed_rotation = np.quaternion(
                final_quat[0], final_quat[1], final_quat[2], final_quat[3]
            )

        return self.smoothed_rotation

    def _is_valid_quaternion(self, quat):
        magnitude_sq = (
            quat.x ** 2 + quat.y ** 2 + quat.z ** 2 + quat.w ** 2
        )
        return 0.9 < magnitude_sq < 1.1

    def _weighted_quaternion_average(self, quaternions):
        n = len(quaternions)
        weights = np.linspace(0.1, 1.0, n)
        weights = weights / np.sum(weights)

        quats_array = np.array([[q.w, q.x, q.y, q.z] for q in quaternions])
        Q = np.zeros((4, 4))
        for i, q in enumerate(quats_array):
            q_normalized = q / np.linalg.norm(q)
            outer_product = np.outer(q_normalized, q_normalized)
            Q += weights[i] * outer_product

        eigenvalues, eigenvectors = np.linalg.eig(Q)
        max_eigenvalue_index = np.argmax(eigenvalues)
        avg_quat = eigenvectors[:, max_eigenvalue_index]

        if avg_quat[0] < 0:
            avg_quat = -avg_quat

        return avg_quat / np.linalg.norm(avg_quat)

    def _slerp(self, q1, q2, t):
        q1 = q1 / np.linalg.norm(q1)
        q2 = q2 / np.linalg.norm(q2)

        dot = np.dot(q1, q2)
        if dot < 0.0:
            q2 = -q2
            dot = -dot

        if dot > 0.9995:
            result = q1 + t * (q2 - q1)
            return result / np.linalg.norm(result)

        theta_0 = np.arccos(dot)
        theta = theta_0 * t
        q3 = q2 - q1 * dot
        q3 = q3 / np.linalg.norm(q3)

        return q1 * np.cos(theta) + q3 * np.sin(theta)
