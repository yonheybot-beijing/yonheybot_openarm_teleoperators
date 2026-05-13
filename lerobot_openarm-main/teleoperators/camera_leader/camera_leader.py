"""Camera-based teleoperator for OpenArm — no physical leader arm needed.

Wraps a RealSense camera + MediaPipe vision pipeline + CasADi IK solver
into LeRobot's Teleoperator interface. Gestures control the grippers.
"""

import logging
import threading
import time

import numpy as np
import pyrealsense2 as rs

from lerobot.teleoperators import Teleoperator
from lerobot.utils.errors import DeviceAlreadyConnectedError, DeviceNotConnectedError

from .config_camera_leader import CameraTeleoperatorConfig
from .tv_wrapper import TeleVisionWrapper
from .ik_solver import OpenArmIK

logger = logging.getLogger(__name__)

# ── Gripper constants ────────────────────────────────────────────────────────
GESTURE_CONFIRM_TIME = 0.5  # seconds a gesture must be held before gripper toggles


class CameraTeleoperator(Teleoperator):
    """Vision-based teleoperator using RealSense + MediaPipe + CasADi IK.

    Replaces the physical leader arm with a camera. The pipeline:
      1. Capture RGB+D from RealSense
      2. MediaPipe Pose + Hands → body/hand keypoints
      3. Wrist pose estimation from keypoints + depth
      4. CasADi IK → 14 joint angles
      5. Hand gestures → gripper open/close

    Implements LeRobot's Teleoperator interface so it can be used directly
    with ``record_loop`` for smolVLA-compatible data collection.
    """

    config_class = CameraTeleoperatorConfig
    name = "camera_leader"

    def __init__(self, config: CameraTeleoperatorConfig):
        super().__init__(config)
        self.config = config

        # RealSense pipeline (created in connect)
        self._pipeline = None
        self._align = None
        self._depth_scale = None

        # Latest frame buffer (populated by capture thread)
        self._color_frame = None
        self._depth_frame = None
        self._frame_lock = threading.Lock()
        self._capture_running = False
        self._capture_thread = None

        # Vision pipeline (lazy init)
        self._tv_wrapper = None
        self._ik_solver = None

        # Gesture state
        self._gesture_state = {
            "left": {"state": "open", "start_time": 0.0},
            "right": {"state": "open", "start_time": 0.0},
        }
        self._left_gripper_state = "open"
        self._right_gripper_state = "open"

        self._is_connected = False

    # ── LeRobot Teleoperator interface ───────────────────────────────────

    @property
    def action_features(self) -> dict[str, type]:
        """Joint positions: RJ1-RJ8, LJ1-LJ8 (matching OpenArmFollower order)."""
        action = {}
        for i in range(8):
            action[f'RJ{i + 1}.pos'] = float
            action[f'LJ{i + 1}.pos'] = float
        return action

    @property
    def feedback_features(self) -> dict[str, type]:
        return {}

    @property
    def is_connected(self) -> bool:
        return self._is_connected

    def connect(self, calibrate: bool = False) -> None:
        if self.is_connected:
            raise DeviceAlreadyConnectedError(f"{self} already connected")

        img_shape = (self.config.camera_width, self.config.camera_height)

        # Initialize RealSense
        self._pipeline = rs.pipeline()
        rs_config = rs.config()
        rs_config.enable_stream(
            rs.stream.color, img_shape[0], img_shape[1],
            rs.format.bgr8, self.config.camera_fps,
        )
        rs_config.enable_stream(
            rs.stream.depth, img_shape[0], img_shape[1],
            rs.format.z16, self.config.camera_fps,
        )
        profile = self._pipeline.start(rs_config)
        self._align = rs.align(rs.stream.color)
        self._depth_scale = (
            profile.get_device()
            .first_depth_sensor()
            .get_depth_scale()
        )

        # Start background capture thread
        self._capture_running = True
        self._capture_thread = threading.Thread(
            target=self._capture_loop, daemon=True
        )
        self._capture_thread.start()

        # Wait for first frame
        for _ in range(50):
            with self._frame_lock:
                if self._color_frame is not None:
                    break
            time.sleep(0.02)

        # Initialize vision + IK pipelines
        self._tv_wrapper = TeleVisionWrapper(img_shape)
        # Override depth scale from RealSense
        self._tv_wrapper.depth_scale = self._depth_scale

        # Resolve URDF path
        import os
        urdf_path = self.config.urdf_path
        if not os.path.isabs(urdf_path):
            urdf_path = os.path.join(
                os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                urdf_path,
            )
        self._ik_solver = OpenArmIK(urdf_path)

        self._is_connected = True
        logger.info(f"{self} connected (camera FPS={self.config.camera_fps}).")

    def disconnect(self) -> None:
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        self._capture_running = False
        if self._capture_thread is not None:
            self._capture_thread.join(timeout=2.0)

        if self._pipeline is not None:
            self._pipeline.stop()

        if self._tv_wrapper is not None:
            self._tv_wrapper.close()

        self._is_connected = False
        logger.info(f"{self} disconnected.")

    def get_action(self) -> dict[str, float]:
        """Capture frame, run vision pipeline + IK, return joint positions.

        Returns a dict with keys LJ1.pos through LJ8.pos and RJ1.pos through RJ8.pos,
        matching the LeRobot action feature schema.
        """
        if not self.is_connected:
            raise DeviceNotConnectedError(f"{self} is not connected.")

        # Get latest frame
        with self._frame_lock:
            if self._color_frame is None or self._depth_frame is None:
                # No frame yet — return zeros in correct order
                action = {}
                for i in range(8):
                    action[f'RJ{i + 1}.pos'] = 0.0
                    action[f'LJ{i + 1}.pos'] = 0.0
                return action
            color = self._color_frame.copy()
            depth = self._depth_frame.copy()

        # Vision pipeline: wrist poses + gestures
        left_wrist, right_wrist, left_gesture, right_gesture, _img = (
            self._tv_wrapper.get_data(color, depth)
        )

        # IK solve
        sol_q, _sol_tau = self._ik_solver.solve_ik(
            left_wrist, right_wrist
        )

        # Map gestures to gripper states
        self._update_gripper_state(left_gesture, "left")
        self._update_gripper_state(right_gesture, "right")

        # Build action dict
        gripper_open = self.config.gripper_open_val
        gripper_close = self.config.gripper_close_val
        left_grip = gripper_open if self._left_gripper_state == "open" else gripper_close
        right_grip = gripper_open if self._right_gripper_state == "open" else gripper_close

        action = {}
        # Match OpenArmFollower order: RJ first, then LJ
        for i in range(7):
            action[f'RJ{i + 1}.pos'] = float(sol_q[i + 7])
            action[f'LJ{i + 1}.pos'] = float(sol_q[i])
        action['RJ8.pos'] = float(right_grip)
        action['LJ8.pos'] = float(left_grip)

        return action

    def send_feedback(self, feedback: dict[str, float]) -> None:
        # No force feedback for camera teleop
        raise NotImplementedError

    def calibrate(self) -> None:
        raise NotImplementedError(
            'calibrate() not implemented for CameraTeleoperator'
        )

    @property
    def is_calibrated(self) -> bool:
        raise NotImplementedError(
            'is_calibrated not implemented for CameraTeleoperator'
        )

    # ── Internal ─────────────────────────────────────────────────────────

    def _capture_loop(self):
        """Background thread: continuously capture RealSense frames into buffer."""
        while self._capture_running:
            try:
                frames = self._pipeline.wait_for_frames(timeout_ms=1000)
                aligned = self._align.process(frames)
                color_frame = aligned.get_color_frame()
                depth_frame = aligned.get_depth_frame()
                if not color_frame or not depth_frame:
                    continue
                with self._frame_lock:
                    self._color_frame = np.asanyarray(color_frame.get_data())
                    self._depth_frame = np.asanyarray(depth_frame.get_data())
            except Exception:
                time.sleep(0.001)

    def _update_gripper_state(self, gesture: str, hand: str):
        """Gesture debounce → toggle gripper state.

        ``gesture`` is one of "open"/"close"/"start"/"end".
        Only "open" and "close" control the gripper.
        """
        current_time = time.time()
        gs = self._gesture_state[hand]

        if gesture != gs["state"]:
            gs["state"] = gesture
            gs["start_time"] = current_time
            return

        # Gesture unchanged — check debounce timer
        elapsed = current_time - gs["start_time"]
        if elapsed < GESTURE_CONFIRM_TIME:
            return

        gripper_attr = f"_{hand}_gripper_state"
        current_gripper = getattr(self, gripper_attr)

        if gesture == "close" and current_gripper != "close":
            setattr(self, gripper_attr, "close")
            # Reset timer to prevent rapid toggling
            gs["start_time"] = current_time
        elif gesture == "open" and current_gripper != "open":
            setattr(self, gripper_attr, "open")
            gs["start_time"] = current_time
