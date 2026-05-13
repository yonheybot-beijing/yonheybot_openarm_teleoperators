"""Camera-based hand/body tracking and wrist pose estimation using MediaPipe.

Adapted from 部署-代码/teleop/open_television/tv_wrapper_camera.py

Captures body pose + hand landmarks from RGB images, estimates 3D wrist poses
using depth data, and outputs wrist transformation matrices for IK solving.
"""

import math
import time
import numpy as np
import cv2
import mediapipe as mp
import quaternion
import queue
import threading

from .utils import (
    const_left_wrist_vuer_mat,
    const_right_wrist_vuer_mat,
    MEDIAPIPE_POSE_KEYPOINTS,
    mat_update,
    fast_mat_inv,
    parse_keypoint_2d,
    parse_keypoint_3d,
    calculate_hand_rot,
    robust_depth_m,
    center_uv,
    KalmanFilterDepth,
    LowPassFilter,
    rotation_matrix_to_quaternion_stable,
    SmoothRotator,
)


class TeleVisionWrapper:
    """MediaPipe-based body/hand tracker that computes wrist poses from camera.

    Takes RGB + depth frames, runs MediaPipe Pose + Hands in parallel threads,
    estimates 3D wrist positions with Kalman-filtered depth, computes hand
    orientation from keypoints, and outputs 4x4 wrist transformation matrices
    in the robot coordinate frame.
    """

    def __init__(self, img_shape):
        self.im_width, self.im_height = img_shape[0], img_shape[1]

        self.last_left_wrist_rot = np.eye(3)
        self.last_right_wrist_rot = np.eye(3)

        # Depth state
        self.last_head_depth = 0.0
        self.last_left_depth = 0.0
        self.last_right_depth = 0.0
        self.last_left2hand_depth = 0.0
        self.last_right2hand_depth = 0.0

        # Kalman filters for depth smoothing
        self.kalman_head = KalmanFilterDepth(
            process_noise=0.001, measurement_noise=0.05, error_estimate=0.05
        )
        self.kalman_left = KalmanFilterDepth(
            process_noise=0.01, measurement_noise=0.08, error_estimate=0.1,
            acceleration_noise=0.002,
        )
        self.kalman_right = KalmanFilterDepth(
            process_noise=0.01, measurement_noise=0.08, error_estimate=0.1,
            acceleration_noise=0.002,
        )

        self.depth_consistency_threshold = 0.56
        self.is_left_moving = False
        self.is_right_moving = False
        self.movement_threshold = 0.02
        self.last_left_velocity = 0
        self.last_right_velocity = 0

        # MediaPipe models
        self.detector_pose = mp.solutions.pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.detector_hand = mp.solutions.hands.Hands(
            static_image_mode=False,
            max_num_hands=2,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )

        # Visualization helpers
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        self.mp_hands = mp.solutions.hands

        # Detection results
        self.detection_result_pose = None
        self.detection_result_hand = None

        # Filters
        self.filter_2d = LowPassFilter(alpha=0.5)
        self.filter_3d = LowPassFilter(alpha=0.5)

        # Initial hand poses (robot convention, arms raised)
        self.left_hand = np.array([
            [0, -1, 0, 0.14],
            [0, 0, -1, 0.3],
            [1, 0, 0, -0.23],
            [0, 0, 0, 1],
        ])
        self.right_hand = np.array([
            [0, -1, 0, -0.14],
            [0, 0, -1, 0.3],
            [1, 0, 0, -0.23],
            [0, 0, 0, 1],
        ])

        self.left_landmarks = np.zeros((21, 3))
        self.right_landmarks = np.zeros((21, 3))

        # Hand rotation smoothing
        self.valid_orientation_left = rotation_matrix_to_quaternion_stable(
            self.left_hand[:3, :3]
        )
        self.valid_orientation_right = rotation_matrix_to_quaternion_stable(
            self.right_hand[:3, :3]
        )
        self.last_valid_orientation_left = rotation_matrix_to_quaternion_stable(
            self.left_hand[:3, :3]
        )
        self.last_valid_orientation_right = rotation_matrix_to_quaternion_stable(
            self.right_hand[:3, :3]
        )

        self.hand_smoothing_factor = 0.3
        self.left_hand_smoother = SmoothRotator(self.hand_smoothing_factor)
        self.right_hand_smoother = SmoothRotator(self.hand_smoothing_factor)

        self.depth_scale = 0.0010000000474974513

        # Threading for parallel pose+hand detection
        self.pose_result_queue = queue.Queue(maxsize=1)
        self.hand_result_queue = queue.Queue(maxsize=1)
        self.pose_event = threading.Event()
        self.hand_event = threading.Event()

        # Arm straightness detection
        self.straight_threshold = 0.8
        self.is_straight_left = False
        self.is_straight_right = False

        # Gesture state
        self.left_gesture = "open"
        self.right_gesture = "open"

    def _pose_detection_thread(self, frame_rgb):
        result = self.detector_pose.process(frame_rgb)
        try:
            self.pose_result_queue.put(result, block=False)
        except queue.Full:
            self.pose_result_queue.get()
            self.pose_result_queue.put(result)
        self.pose_event.set()

    def _hand_detection_thread(self, frame_rgb):
        result = self.detector_hand.process(frame_rgb)
        try:
            self.hand_result_queue.put(result, block=False)
        except queue.Full:
            self.hand_result_queue.get()
            self.hand_result_queue.put(result)
        self.hand_event.set()

    def get_data(self, color_bgr, depth_image):
        """Process one frame and return wrist poses, gestures, and annotated image.

        Args:
            color_bgr: BGR image (H, W, 3) from RealSense
            depth_image: depth image (H, W) in uint16 from RealSense

        Returns:
            left_wrist:  4x4 pose matrix in robot frame
            right_wrist: 4x4 pose matrix in robot frame
            left_gesture: str, one of "open"/"close"/"start"/"end"
            right_gesture: str
            image_show: annotated BGR image for visualization
        """
        image_show = self._detection_processor(color_bgr, depth_image)

        left_wrist_vuer_mat, left_wrist_flag = mat_update(
            const_left_wrist_vuer_mat, self.left_hand.copy()
        )
        right_wrist_vuer_mat, right_wrist_flag = mat_update(
            const_right_wrist_vuer_mat, self.right_hand.copy()
        )

        # Coordinate transform: OpenXR → Robot
        # Robot convention: x=forward, y=left, z=up
        T_robot_openxr = np.array([
            [0, 0, -1, 0],
            [1, 0, 0, 0],
            [0, -1, 0, 0],
            [0, 0, 0, 1],
        ])

        left_wrist_mat = (
            T_robot_openxr @ left_wrist_vuer_mat @ fast_mat_inv(T_robot_openxr)
        )
        right_wrist_mat = (
            T_robot_openxr @ right_wrist_vuer_mat @ fast_mat_inv(T_robot_openxr)
        )

        # Transform to OpenArm wrist convention
        T_to_openarm_left_wrist = np.array([
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1],
        ])
        T_to_openarm_right_wrist = np.array([
            [0, -1, 0, 0],
            [0, 0, -1, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1],
        ])

        unitree_left_wrist = left_wrist_mat @ T_to_openarm_left_wrist
        unitree_right_wrist = right_wrist_mat @ T_to_openarm_right_wrist

        # Rotational correction
        T_rotate_left = np.array([
            [0, 1, 0, 0],
            [-1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])
        T_rotate_right = np.array([
            [0, 1, 0, 0],
            [-1, 0, 0, 0],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ])

        unitree_left_wrist = unitree_left_wrist @ fast_mat_inv(T_rotate_left)
        unitree_right_wrist = unitree_right_wrist @ fast_mat_inv(T_rotate_right)

        if left_wrist_flag and right_wrist_flag:
            unitree_left_hand = self.left_landmarks.copy()
            unitree_right_hand = self.right_landmarks.copy()
            if (
                not np.array_equal(unitree_left_hand, np.zeros((21, 3)))
                and not np.array_equal(unitree_right_hand, np.zeros((21, 3)))
            ):
                self.left_gesture = self._recognize_gesture(unitree_left_hand)
                self.right_gesture = self._recognize_gesture(unitree_right_hand)
            else:
                self.left_gesture = "open"
                self.right_gesture = "open"

            # Translate from HEAD to WAIST origin for IK
            unitree_left_wrist[2, 3] += 0.72
            unitree_right_wrist[2, 3] += 0.72

            # Clamp x translation
            if unitree_left_wrist[0, 3] > 0.48:
                unitree_left_wrist[0, 3] = 0.48
            if unitree_right_wrist[0, 3] > 0.48:
                unitree_right_wrist[0, 3] = 0.48
            if unitree_left_wrist[0, 3] < 0:
                unitree_left_wrist[0, 3] = 0
            if unitree_right_wrist[0, 3] < 0:
                unitree_right_wrist[0, 3] = 0

            # Straight-arm special handling
            if self.is_straight_left:
                left_loc = unitree_left_wrist[:, 3]
                is_valid = (
                    left_loc[0] > 0 and left_loc[2] < 0.15
                    and left_loc[1] > 0.21 and left_loc[1] < 0.3
                    and left_loc[2] > 0.0 and left_loc[2] < 0.2
                )
                if is_valid:
                    unitree_left_wrist[:3, :3] = np.array([
                        [1., 0., 0.],
                        [0., -1., 0.],
                        [0., 0., -1.],
                    ])

            if self.is_straight_right:
                right_loc = unitree_right_wrist[:, 3]
                is_valid = (
                    right_loc[0] < 0 and right_loc[2] < 0.15
                    and right_loc[1] > -0.3 and right_loc[1] < -0.21
                    and right_loc[2] > 0.0 and right_loc[2] < 0.2
                )
                if is_valid:
                    unitree_right_wrist[:3, :3] = np.array([
                        [1., 0., 0.],
                        [0., -1., 0.],
                        [0., 0., -1.],
                    ])

            return (
                unitree_left_wrist, unitree_right_wrist,
                self.left_gesture, self.right_gesture,
                image_show,
            )
        else:
            # Fallback: default wrist poses
            self.left_gesture = "open"
            self.right_gesture = "open"
            unitree_left_wrist = np.array([
                [1., 0., 0., 0.],
                [0., -1., 0., 0.14],
                [0., 0., -1., 0.14],
                [0., 0., 0., 1.],
            ])
            unitree_right_wrist = np.array([
                [1., 0., 0., 0.],
                [0., -1., 0., -0.14],
                [0., 0., -1., 0.14],
                [0., 0., 0., 1.],
            ])
            return (
                unitree_left_wrist, unitree_right_wrist,
                self.left_gesture, self.right_gesture,
                image_show,
            )

    def _detection_processor(self, color_bgr, depth):
        """Run MediaPipe pipeline on a frame."""
        image_show = color_bgr.copy()
        frame_rgb = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2RGB)

        # Parallel pose + hand detection
        self.pose_event.clear()
        self.hand_event.clear()
        pose_thread = threading.Thread(
            target=self._pose_detection_thread, args=(frame_rgb.copy(),)
        )
        hand_thread = threading.Thread(
            target=self._hand_detection_thread, args=(frame_rgb.copy(),)
        )
        pose_thread.start()
        hand_thread.start()
        self.pose_event.wait(timeout=0.1)
        self.hand_event.wait(timeout=0.1)

        self.detection_result_pose = (
            self.pose_result_queue.get()
            if not self.pose_result_queue.empty() else None
        )
        self.detection_result_hand = (
            self.hand_result_queue.get()
            if not self.hand_result_queue.empty() else None
        )

        # Parse body keypoints
        keypoint_2d_body, keypoint_2d_body_array, keypoint_3d_body, \
            keypoint_3d_body_array, visib = self._body_track()

        # Parse hand keypoints
        (
            keypoint_2d_left_array, keypoint_2d_right_array,
            keypoint_3d_left_array, keypoint_3d_right_array,
            keypoint_2d_left, keypoint_2d_right,
        ) = self._hand_track()

        if keypoint_3d_body_array is not None:
            # Filter keypoints
            keypoint_2d_body_array = self.filter_2d.next(keypoint_2d_body_array)
            keypoint_3d_body_array = self.filter_3d.next(keypoint_3d_body_array)

            self.is_straight_left = self._is_arm_straight(
                keypoint_3d_body_array, "left"
            )
            self.is_straight_right = self._is_arm_straight(
                keypoint_3d_body_array, "right"
            )

            # Compute depth
            head_depth_m, left_depth_m, right_depth_m = (
                self._cal_left_right_head_depth(
                    keypoint_2d_body_array, visib, depth
                )
            )

            # Compute relative displacement (head → wrist)
            NOSE_IDX = MEDIAPIPE_POSE_KEYPOINTS.index('nose')
            LW_IDX = MEDIAPIPE_POSE_KEYPOINTS.index('left_wrist')
            RW_IDX = MEDIAPIPE_POSE_KEYPOINTS.index('right_wrist')

            left_loc = keypoint_3d_body_array[LW_IDX].copy()
            right_loc = keypoint_3d_body_array[RW_IDX].copy()
            head_loc = keypoint_3d_body_array[NOSE_IDX].copy()
            left_loc[-1] = left_depth_m
            right_loc[-1] = right_depth_m
            head_loc[-1] = head_depth_m
            left2head = np.round(left_loc - head_loc, 2)
            right2head = np.round(right_loc - head_loc, 2)

            self.last_left2hand_depth = left2head[-1]
            self.last_right2hand_depth = right2head[-1]

            # Compute hand rotations
            left_wrist_rot = (
                calculate_hand_rot(keypoint_3d_left_array)
                if keypoint_3d_left_array is not None
                else self.last_left_wrist_rot
            )
            right_wrist_rot = (
                calculate_hand_rot(keypoint_3d_right_array)
                if keypoint_3d_right_array is not None
                else self.last_right_wrist_rot
            )

            # Smooth rotations
            self.valid_orientation_left = rotation_matrix_to_quaternion_stable(
                left_wrist_rot
            )
            self.valid_orientation_right = rotation_matrix_to_quaternion_stable(
                right_wrist_rot
            )

            smoothed_left = self.left_hand_smoother.smooth_rotation(
                self.valid_orientation_left
            )
            smoothed_right = self.right_hand_smoother.smooth_rotation(
                self.valid_orientation_right
            )
            left_wrist_rot = quaternion.as_rotation_matrix(smoothed_left)
            right_wrist_rot = quaternion.as_rotation_matrix(smoothed_right)

            self.last_left_wrist_rot = left_wrist_rot
            self.last_right_wrist_rot = right_wrist_rot

            # Build transform matrices
            left_hand_matrix = np.eye(4)
            left_hand_matrix[:3, :3] = left_wrist_rot
            left_hand_matrix[:3, 3] = left2head
            self.left_hand = left_hand_matrix

            right_hand_matrix = np.eye(4)
            right_hand_matrix[:3, :3] = right_wrist_rot
            right_hand_matrix[:3, 3] = right2head
            self.right_hand = right_hand_matrix

            # Store landmarks
            if keypoint_3d_left_array is not None:
                self.left_landmarks = keypoint_3d_left_array
            if keypoint_3d_right_array is not None:
                self.right_landmarks = keypoint_3d_right_array

            # Draw annotations
            image_show = self._draw_pose_on_image(
                image_show, keypoint_2d_body
            )
            image_show = self._draw_skeleton_on_image(
                image_show, keypoint_2d_left, keypoint_2d_right
            )
            self._draw_coordinate_system(
                image_show, keypoint_2d_left_array, left_wrist_rot
            )
            self._draw_coordinate_system(
                image_show, keypoint_2d_right_array, right_wrist_rot
            )

        return image_show

    def _body_track(self):
        if (
            self.detection_result_pose is None
            or not self.detection_result_pose.pose_landmarks
        ):
            return None, None, None, None, None

        keypoint_2d_body = self.detection_result_pose.pose_landmarks.landmark
        keypoint_2d_body_array = np.array([
            [lm.x * self.im_width, lm.y * self.im_height]
            for lm in keypoint_2d_body
        ])
        keypoint_3d_body = (
            self.detection_result_pose.pose_world_landmarks.landmark
        )
        keypoint_3d_body_array = np.array([
            [lm.x, lm.y, lm.z] for lm in keypoint_3d_body
        ])
        visib = np.array([
            lm.visibility > 0.2
            for lm in self.detection_result_pose.pose_landmarks.landmark
        ])

        return (
            keypoint_2d_body, keypoint_2d_body_array,
            keypoint_3d_body, keypoint_3d_body_array, visib,
        )

    def _hand_track(self):
        """Parse hand landmarks from MediaPipe results.

        Note: MediaPipe's handedness labels are swapped vs. camera perspective.
        'Right' → operator's right hand (appears on left side of image).
        """
        (
            keypoint_2d_left_array, keypoint_2d_right_array,
            keypoint_3d_left_array, keypoint_3d_right_array,
            keypoint_2d_left, keypoint_2d_right,
        ) = (None,) * 6

        if (
            self.detection_result_hand is None
            or not self.detection_result_hand.multi_hand_landmarks
        ):
            return (
                keypoint_2d_left_array, keypoint_2d_right_array,
                keypoint_3d_left_array, keypoint_3d_right_array,
                keypoint_2d_left, keypoint_2d_right,
            )

        for i in range(len(self.detection_result_hand.multi_hand_landmarks)):
            label = (
                self.detection_result_hand.multi_handedness[i]
                .ListFields()[0][1][0].label
            )
            if label == 'Right':
                keypoint_3d_left = (
                    self.detection_result_hand.multi_hand_world_landmarks[i]
                )
                keypoint_2d_left = (
                    self.detection_result_hand.multi_hand_landmarks[i]
                )
                keypoint_2d_left_array = parse_keypoint_2d(
                    keypoint_2d_left, (self.im_height, self.im_width)
                )
                keypoint_3d_left_array = parse_keypoint_3d(keypoint_3d_left)
            else:
                keypoint_3d_right = (
                    self.detection_result_hand.multi_hand_world_landmarks[i]
                )
                keypoint_2d_right = (
                    self.detection_result_hand.multi_hand_landmarks[i]
                )
                keypoint_2d_right_array = parse_keypoint_2d(
                    keypoint_2d_right, (self.im_height, self.im_width)
                )
                keypoint_3d_right_array = parse_keypoint_3d(keypoint_3d_right)

        return (
            keypoint_2d_left_array, keypoint_2d_right_array,
            keypoint_3d_left_array, keypoint_3d_right_array,
            keypoint_2d_left, keypoint_2d_right,
        )

    def _cal_left_right_head_depth(self, keypoint_2d_body_array, visib, depth):
        HEAD_IDXS = [0, 9, 10]
        LEFT_HAND_IDXS = [15, 17, 19, 21]
        RIGHT_HAND_IDXS = [16, 18, 20, 22]

        head_patch = 15
        hand_patch = 12

        current_time = time.time()

        head_uv = center_uv(keypoint_2d_body_array, visib, HEAD_IDXS)
        head_depth_m = (
            robust_depth_m(
                depth, self.depth_scale, *head_uv, patch=head_patch
            )
            if head_uv is not None else None
        )

        left_uv = center_uv(keypoint_2d_body_array, visib, LEFT_HAND_IDXS)
        left_depth_m = (
            robust_depth_m(
                depth, self.depth_scale, *left_uv, patch=hand_patch
            )
            if left_uv is not None else None
        )

        right_uv = center_uv(keypoint_2d_body_array, visib, RIGHT_HAND_IDXS)
        right_depth_m = (
            robust_depth_m(
                depth, self.depth_scale, *right_uv, patch=hand_patch
            )
            if right_uv is not None else None
        )

        # Dynamic filter parameter adjustment
        if hasattr(self.kalman_left, 'v') and hasattr(self.kalman_right, 'v'):
            self.is_left_moving = abs(self.kalman_left.v) > self.movement_threshold
            self.is_right_moving = abs(self.kalman_right.v) > self.movement_threshold
            self.last_left_velocity = abs(self.kalman_left.v)
            self.last_right_velocity = abs(self.kalman_right.v)

        self.kalman_left.R = 0.05 if self.is_left_moving else 0.08
        self.kalman_right.R = 0.05 if self.is_right_moving else 0.08

        self.last_head_depth = self.kalman_head.update(head_depth_m, current_time)
        self.last_left_depth = self.kalman_left.update(left_depth_m, current_time)
        self.last_right_depth = self.kalman_right.update(right_depth_m, current_time)

        # Depth consistency with head
        if self.last_head_depth > 0:
            head_range_min = max(0.2, self.last_head_depth - 0.6)
            head_range_max = self.last_head_depth + 0.6

            if self.last_left_depth > 0:
                if not (head_range_min <= self.last_left_depth <= head_range_max):
                    dist_min = abs(self.last_left_depth - head_range_min)
                    dist_max = abs(self.last_left_depth - head_range_max)
                    ref = head_range_min if dist_min < dist_max else head_range_max
                    if self.is_left_moving and left_depth_m is not None:
                        clamped = max(head_range_min, min(head_range_max, left_depth_m))
                        self.last_left_depth = 0.8 * clamped + 0.2 * self.last_left_depth
                    else:
                        self.last_left_depth = 0.6 * ref + 0.4 * self.last_left_depth

            if self.last_right_depth > 0:
                if not (head_range_min <= self.last_right_depth <= head_range_max):
                    dist_min = abs(self.last_right_depth - head_range_min)
                    dist_max = abs(self.last_right_depth - head_range_max)
                    ref = head_range_min if dist_min < dist_max else head_range_max
                    if self.is_right_moving and right_depth_m is not None:
                        clamped = max(head_range_min, min(head_range_max, right_depth_m))
                        self.last_right_depth = 0.8 * clamped + 0.2 * self.last_right_depth
                    else:
                        self.last_right_depth = 0.6 * ref + 0.4 * self.last_right_depth

        self.last_head_depth = max(0.1, self.last_head_depth)
        self.last_left_depth = max(0.1, self.last_left_depth)
        self.last_right_depth = max(0.1, self.last_right_depth)

        return self.last_head_depth, self.last_left_depth, self.last_right_depth

    def _is_arm_straight(self, keypoints_3d, side="right"):
        if side == "right":
            shoulder_idx = self.mp_pose.PoseLandmark.RIGHT_SHOULDER
            elbow_idx = self.mp_pose.PoseLandmark.RIGHT_ELBOW
            wrist_idx = self.mp_pose.PoseLandmark.RIGHT_WRIST
        elif side == "left":
            shoulder_idx = self.mp_pose.PoseLandmark.LEFT_SHOULDER
            elbow_idx = self.mp_pose.PoseLandmark.LEFT_ELBOW
            wrist_idx = self.mp_pose.PoseLandmark.LEFT_WRIST
        else:
            return False

        shoulder = np.array(keypoints_3d[shoulder_idx])
        elbow = np.array(keypoints_3d[elbow_idx])
        wrist = np.array(keypoints_3d[wrist_idx])

        vec1 = elbow - shoulder
        vec2 = wrist - elbow

        norm1 = np.linalg.norm(vec1)
        norm2 = np.linalg.norm(vec2)
        if norm1 == 0 or norm2 == 0:
            return False

        cos_theta = np.dot(vec1, vec2) / (norm1 * norm2)
        return cos_theta > self.straight_threshold

    def _recognize_gesture(self, landmarks):
        wrist = landmarks[self.mp_hands.HandLandmark.WRIST]

        middle_mcp = landmarks[self.mp_hands.HandLandmark.MIDDLE_FINGER_MCP]
        palm_size = self._calc_distance(wrist, middle_mcp)

        thumb_tip = landmarks[self.mp_hands.HandLandmark.THUMB_TIP]
        index_tip = landmarks[self.mp_hands.HandLandmark.INDEX_FINGER_TIP]
        middle_tip = landmarks[self.mp_hands.HandLandmark.MIDDLE_FINGER_TIP]
        ring_tip = landmarks[self.mp_hands.HandLandmark.RING_FINGER_TIP]
        pinky_tip = landmarks[self.mp_hands.HandLandmark.PINKY_TIP]

        thumb_index_dist = self._calc_distance(thumb_tip, index_tip) / palm_size
        thumb_ring_dist = self._calc_distance(thumb_tip, ring_tip) / palm_size
        thumb_pinky_dist = self._calc_distance(thumb_tip, pinky_tip) / palm_size

        index_mcp = landmarks[self.mp_hands.HandLandmark.INDEX_FINGER_MCP]
        ring_mcp = landmarks[self.mp_hands.HandLandmark.RING_FINGER_MCP]
        pinky_mcp = landmarks[self.mp_hands.HandLandmark.PINKY_MCP]

        index_extended = self._calc_distance(index_tip, wrist) > self._calc_distance(index_mcp, wrist)
        middle_extended = self._calc_distance(middle_tip, wrist) > self._calc_distance(middle_mcp, wrist)
        ring_extended = self._calc_distance(ring_tip, wrist) > self._calc_distance(ring_mcp, wrist)
        pinky_extended = self._calc_distance(pinky_tip, wrist) > self._calc_distance(pinky_mcp, wrist)

        if thumb_index_dist < 0.3 and all([middle_extended, ring_extended, pinky_extended]):
            return "close"
        elif thumb_ring_dist < 0.3 and all([index_extended, middle_extended, pinky_extended]):
            return "end"
        elif thumb_pinky_dist < 0.3 and all([index_extended, middle_extended, ring_extended]):
            return "start"
        else:
            return "open"

    def _calc_distance(self, p1, p2):
        return math.sqrt(
            (p2[0] - p1[0]) ** 2 + (p2[1] - p1[1]) ** 2 + (p2[2] - p1[2]) ** 2
        )

    # ── Drawing helpers ──────────────────────────────────────────────────

    def _draw_coordinate_system(self, image, keypoint_2d, wrist_rot, scale=50):
        if keypoint_2d is None or wrist_rot is None:
            return image
        wrist_x = int(keypoint_2d[0][0])
        wrist_y = int(keypoint_2d[0][1])
        colors = {'x': (0, 0, 255), 'y': (0, 255, 0), 'z': (255, 0, 0)}
        for i, axis in enumerate(['x', 'y', 'z']):
            axis_vector = wrist_rot[:, i]
            ex = int(wrist_x + axis_vector[0] * scale)
            ey = int(wrist_y + axis_vector[1] * scale)
            cv2.line(image, (wrist_x, wrist_y), (ex, ey), colors[axis], 2)
            cv2.putText(
                image, axis, (ex, ey),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, colors[axis], 2,
            )
        return image

    def _draw_pose_on_image(self, image, pose_landmarks):
        if self.detection_result_pose is None:
            return image
        mp.solutions.drawing_utils.draw_landmarks(
            image,
            self.detection_result_pose.pose_landmarks,
            self.mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=self.mp_drawing.DrawingSpec(
                color=(255, 0, 0), thickness=2
            ),
            connection_drawing_spec=self.mp_drawing.DrawingSpec(
                color=(0, 255, 0), thickness=2
            ),
        )
        return image

    def _draw_skeleton_on_image(self, image, keypoint_2d_l, keypoint_2d_r):
        if keypoint_2d_l is not None:
            mp.solutions.drawing_utils.draw_landmarks(
                image,
                keypoint_2d_l,
                mp.solutions.hands.HAND_CONNECTIONS,
                mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
                mp.solutions.drawing_styles.get_default_hand_connections_style(),
            )
        if keypoint_2d_r is not None:
            mp.solutions.drawing_utils.draw_landmarks(
                image,
                keypoint_2d_r,
                mp.solutions.hands.HAND_CONNECTIONS,
                mp.solutions.drawing_styles.get_default_hand_landmarks_style(),
                mp.solutions.drawing_styles.get_default_hand_connections_style(),
            )
        return image

    def close(self):
        """Release MediaPipe resources."""
        self.detector_pose.close()
        self.detector_hand.close()
