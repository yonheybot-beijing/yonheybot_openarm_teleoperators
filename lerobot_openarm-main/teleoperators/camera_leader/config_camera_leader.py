"""Configuration for CameraTeleoperator."""

from dataclasses import dataclass, field

from lerobot.teleoperators.config import TeleoperatorConfig


@TeleoperatorConfig.register_subclass("camera_leader")
@dataclass
class CameraTeleoperatorConfig(TeleoperatorConfig):
    """Configuration for vision-based teleoperation via RealSense camera.

    The camera captures RGB+D, MediaPipe tracks body/hand keypoints,
    and CasADi IK solves for joint angles — no physical leader arm needed.

    Attributes:
        camera_width: RGB frame width.
        camera_height: RGB frame height.
        camera_fps: RealSense capture FPS.
        urdf_path: Path to the bimanual OpenArm URDF for IK solving.
            Defaults to the model included with lerobot_openarm.
        gripper_open_val: Motor position value for open grippers.
        gripper_close_val: Motor position value for closed grippers.
    """

    camera_width: int = 640
    camera_height: int = 480
    camera_fps: int = 30

    urdf_path: str = "model/openarm_description.urdf"

    gripper_open_val: float = 50.0
    gripper_close_val: float = 0.0
