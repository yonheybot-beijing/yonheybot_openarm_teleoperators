"""Record episodes using camera-based teleoperation for smolVLA data collection.

Usage:
    python record_camera_teleop.py

Uses RealSense camera + MediaPipe body tracking + CasADi IK instead of a
physical leader arm. Data is saved in standard LeRobot format ready for
smolVLA training.
"""

from dotenv import load_dotenv
load_dotenv()

from huggingface_hub import login
import os
import shutil
import time

hf_token = os.environ.get("HF_TOKEN")
shutil.rmtree('/home/csl/.cache/huggingface/lerobot', ignore_errors=True)

if hf_token:
    login(token=hf_token)
    print("Logged in successfully!")
else:
    print("HF_TOKEN environment variable not set. Cannot log in.")

from lerobot.cameras.opencv.configuration_opencv import OpenCVCameraConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import hw_to_dataset_features
from lerobot.processor import make_default_processors
from lerobot.scripts.lerobot_record import record_loop
from lerobot.utils.control_utils import init_keyboard_listener
from lerobot.utils.utils import log_say
from lerobot.utils.visualization_utils import init_rerun

from teleoperators.camera_leader import CameraTeleoperator, CameraTeleoperatorConfig
from robots.openarm_follower import OpenArmFollowerConfig, OpenArmFollower

# ── Configuration ────────────────────────────────────────────────────────────
NUM_EPISODES = 3
FPS = 30
EPISODE_TIME_SEC = 10
RESET_TIME_SEC = 2
TASK_DESCRIPTION = "My task description"

# URDF path for IK solving (relative to lerobot_openarm dir)
import pathlib
_MODEL_DIR = pathlib.Path(__file__).parent / "model"
_URDF_PATH = str(_MODEL_DIR / "openarm_description.urdf")

# ── Camera config for recording observations ─────────────────────────────────
# Uses a separate OpenCV camera for LeRobot observation recording.
# Adjust index_or_path to match your setup.
camera_config = {
    "right_camera": OpenCVCameraConfig(
        index_or_path=4, width=640, height=480, fps=FPS
    )
}

# ── Robot (follower arm via CAN bus) ─────────────────────────────────────────
robot_config = OpenArmFollowerConfig(
    right_port='can2',
    left_port='can3',
    enable_fd=True,
    model_path=str(_MODEL_DIR / "openarm_description.urdf"),
    cameras=camera_config,  # type: ignore
)

# ── Camera teleoperator (vision-based, no physical leader arm) ───────────────
teleop_config = CameraTeleoperatorConfig(
    camera_width=640,
    camera_height=480,
    camera_fps=FPS,
    urdf_path=_URDF_PATH,
)

# ── Initialize ───────────────────────────────────────────────────────────────
robot = OpenArmFollower(robot_config)
teleop = CameraTeleoperator(teleop_config)

robot.connect()
teleop.connect()

time.sleep(1.0)

# ── Dataset setup ────────────────────────────────────────────────────────────
action_features = hw_to_dataset_features(robot.action_features, "action")  # type: ignore
obs_features = hw_to_dataset_features(robot.observation_features, "observation")
dataset_features = {**action_features, **obs_features}

dataset = LeRobotDataset.create(
    repo_id="trash/trash",
    fps=FPS,
    features=dataset_features,
    robot_type=robot.name,
    use_videos=True,
    image_writer_threads=4,
    video_backend='torchcodec',
)

_, events = init_keyboard_listener()
init_rerun(session_name="recording_camera_teleop")

teleop_action_processor, robot_action_processor, robot_observation_processor = \
    make_default_processors()

# ── Record episodes ──────────────────────────────────────────────────────────
episode_idx = 0
while episode_idx < NUM_EPISODES and not events["stop_recording"]:
    log_say(f"Recording episode {episode_idx + 1} of {NUM_EPISODES}")

    record_loop(
        robot=robot,
        events=events,
        fps=FPS,
        teleop_action_processor=teleop_action_processor,
        robot_action_processor=robot_action_processor,
        robot_observation_processor=robot_observation_processor,
        teleop=teleop,
        dataset=dataset,
        control_time_s=EPISODE_TIME_SEC,
        single_task=TASK_DESCRIPTION,
        display_data=True,
    )

    if not events["stop_recording"] and (
        episode_idx < NUM_EPISODES - 1 or events["rerecord_episode"]
    ):
        log_say("Reset the environment")
        record_loop(
            robot=robot,
            events=events,
            fps=FPS,
            teleop_action_processor=teleop_action_processor,
            robot_action_processor=robot_action_processor,
            robot_observation_processor=robot_observation_processor,
            teleop=teleop,
            control_time_s=RESET_TIME_SEC,
            single_task=TASK_DESCRIPTION,
            display_data=True,
        )

    dataset.save_episode()
    episode_idx += 1

# ── Cleanup ──────────────────────────────────────────────────────────────────
log_say("Stop recording")
dataset.meta._flush_metadata_buffer()
robot.disconnect()
teleop.disconnect()
dataset.push_to_hub()
