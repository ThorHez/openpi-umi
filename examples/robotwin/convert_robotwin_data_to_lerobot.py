"""Convert RoboTwin XPolicyLab HDF5 episodes to a local LeRobot dataset.

The converter preserves RoboTwin's 14-D joint-space state/action convention and
stores current-frame end-effector poses as separate observation features.  The
EEF features are intentionally not concatenated into ``observation.state`` or
``action``: policy BC remains joint-space, while auxiliary consumers such as DTW
pairing can read EEF trajectories directly.  Images are decoded with XPolicyLab's
shared decoder so both legacy and marker-based RGB JPEG buffers are handled.
"""

import argparse
import contextlib
import json
from pathlib import Path
import shutil
import sys

import h5py
from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME
from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
import numpy as np

CAMERA_MAP = {
    "cam_head": "cam_high",
    "cam_left_wrist": "cam_left_wrist",
    "cam_right_wrist": "cam_right_wrist",
}
MOTORS = [
    *[f"left_joint_{index}" for index in range(6)],
    "left_gripper",
    *[f"right_joint_{index}" for index in range(6)],
    "right_gripper",
]
EEF_POSE_NAMES = ["x", "y", "z", "qw", "qx", "qy", "qz"]


def _episode_number(path: Path) -> int:
    return int(path.stem.rsplit("_", 1)[-1])


def _decode_instruction(dataset: h5py.Dataset | None, fallback: str) -> str:
    if dataset is None:
        return fallback
    value = dataset[()]
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    with contextlib.suppress(TypeError, json.JSONDecodeError):
        value = json.loads(value)
    if isinstance(value, list | tuple):
        return str(value[0]) if value else fallback
    return str(value) if value else fallback


def _concat_joint_values(group: h5py.Group) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(group["left_arm_joint_states"], dtype=np.float32),
            np.asarray(group["left_ee_joint_states"], dtype=np.float32).reshape(-1, 1),
            np.asarray(group["right_arm_joint_states"], dtype=np.float32),
            np.asarray(group["right_ee_joint_states"], dtype=np.float32).reshape(-1, 1),
        ],
        axis=1,
    )


def _load_episode(path: Path, decode_image_bit, fallback_task: str):
    with h5py.File(path, "r") as episode:
        state = _concat_joint_values(episode["state"])
        action = _concat_joint_values(episode["action"])
        if state.shape != action.shape or state.shape[1] != 14:
            raise ValueError(f"Invalid state/action shapes in {path}: {state.shape}, {action.shape}")

        left_eef_pose = np.asarray(episode["state/left_ee_poses"], dtype=np.float32)
        right_eef_pose = np.asarray(episode["state/right_ee_poses"], dtype=np.float32)
        if left_eef_pose.shape != (len(state), 7) or right_eef_pose.shape != (
            len(state),
            7,
        ):
            raise ValueError(
                f"Invalid EEF pose shapes in {path}: "
                f"left={left_eef_pose.shape}, right={right_eef_pose.shape}, "
                f"frames={len(state)}"
            )

        # Gripper observations are already present in the 14-D joint state, but
        # keep explicit 1-D fields beside each EEF pose so DTW feature extraction
        # does not need to know the joint-state layout.
        left_gripper = np.asarray(episode["state/left_ee_joint_states"], dtype=np.float32).reshape(-1, 1)
        right_gripper = np.asarray(episode["state/right_ee_joint_states"], dtype=np.float32).reshape(-1, 1)

        images = {}
        for source_name, target_name in CAMERA_MAP.items():
            if source_name not in episode["vision"]:
                raise KeyError(f"Missing vision/{source_name} in {path}")
            images[target_name] = np.asarray(
                decode_image_bit(episode[f"vision/{source_name}/colors"][()]),
                dtype=np.uint8,
            )

        frame_count = state.shape[0]
        for camera_name, frames in images.items():
            if frames.ndim != 4 or frames.shape[-1] != 3:
                raise ValueError(f"Invalid {camera_name} shape in {path}: {frames.shape}")
            if len(frames) != frame_count:
                raise ValueError(f"Frame mismatch in {path}: state={frame_count}, {camera_name}={len(frames)}")

        frequency = int(np.asarray(episode["additional_info/frequency"]).item())
        task = _decode_instruction(episode.get("instructions"), fallback_task)
    return (
        state,
        action,
        left_eef_pose,
        right_eef_pose,
        left_gripper,
        right_gripper,
        images,
        frequency,
        task,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/robotwin_stamp_seal_all_fixed")
    parser.add_argument("--robotwin-root", type=Path, required=True)
    parser.add_argument("--fallback-task", default="stamp the seal on the colored mat")
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--mode", choices=["video", "image"], default="video")
    args = parser.parse_args()

    robotwin_root = args.robotwin_root.resolve()
    if str(robotwin_root) not in sys.path:
        sys.path.insert(0, str(robotwin_root))
    from XPolicyLab.utils.process_data import decode_image_bit

    episode_files = sorted(args.raw_dir.glob("episode_*.hdf5"), key=_episode_number)
    if args.max_episodes is not None:
        episode_files = episode_files[: args.max_episodes]
    if not episode_files:
        raise FileNotFoundError(f"No episode_*.hdf5 files found in {args.raw_dir}")

    first = _load_episode(episode_files[0], decode_image_bit, args.fallback_task)
    _, _, _, _, _, _, first_images, fps, _ = first
    height, width = first_images["cam_high"].shape[1:3]

    output_root = HF_LEROBOT_HOME / args.repo_id
    if output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"Dataset already exists: {output_root}; pass --overwrite")
        shutil.rmtree(output_root)

    features = {
        "observation.state": {
            "dtype": "float32",
            "shape": (14,),
            "names": [MOTORS],
        },
        "action": {
            "dtype": "float32",
            "shape": (14,),
            "names": [MOTORS],
        },
        "observation.left_eef_pose": {
            "dtype": "float32",
            "shape": (7,),
            "names": [EEF_POSE_NAMES],
        },
        "observation.right_eef_pose": {
            "dtype": "float32",
            "shape": (7,),
            "names": [EEF_POSE_NAMES],
        },
        "observation.left_gripper": {
            "dtype": "float32",
            "shape": (1,),
            "names": [["opening_ratio"]],
        },
        "observation.right_gripper": {
            "dtype": "float32",
            "shape": (1,),
            "names": [["opening_ratio"]],
        },
    }
    for camera_name in CAMERA_MAP.values():
        features[f"observation.images.{camera_name}"] = {
            "dtype": args.mode,
            "shape": (3, height, width),
            "names": ["channels", "height", "width"],
        }

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=fps,
        robot_type="aloha",
        features=features,
        use_videos=args.mode == "video",
        tolerance_s=0.0001,
        image_writer_processes=0,
        image_writer_threads=4,
    )

    for episode_index, episode_path in enumerate(episode_files):
        if episode_index == 0:
            (
                state,
                action,
                left_eef_pose,
                right_eef_pose,
                left_gripper,
                right_gripper,
                images,
                episode_fps,
                task,
            ) = first
        else:
            (
                state,
                action,
                left_eef_pose,
                right_eef_pose,
                left_gripper,
                right_gripper,
                images,
                episode_fps,
                task,
            ) = _load_episode(episode_path, decode_image_bit, args.fallback_task)
        if episode_fps != fps:
            raise ValueError(f"FPS mismatch in {episode_path}: {episode_fps} != {fps}")
        for frame_index in range(len(state)):
            frame = {
                "observation.state": state[frame_index],
                "action": action[frame_index],
                "observation.left_eef_pose": left_eef_pose[frame_index],
                "observation.right_eef_pose": right_eef_pose[frame_index],
                "observation.left_gripper": left_gripper[frame_index],
                "observation.right_gripper": right_gripper[frame_index],
                "task": task,
            }
            for camera_name, frames in images.items():
                frame[f"observation.images.{camera_name}"] = frames[frame_index]
            dataset.add_frame(frame)
        dataset.save_episode()
        print(f"[{episode_index + 1}/{len(episode_files)}] {episode_path.name}: {len(state)} frames")

    if hasattr(dataset, "consolidate"):
        dataset.consolidate()
    print(f"Converted {len(episode_files)} episodes to {output_root}")


if __name__ == "__main__":
    main()
