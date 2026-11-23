from pathlib import Path
from types import SimpleNamespace

import datasets
import numpy as np
import pytest
import torch

from lerobot.common.datasets import lerobot_dataset
from lerobot.common.datasets.utils import hf_transform_to_torch
from openpi import transforms
from openpi.training import stage_progress


@pytest.mark.parametrize("video_history", [False, True])
def test_annotation_observations_preserve_single_row_transforms(tmp_path, monkeypatch, video_history):
    data_loader = stage_progress.data_loader
    raw_dataset = object.__new__(lerobot_dataset.LeRobotDataset)
    raw_dataset.root = tmp_path
    raw_dataset.tolerance_s = 1e-4
    raw_dataset.video_backend = "pyav"
    raw_dataset.image_transforms = None
    raw_dataset.delta_indices = {"action": [0, 1]}
    if video_history:
        raw_dataset.delta_indices["front"] = [-1, 0]
    raw_dataset.episode_data_index = {"from": torch.tensor([0, 5]), "to": torch.tensor([5, 8])}
    cameras = ("front", "wrist")
    tasks = {0: "fold", 1: "flatten"}
    raw_dataset.meta = SimpleNamespace(
        video_keys=cameras,
        tasks=tasks,
        get_video_file_path=lambda episode, key: Path(key) / f"{episode}.mp4",
    )
    raw_dataset.hf_dataset = datasets.Dataset.from_dict({
        "index": list(range(30, 38)),
        "episode_index": [0] * 5 + [1] * 3,
        "frame_index": [0, 1, 2, 3, 4, 0, 1, 2],
        "task_index": [0] * 5 + [1] * 3,
        "timestamp": [0.0, 0.1, 0.2, 0.3, 0.4, 0.0, 0.1, 0.2],
        "stage_progress_gt": [0.0, 0.2, 0.5, 0.6, 1.0, 0.0, 0.7, 1.0],
        "action": [[row, row + 100] for row in range(8)],
    })
    raw_dataset.hf_dataset.set_transform(hf_transform_to_torch)

    decode_calls = []

    def decode(path, timestamps, tolerance, backend):
        assert tolerance == 1e-4 and backend == "pyav"
        episode = int(path.stem)
        camera = cameras.index(path.parent.name)
        decode_calls.append((episode, path.parent.name, tuple(round(ts, 1) for ts in timestamps)))
        frames = [torch.full((3, 2, 2), ts + episode + 2 * camera) for ts in timestamps]
        return torch.stack(frames)

    def transform(sample):
        assert sample["task"] == sample["prompt"]
        return {
            "image": {key: np.asarray(sample[key]) for key in cameras},
            "image_mask": {key: True for key in cameras},
            "state": np.concatenate([sample["action"].numpy().reshape(-1), sample["action_is_pad"].numpy()]),
            "tokenized_prompt": np.array(list(map(ord, sample["prompt"]))),
            "tokenized_prompt_mask": np.ones(len(sample["prompt"]), dtype=bool),
        }

    monkeypatch.setattr(lerobot_dataset, "decode_video_frames", decode)
    wrapped = data_loader.TransformedDataset(raw_dataset, [transforms.PromptFromLeRobotTask(tasks)])
    monkeypatch.setattr(data_loader, "create_torch_dataset", lambda *_: wrapped)
    monkeypatch.setattr(data_loader, "_apply_global_normalization", lambda data, _config: data)
    monkeypatch.setattr(data_loader, "transform_dataset",
                        lambda dataset, *_args, **_kwargs: data_loader.TransformedDataset(dataset, [transform]))
    monkeypatch.setattr(stage_progress, "_ANNOTATION_VIDEO_BATCH_SIZE", 2)
    data = SimpleNamespace(repo_id=str(tmp_path), rlds_data_dir=None, repack_transforms=SimpleNamespace(inputs=()))
    config = SimpleNamespace(
        data=SimpleNamespace(create=lambda *_: data),
        assets_dirs=tmp_path,
        model=SimpleNamespace(action_horizon=2, image_keys=cameras, depth_keys=()),
    )
    source = stage_progress.StageProgressSource(config, skip_norm_stats=True)
    rows = [0, 2, 3, 4, 5, 6, 7, 2]
    expected = {row: source.observation(row) for row in dict.fromkeys(rows)}
    single_row_decodes = decode_calls[:]
    decode_calls.clear()

    np.testing.assert_equal(source.observations(rows), expected)
    if video_history:
        assert decode_calls == single_row_decodes
    else:
        expected_groups = [(0, (0.0,)), (0, (0.2, 0.3)), (0, (0.4,)), (1, (0.0, 0.1)), (1, (0.2,))]
        assert decode_calls == [(episode, camera, timestamps)
                                for episode, timestamps in expected_groups for camera in cameras]
