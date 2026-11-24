import dataclasses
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


def test_stage_progress_config_defaults_to_one_group_and_retains_explicit_stages():
    from openpi.models.pi0_stage_progress import Pi0StageProgressConfig

    assert Pi0StageProgressConfig().stage_count == 1
    assert Pi0StageProgressConfig(stage_count=2).stage_count == 2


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


@pytest.mark.parametrize("stage,stage_count", [("stage_annotation", 1), ("stage_annotation", 2), ("stage_progress", 1)])
def test_global_annotation_ignores_legacy_progress_mapping_but_supervised_stages_require_it(
        tmp_path, monkeypatch, stage, stage_count):
    data_loader = stage_progress.data_loader
    raw_dataset = SimpleNamespace(hf_dataset=datasets.Dataset.from_dict({
        "index": [10, 20], "episode_index": [0, 0], "frame_index": [0, 1], "task_index": [0, 0],
    }))
    created = []

    @dataclasses.dataclass(frozen=True)
    class Factory:
        composition: dict
        training_stage: str = "stage_progress"

        def create(self, *_):
            created.append(self)
            repack = stage_progress.composed_processing.LeRobotComposedRepack(self.composition, ())
            return SimpleNamespace(repo_id=str(tmp_path), rlds_data_dir=None,
                                   repack_transforms=transforms.Group(inputs=(repack,)))

    factory = Factory({"aux_keys": ["stage_progress_gt"], "stage_progress_key": "annotation.progress"})
    config = SimpleNamespace(data=factory, assets_dirs=tmp_path, recap_training_stage=stage,
                             model=SimpleNamespace(stage_count=stage_count, action_horizon=1, image_keys=(), depth_keys=()))
    monkeypatch.setattr(data_loader, "create_torch_dataset", lambda *_: raw_dataset)
    monkeypatch.setattr(data_loader, "_apply_global_normalization", lambda data, _: data)
    monkeypatch.setattr(data_loader, "transform_dataset", lambda dataset, *_args, **_kwargs: dataset)
    if stage == "stage_annotation" and stage_count == 1:
        source = stage_progress.StageProgressSource(config, skip_norm_stats=True)
        assert source.progress is None
        assert source.episodes[0].tolist() == [0, 1]
        assert created[0].training_stage == "stage_annotation"
        assert created[0].composition == {"aux_keys": []}
        assert config.data is factory and factory.composition["stage_progress_key"] == "annotation.progress"
    else:
        with pytest.raises(ValueError, match="缺少物理列.*annotation.progress"):
            stage_progress.StageProgressSource(config, skip_norm_stats=True)
