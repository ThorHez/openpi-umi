import json
from pathlib import Path
import runpy
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from openpi import training
from openpi.training import stage_progress_annotation


@pytest.fixture
def annotation(tmp_path, monkeypatch):
    checkpoint = tmp_path / "model"
    checkpoint.mkdir()
    (checkpoint / "model.safetensors").touch()
    (checkpoint / "recap_checkpoint.json").write_text(
        json.dumps({"schema_version": 1, "backend": "pytorch", "stage": "stage_progress", "step": 42})
    )
    root = tmp_path / "source"
    (root / "data").mkdir(parents=True)
    (root / "meta").mkdir()
    (root / "meta/info.json").write_text('{"features": {}}')
    indices = np.array([80, 20, 40, 90, 60, 10, 50, 70])
    progress = np.array([1.0, 0.45, 0.3, 0.5, 0.75, 0.0, 0.0, 1.0], dtype=np.float32)
    values = torch.tensor([0.9, 0.25, 0.08, 0.3, 0.6, 0.0, 0.0, 0.19])
    episodes = (np.array([6, 1, 4, 0]), np.array([5, 2, 7]), np.array([3]))
    source = SimpleNamespace(root=root, indices=indices, progress=progress, episodes=episodes,
                             observation=lambda row: values[row])
    parquet = Path("data/episodes.parquet")
    order = np.concatenate(episodes)
    pq.write_table(pa.table({"index": indices[order], "stage_progress_gt": progress[order]}), root / parquet)
    config = SimpleNamespace(recap_training_stage="stage_annotation", pytorch_weight_path=checkpoint,
                             data=SimpleNamespace(), batch_size=3, seed=21,
                             model=SimpleNamespace(n_step=2, stage_count=2, positive_ratio=0.5,
                                                   image_keys=(), depth_keys=()))
    monkeypatch.setattr(training, "stage_progress", SimpleNamespace(StageProgressSource=lambda *_, **__: source),
                        raising=False)
    monkeypatch.setattr(training, "data_loader", SimpleNamespace(_collate_fn=lambda rows, **_: torch.stack(rows)),
                        raising=False)
    runtime = stage_progress_annotation.recap_pytorch
    monkeypatch.setattr(runtime, "_device", lambda rank: torch.device("cuda", rank))
    monkeypatch.setattr(runtime, "torch_observation", lambda rows, _device: rows)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    loaded = []

    def load(_, checkpoint_path, stage, device):
        assert checkpoint_path == checkpoint and stage == "stage_progress"
        loaded.append(str(device))
        return SimpleNamespace(predict_progress=lambda reference, current: current - reference)

    monkeypatch.setattr(runtime, "load_scoring_model", load)
    script = Path(__file__).resolve().parents[1] / "scripts/acp/lerobot_stage_progress_infer_pytorch.py"
    return SimpleNamespace(config=config, source=source, parquet=parquet, loaded=loaded, main=runpy.run_path(str(script))["main"])


@pytest.mark.parametrize("gpu_count", [2, 3])
def test_parallel_annotation_balances_complete_episodes_and_applies_one_global_threshold(
        annotation, tmp_path, monkeypatch, gpu_count):
    assignments = ((0,), (1, 2))
    if gpu_count == 3:
        annotation.source.episodes = (np.array([6, 1, 4]), np.array([5, 2, 7]), np.array([3, 0]))
        assignments = ((0,), (1,), (2,))

    def spawn(worker, args, nprocs):
        assert nprocs == gpu_count
        assert args[2] == assignments
        for rank in reversed(range(nprocs)):
            worker(rank, *args)

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: gpu_count)
    single = annotation.main(annotation.config, output_dir=tmp_path / "single", device="cpu")
    setups = []

    def setup(config):
        setups.append(config)
        return config

    parallel = annotation.main(annotation.config, output_dir=tmp_path / "parallel",
                               gpu_count=gpu_count, worker_setup=setup)
    assert annotation.loaded == ["cpu", *(f"cuda:{rank}" for rank in reversed(range(gpu_count)))]
    assert setups == [annotation.config] * (gpu_count + 1)
    table = pq.read_table(parallel / annotation.parquet)
    assert table.equals(pq.read_table(single / annotation.parquet))
    receipt = "meta/stage_advantage.json"
    assert (parallel / receipt).read_bytes() == (single / receipt).read_bytes()
    # All positive first-stage rows come from the faster episode. Computing
    # each shard's threshold independently would also label its slower peer.
    assert table["is_positive"].to_pylist()[:2] == [1, 1]
    assert table["is_positive"].to_pylist()[4:6] == [0, 0]
    assert list(parallel.parent.iterdir()) == [parallel]


def test_dual_annotation_rejects_insufficient_visible_devices_or_scorable_episodes(
        annotation, tmp_path, monkeypatch):
    output = tmp_path / "output"
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    with pytest.raises(ValueError, match="申请 2 张 GPU，当前可见 1 张"):
        annotation.main(annotation.config, output_dir=output, gpu_count=2)
    assert not output.exists()
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    annotation.source.episodes = (np.arange(7), np.array([7]))
    with pytest.raises(ValueError, match="至少需要 2 条各含两帧"):
        annotation.main(annotation.config, output_dir=output, gpu_count=2)
    assert not annotation.loaded
    assert list(output.iterdir()) == []


@pytest.mark.parametrize("failure", ["worker", "row_index"])
def test_dual_annotation_does_not_publish_partial_or_misaligned_results(annotation, tmp_path, monkeypatch, failure):
    def spawn(worker, args, nprocs):
        worker(0, *args)
        if failure == "worker":
            raise RuntimeError("worker failed")
        annotation.source.indices = annotation.source.indices.copy()
        annotation.source.indices[5] = -99
        worker(1, *args)
        annotation.source.indices[5] = 10

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    output = tmp_path / "output"
    with pytest.raises((RuntimeError, ValueError), match="worker failed|与原始数据行不一致"):
        annotation.main(annotation.config, output_dir=output, gpu_count=2)
    assert list(output.iterdir()) == []
    assert "is_positive" not in pq.read_schema(annotation.source.root / annotation.parquet).names
