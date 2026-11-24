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
                             observations=lambda rows: {row: values[row] for row in rows})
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
        return SimpleNamespace(
            encode_progress_observations=lambda values: SimpleNamespace(select=lambda indices: values[indices]),
            predict_progress_from_encoded=lambda reference, current: current - reference,
        )

    monkeypatch.setattr(runtime, "load_scoring_model", load)
    script = Path(__file__).resolve().parents[1] / "scripts/acp/lerobot_stage_progress_infer_pytorch.py"
    return SimpleNamespace(config=config, source=source, parquet=parquet, loaded=loaded, main=runpy.run_path(str(script))["main"])


@pytest.mark.parametrize("gpu_count", [2, 3])
@pytest.mark.parametrize("stage_count", [1, 2])
def test_parallel_annotation_balances_complete_episodes_and_applies_one_global_threshold(
        annotation, tmp_path, monkeypatch, capsys, gpu_count, stage_count):
    annotation.config.model.stage_count = stage_count
    if stage_count == 1:
        annotation.source.progress = None
        path = annotation.source.root / annotation.parquet
        pq.write_table(pq.read_table(path).drop(["stage_progress_gt"]), path)
    assignments = ((0,), (1, 2))
    if gpu_count == 3:
        annotation.source.episodes = (np.array([6, 1, 4]), np.array([5, 2, 7]), np.array([3, 0]))
        assignments = ((0,), (1,), (2,))

    def spawn(worker, args, nprocs, *, join):
        assert nprocs == gpu_count
        assert args[2] == assignments
        assert join is False
        ranks = iter(reversed(range(nprocs)))

        def join_next(timeout):
            rank = next(ranks)
            worker(rank, *args)
            return rank == 0

        return SimpleNamespace(join=join_next)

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
    if stage_count == 2:
        assert table["is_positive"].to_pylist()[:2] == [1, 1]
        assert table["is_positive"].to_pylist()[4:6] == [0, 0]
    else:
        assert "stage_progress_gt" not in table.column_names
        assert table["is_positive"].to_pylist().count(1) == 4
    assert list(parallel.parent.iterdir()) == [parallel]

    logs = capsys.readouterr().out
    for rank in range(gpu_count):
        assert f"cuda:{rank} 正在加载检查点" in logs
        assert f"cuda:{rank} 首批推理完成" in logs
        assert f"cuda:{rank} 已保存" in logs
    assert f"已收齐 {gpu_count} 张 GPU 的分片结果" in logs
    first_result = "4/10 个帧对（40.0%）" if gpu_count == 2 else "2/10 个帧对（20.0%）"
    assert f"总打分进度 {first_result}" in logs
    assert "总打分进度 10/10 个帧对（100.0%）" in logs
    assert f"正在用全量 8 帧计算 {stage_count} 个阶段的正例阈值" in logs
    assert "正在写出派生 LeRobot 数据集" in logs
    assert f"已发布 {parallel}" in logs


def test_scoring_progress_reports_first_batch_periodic_update_and_completion(monkeypatch, capsys):
    current = [0.0]
    monkeypatch.setattr(stage_progress_annotation, "time", SimpleNamespace(monotonic=lambda: current[0]))
    report = stage_progress_annotation._progress_reporter(torch.device("cuda", 1),
                                                          (np.arange(4), np.arange(2)))
    report(0, 0, 2)
    current[0] = 5.0
    report(0, 0, 4)
    current[0] = 30.0
    report(1, 4, 6)
    current[0] = 31.0
    report(2, 6, 8)

    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3
    assert "cuda:1 首批推理完成" in lines[0] and "已推理 2/8 个帧对" in lines[0]
    assert "已完成 1/2 条轨迹、4/6 帧" in lines[1] and "已推理 6/8 个帧对" in lines[1]
    assert "（75.0%），按当前速度预计剩余打分 0:00:10" in lines[1]
    assert "已完成 2/2 条轨迹、6/6 帧" in lines[2] and "已推理 8/8 个帧对" in lines[2]


def test_predictor_batches_distinct_rows_and_reuses_recent_observations(annotation):
    calls = []
    fetch = annotation.source.observations

    def observations(rows):
        calls.append(rows)
        return fetch(rows)

    annotation.source.observations = observations
    predict_batches = stage_progress_annotation._predictor(
        annotation.config, annotation.source, annotation.config.pytorch_weight_path, torch.device("cpu")
    )
    first, second = predict_batches([
        (np.array([0, 0, 0]), np.array([1, 2, 3])),
        (np.array([2, 3, 3]), np.array([4, 5, 6])),
    ])

    assert calls == [[0, 1, 2, 3], [4, 5, 6]]
    np.testing.assert_allclose(first, [-0.65, -0.82, -0.6], atol=1e-6)
    np.testing.assert_allclose(second, [0.52, -0.3, -0.3], atol=1e-6)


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
    def spawn(worker, args, nprocs, *, join):
        worker(0, *args)
        if failure == "worker":
            raise RuntimeError("worker failed")
        annotation.source.indices = annotation.source.indices.copy()
        annotation.source.indices[5] = -99
        worker(1, *args)
        annotation.source.indices[5] = 10
        return SimpleNamespace(join=lambda *, timeout: True)

    monkeypatch.setattr(torch.multiprocessing, "spawn", spawn)
    output = tmp_path / "output"
    with pytest.raises((RuntimeError, ValueError), match="worker failed|与原始数据行不一致"):
        annotation.main(annotation.config, output_dir=output, gpu_count=2)
    assert list(output.iterdir()) == []
    assert "is_positive" not in pq.read_schema(annotation.source.root / annotation.parquet).names
