"""Score complete LeRobot trajectories with one stage-progress model per GPU."""

import functools
import logging
from pathlib import Path
import tempfile

import numpy as np
import torch

from openpi.training import recap_pytorch
from openpi.training import stage_progress_labels


def _predictor(config, source, checkpoint, device):
    from openpi.training import data_loader

    model = recap_pytorch.load_scoring_model(config, checkpoint, "stage_progress", device)
    collate = functools.partial(data_loader._collate_fn, image_keys=config.model.image_keys,
                                depth_keys=config.model.depth_keys)

    @torch.inference_mode()
    def predict(reference, current):
        samples = {int(row): source.observation(row) for row in np.union1d(reference, current)}
        ref = recap_pytorch.torch_observation(collate([samples[int(row)] for row in reference]), device)
        cur = recap_pytorch.torch_observation(collate([samples[int(row)] for row in current]), device)
        return model.predict_progress(ref, cur).detach().float().cpu().reshape(-1).numpy()

    return predict


def _episode_shards(episodes, gpu_count):
    if sum(len(rows) > 1 for rows in episodes) < gpu_count:
        raise ValueError(
            f"STAGE_ANNOTATION_EPISODES_REQUIRED: {gpu_count} 卡标注至少需要 {gpu_count} 条各含两帧的完整轨迹"
        )
    shards = [[] for _ in range(gpu_count)]
    loads = [0] * gpu_count
    for index in sorted(range(len(episodes)), key=lambda index: -len(episodes[index])):
        rank = min(range(gpu_count), key=loads.__getitem__)
        shards[rank].append(index)
        loads[rank] += len(episodes[index])
    return tuple(tuple(shard) for shard in shards)


def _score_shard(rank, config, checkpoint, assignments, directory, worker_setup):
    # Spawn needs this target in an importable module. The platform loads the
    # entrypoint itself under a temporary module name.
    logging.basicConfig(level=logging.INFO)
    if worker_setup is not None:
        config = worker_setup(config)
    from openpi.training import stage_progress

    device = recap_pytorch._device(rank)
    if device.type != "cuda":
        raise ValueError("STAGE_ANNOTATION_GPU_COUNT: 多卡标注的工作进程必须绑定到 CUDA")
    torch.manual_seed(config.seed + rank)
    source = stage_progress.StageProgressSource(config, skip_norm_stats=True)
    episodes = [source.episodes[index] for index in assignments[rank]]
    rows = np.concatenate(episodes)
    local_episodes = np.split(np.arange(len(rows)), np.cumsum([len(episode) for episode in episodes])[:-1])
    logging.info("阶段优势标注 %s 加载模型，准备打分 %d 条轨迹（%d 帧）", device, len(episodes), len(rows))
    predict = _predictor(config, source, checkpoint, device)

    def predict_local(reference, current):
        return predict(rows[reference], rows[current])

    columns = stage_progress_labels.score_episodes(
        local_episodes, len(rows), predict_local, n_step=config.model.n_step, batch_size=config.batch_size
    )
    np.savez(directory / f"gpu-{rank}.npz", rows=rows, indices=source.indices[rows], **columns)
    logging.info("阶段优势标注 %s 完成 %d 条轨迹（%d 帧）", device, len(episodes), len(rows))


def _merge_shards(source, assignments, directory):
    columns = {name: np.empty(len(source.indices), dtype=np.float32) for name in stage_progress_labels.SCORE_COLUMNS}
    seen = np.zeros(len(source.indices), dtype=bool)
    for rank, assignment in enumerate(assignments):
        expected_rows = np.concatenate([source.episodes[index] for index in assignment])
        with np.load(directory / f"gpu-{rank}.npz", allow_pickle=False) as shard:
            rows = shard["rows"]
            if (rows.dtype.kind not in "iu" or not np.array_equal(rows, expected_rows)
                    or np.any(rows < 0) or np.any(rows >= len(seen)) or np.any(seen[rows])
                    or np.unique(rows).size != len(rows) or not np.array_equal(shard["indices"], source.indices[rows])):
                raise ValueError(f"GPU {rank} 的阶段优势标注结果与原始数据行不一致")
            for name, output in columns.items():
                values = shard[name]
                if values.shape != rows.shape or not np.all(np.isfinite(values)):
                    raise ValueError(f"GPU {rank} 的阶段优势标注分数无效：{name}")
                output[rows] = values
            seen[rows] = True
    if not seen.all():
        raise ValueError("多卡阶段优势标注结果未覆盖所有原始数据行")
    return columns


def _score_parallel(config, checkpoint, source, output, gpu_count, worker_setup):
    assignments = _episode_shards(source.episodes, gpu_count)
    with tempfile.TemporaryDirectory(dir=output, prefix=".stage-scores-") as temporary:
        directory = Path(temporary)
        torch.multiprocessing.spawn(
            _score_shard, args=(config, checkpoint, assignments, directory, worker_setup), nprocs=gpu_count
        )
        logging.info("%d 卡阶段优势打分完成，正在汇总全部轨迹和计算每个阶段的阈值", gpu_count)
        return _merge_shards(source, assignments, directory)


def run(config, checkpoint, output, *, gpu_count=1, device=None, worker_setup=None):
    if type(gpu_count) is not int or gpu_count < 1:
        raise ValueError("STAGE_ANNOTATION_GPU_COUNT: 阶段优势标注的 GPU 数量须为正整数")
    if gpu_count > 1:
        if device is not None:
            raise ValueError("STAGE_ANNOTATION_GPU_COUNT: 多卡标注由各进程选择 CUDA GPU，不能指定单独的 device")
        visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if gpu_count > visible:
            raise ValueError(f"STAGE_ANNOTATION_GPU_COUNT: 标注申请 {gpu_count} 张 GPU，当前可见 {visible} 张 CUDA GPU")
    worker_config = config
    if worker_setup is not None:
        config = worker_setup(config)
    from openpi.training import stage_progress

    if gpu_count == 1:
        device = recap_pytorch._device(0) if device is None else torch.device(device)
        torch.manual_seed(config.seed)
    output = Path(output).resolve()
    source = stage_progress.StageProgressSource(config, skip_norm_stats=True)
    if gpu_count == 1:
        predict = _predictor(config, source, checkpoint, device)
        return stage_progress_labels.annotate_dataset(config, source, predict, output)
    score_dataset = functools.partial(_score_parallel, worker_config, checkpoint, source, output, gpu_count,
                                      worker_setup)
    return stage_progress_labels.annotate_dataset(config, source, None, output, score_dataset=score_dataset)
