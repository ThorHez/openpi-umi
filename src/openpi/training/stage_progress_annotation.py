"""Score complete LeRobot trajectories with one stage-progress model per GPU."""

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import functools
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from openpi.training import recap_pytorch
from openpi.training import stage_progress_labels


_PROGRESS_INTERVAL_SECONDS = 30


def _predictor(config, source, checkpoint, device):
    from openpi.training import data_loader

    print(f"阶段优势标注 {device} 正在加载检查点 {checkpoint}", flush=True)
    model = recap_pytorch.load_scoring_model(config, checkpoint, "stage_progress", device)
    collate = functools.partial(data_loader._collate_fn, image_keys=config.model.image_keys,
                                depth_keys=config.model.depth_keys)
    observations = OrderedDict()
    cache_capacity = 3 * config.batch_size + 1
    print(f"阶段优势标注 {device} 已加载 {type(model).__name__}，正在准备首个推理批次", flush=True)

    def prepare(reference, current):
        rows = np.union1d(reference, current).tolist()
        missing = [row for row in rows if row not in observations]
        if missing:
            observations.update(source.observations(missing))
        for row in rows:
            observations.move_to_end(row)
        while len(observations) > cache_capacity:
            observations.popitem(last=False)
        batch = collate([observations[row] for row in rows])
        positions = np.searchsorted(rows, np.stack((reference, current)))
        return batch, positions

    @torch.inference_mode()
    def predict(prepared):
        batch, positions = prepared
        batch = recap_pytorch.torch_observation(batch, device)
        features = model.encode_progress_observations(batch)
        ref = features.select(positions[0])
        cur = features.select(positions[1])
        return model.predict_progress_from_encoded(ref, cur).detach().float().cpu().reshape(-1).numpy()

    def predict_batches(pairs):
        pairs = iter(pairs)
        first = next(pairs, None)
        if first is None:
            return
        with ThreadPoolExecutor(max_workers=1) as loader:
            pending = loader.submit(prepare, *first)
            for pair in pairs:
                batch = pending.result()
                pending = loader.submit(prepare, *pair)
                yield predict(batch)
            yield predict(pending.result())

    return predict_batches


def _scoring_eta(counts, totals, elapsed):
    if elapsed < _PROGRESS_INTERVAL_SECONDS or not all(counts) or counts == totals:
        return ""
    remaining = max(elapsed * (total - count) / count for count, total in zip(counts, totals, strict=True))
    return f"，按当前速度预计剩余打分 {timedelta(seconds=round(remaining))}"


def _progress_reporter(device, episodes, *, pair_counts=None):
    total_episodes = len(episodes)
    total_frames = sum(map(len, episodes))
    total_pairs = 2 * (total_frames - total_episodes)
    started = last_report = time.monotonic()
    first_batch_reported = False

    def report(completed_episodes, completed_frames, predicted_pairs):
        nonlocal last_report, first_batch_reported
        now = time.monotonic()
        if pair_counts is not None:
            pair_counts[device.index] = predicted_pairs
        first_batch = predicted_pairs > 0 and not first_batch_reported
        finished = completed_episodes == total_episodes
        if first_batch or finished or now - last_report >= _PROGRESS_INTERVAL_SECONDS:
            label = "首批推理完成" if first_batch else "打分进度"
            progress = predicted_pairs / total_pairs if total_pairs else 1.0
            eta = _scoring_eta((predicted_pairs,), (total_pairs,), now - started) if pair_counts is None else ""
            print(f"阶段优势标注 {device} {label}，"
                  f"已完成 {completed_episodes:,}/{total_episodes:,} 条轨迹、"
                  f"{completed_frames:,}/{total_frames:,} 帧，"
                  f"已推理 {predicted_pairs:,}/{total_pairs:,} 个帧对（{progress:.1%}）{eta}", flush=True)
            last_report = now
            first_batch_reported = first_batch_reported or first_batch

    return report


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


def _score_shard(rank, config, checkpoint, assignments, directory, worker_setup, pair_counts):
    # Spawn needs this target in an importable module. The platform loads the
    # entrypoint itself under a temporary module name.
    print(f"阶段优势标注 cuda:{rank} 正在准备数据和图像解码", flush=True)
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
    predict_batches = _predictor(config, source, checkpoint, device)

    def predict_local(batches):
        return predict_batches((rows[reference], rows[current]) for reference, current in batches)

    columns = stage_progress_labels.score_episodes(
        local_episodes, len(rows), None, n_step=config.model.n_step, batch_size=config.batch_size,
        progress=_progress_reporter(device, local_episodes, pair_counts=pair_counts), batch_predictor=predict_local,
    )
    np.savez(directory / f"gpu-{rank}.npz", rows=rows, indices=source.indices[rows], **columns)
    print(f"阶段优势标注 {device} 已保存 {len(rows):,} 帧的分片结果", flush=True)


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
    pair_totals = []
    for rank, shard in enumerate(assignments):
        frames = sum(len(source.episodes[index]) for index in shard)
        pair_totals.append(2 * (frames - len(shard)))
        print(f"阶段优势标注分配 cuda:{rank}，{len(shard):,} 条轨迹、{frames:,} 帧", flush=True)
    pair_totals = tuple(pair_totals)
    total_pairs = sum(pair_totals)
    pair_counts = torch.multiprocessing.get_context("spawn").Array("q", gpu_count)
    with tempfile.TemporaryDirectory(dir=output, prefix=".stage-scores-") as temporary:
        directory = Path(temporary)
        started = time.monotonic()
        workers = torch.multiprocessing.spawn(
            _score_shard, args=(config, checkpoint, assignments, directory, worker_setup, pair_counts),
            nprocs=gpu_count, join=False,
        )
        counter_lock = pair_counts.get_lock()
        while not workers.join(timeout=_PROGRESS_INTERVAL_SECONDS):
            if not counter_lock.acquire(False):
                continue
            try:
                counts = tuple(pair_counts[:])
            finally:
                counter_lock.release()
            completed = sum(counts)
            if completed == total_pairs:
                continue
            card_progress = "，".join(
                f"cuda:{rank} {count:,}/{total:,}" for rank, (count, total) in enumerate(zip(counts, pair_totals))
            )
            eta = _scoring_eta(counts, pair_totals, time.monotonic() - started)
            print(f"阶段优势标注总打分进度 {completed:,}/{total_pairs:,} 个帧对"
                  f"（{completed / total_pairs:.1%}），{card_progress}{eta}", flush=True)
        print(f"已收齐 {gpu_count} 张 GPU 的分片结果，正在按原始行顺序汇总", flush=True)
        columns = _merge_shards(source, assignments, directory)
        print(f"阶段优势标注总打分进度 {total_pairs:,}/{total_pairs:,} 个帧对（100.0%）",
              flush=True)
        return columns


def run(config, checkpoint, output, *, gpu_count=1, device=None, worker_setup=None):
    if type(gpu_count) is not int or gpu_count < 1:
        raise ValueError("STAGE_ANNOTATION_GPU_COUNT: 阶段优势标注的 GPU 数量须为正整数")
    if gpu_count > 1:
        if device is not None:
            raise ValueError("STAGE_ANNOTATION_GPU_COUNT: 多卡标注由各进程选择 CUDA GPU，不能指定单独的 device")
        visible = torch.cuda.device_count() if torch.cuda.is_available() else 0
        if gpu_count > visible:
            raise ValueError(f"STAGE_ANNOTATION_GPU_COUNT: 标注申请 {gpu_count} 张 GPU，当前可见 {visible} 张 CUDA GPU")
    print(f"阶段优势标注启动，申请 {gpu_count} 张 GPU，每卡批大小 {config.batch_size}，正在读取数据集", flush=True)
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
        predict_batches = _predictor(config, source, checkpoint, device)
        return stage_progress_labels.annotate_dataset(
            config, source, None, output, progress=_progress_reporter(device, source.episodes),
            batch_predictor=predict_batches,
        )
    score_dataset = functools.partial(_score_parallel, worker_config, checkpoint, source, output, gpu_count,
                                      worker_setup)
    return stage_progress_labels.annotate_dataset(config, source, None, output, score_dataset=score_dataset)
