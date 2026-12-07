# 仓库差异记录

以下是两个目录基于同一个 Git 提交 `6c79879` 时的差异记录节选。

## 1. 新增的核心脚本

### `scripts/precompute_dtw_pairs.py`

新增离线 DTW 配对流程：

- 从 LeRobot 数据集中按 episode 读取轨迹。
- 使用左右臂末端位置拼成 6 维轨迹。
- 用 Numba 实现动态规划 DTW。
- 为每条 target episode 匹配 source episodes。
- 保存：
  - 归一化 DTW 距离；
  - target 时间点到 source 时间点的映射；
  - episode 和全局帧索引。
- 支持：
  - `--candidate-pool`：先用16点轨迹描述子预筛；
  - `--top-k`：仅保留最近的若干 source；
  - `.json.gz` 压缩输出。

当前正式 WBCD 配对使用 `candidate-pool=0`，即所有 source episode 都进行精确 DTW。

## 2. 推理脚本修改

### `scripts/infer_local.py`

这部分主要是让本地评估适配 `pi05_umi_robustness`：

- 参数改为 Tyro CLI；
- 支持 `chunk-*` 下的 episode 文件；
- 从 Parquet 读取四路腕部相机；
- 构造双臂的十组状态字段；
- 支持双臂 20 维有效动作；
- 将模型 32 维输出裁剪到前 20 维；
- 在反归一化之前移除 padding 动作维度；
- 动态生成每个动作维度的名称和可视化子图；
- 改为评估指定的单个 episode；
- 删除保存每帧观测图像的逻辑；
- 移除 Seaborn 依赖。

## 3. 新增辅助文件和生成物

新增：

- `activate.sh`：复用原仓库 `.venv` 和缓存，但让 Python 优先导入 robustness 仓库代码。
- `artifacts/dtw/elec_meta_pair_info.json.gz`：约 34.3 MB。
- `artifacts/dtw/pi05_umi_robustness_pair_info.json.gz`：约 23.5 MB。
- `inference_results/`：推理结果，不属于核心源码。

`activate.sh` 的核心作用是：

```bash
source /data2/hzl_workspace_for_pi/openpi-umi/.venv/bin/activate
export PYTHONPATH=/data2/hzl_workspace_for_pi/openpi-umi-robustness/src:...
```

所以 robustness 仓库没有重新安装一套依赖。

## 4. 两边相同、并非 robustness 独有的改动

下面这些文件虽然相对 Git 基线有本地改动，但两个目录内容完全相同，因此不是 robustness 分支新增的差异：

- `scripts/train.py`
- `scripts/train_multi_dataset.py`
- `scripts/compute_norm_stats.py`
- `src/openpi/policies/umi_policy.py`
- `src/openpi/shared/runtime_paths.py`
- `examples/umi/convert_umi_data_to_lerobot_add_target_value.py`
- `examples/umi/config/dataset_config_pick_elec_meta.yaml`
