# 无向 DTW 分片配对与 UOT 训练指南

本文档说明 `openpi-umi-robustness` 的无向 DTW 配对如何生成、如何进入 UOT 训练，以及如何从旧的单 target 配置迁移。

## 1. 旧逻辑与新逻辑

旧逻辑在一个配对文件中固定一个 target 数据集：

```python
# pair_info_path = ".../pair_info.json.gz"
# target_dataset_index = 5
# pair_source_dataset_indices = (0, 1, 2, 3, 4, 6)
```

所有 UOT 锚点帧都来自索引 5，其他数据集只能提供 source 轨迹。

新逻辑只声明哪些数据集参与配对：

```python
pair_info_dir = ".../openpi_robustness_1025_all_pairs"
pair_dataset_indices = (0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12)
```

`pair_dataset_indices=None` 表示 `MultiDataConfigFactory.datasets` 中的所有数据集都参与。参与数据集两两只计算一次 DTW：

```text
dataset 0 ↔ dataset 1
dataset 0 ↔ dataset 2
dataset 1 ↔ dataset 2
```

不会同时生成 `0 → 1` 和 `1 → 0`。每个分片保存 `left_to_right` 和 `right_to_left` 两个时间映射，同一份 DTW 结果可从任意一侧读取。

## 2. 离线配对使用的轨迹

DTW 读取每条 episode 的当前帧状态。默认使用末端 XYZ、旋转和夹爪三个特征块。
四元数（wxyz）和 6D 旋转都会转换为旋转矩阵。候选筛选和 DTW 使用同一组特征。
DTW 对每个所选块计算按维度归一化的平方 L2 距离，再对所选块取平均。

在 `src/openpi/training/config.py` 对应训练配置的 `psa=PSAConfig(...)` 或 `uot=UOTConfig(...)` 中设置 `dtw_feature_blocks`。
可选块为 `translation`、`rotation`、`gripper`，可选任意非空组合。
例如，`dtw_feature_blocks=("translation",)` 只用各臂末端 XYZ。
`dtw_arm_features` 定义每只手的列和切片，旧配置可使用 `dtw_xyz_keys` 等独立列参数。
这个开关只控制离线配对。UOT 训练的标签代价仍使用三个块。

RoboTwin PSA 配置按配对特征分开。原配置使用 XYZ、四元数和夹爪，XYZ 配置使用独立的 `*_xyz` 配对目录。

| 数据集 | XYZ、四元数和夹爪 | 仅 XYZ |
| --- | --- | --- |
| Stamp Seal | `pi05_robotwin_stamp_seal_psa` | `pi05_robotwin_stamp_seal_psa_xyz` |
| Demo Randomized | `pi05_robotwin_stamp_seal_demo_randomized_psa` | `pi05_robotwin_stamp_seal_demo_randomized_psa_xyz` |

```bash
.venv/bin/python scripts/precompute_dtw_pairs.py --config-name pi05_robotwin_stamp_seal_psa_xyz
```

## 3. 配对产物

例如 12 个参与数据集会生成 `12 * 11 / 2 = 66` 个无向分片：

```text
artifacts/dtw/openpi_robustness_1025_all_pairs/
├── manifest.json
├── pair_000_001.sqlite3
├── pair_000_002.sqlite3
├── pair_000_003.sqlite3
└── ...
```

`manifest.json` 保存：

- 配置中的 dataset index 与 `repo_id`；
- episode 到 LeRobot 全局帧索引的映射；
- 状态列定义；
- 所有无向分片的文件名。

每个 SQLite 分片保存一对数据集的 episode-pair DTW 距离和双向时间映射。SQLite 允许 loader 随机读取一个 episode pair，无需把整个数 GB 配对 JSON 解压到内存。

## 4. 生成全部无向配对

先确保训练配置已填写 `pair_info_dir` 和 `pair_dataset_indices`，然后运行：

```bash
cd /data2/hzl_workspace_for_pi/openpi-umi-robustness

uv run scripts/precompute_dtw_pairs.py \
  --config-name openpi_robustness_1025
```

脚本会：

1. 从配置读取参与数据集；
2. 生成 `manifest.json`；
3. 依次生成每个 `i < j` 的 SQLite 分片；
4. 自动跳过已存在的完整分片。

因此中断后可直接重新执行同一命令续算。

## 5. 只生成或重算指定数据集对

`--pair` 使用配置中的 dataset index：

```bash
uv run scripts/precompute_dtw_pairs.py \
  --config-name openpi_robustness_1025 \
  --pair 0:1
```

可一次指定多个分片：

```bash
uv run scripts/precompute_dtw_pairs.py \
  --config-name openpi_robustness_1025 \
  --pair 0:1 \
  --pair 0:2 \
  --pair 1:2
```

覆盖已有分片：

```bash
uv run scripts/precompute_dtw_pairs.py \
  --config-name openpi_robustness_1025 \
  --pair 0:1 \
  --overwrite
```

`--pair 1:0` 会自动归一化为无向配对 `0:1`。不允许 `--pair 1:1`。

`--pair` 只限制本次实际计算的分片，`manifest.json` 仍会列出所选数据集之间的完整无向配对图。因此它可以用于分批或并行生成；在所有 manifest 声明的分片齐备之前，训练 loader 会明确报告缺失分片，不会静默退化成部分配对。

## 6. 手动指定数据集

不使用已注册配置时，可重复传入 `--dataset`：

```bash
uv run scripts/precompute_dtw_pairs.py \
  --dataset /path/to/dataset_a \
  --dataset /path/to/dataset_b \
  --dataset /path/to/dataset_c \
  --output-dir artifacts/dtw/manual_all_pairs \
  --xyz-key robot0_eef_pos_wrt_start \
  --xyz-key robot1_eef_pos_wrt_start \
  --rotation-key robot0_eef_rot_axis_angle_wrt_start \
  --rotation-key robot1_eef_rot_axis_angle_wrt_start \
  --gripper-key robot0_gripper_width \
  --gripper-key robot1_gripper_width
```

手动模式的 dataset index 按 `--dataset` 出现顺序从 0 开始。

## 7. `candidate-pool` 和 `top-k`

默认沿用配置值：

```python
dtw_candidate_pool = 0
dtw_top_k = 0
```

`0` 表示每个数据集对内的所有 episode 都做精确 DTW 并保留。全量无向配对计算量较大，可用命令行临时覆盖：

```bash
uv run scripts/precompute_dtw_pairs.py \
  --config-name openpi_robustness_1025 \
  --candidate-pool 100 \
  --top-k 30
```

`candidate-pool` 先用 16 点轨迹描述子筛选，减少精确 DTW 数量；`top-k` 在精确 DTW 后只保留每条 right episode 最近的 K 条 left episode。

## 8. 配对如何进入训练

`DTWPairedDataset` 初始化时：

1. 读取 `manifest.json`；
2. 校验 manifest 中的 `repo_id` 和 dataset index 与训练配置完全一致；
3. 只从 SQLite 读取轻量的 episode-pair 索引和 DTW 距离；
4. 展平所有参与数据集的可配对帧。

这里没有增加“先均匀选数据集”的两级采样。锚点帧仍按展平数据集自然采样，数据集的帧数会自然影响其出现频率。

每次 `__getitem__`：

1. 取一个当前锚点帧；
2. 找到所有包含该 episode 的无向分片候选；
3. 按归一化 DTW 距离计算候选权重：

   ```python
   sigmoid(sharpness * (cutoff - normalized_distance))
   ```

4. 选择一条伙伴 episode；
5. 从 SQLite 随机读取该 episode pair 的双向 DTW 映射；
6. 根据锚点在 left 还是 right 一侧，使用 `left_to_right` 或 `right_to_left`；
7. 读取对齐的两个 OpenPI observation 和当前状态标签。

为了兼容现有 `train_uot.py`，返回字段仍命名为：

```text
source       = DTW 对齐伙伴帧
target       = 当前展平锚点帧
source_label = 伙伴帧当前 SE(3)+gripper
target_label = 锚点帧当前 SE(3)+gripper
```

`source`/`target` 只是接口名称，不再表示固定数据域。同一数据集的帧既能作为锚点，也能成为其他数据集锚点的配对伙伴。

## 9. 开始训练

所有 manifest 中声明的分片必须存在，否则 loader 会立即报错，避免静默漏掉数据集对。

生成完成后，使用原 UOT 训练入口：

```bash
uv run scripts/train_uot.py openpi_robustness_1025 \
  --exp-name your_experiment_name
```

每个训练 step 仍然读取：

```text
一个 BC batch：observation + 32 步 action chunk
一个 UOT batch：任意两个参与数据集之间的 DTW 对齐帧
```

总损失保持不变：

```text
L_total = L_BC + alignment_weight * L_UOT
```

BC action sequence、UOT/Sinkhorn 数学实现、优化器和 checkpoint 格式都没有改变。

## 10. 常见错误

### manifest 不存在

```text
FileNotFoundError: .../manifest.json
```

先运行 `precompute_dtw_pairs.py --config-name ...`。

### 分片缺失

```text
FileNotFoundError: Missing DTW shard
```

重新运行生成命令。已存在的分片会自动跳过。

### dataset index 不一致

```text
DTW dataset index mismatch
```

说明生成配对后更改了 `MultiDataConfigFactory.datasets` 顺序。需要用新配置重新生成 manifest 和相关分片。

### 只想做小规模验证

若只想验证配对脚本本身，可以在独立输出目录中手动指定两个小数据集：

```bash
uv run scripts/precompute_dtw_pairs.py \
  --dataset /path/to/small_dataset_a \
  --dataset /path/to/small_dataset_b \
  --output-dir /tmp/dtw_smoke_test
```

如果对完整训练配置使用 `--pair 0:1`，它只生成该分片，但 manifest 仍声明完整配对图；这是为了支持安全续算，不应在其余分片缺失时直接启动训练。
