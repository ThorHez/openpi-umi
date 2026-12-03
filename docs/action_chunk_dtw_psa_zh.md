# RoboTwin 窗口 DTW + PSA

新配置名为 `pi05_robotwin_stamp_seal_demo_randomized_psa_xyz_action_chunk`，从现有 `pi05_robotwin_stamp_seal_demo_randomized_psa_xyz` 派生。训练仍走 `scripts/train_psa.py`，优化 BC 加最后一层图像 prefix K/V 的 PSA 对齐损失。

## 配对过程

1. 从每个 episode 读取两只手的绝对 EEF XYZ，步长为 1，保留完整的 16 帧窗口。末尾不足 16 帧的起点跳过。
2. 计算不同 episode 的窗口之间的 DTW。每步代价是选中状态块的等权 MSE，累计代价除以固定窗口长度。配置沿用 `pairing_scope="within_dataset"`，因此可以在 RoboTwin 单数据集内部跨 episode 配对。
3. 写出独立产物。 `starts.npy` 的行是 `(dataset_index, episode_index, dataset_row)`，其中 `dataset_row` 指向窗口起始帧。 `distances.npy` 的行列对应这个索引，禁配项为无穷大。 `manifest.json` 记录窗口长度、数据集、配对范围和特征配置。每个 DTW 只保留标量距离。
4. Loader 对所有有限的无向距离取全局 P5，保留距离小于或等于阈值的候选。每轮 shuffle 等概率遍历有候选的窗口作为 anchor，再从该 anchor 合格的窗口中均匀抽一个 partner。训练取两个窗口的起始帧及其正常训练用的动作序列。距离只用于采样。

## 预计算和训练

在 `/data4/casper/openpi-umi-robustness` 下执行。

```bash
CFG=pi05_robotwin_stamp_seal_demo_randomized_psa_xyz_action_chunk
uv run --no-sync python -m scripts.precompute_action_chunk_dtw --config-name "$CFG"
uv run --no-sync python scripts/train_psa.py "$CFG" --exp-name stamp_seal_xyz_chunk_h16_p5
```

当前实例的预计算目录为 `artifacts/dtw/robotwin_stamp_seal_demo_randomized_within_absolute_xyz_chunk_h16`。服务器上已有这份产物，可以直接启动训练。预计算要求一个新的输出目录，完成后才会发布产物。可用 `--num-threads` 调整预计算线程数。

## 调分位数和特征

- 修改 `psa.dtw_chunk_quantile` 可以直接重用距离文件，例如在训练命令加 `--psa.dtw-chunk-quantile 0.03` 并使用新的实验名。Loader 会打印实际距离阈值和可采 anchor 数。窗口模式使用这个全局分位数，episode 模式使用原来的距离阈值、采样权重和时间偏移参数。
- 要加入旋转和夹爪，在派生配置的 `psa` 中设置 `dtw_feature_blocks=("translation", "rotation", "gripper")`，为 `pair_info_dir` 设一个新目录，再重新预计算。左右臂的字段和四元数格式已从 XYZ 配置继承。更改 `dtw_chunk_horizon` 也需要重新预计算。
- 要回到整条 episode 的 DTW，选用原来的 `pi05_robotwin_stamp_seal_demo_randomized_psa_xyz` 配置。它继续读取之前的 SQLite 分片。

实际 RoboTwin 产物包含 50 条 episode 的 6,259 个完整窗口。P5 的阈值为 `0.000596534723`，共有 6,252 个可采 anchor、959,746 个合格无向窗口对。

双卡冒烟测试使用 `CUDA_VISIBLE_DEVICES=5,6`、`XLA_PYTHON_CLIENT_MEM_FRACTION=.95`、`--fsdp-devices 2`，BC batch 和 pair batch 都为 2，完成了一步更新。单卡和双卡默认显存分配的尝试均遇到 OOM。正式训练的默认 batch 沿用原配置，显存需求需按正式 batch 评估。
