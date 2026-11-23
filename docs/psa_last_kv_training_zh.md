# π0.5 最后一层 Image-KV PSA 最小工具包

## 目标与边界

该训练路径在现有行为克隆（BC）之外增加 policy-sensitive alignment（PSA），不修改原有 `scripts/train.py` 与 `scripts/train_uot.py` 的行为。

- 不使用 OT 或 Sinkhorn。
- 配对完全复用仓库的无向 DTW 数据与 `DTWPairedDataset`。
- DTW 距离只用于候选配对的采样概率：

  \[
  p(c\mid a)\propto \sigma\!\left(s(\tau-d_{ac})\right).
  \]

- 新入口：`scripts/train_psa.py`。
- 新配置：`openpi_tablecloth_generalization_v0_psa_last_kv`。

新配置是 `_CONFIGS` 中显式定义的独立 `TrainConfig`，不通过 `dataclasses.replace` 继承，也不依赖 `UOTConfig`。其中明确写出与 tablecloth v0 相同的 10 个数据集、`[1.0] * 10` 权重、优化器、基础 checkpoint 与 BC batch size。

## 表征定义

`z` 定义为 π0.5 joint-attention 最后一层中、仅 image-prefix token 对应的 K/V：

\[
z=(K^{L}_{\mathrm{img}},V^{L}_{\mathrm{img}}).
\]

语言 token、π0.5 prefix 内的离散 state token、padding token 不进入 \(\Delta z\)。两端有效 image token mask 的交集为 \(M_{ij}\)：

\[
\Delta z_{ij}=M_{ij}\odot(z_i-z_j).
\]

最后一层之前的 cache，以及最后一层非 image-prefix 的 cache，在 metric 计算中均视为固定上下文。action expert 通过原本的 cached suffix 路径读取替换后的最后层 prefix KV；没有新增 connector。

## Frozen-metric JVP + VJP

每个无向配对的两端共享 flow time/noise，以保持单步估计对 source/target 交换对称并降低方差。两端各自使用自己的 action 构造 noisy action。

对每个端点先计算：

\[
u_i=J_i\Delta z,\qquad h_i=J_i^\top W_i u_i.
\]

其中 \(W_i\) 使用样本的 `action_loss_mask`；没有样本 mask 时退回模型的 20/32 action-dimension mask，并按有效 action 元素数归一化。

用于训练的 surrogate 是：

\[
\widetilde{\mathcal L}_{ij}
=
\left\langle
\operatorname{sg}(h_i+h_j),
M_{ij}\odot(z_i-z_j)
\right\rangle.
\]

因此 JVP/VJP 构造当前局部的 \(J^\top WJ\Delta z\)，但 metric direction 被 stop-gradient：

- 不显式构造 Jacobian \(J\)；
- 不显式构造 \(G=J^\top WJ\)；
- 外层训练不会对 \(J\) 求二阶导；
- action expert 不能通过把 \(J\) 压到零直接降低这一项；
- 被 token mask 去掉的位置不会从 PSA surrogate 获得直接梯度。

真实能量

\[
\frac12u_i^\top W_i u_i+\frac12u_j^\top W_j u_j
\]

只用于日志，不作为直接反向的 scalar loss。

## 独立配置

`PSAConfig` 自己保存以下参数，不读取 `config.uot`：

- DTW shard 目录和参与配对的数据集索引；
- DTW state keys、top-k 与 candidate pool；
- 距离 cutoff、sharpness 和 temporal window；
- paired batch size 与 alignment weight；
- KV layer 与 token scope。

## 数据准备

配置期待以下目录存在：

`artifacts/dtw/openpi_tablecloth_generalization_v0_all_pairs/manifest.json`

生成全部 10 个数据集的无向配对：

```bash
source activate.sh
python scripts/precompute_dtw_pairs.py \
  --config-name openpi_tablecloth_generalization_v0_psa_last_kv \
  --overwrite
```

该操作可能很耗时且会生成大量 SQLite 分片；训练代码不会自动触发预计算。

## 启动训练

```bash
source activate.sh
python scripts/train_psa.py openpi_tablecloth_generalization_v0_psa_last_kv \
  --exp-name=psa_last_kv_v0 \
  --overwrite
```

默认 PSA 参数：

- `pair_batch_size=8`（适配 8 张设备）；
- `alignment_weight=0.01`；
- `kv_layer=-1`；
- `token_scope="image"`。

建议先以较小训练步数完成显存 smoke test，再调 `pair_batch_size` 与 `alignment_weight`。最后层 KV 方案仍需要对每个配对端点各做 JVP 和 VJP，但不会像“全部层 KV”那样让方向变量与反向残差覆盖每一层。

## 验证

```bash
source activate.sh
pytest -q src/openpi/training/psa_test.py
```

测试覆盖：

1. cached prefix-KV suffix forward 与原 joint forward 数值等价；
2. 相同配对产生零 \(\Delta z\)、零能量与零 surrogate；
3. PSA surrogate 可被外层 NNX 参数反向且梯度有限；
4. 非线性 toy policy 上的 surrogate 梯度精确等于 frozen \(J^\top J\Delta z\)。
