# 方案 D4：Gaussian-OBB 微小目标匹配与辅助损失（review）

**日期**：2026-12-27
**来源调研**：`20261227_小目标检测_DETR方向与代表性方法_补充调研.md`（RFLA / NWD / DotD；MaLoFlowDet 的几何一致性提示）
**状态**：代码与 CPU 契约测试完成；未启动 GPU 训练（当前 168 GPU0/1/2 正被 90-epoch 重跑占用，不干扰现有实验）。
**基线**：`configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml`（90 epoch 统一 schedule）。

## 1. 设计

将每个 OBB `(cx, cy, w, h, θ)`（归一化 cxcywh，物理角 θ∈[-π/2,π/2) 或 π 周期）视为二维高斯：

```text
μ = (cx, cy)
Σ = R(θ) diag((w/2)^2, (h/2)^2) R(θ)^T
```

- **匹配代价**：`HungarianMatcher` 对 OBB 增加 `cost_gaussian * (1 - exp(-W2 / size_norm))`。
  `W2` 为二维高斯 Wasserstein-2 距离（非平方，闭式 2×2 Bures 项，无特征分解）。
- **辅助损失**：`DEIMCriterion.loss_boxes` 对匹配上的 `(pred, target)` 对增加
  `loss_gaussian = mean(1 - exp(-W2 / size_norm))`；现有 `losses` 循环会将其自动应用到
  main/pre/aux/encoder aux 输出（按 `weight_dict['loss_gaussian']` 加权）。
- **默认关闭**：`cost_gaussian=0.0`、`use_gaussian_loss=False` 时无额外计算/不改输出；
  仅新配置启用，baseline/既有方向配置不变。
- **尺度归一化**：`gaussian_size_norm=0.03`（归一化坐标；约 30px@1024 / 近小目标尺度），
  相对绝对 W2 更强调微小框中心/尺度/角度误差；`W2` 对旋转角 π 周期。
- 不修改 backbone/encoder/decoder 层、query 数、anchor、角度分支或 OBB 契约。

## 2. 配置

新配置：`configs/custom_obb/dota15/s_fz_rep3_cls6_168_d4_gauss.yml`

- `output_dir: ./outputs/dota15_cls6_s_fz_d4_gauss`
- `DEIMCriterion.weight_dict` 增加 `loss_gaussian: 2`
- `DEIMCriterion.use_gaussian_loss: true`、`gaussian_size_norm: 0.03`
- `DEIMCriterion.matcher.cost_gaussian: 2.0`、`gaussian_size_norm: 0.03`
- 其余 90 epoch schedule、数据、优化器、loss 权重与 baseline 一致；一次只改该方案。

## 3. 代码与测试

- 新模块：`engine/deim/obb_gaussian.py`（`obb_to_gaussian`、`gaussian_wasserstein_distance`、
  `gaussian_nwd_matrix`、`gaussian_obb_loss` 等）。
- 接入：`engine/deim/matcher.py`（可选 `cost_gaussian` / `gaussian_size_norm`；仅在 OBB 模式生效）、
  `engine/deim/deim_criterion.py`（可选 `use_gaussian_loss` / `gaussian_size_norm`）。
- 契约测试：
  - `test/contracts/test_next_gaussian_obb.py`：6 个模块级测试（解析轴对齐 W2、对称/周期/极小框、
    旋转数值梯度、NWD 矩阵范围/空输入、loss reduction/backward 等）。
  - `test/contracts/test_next_gaussian_obb_integration.py`：3 个集成测试（默认关闭路径一致；
    matcher 正常返回有效匹配；criterion 可选 `loss_gaussian` 有限、GT 匹配为 0、偏移增大、梯度有限；
    配置启用且 baseline YAML 未改动）。
- 本地运行（`imw` 环境，torch 2.4.0 CPU；仅 stub `faster_coco_eval`/`calflops` 无关依赖）：
  `run_next_tests.py test_next_gaussian_obb test_next_gaussian_obb_integration` → **9/9 passed**。
- `py_compile` 新模块/改动文件通过；`YAMLConfig` 解析通过。

## 4. 风险 / 后续

- 这是新方向的第一版；未做 GPU 训练，不声称已有 AP 收益。
- 主要风险：NWD 尺度项 `size_norm`、`cost_gaussian`/`loss_gaussian` 权重需在 small_cls6 验证；
  匹配代价对 Hungarian 分配可能产生 non-trivial 变化，需固定 seed 对照 baseline。
- 与 RFLA/NWD 原论文的 anchor-based 分配不同：这里是 DETR global matching + OBB Gaussian 距离，
  属于针对本项目的适配；不直接替换现有 ProbIoU/angle loss。
- **并发提交说明**：集成过程中另一个并发会话的 tracker 提交 `802820c` 已包含 `matcher.py` /
  `deim_criterion.py` 的初版 D4 修改；本方案级提交补齐模块、配置、测试、文档和 matcher 初始化顺序修正。
  不改写该共享历史。

## 5. 复现实验准备（待 GPU 空闲）

```bash
python tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d4_gauss.yml --seed=0
```

（不要在当前 90-epoch 重跑期间启动；输出目录独立 `outputs/dota15_cls6_s_fz_d4_gauss`。）
