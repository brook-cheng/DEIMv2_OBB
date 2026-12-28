# 方案 D5：DPGS-inspired tiny-anchor query quota（review）

**日期**：2026-12-27
**来源调研**：`20261227_小目标检测_DETR方向与代表性方法_补充调研.md`（Revive-DETR, BMVC 2026, DPGS；DQ-DETR/D3Q/BUTR 动态 query 脉络）
**状态**：代码与 CPU 契约测试完成；未启动 GPU 训练（当前 90-epoch 重跑占用 GPU0/1/2）。
**基线**：`configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml`（90 epoch 统一 schedule）。

## 1. 动机与设计

Revive-DETR 认为 tiny 目标在 query selection 时会被较大目标/背景响应挤压；DPGS 用空间先验 + 几何线索给 tiny 对象独立 query 配额。本方案在 DEIM 固定 300 query 的约束下实现无参数适配版：

- **总 query 数不变**：仍为 `num_queries=300`；
- 对每个样本，先按 baseline 默认分数 `max_class_logit` 排序；
- 将 anchor 先验 `max(w,h)=max(sigmoid(anchors[...,2:4])) <= 0.08` 的 token 视为 tiny-prior token；
  在 baseline 的 anchor prior（P3/P4/P5 = 0.05/0.1/0.2）下，`0.08` 等价于只把最高分辨率 P3 的 anchor 归入 tiny 配额；
- 预留 `n_tiny = round(topk * tiny_ratio)` 个名额（默认 0.25 → 75/300），从有效 tiny-prior token 中按分数选；
- 其余名额从所有有效 token 中**排除已选者**后按分数补齐；不足时按确定性排序回退；无效 anchor（+inf/非有限）不参与有效池；
- 仅使用 `enc_score_head` 输出和已缓存的 anchors，**无新增参数、无新增 loss、无新输出键**；
- 只有当 `tiny_query_quota=True` 时走新选择路径；默认 False，旧路径完全不变；
- 只允许与 `query_select_method='default'` 搭配（`one2many/agnostic` 分数语义不同），避免误配置。

## 2. 配置

新配置：`configs/custom_obb/dota15/s_fz_rep3_cls6_168_d5_dpgs.yml`

- `output_dir: ./outputs/dota15_cls6_s_fz_d5_dpgs`
- `DEIMTransformer.tiny_query_quota: True`
- `DEIMTransformer.tiny_query_ratio: 0.25`
- `DEIMTransformer.tiny_query_size_threshold: 0.08`
- 其它配置/数据/90 epoch schedule/loss 与 baseline 一致；独立配置、一次只改这一项。

## 3. 代码与测试

- 新模块：`engine/deim/tiny_query_quota.py`
  - `allocate_tiny_quota_indices(enc_scores, anchors_logits, topk, tiny_ratio=0.25, size_threshold=0.08, eps=1e-6) -> (indices, tiny_mask)`
  - `@register() TinyQueryQuotaSelector`（无参数 nn.Module 门面，state_dict 为空）。
- 接入：`engine/deim/deim_decoder.py`
  - `DEIMTransformer.__init__` 新增 `tiny_query_quota=False, tiny_query_ratio=0.25, tiny_query_size_threshold=0.08`；
  - `_get_decoder_input` 在 quota 开启时调用 `allocate_tiny_quota_indices` 后按返回索引 gather memory/logits/anchors（新增 `_select_topk_by_indices`）；其余前向/输出不变。
- 导出注册：`engine/deim/__init__.py` 导入 `TinyQueryQuotaSelector`。
- 契约测试：
  - `test/contracts/test_next_tiny_query_quota.py`：11 个模块测试（配额数量/排序/唯一性、按图 anchor prior、HBB/OBB、无效 anchor、确定性 tie-break、P3/300 query 真实规模、注册/校验等）。
  - `test/contracts/test_next_tiny_query_quota_integration.py`：3 个集成测试（默认 false 与省略参数输出一致；quota=True 时实际调用分配函数、topk/超参数正确、eval 输出形状/有限；无效参数抛 ValueError；配置加载与 baseline 文本未改）。
- 本地结果：`run_next_tests.py test_next_tiny_query_quota test_next_tiny_query_quota_integration` → **14/14 passed**；`YAMLConfig` 解析通过。

## 4. 风险 / 后续

- 未训练，不声称已有 AP 收益。
- 关键超参数：`tiny_ratio`（0.25 → 75 slots）、`size_threshold=0.08`（仅 P3 先验）；不同数据/尺度分布需调。
- 这是 **无学习近似 DPGS**：原论文还包含 learned shadow Gaussian prior 与 Laplacian curvature stream；本实现只保留"tiny 专用配额 + 不重复选择的全局补足"这一最可落地部分。它和 D6（TASI 注入）可分开消融，也可后续叠加。
- 对 our small_cls6：若 P3 的 top-score 已被全局 top-k 选中，则配额只是重新排序/保证数量，实际新增的 P3 token 数取决于 `tiny_ratio` 与分数分布；需在训练后检查选中的 level 分布与 APvt/APt 分桶。

## 5. 复现实验准备（待 GPU 空闲）

```bash
python tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d5_dpgs.yml --seed=0
```
