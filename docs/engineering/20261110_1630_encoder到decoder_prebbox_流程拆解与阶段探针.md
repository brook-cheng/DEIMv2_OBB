# Encoder→Decoder pre_bboxes：流程拆解与阶段探针

> **结果更新 / Results**: 四组 detector 与 P8/P9 结果见 [20261110_1750_四组detector与P8P9结果.md](20261110_1750_四组detector与P8P9结果.md)。


**时间**：2026-11-10 16:30
**模型**：`dota15_sp_ft_rep3/best_stg2.pth`（DINOv3 ViT-S/16plus，1024，16 类，epoch 186）
**数据**：DOTA-v1.5 val，5297 patch / 64,514 非 difficult GT
**目的**：从 `encoder select_topk` 到 decoder L0 的 `pre_bboxes` / `inter_ref_bbox` 逐段拆解模型结构与张量流，插入阶段探针，定位首层内部真正的损失点。

> 本文中英对照；代码/表格只保留一份。E1–E6 验证方案已记录在上一份证据报告，本文先聚焦“结构拆解 + 阶段探针”。

## 0. 结论先行 / TL;DR

- 在 encoder 参考框覆盖的 **<16px** GT 中，同一 query 的覆盖率为：

```text
encoder ref 100%
→ L0 pre_bboxes 82.4%     （净损失 17.6%）
→ L0 inter_ref_bbox 52.4% （净损失 30.0%，其中 lost 38.8% / gained 8.8%）
→ final 53.0%             （基本不变）
```

- **主要损失不在 attention / pre_bbox_head，而在 `pre_bboxes → inter_ref_bbox` 的 FDR/回归分支**：`dec_bbox_head` + `dec_angle_head` → `Integral` → `distance2bbox_obb`。
- 这比之前“L0 丢失 46%”的结论更进一步：把第一层内部的 46% 拆成“pre-head 前 17.6% + FDR 30%”。
- 下一步应直接对 FDR 分支做分解：xywh 漂移 vs 角度漂移、distribution 预测 vs GT 所需 distance、两个 head 的贡献。

## 1. 从 encoder select_topk 到 decoder pre_bboxes 的完整流程

![Stage flow / 阶段流程](../../figures/dota_diagnostics/fig_l0_stage_flow.png)

### 1.1 逐阶段表 / Stage table

| 阶段 | 操作 | 具体结构/参数 | 输出张量 | 代码 |
|---|---|---|---|---|
| S0 | Backbone + STA adapter | DINOv3 ViT-S/16plus，hidden 256 | 3 个特征图 | `engine/deim/deim.py:31-35` |
| S1 | HybridEncoder | in_channels [256,256,256]，strides [8,16,32] | P3 128×128×256；P4 64×64×256；P5 32×32×256 | `engine/deim/hybrid_encoder.py:478-498` |
| S2 | `_get_encoder_input` | input_proj（Identity），flatten+concat | `memory` [B, 21504, 256]；`spatial_shapes` [[128,128],[64,64],[32,32]] | `deim_decoder.py:820-843` |
| S3 | valid mask + anchors | cached anchors [1,21504,5]，valid_mask | `memory = valid_mask * memory`；invalid anchor = inf | `deim_decoder.py:947-958` |
| S4 | `enc_score_head` | Linear(256, 16)（query_select_method=default） | `enc_logits` [B,21504,16] | `deim_decoder.py:587-590, 960` |
| S5 | `_select_topk` | default: top-300 by `logits.max(-1)` | selected memory/logits/anchors [B,300,...] | `deim_decoder.py:1002-1039, 963-965` |
| S6 | `enc_bbox_head` | MLP(256→256→256→5)，3 层；残差 + anchor | `enc_topk_bbox_unact` [B,300,5] | `deim_decoder.py:592-594, 967-969` |
| S7 | Decoder init | `content = enc_topk_memory.detach()`；`init_ref_points_unact = enc_topk_bbox_unact` | content [B,300,256]；refs [B,300,5] | `deim_decoder.py:987-1000, 1069-1072` |
| S8 | query embedding | `query_pos_head` MLP(4→256)；`query_angle_head` MLP(1→256) | pos/angle embedding [B,300,256] | `deim_decoder.py:282-300` |
| S9 | L0 self-attn | MultiheadAttention(256, 8 heads) | target [B,300,256] | `deim_decoder.py:304-335` |
| S10 | L0 cross-attn | MSDeformableAttention(256, 8 heads, 3 levels, points [3,6,3]) | target [B,300,256] | `deim_decoder.py:328-335` |
| S11 | **pre_bboxes** | `pre_bbox_head` MLP(256→256→256→4) + pre_angle_head MLP(256→256→256→1) | **`pre_bboxes` [B,300,5]** | `deim_decoder.py:337-343, 361-370, 626-631, 663-668` |
| S12 | **FDR / inter_ref_bbox** | `dec_bbox_head` MLP(→4×33)；`dec_angle_head` MLP(→33)；`Integral`；`distance2bbox_obb` | **`inter_ref_bbox` [B,300,5]**（L0 框） | `deim_decoder.py:343-347, 349-412` |
| S13 | 后续层 | layers 1–5 依次 refinement | final [B,300,5] | `deim_decoder.py:414-423` |

### 1.2 关键结构细节

- **Encoder feature resolution**：1024 输入时 P3=128×128，P4=64×64，P5=32×32；token 总数 **21,504**。
- **Top-k 是 class-agnostic**：`_select_topk:1010` 用 `outputs_logits.max(-1).values`；不是每类各取 top-k。
- **参考框是 anchor+回归**：anchor 为归一化 logit，`enc_bbox_head` 输出 5 维 delta；`sigmoid` 后得到 5D reference。
- **`pre_bboxes` 不是 L0 输出框**：它是 L0 attention 之后、FDR 之前的**初始框**：
  - `pre_bboxes` 4D 来自 `pre_bbox_head(output)+inverse_sigmoid(sigmoid(ref4))`；
  - angle 来自独立 `pre_angle_head` + `ref_dec_angle_detach`；
  - `pre_bboxes` 只在 5D 拼接后作为 `ref_points_initial` 送入 FDR；正常 `model(x)` 不返回它。
- **FDR 分支**：
  - `dec_bbox_head[0]` 输出 4×33 的 distribution → `Integral` 得到 4 个 distance；
  - `dec_angle_head[0]` 输出 33 → `Integral` 得到 1 个 dθ；
  - `distance2bbox_obb`：`distance.shape[-1]==5` 分支：
    ```python
    n_obbox_cxcywh = distance2bbox(points[..., :4], distance[..., :4], reg_scale)
    n_obboxes_angle = (points[..., 4:5] + distance[..., 4:5] / reg_scale) % pi
    n_obboxes = cat([n_obbox_cxcywh, n_obboxes_angle], -1)
    ```
- **LQE**：每层 `LQE(4,64,2,reg_max=32,num_reg_dist=5)` 基于 `pred_corners` 修正分类分数；影响分数/排序，不直接改框。

<small>流程重点：S5 的 top-k 是 class-agnostic；S11 的 `pre_bboxes` 是 FDR 的初始参考框，不是最终 L0 框；S12 才通过 dec_bbox_head/dec_angle_head + Integral + distance2bbox_obb 生成 L0 的 `inter_ref_bbox`。因此“L0 丢失”可能发生在 S11 前，也可能发生在 S11→S12。</small>

## 2. 插入的阶段探针 P6/P8

### 2.1 探针设计

现有探针只记录了 encoder ref 和 L0 `inter_ref_bbox`，无法区分 S11 和 S12。新增 `dota_l0_stage_probe.py`：

- 对每个 GT，先在 encoder 300 个参考框中选最佳 query `q`；
- 对**同一 query q**，记录：
  - `enc_iou`：encoder 参考框 vs GT；
  - `pre_iou`：decoder L0 `pre_bboxes` vs GT；
  - `l0_iou`：decoder L0 `inter_ref_bbox` vs GT；
  - `final_iou`：最终层框 vs GT。
- `pre_bboxes` 获取方式：hook `pre_bbox_head` / `pre_angle_head` 输出，再按 `deim_decoder.py:337-370` 公式重组；验证其与模型实际送入 `distance2bbox_obb` 的 `ref_phys0` **max diff 0.0**。
- 全量 val：64,514 GT，5297 patch，单次前向（不改权重、不训练）。

### 2.2 阶段结果（同 query，阈值 0.5）

| 组别 | encoder 覆盖 GT | pre_bboxes 覆盖 | L0 inter_ref_bbox 覆盖 | final 覆盖 | enc→pre 净损失 | pre→L0 净损失 |
|---|---:|---:|---:|---:|---:|---:|
| <16px | 25,225 | 82.4% | **52.4%** | 53.0% | 17.6% | **30.0%** |
| ≥16px | 30,955 | 93.6% | 80.1% | 80.2% | 6.4% | 13.5% |
| 全部 GT | 56,180 | 88.6% | 67.7% | 68.0% | 11.4% | 20.9% |

逐阶段细节（同 query，<16px，encoder 覆盖集合）：

| 阶段转换 | lost | gained | 说明 |
|---|---:|---:|---|
| encoder ref → pre_bboxes | 17.6% | — | attention + pre_bbox_head/angle |
| pre_bboxes → L0 inter_ref_bbox | **38.8%** | **8.8%** | **FDR/dec_bbox_head/dec_angle_head 主导** |
| L0 inter_ref_bbox → final | 0.7% | ~ | 后续层基本不变 |

中位 IoU（同 query，<16px encoder 覆盖集合，n=25,225）：

```text
enc_iou   0.744
pre_iou   0.741
l0_iou    0.573
final_iou 0.597
```

<small>阶段结果：<16px 中，encoder→pre 净损失 17.6%（attention/pre-head），pre→L0 净损失 30.0%（FDR 分支，lost 38.8%/gained 8.8%），L0→final 几乎不变。中位 IoU 从 0.744（enc）到 0.741（pre），再掉到 0.573（L0）。所以主要问题缩小到 FDR/回归分支，而不是 attention/pre_bbox_head。</small>

![Stage coverage / 阶段覆盖](../../figures/dota_diagnostics/fig_l0_stage_coverage.png)

## 3. 下一层探针：拆解 FDR 分支

### 3.1 为什么还需要拆

`pre_bboxes→inter_ref_bbox` 内部还有 4 个可能环节：

1. `dec_bbox_head` 4D distribution（cx,cy,w,h）
2. `dec_angle_head` 1D distribution（dθ）
3. `Integral` + `project` / `reg_scale` 的距离解码
4. `distance2bbox_obb` 的 OBB 组合（角度单位、mod π、w/h 顺序）

需要把“FDR 分支的 30% 净损失”继续拆成 xywh / angle / 解码。

### 3.2 探针 P8a：pre→L0 分量漂移

对每个 encoder 覆盖的 GT、同一 query q：

- `B_pre = pre_bboxes[q]`、`B_l0 = inter_ref_bbox[q]`；
- 分解：
  - Δcenter（按 GT 对角线归一化）
  - Δlog(w)、Δlog(h)
  - Δθ（mod π）
  - 长短边翻转（w/h swap）
- 统计：中位/95 分位漂移；按尺寸/类别；ΔIoU 与各分量的相关性。

**判定**：
- 角度项主导 → 解耦角度流/角度回归问题；
- w/h 主导 → 尺寸 regression / distribution 问题；
- center 主导 → offset regression 问题；
- 三者均匀 → FDR 整体解码/尺度问题。

### 3.3 探针 P8b：head 分离反事实

在同一 query 上，构造三个无训练变体：

1. 用 `pre_bboxes` 的 xywh + FDR 的 angle；
2. 用 FDR 的 xywh + `pre_bboxes` 的 angle；
3. 用 `pre_bboxes` 完全替代 FDR（identity）。

比较 L0/final 的 coverage@0.5 或 AP（可用 stage probe 的 GT 匹配）。

**判定**：哪一种替换能恢复覆盖，就指向对应 head/分量。

### 3.4 探针 P8c：distance 与 GT 所需距离对比

- 取 `distance`（Integral 后的 5 维）与 `distance2bbox_obb` 输入 `ref_phys`；
- 对同一 query，计算从 `ref_phys` 到 GT 所需的 distance（用 `bbox2distance_obb` 或反解）；
- 比较预测 distance vs 所需 distance，检查：
  - 系统性偏差（整体偏大/偏小）；
  - 角度距离偏差/符号；
  - 分布 bin 的 truncation（reg_max 边界）。
- 按尺寸/长宽比分层。

### 3.5 探针 P8d：angle 分支专项

- 比较 `pre_angle`、FDR angle、GT angle；
- 统计 Δθ、长宽比/近方形条件（近方形角度病态，单独看）；
- 若角度错误集中在某类/某长宽比，检查 `dec_angle_head`/`decouple_angle_layers`。

### 3.6 探针 P9：LQE/分数是否影响

当前 coverage 是 class-agnostic，不受分类分数影响；但最终 AP 还受 LQE/分数影响。后续用 `pre_scores` / LQE 前后分数、匹配 query 排名，判断“框恢复但分数不够”的情况。

<small>下一层探针：P8a 分量漂移（center/w/h/θ）、P8b head 分离反事实、P8c 预测 distance vs GT 所需 distance、P8d 角度专项、P9 LQE/分数。这些都在同一 query 上做，不需要训练。</small>

## 4. 当前证据下的结构定位

```text
encoder ref (100%)
  │  attention + pre_bbox_head/pre_angle_head: 净损失 17.6%
  ▼
pre_bboxes (82.4%)
  │  FDR: dec_bbox_head + dec_angle_head + Integral + distance2bbox_obb
  │  净损失 30.0%  ← 主要损失
  ▼
inter_ref_bbox (52.4%)
  │  layers 1-5: ~0
  ▼
final (53.0%)
```

**初步结论**：小目标损失主要不是“top-k 选不出参考框”，也不是“attention/pre_bboxes 阶段”，而是 **pre_bboxes 之后、inter_ref_bbox 之前的 FDR/回归分支**。下一步应在该分支内部继续拆分 xywh / angle / distance 解码。

<small>结构定位：encoder 参考框 100% → pre_bboxes 82.4% → inter_ref_bbox 52.4% → final 53.0%；主要损失在 FDR 分支。下一步拆 xywh/angle/distance 解码，而不是继续在 attention 或 top-k 上找原因。</small>

## 5. 代码引用

| 项目 | 文件:行号 |
|---|---|
| `_get_encoder_input` | `engine/deim/deim_decoder.py:820-843` |
| `_generate_anchors` | `engine/deim/deim_decoder.py:845-899` |
| `_get_decoder_input` / valid mask / enc_topk | `engine/deim/deim_decoder.py:901-1000` |
| `_select_topk` | `engine/deim/deim_decoder.py:1002-1039` |
| `enc_score_head` / `enc_bbox_head` | `engine/deim/deim_decoder.py:587-594` |
| `query_pos_head` / `query_angle_head` | `engine/deim/deim_decoder.py:629-631, 666-668` |
| Decoder layer forward / attention | `engine/deim/deim_decoder.py:246-374` |
| `pre_bboxes` / `pre_angle` | `engine/deim/deim_decoder.py:337-370, 626-631, 663-668` |
| `dec_bbox_head` / `dec_angle_head` | `engine/deim/deim_decoder.py:632-680` |
| FDR / `distance2bbox_obb` | `engine/deim/deim_decoder.py:386-412`；`engine/deim/dfine_utils.py:194-235` |
| `Integral` | `engine/deim/dfine_decoder.py:320-342` |
| Stage probe script | `tools/analysis/dota_study/dota_l0_stage_probe.py` |
| Stage summary script | `tools/analysis/dota_study/summarize_l0_stage.py` |
| Stage figures | `figures/dota_diagnostics/fig_l0_stage_flow.png`、`fig_l0_stage_coverage.png` |
