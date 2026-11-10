# Encoder→Decoder First-Layer Small-Object Loss: Code-Level Evidence and Verification Design (v2, bilingual)

> **后续阶段探针 / Follow-up stage probe**: [20261110_1630_encoder到decoder_prebbox_流程拆解与阶段探针.md](20261110_1630_encoder到decoder_prebbox_流程拆解与阶段探针.md) — same-query 分解显示 pre_bboxes→inter_ref_bbox（FDR 分支）是主要损失点（<16px 净损失 30.0%）。

# Encoder→Decoder 首层小目标损失：代码级证据与验证设计（v2，中英对照）

**Time / 时间**: 2026-11-10 12:10（bilingual merge / 中英合并）
**Review feedback addressed / 对应审阅意见**: (1) structure/code-level specificity; (2) direct visual evidence of the encoder→L0 change; (3) metric definitions tied to code; (4) reliability argument focused on the main claim; (5) direct inference-to-experiment links with detailed designs.
**对应审阅意见**：(1) 精确到模型结构与代码；(2) 直接展示 encoder→L0 变化过程的可视化；(3) 指标定义对应具体代码；(4) 可靠性论证只围绕主结论；(5) 推论与验证实验直接建立联系。

**Model / 模型**: `outputs/dota15_sp_ft_rep3/best_stg2.pth` (DINOv3 ViT-S/16plus, 1024, 16 classes, epoch 186)
**Data / 数据**: DOTA-v1.5 val, 5297 patches / 64,514 non-difficult GT
**Status / 状态**: authoritative audit; supersedes `20261109_1830` version. / 最终审计版本，替代 `20261109_1830` 版本。

## 0. Corrected conclusion and probe fix / 修正后的结论与探针修复

### 0.1 Precise supported statement / 可被证据支持的精确结论

**English**

> In the encoder top-k stage, the selected 300 reference boxes spatially cover 83.0% of <16px GTs. After decoder layer 0, only 53.9% of those encoder-covered small GTs remain covered; 46.1% are lost at layer 0, and only 3.7% of the lost ones are recovered by later layers. The remaining error is localization-dominated. Therefore decoder layer 0 is the leading suspect for the small-object gap.

**中文**

> 在 encoder top-k 阶段，选出的 300 个参考框在空间上覆盖了 **83.0%** 的 <16px GT。经过 decoder 第一层后，这些已被覆盖的小目标只有 **53.9%** 仍被覆盖；**46.1%** 在 L0 丢失，且丢失的只有 **3.7%** 能被后续层恢复。剩余错误以定位错误为主。因此 decoder 第一层是当前小目标差距的首要嫌疑点。

**Not supported by current evidence / 当前证据不支持的说法:**

- “mAP drops after the first decoder”: per-layer mAP50 is 47.45 at L0 → 52.45 at L5; mAP **increases**. The drop is in *coverage*, not mAP.
- “decoder 第一层后 mAP 明显下降”：逐层 mAP50 是 L0 47.45 → L5 52.45，mAP **上升**；下降的是 **coverage（候选覆盖）**，不是 mAP。
- “Encoder has sufficient small-object **class** feature information”: current encoder measurement is class-agnostic reference-box coverage; no encoder class-aware AP was measured.
- “encoder 已有足够的小目标**类别**特征信息”：当前 encoder 测量的是 class-agnostic 参考框覆盖，没有测 encoder 类别 AP。
- “First-layer loss is proven causal”: the evidence is observational; causal proof needs E1–E3 below.
- “第一层损失已被证明是因果”：现有证据是观察性的；因果证明需要后文的 E1–E3。

### 0.2 Probe fidelity issue found and fixed / 发现并修复的探针问题

**English**

During the review preparation we discovered that the earlier manual encoder probe missed the model's `valid_mask * memory` step (`deim_decoder.py:958`). It was corrected, and the corrected probe now reproduces the model's actual `_get_decoder_input` output:

- encoder reference boxes vs model `init_ref_points_unact`: **max diff 0.0**
- probe final decoder boxes/logits vs normal `model(x)` output: **max diff 0.0**

The corrected results are essentially unchanged for the main conclusion (<16px encoder coverage 82.9% → **83.0%**; layer-0 loss 46.1% → **46.1%**). All numbers in this report use the corrected probe.

**中文**

准备审阅材料时发现：原先手工复现的 encoder 探针漏掉了模型中的 `valid_mask * memory`（`deim_decoder.py:958`）。修正后，探针与模型真实路径完全一致：

- encoder 参考框 vs 模型 `init_ref_points_unact`：**最大差 0.0**
- 探针的最终 decoder 框/logits vs 正常 `model(x)` 输出：**最大差 0.0**

修正后主结论基本不变：<16px 的 encoder 覆盖 82.9%→**83.0%**，L0 丢失 46.1%→**46.1%**。本文全部使用修正后的数据。

## 1. Problem point mapped to model structure / 问题点与模型结构对应

### 1.1 Pipeline and probe points / 模型路径与探针位置

![Model pipeline and probe points / 模型结构与探针位置](../../figures/dota_diagnostics/fig_encoder_decoder_process_schematic.png)

**English**

Model path (`engine/deim/deim.py:31-35`):

```python
x = self.backbone(x)         # DINOv3 ViT-S/16plus
x = self.encoder(x)          # HybridEncoder -> P3/P4/P5 feature maps
x = self.decoder(x, targets) # DEIMTransformer -> query prediction
```

`DEIMTransformer.forward` produces the decoder initial reference points and runs the decoder (`engine/deim/deim_decoder.py:1041-1095`). The relevant structure:

1. **HybridEncoder output**: three feature maps P3/P4/P5; see `engine/deim/hybrid_encoder.py:478-498`.
2. **Encoder top-k + reference boxes**: `engine/deim/deim_decoder.py:947-1000`:
   ```python
   anchors = self.anchors
   valid_mask = self.valid_mask
   memory = valid_mask.to(memory.dtype) * memory          # :958
   enc_outputs_logits = self.enc_score_head(memory)       # :960
   enc_topk_memory, enc_topk_logits, enc_topk_anchors = self._select_topk(
       memory, enc_outputs_logits, anchors, self.num_queries)   # :963-965
   enc_topk_bbox_unact = self.enc_bbox_head(enc_topk_memory) + enc_topk_anchors  # :967-969
   ```
   `_select_topk` (`:1002-1039`) uses top-k of `outputs_logits.max(-1).values` (class-agnostic max score).
3. **Decoder layer 0**: `engine/deim/deim_decoder.py:304-423`:
   - layer loop starts at `:304`;
   - first-layer `pre_bboxes` from `pre_bbox_head` at `:337-343`;
   - OBB refinement `inter_ref_bbox = distance2bbox_obb(ref_phys, distance, reg_scale)` at `:400-412`;
   - layer outputs collected at `:414-420`;
   - normal eval breaks at the final layer (`:422-423`), so the first-layer output is not exposed by the standard `model(x)` API.

**Probe points**:
- **A**: the 300 selected encoder reference boxes (`enc_topk_bbox_unact` → sigmoid → pixel), from `:967-969`.
- **B**: the same query index's decoder L0 box (`out_bboxes[0]` from the first decoder layer after `:400-412`), collected by the analysis-only `inner.training=True` path. No weights change.

**中文**

模型主路径（`engine/deim/deim.py:31-35`）：

```python
x = self.backbone(x)         # DINOv3 ViT-S/16plus
x = self.encoder(x)          # HybridEncoder -> P3/P4/P5 特征图
x = self.decoder(x, targets) # DEIMTransformer -> query 预测
```

`DEIMTransformer.forward` 生成 decoder 初始参考点并运行 decoder（`engine/deim/deim_decoder.py:1041-1095`）。相关结构：

1. **HybridEncoder 输出**：3 个特征图 P3/P4/P5，见 `engine/deim/hybrid_encoder.py:478-498`。
2. **Encoder top-k + 参考框**：`engine/deim/deim_decoder.py:947-1000`：
   - `:958` 用 `valid_mask * memory`；
   - `:960` 计算 `enc_score_head`；
   - `:963-965` 调用 `_select_topk` 选 300 个 token；
   - `:967-969` 用 `enc_bbox_head(topk_memory) + topk_anchors` 得到参考框。
   `_select_topk`（`:1002-1039`）按 `outputs_logits.max(-1).values` 取 top-k（class-agnostic 最大类分数）。
3. **Decoder 第一层**：`engine/deim/deim_decoder.py:304-423`：
   - 层循环从 `:304` 开始；
   - 第一层 `pre_bboxes` 来自 `pre_bbox_head`，`:337-343`；
   - OBB refinement：`inter_ref_bbox = distance2bbox_obb(ref_phys, distance, reg_scale)`，`:400-412`；
   - 每层输出收集：`:414-420`；
   - 正常 eval 在最后一层 `break`（`:422-423`），因此标准 `model(x)` 不暴露第一层输出。

**探针位置**：
- **A**：300 个 encoder 参考框（`enc_topk_bbox_unact` → sigmoid → 像素坐标），来自 `:967-969`。
- **B**：同一 query index 的 decoder L0 框（第一层 `inter_ref_bbox`，`:400-412`），由分析脚本的 `inner.training=True` 路径收集；不改权重。

### 1.2 Why this is a first-layer question / 为什么这是“第一层”问题

**English**: The encoder produces **reference boxes**, not final class-specific detections. The decoder consumes these references and refines them. The measured transition asks: if an encoder reference already covers a GT, does the decoder's first refinement preserve that coverage? The answer is no for a large fraction of small GTs, which localizes the loss to the encoder→L0 interface / first refinement.

**中文**：Encoder 产出的是**参考框**，不是最终类别检测。Decoder 消费这些参考框并做 refinement。我们测的转移问题是：**如果 encoder 参考框已经覆盖某个 GT，decoder 的第一次 refinement 是否仍保持覆盖？** 对小目标，很大一部分没有保持住，这把损失定位到 encoder→L0 接口 / 第一层 refinement。

## 2. Metric definitions tied to code / 指标定义与代码对应

### 2.1 Decoder coverage (`cov@IoU0.5`)

**English**

Computed by `tools/analysis/dota_study/dota_probe_layers.py`:

- layer outputs collected at `:154-173` (inner decoder with `training=True`);
- per-layer top-300 predictions saved at `:175-196`;
- for each GT, best IoU over the 300 top-k queries at layer ℓ is computed at `:199-228`.

```python
# tools/analysis/dota_study/dota_probe_layers.py (paraphrased, lines 199-228)
for layer in range(L):
    best_iou = max(poly_iou(query_box, gt_corners) for query_box in top_boxes[layer])
    row["layer_iou"].append(best_iou)
```

Definition: `cov@0.5` = fraction of GTs with best class-agnostic query IoU ≥ 0.5 at that layer. It is **not mAP**, does not use class/score ranking, and uses an oracle best query per GT.

**中文**

由 `tools/analysis/dota_study/dota_probe_layers.py` 计算：

- 在 `:154-173` 用 `inner.training=True` 收集每一层输出；
- 在 `:175-196` 保存每层 top-300 预测；
- 在 `:199-228` 对每个 GT 计算该层 300 个 query 中的最佳 IoU。

定义：`cov@0.5` = 最佳 class-agnostic query IoU ≥ 0.5 的 GT 比例。**它不是 mAP**，不考虑类别与分数排序，是对每个 GT 取 oracle 最佳 query。

### 2.2 Encoder reference coverage (`ref cov@IoU0.5`)

**English**

Computed by `tools/analysis/dota_study/dota_encoder_topk.py:117-128`:

```python
valid_mask = dtrans.valid_mask
if anchors.shape[0] == 1 and memory.shape[0] > 1:
    anchors = anchors.repeat(memory.shape[0], 1, 1)
memory = valid_mask.to(memory.dtype) * memory        # mirrors deim_decoder.py:958
logits = dtrans.enc_score_head(memory)
scores = logits.max(-1).values
_, topk_ind = torch.topk(scores, topk, dim=-1)
topk_anchors = anchors.gather(...)
topk_memory = memory.gather(...)
ref_unact = dtrans.enc_bbox_head(topk_memory) + topk_anchors
ref = torch.sigmoid(ref_unact)
```

Then `xywhr_to_xyxyxyxy` converts to corners and IoU is computed against GT. Definition: `ref cov@0.5` = fraction of GTs with best IoU over the 300 **encoder reference boxes** ≥0.5. These are anchor+regression reference boxes, not semantic detections; the selection itself is class-agnostic (`_select_topk:1010` uses `max(-1)`).

**中文**

由 `tools/analysis/dota_study/dota_encoder_topk.py:117-128` 计算。探针严格按模型真实路径：`valid_mask*memory`（与 `deim_decoder.py:958` 一致）→ `enc_score_head` → top-300 → `enc_bbox_head(topk_memory)+topk_anchors` → sigmoid；再用 `xywhr_to_xyxyxyxy` 转四角点并和 GT 算 IoU。

定义：`ref cov@0.5` = 300 个 **encoder 参考框**中最佳 IoU ≥0.5 的 GT 比例。这些是 anchor+回归得到的参考框，不是语义检测；top-k 选择本身也是 class-agnostic（`_select_topk:1010` 用 `max(-1)`）。

### 2.3 Transition analysis / 转移统计

**English**

`tools/analysis/dota_study/analyze_encoder_decoder_transition.py`:

1. Align encoder rows and decoder coverage rows by `(patch, class, rounded short/long/angle/aspect)`; **64,514/64,514 matched**.
2. For each GT, encoder coverage uses the **best IoU over its 300 encoder reference boxes**; `encoder-covered` means that best IoU ≥ threshold.
3. Decoder coverage at a layer uses the **best IoU over that layer's 300 top-k decoder queries** (class-agnostic, score-agnostic). This is **best-query coverage, not same-query tracking**.
4. `L0 covered` means the best L0-query IoU ≥ threshold; `final covered` means the best final-layer query IoU ≥ threshold.
5. `lost@L0` = encoder-covered but not L0-covered; `recovered` = among lost GTs, final-covered again.
6. Report at threshold 0.5 and repeat at 0.3/0.7 for sensitivity.

**中文**

`tools/analysis/dota_study/analyze_encoder_decoder_transition.py`：

1. 按 `(patch, 类别, 四舍五入的 short/long/angle/aspect)` 对齐 encoder 行与 decoder coverage 行；**64,514/64,514 全部匹配**。
2. 对每个 GT，encoder 覆盖取其在 **300 个 encoder 参考框中的最佳 IoU**；最佳 IoU ≥ 阈值记为 `encoder-covered`。
3. decoder 某层覆盖取该层 **300 个 top-k decoder query 中的最佳 IoU**（class-agnostic、score-agnostic）；这是 **best-query 覆盖，不是同一 query 追踪**。
4. `L0 covered` 指 best L0-query IoU ≥ 阈值；`final covered` 指 best final-query IoU ≥ 阈值。
5. `lost@L0` = encoder-covered 但非 L0-covered；`recovered` = 丢失后最终又覆盖的比例。
6. 主表用阈值 0.5，再用 0.3/0.7 做敏感性。

### 2.4 Visual probe / 可视化探针

**English**: `tools/analysis/dota_study/vis_encoder_decoder_boxes.py` reproduces the encoder top-k path, runs the same query index through decoder L0, and draws green GT / blue encoder reference (thick = covering) / red lost reference / yellow same-query L0 box.

**中文**：`tools/analysis/dota_study/vis_encoder_decoder_boxes.py` 按模型真实路径复现 encoder top-k 参考框，把同一 query index 送入 decoder 第一层；绘制绿色 GT、蓝色 encoder 参考框（粗线为覆盖 GT 的框）、红色为 L0 丢失的参考框、黄色为同一 query 的 L0 框。

## 3. Visual evidence of the process / 过程可视化证据

### 3.1 Schematic and lost cases / 结构示意与丢失案例

![Model pipeline and probe points / 模型结构与探针位置](../../figures/dota_diagnostics/fig_encoder_decoder_process_schematic.png)

![Lost cases / 丢失案例总览](../../figures/dota_diagnostics/fig_evidence_lost_cases.png)

**English**: Each panel is half full patch + half zoom around GT. Colors: green = GT; blue = encoder top-k reference(s); red = encoder reference that covered GT but lost coverage at L0; yellow = same query's L0 box. Captions give `refIoU`, `L0IoU`, GT short side.

**中文**：每个面板左半为完整 patch，右半为 GT 附近放大。颜色：**绿=GT；蓝=encoder top-k 参考框；红=覆盖 GT 但在 L0 丢失的 encoder 参考框；黄=同一 query 的 L0 框**。标题中给出 `refIoU`、`L0IoU`、GT 短边尺寸。

Single cases / 单例：

![Lost small-vehicle / 小目标丢失](../../figures/dota_diagnostics/evidence_examples/lost_small-vehicle_P0003__1__0___0_0.png)

![Lost bridge / bridge 丢失](../../figures/dota_diagnostics/evidence_examples/lost_bridge_P1225__1__0___2472_0.png)

![Lost ship / ship 丢失](../../figures/dota_diagnostics/evidence_examples/lost_ship_P0019__1__2472___0_0.png)

Successful contrast / 成功对照（encoder 参考框和 L0 框都覆盖 GT）：

![Success / 成功案例](../../figures/dota_diagnostics/evidence_examples/success_small-vehicle_P0003__1__0___0_25.png)

### 3.2 Aggregate transition / 聚合转移统计

**Coverage definition / 覆盖定义**：对每个 GT `g` 和 IoU 阈值 `t`：

```text
encoder_covered(g; t) = 1[ max_{k=1..300} IoU(encoder_ref_k, g) >= t ]
l0_covered(g; t)      = 1[ max_{j=1..300} IoU(decoder_L0_query_j, g) >= t ]
lost_at_L0(g)         = encoder_covered(g; t) AND NOT l0_covered(g; t)
recovered(g)          = lost_at_L0(g) AND final_covered(g; t)
```

- **覆盖数** = 满足上述条件的 **GT 数量**，不是框数量；每个 GT 只计一次。
- **IoU** = 预测 OBB 四角点与 GT 四角点的多边形 IoU（`cv2.intersectConvexConvex` 交面积 / 并面积）。
- 两侧都取最佳 IoU：encoder 侧最佳参考框，decoder 侧最佳 top-k query；**不是同一 query 的配对**。
- 主表使用 `t = 0.5`；敏感性表用 `t = 0.3/0.7` 重新计算上述集合。

<small>覆盖定义：每个 GT 取 300 个 encoder 参考框中的最大 IoU，≥t 记为覆盖；decoder 取该层 300 个 query 中的最大 IoU，≥t 记为覆盖；两者均为 best-query，不是同一 query。覆盖数是 GT 个数，不是框数；IoU 是多边形 IoU。主表 t=0.5，敏感性 t=0.3/0.7。</small>

![Transition / 转移统计](../../figures/dota_diagnostics/fig_encoder_decoder_transition.png)

| Group / 组别 | encoder-covered / 覆盖数 | L0 covered / L0 仍覆盖 | Lost at L0 / L0 丢失 | Recovered / 恢复 | Final covered / final 覆盖 |
|---|---:|---:|---:|---:|---:|
| <16px | 25,225 | 53.9% | **46.1%** | **3.7%** | 54.8% |
| ≥16px | 30,955 | 81.9% | 18.1% | 4.8% | 81.6% |
| All GT / 全部 | 56,180 | 69.4% | 30.6% | 4.1% | 69.6% |

Threshold sensitivity for <16px / <16px 阈值敏感性：

| Threshold / 阈值 | encoder-covered | Lost at L0 | Recovered |
|---:|---:|---:|---:|
| 0.3 | 26,751 | 32.4% | 7.0% |
| 0.5 | 25,225 | 46.1% | 3.7% |
| 0.7 | 16,715 | 53.7% | 6.0% |

**English**: The loss is size-selective and present at all thresholds; <16px loss (46.1%) is much larger than ≥16px (18.1%).

**中文**：丢失具有尺寸选择性，且在 0.3/0.5/0.7 各阈值下都存在；<16px 丢失（46.1%）显著高于 ≥16px（18.1%）。

## 4. Why localization, not classification / 为什么是定位问题，不是分类问题

**English**

| Layer | mAP50 | mAP75 | cov@0.5 <16px |
|---|---:|---:|---:|
| 0 | 47.45 | 25.92 | 46.9% |
| 1 | 47.77 | 28.49 | 47.8% |
| 2 | 50.78 | 30.49 | 47.5% |
| 3 | 51.73 | 31.48 | 47.6% |
| 4 | 51.88 | 31.13 | 47.7% |
| 5 | 52.45 | 32.12 | 48.0% |

- mAP rises; coverage is flat; the coverage loss already exists at L0.
- Final-layer error taxonomy: TP 62.4%, localization error 29.6%, no candidate 7.7%, class error 0.3%; L0 is almost identical (TP 61.8%, loc 30.0%, no candidate 7.8%, class 0.4%).
- This supports a **box refinement/localization** interpretation, not a class-head interpretation.

**中文**

| Layer | mAP50 | mAP75 | cov@0.5 <16px |
|---|---:|---:|---:|
| 0 | 47.45 | 25.92 | 46.9% |
| 1 | 47.77 | 28.49 | 47.8% |
| 2 | 50.78 | 30.49 | 47.5% |
| 3 | 51.73 | 31.48 | 47.6% |
| 4 | 51.88 | 31.13 | 47.7% |
| 5 | 52.45 | 32.12 | 48.0% |

- mAP 上升，coverage 基本不变；coverage 的损失在 L0 已经形成。
- 最终层错误构成：TP 62.4%、定位错误 29.6%、无候选 7.7%、类别错误 0.3%；L0 几乎相同（TP 61.8%、定位 30.0%、无候选 7.8%、类别 0.4%）。
- 这支持“框 refinement/定位”解释，而不是“分类头”解释。

## 5. Reliability of the main claim / 主结论可靠性

This section only concerns the main claim: **decoder L0 loses encoder-covered small objects**. Other module observations are not used as evidence here. / 本节只讨论主结论：**decoder L0 丢失 encoder 已覆盖的小目标**；其他模块的观察不在这里当作证据。

### 5.1 Measurement fidelity / 测量口径合规性

**English**

- The probe path was verified against the model: encoder reference boxes vs `init_ref_points_unact` max diff **0.0**; final decoder boxes/logits vs normal `model(x)` max diff **0.0**.
- The earlier missing `valid_mask` was found and fixed; corrected numbers are used throughout.

**中文**

- 探针与模型真实路径做了对齐验证：encoder 参考框 vs `init_ref_points_unact` 最大差 **0.0**；最终 decoder 框/logits vs 正常前向最大差 **0.0**。
- 此前遗漏的 `valid_mask` 已发现并修复；本文全部使用修正后数据。

### 5.2 Query identity and geometry / Query 身份与几何一致性

**English**

- `topk_ind` order defines decoder query order; `_get_decoder_input` returns `content` and `enc_topk_bbox_unact` in the same order (`deim_decoder.py:963-998`). This supports the **visual** same-query examples.
- **Important correction**: the aggregate transition table compares per-GT **best encoder-ref IoU** with per-GT **best decoder-layer IoU**, not the same query. It answers "does any L0 query still cover the GT", not "does the same query q keep covering it".
- The visual examples track the same query index; they illustrate a plausible mechanism, but they are **not** the aggregate statistic.
- Same-query aggregate tracking is exactly the purpose of **E2**; until E2 is run, aggregate causality remains limited.

**中文**

- `topk_ind` 的顺序就是 decoder query 顺序；`_get_decoder_input` 返回的 `content` 与 `enc_topk_bbox_unact` 保持同一顺序（`deim_decoder.py:963-998`）。这支持**可视化**中的同一 query 示例。
- **重要更正**：聚合转移表比较的是每个 GT 的 **encoder 最佳参考框 IoU** 与 **decoder 该层最佳 query IoU**，不是同一 query。它回答的是“L0 是否还有任意 query 覆盖这个 GT”，而不是“同一个 query q 是否还覆盖它”。
- 可视化例子追踪同一 query index，用来说明可能的机制，但它**不是**聚合统计。
- 同一 query 的聚合追踪正是 **E2** 要做的；在 E2 完成前，聚合层面的因果性仍有限。

### 5.3 Metric validity and sensitivity / 指标有效性与敏感性

**English**

- Encoder and decoder use the same definition: best IoU vs GT, class-agnostic, threshold 0.5.
- Main conclusion is not threshold-specific: <16px loss 32.4%/46.1%/53.7% at 0.3/0.5/0.7.
- Sample is large: 25,225 encoder-covered <16px GTs; 64,514 matched rows.
- Transition matching uses rounded geometry keys; duplicates exist but cannot plausibly create a 46.1% vs 18.1% size gap.

**中文**

- encoder 与 decoder 使用同一定义：对 GT 的最佳 IoU，class-agnostic，阈值 0.5。
- 主结论不是阈值偶然：<16px 丢失率在阈值 0.3/0.5/0.7 下为 32.4%/46.1%/53.7%。
- 样本量足够：25,225 个 encoder 覆盖的 <16px GT；全量 64,514 个 GT 全部匹配。
- 转移匹配用四舍五入几何 key；存在重复几何歧义，但不足以解释 46.1% vs 18.1% 的尺寸差异。

### 5.4 Validity limits / 边界与限制

**English**

1. Reference boxes are not semantic detections; encoder coverage proves spatial candidate availability, not class feature quality. “Encoder has small-object class features” remains unproven (needs E1).
2. Coverage is oracle best-query; it ignores score/class ranking and is not AP.
3. No causal intervention; causal attribution needs E2/E3.
4. Single model/dataset; not yet replicated on ViT-L/1280 or business data.
5. Observational alignment; query-level tracking (E2) will further remove residual ambiguity.
6. Aggregate transition is best-query/oracle, not same-query; same-query preservation is not yet measured.

**中文**

1. **参考框不是语义检测**：encoder 覆盖说明“空间候选存在”，不能证明“类别特征足够”；后者需要 E1。
2. **coverage 是 oracle best-query**：不看分数/类别排序，不是 AP；被覆盖的 query 也可能低分/重复。
3. **没有干预实验**：只是比较 encoder 参考框与 decoder 行为，因果性需要 E2/E3。
4. **单模型/单数据集**：ViT-S/1024 DOTA，尚未在 ViT-L/1280 或业务数据复现。
5. **观察性对齐**：转移依赖几何匹配；虽然 100% 匹配，但 query 级追踪（E2）可进一步消除残余歧义。
6. **聚合转移是 best-query/oracle，不是同一 query**；同一 query 是否保持覆盖尚未测量，正是 E2 的内容。

**Reliability verdict / 可靠性判定**

- **High / 高**: decoder L0 is where encoder-covered small GTs lose coverage; later layers do not recover.
- **Medium / 中**: this loss is caused by first-layer box refinement/localization (no intervention yet).
- **Low/unproven / 低/未证**: encoder class information sufficiency; causal effect on final mAP.

## 6. Verification experiments directly linked to the claim / 与主结论直接对应的验证实验

Hypothesis H: **decoder L0's box refinement moves an already-covered small-object reference away from the GT on the same query.** / 待检验假设 H：**decoder L0 的框 refinement 会把同一 query 上已经覆盖小目标的参考框移走。**

### E1 — Encoder class-aware AP / Encoder 类别 AP（检验前提）

**English**

**Goal**: measure whether the encoder already has class-specific small-object detections, not just spatial coverage.

**Implementation (inference only)**:
- At `deim_decoder.py:960` take `enc_score_head(memory)`; at `:967-969` take `enc_bbox_head` reference boxes.
- Decode top-k references into `(cx,cy,w,h,θ)`; class = argmax `enc_score_head` at the selected token; score = sigmoid.
- Compute patch-level AP50/AP75 per class using the same GT/eval code as Layer A.
- Optional stronger probe: linear classifier on encoder memory tokens inside GT (train split train, val evaluate); training-free for the detector.

**Output**: `AP_enc` vs `AP_L0` vs `AP_final`.

**Decision**:
- `AP_enc` low while spatial coverage high → the premise “encoder has class features” is false; problem is encoder classification/feature quality.
- `AP_enc` high while `AP_L0` low → the decoder first layer destroys class-aware detections; strongly supports H.

**中文**

**目的**：测 encoder 是否已经具备类别相关的检测能力，而不是仅有空间覆盖。

**实现（纯推理）**：
- 在 `deim_decoder.py:960` 取 `enc_score_head(memory)`；在 `:967-969` 取 `enc_bbox_head` 参考框。
- 把 top-k 参考框解码为 `(cx,cy,w,h,θ)`，类别取该 token 的 `enc_score_head` argmax，分数取 sigmoid。
- 用与 Layer A 相同的 patch 级评测算 `AP50/AP75`。
- 可选：在 encoder memory token 上做线性分类器（train 集训练，val 评估），测特征可分性；不改检测器权重。

**输出**：`AP_enc(encoder)`、`AP_L0`、`AP_final` 对比。

**判定**：
- `AP_enc` 低而空间覆盖高 → 前提不成立，问题在 encoder 分类/特征；
- `AP_enc` 高而 `AP_L0` 低 → decoder 第一层破坏类别检测，强支持 H。

### E2 — Same-query box drift decomposition / 同一 query 的框漂移分解（直接检验 H）

**English**

**Goal**: track the same query and quantify what the first decoder layer changes.

**Implementation**:
- Reproduce encoder `topk_ind` (`dota_encoder_topk.py:117-128`).
- For each GT covered by encoder ref index `q`:
  - `B_ref(q)` = `enc_bbox_head(topk_memory[q]) + topk_anchors[q]`;
  - `B_l0(q)` = `out_bboxes[0][q]`;
  - `B_l5(q)` = `out_bboxes[-1][q]`.
- Decompose per stage: Δcenter/GT-diag, Δlog(w), Δlog(h), Δθ (mod π), long/short-side flip.
- Stratify by GT short side (<16, 16–32, ≥32) and class.
- Report median/95th percentile drift, fraction of covered GTs whose IoU falls below 0.5, correlation between drift and size.

**Decision**:
- Large drift of L0 boxes for small GTs with stable scores → H (localization).
- Boxes stable but class scores collapse → score/ranking issue (E4).
- Encoder→L0 query identity mismatch → query identity issue (E5).

**中文**

**目的**：追踪同一 query，量化第一层到底改了什么。

**实现**：
- 复现 encoder `topk_ind`（`dota_encoder_topk.py:117-128`）。
- 对每个被 encoder 参考框覆盖的 GT，取覆盖它的 query `q`：
  - encoder 框 `B_ref(q)` = `enc_bbox_head(topk_memory[q]) + topk_anchors[q]`；
  - L0 框 `B_l0(q)` = `out_bboxes[0][q]`；
  - final 框 `B_l5(q)` = `out_bboxes[-1][q]`。
- 分解每阶段：中心偏移/GT 对角线、Δlog(w)、Δlog(h)、Δθ（mod π）、长短边翻转。
- 按 GT 短边（<16、16–32、≥32）和类别分层。
- 报告：漂移中位数/95 分位；覆盖 GT 中 IoU 掉到 0.5 以下的比例；漂移与尺寸相关性。

**判定**：
- 小目标 L0 框明显漂移而分数不低 → H（定位）成立；
- 框稳定但类别分数塌缩 → 分数/排序问题（E4）；
- encoder→L0 的 query 身份对不上 → query 身份问题（E5）。

### E3 — Counterfactual reference intervention / 反事实参考框干预（最强的无训练因果检验）

**English**

Three controlled variants, all inference-only:

1. **V1 — encoder detection**: encoder reference boxes + encoder class scores as detections; compute AP (also E1).
2. **V2 — reference override**: force L0 reference boxes to equal encoder refs (or bypass L0 refinement and feed `B_ref` as `ref_points_initial` into layer 1); compare AP.
3. **V3 — score override**: keep normal L0 boxes but replace L0 query class scores with encoder class scores; compare AP.

**Decision matrix**:

| V1 encoder AP | V2 override AP | V3 score override AP | Conclusion |
|---|---|---|---|
| high | recovers | — | L0 **box refinement** is causal |
| high | no change | recovers | L0 **score/classification** is causal |
| high | no change | no change | L0 **query feature/attention** issue |
| low | — | — | encoder class features insufficient (premise false) |

**中文**

三个受控变体，全部纯推理：

1. **V1 — encoder 检测**：encoder 参考框 + encoder 类别分数作为检测，算 AP（也用于 E1）。
2. **V2 — 参考框覆盖**：在 decoder L0 输入处，把 `init_ref_points_unact` 强制设为 encoder `enc_topk_bbox_unact`（正常模型二者本就相同；关键是要强制 L0 输出参考框等于 encoder ref，或绕过 L0 refinement，把 `B_ref` 作为 `ref_points_initial` 送入第 1 层），比较 AP。
3. **V3 — 分数覆盖**：保留正常 L0 框，但把 L0 query 类别分数替换成 encoder 类别分数，比较 AP。

**判定矩阵**：

| V1 encoder AP | V2 覆盖 AP | V3 分数覆盖 AP | 结论 |
|---|---|---|---|
| 高 | 恢复 | — | L0 **框 refinement** 因果成立 |
| 高 | 不变 | 恢复 | L0 **分数/分类** 因果 |
| 高 | 不变 | 不变 | L0 **query 特征/注意力** 问题 |
| 低 | — | — | encoder 类别特征不足（前提不成立） |

### E4–E6 / 补充实验

**English**

- **E4 score collapse**: for encoder-covered but L0-lost GTs, compare encoder class score vs L0 same-query score and query ranking. High encoder but low L0 → classification/ranking; both high but box moved → localization.
- **E5 query identity**: log `topk_ind`; compare `content[q]` / `enc_topk_bbox_unact[q]` with decoder input `init_ref_contents[q]` / `init_ref_points_unact[q]`; assert exact correspondence.
- **E6 replication**: repeat E1–E3 on ViT-L/1280 or a second DOTA model. If the L0 loss is size-selective there too, the direction generalizes; otherwise it may be ViT-S/1024-specific.

**中文**

- **E4 分数塌缩**：对 encoder 覆盖但 L0 丢失的 GT，比较 encoder 类别分数与 L0 同一 query 的分数/排名。encoder 高、L0 低 → 分类/排序；两者都高但框移走 → 定位。
- **E5 query 身份**：记录 `topk_ind`，比较 `content[q]`/`enc_topk_bbox_unact[q]` 与 decoder 输入 `init_ref_contents[q]`/`init_ref_points_unact[q]`，断言完全对应。
- **E6 复现**：在 ViT-L/1280 或第二个 DOTA 模型上重复 E1–E3。若 L0 损失仍尺寸选择性，方向可推广；否则可能是 ViT-S/1024 特有。

## 7. Next phase / 下一阶段建议

**English**: Run **E1 + E2 + E5** first (no training); then **E3** after E2 shows box drift. If E1 shows low encoder class AP, redirect to encoder feature/classification; if E2 shows score collapse, redirect to classification/ranking. Only after these consider architecture changes (P3/P4 resolution, refinement head, etc.); no training experiments before this audit.

**中文**：先做 **E1 + E2 + E5**（无训练）；E2 显示框漂移后再做 **E3** 因果检验。若 E1 显示 encoder 类别 AP 低，转向 encoder 特征/分类；若 E2 显示分数塌缩，转向分类/排序。之后才考虑结构改动（P3/P4 分辨率、refinement head 等）；当前不做训练实验。

## Appendix: code reference table / 附录：代码引用表

| Item / 项目 | File:lines / 文件:行号 |
|---|---|
| Backbone/encoder/decoder pipeline | `engine/deim/deim.py:31-35` |
| HybridEncoder outputs | `engine/deim/hybrid_encoder.py:478-498` |
| Encoder top-k + reference boxes | `engine/deim/deim_decoder.py:947-1000` |
| `valid_mask * memory` | `engine/deim/deim_decoder.py:958` |
| `_select_topk` (default max-score top-k) | `engine/deim/deim_decoder.py:1002-1039` |
| Decoder layer loop / L0 `inter_ref_bbox` | `engine/deim/deim_decoder.py:304-423` |
| L0 OBB refinement | `engine/deim/deim_decoder.py:400-412` |
| Layer output collection / eval break | `engine/deim/deim_decoder.py:414-423` |
| Normal eval returns final layer only | `engine/deim/deim_decoder.py:1146-1154` |
| Encoder probe reconstruction | `tools/analysis/dota_study/dota_encoder_topk.py:117-128` |
| Decoder per-layer probe | `tools/analysis/dota_study/dota_probe_layers.py:154-186, 199-228` |
| Transition analysis | `tools/analysis/dota_study/analyze_encoder_decoder_transition.py` |
| Visual probe | `tools/analysis/dota_study/vis_encoder_decoder_boxes.py` |
