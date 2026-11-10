# Encoder→Decoder First-Layer Small-Object Loss: Code-Level Evidence and Verification Design (v2)

> **中文版 / Chinese version**: [20261110_1130_encoder_decoder_首层损失_证据与验证设计_中文版.md](20261110_1130_encoder_decoder_首层损失_证据与验证设计_中文版.md)


**Time / 时间**: 2026-11-10 11:00 (revision after review)
**Review feedback addressed / 对应审阅意见**: (1) structure/code-level specificity; (2) direct visual evidence of the encoder→L0 change; (3) metric definitions tied to code; (4) reliability argument focused on the main claim; (5) direct inference-to-experiment links with detailed designs.
**Model / 模型**: `outputs/dota15_sp_ft_rep3/best_stg2.pth` (DINOv3 ViT-S/16plus, 1024, 16 classes, epoch 186)
**Data / 数据**: DOTA-v1.5 val, 5297 patches / 64,514 non-difficult GT
**Status / 状态**: this is the authoritative audit; it supersedes the earlier `20261109_1830` version.

## 0. Corrected conclusion and important probe fix / 修正后的结论与探针修复

### 0.1 The precise supported statement

> **In the encoder top-k stage, the selected 300 reference boxes spatially cover 83.0% of <16px GTs. After decoder layer 0, only 53.9% of those encoder-covered small GTs remain covered; 46.1% are lost at layer 0, and only 3.7% of the lost ones are recovered by later layers. The remaining error is localization-dominated. Therefore decoder layer 0 is the leading suspect for the small-object gap.**

**Not supported by current evidence**:
- "mAP drops after the first decoder": per-layer mAP50 is 47.45 at L0 → 52.45 at L5; mAP **increases**. The drop is in *coverage*, not mAP.
- "Encoder has sufficient small-object **class** feature information": current encoder measurement is class-agnostic reference-box coverage; no encoder class-aware AP was measured.
- "First-layer loss is proven causal": the evidence is observational; causal proof needs E1–E3 below.

<small>精确结论：encoder top-k 参考框覆盖 83.0% 的 <16px GT；其中 46.1% 在 decoder L0 丢失，最终仅恢复 3.7%；错误以定位为主。所以 L0 是首要嫌疑点。但“decoder 后 mAP 下降”不成立（mAP 从 47.45 升到 52.45，下降的是 coverage），“encoder 已有足够类别特征”未测，且尚无因果干预证明。</small>

### 0.2 Probe fidelity issue found and fixed

During the review preparation we discovered that the earlier manual encoder probe missed the model's `valid_mask * memory` step (`deim_decoder.py:958`). It was corrected, and the corrected probe now reproduces the model's actual `_get_decoder_input` output:

- encoder reference boxes vs model `init_ref_points_unact`: **max diff 0.0**
- probe final decoder boxes/logits vs normal `model(x)` output: **max diff 0.0**

The corrected results are essentially unchanged for the main conclusion (<16px encoder coverage 82.9% → **83.0%**; layer-0 loss 46.1% → **46.1%**). All numbers in this report use the corrected probe.

<small>审阅准备期间发现并修复了手工 encoder 探针遗漏 `valid_mask * memory` 的问题；修正后与模型真实 `init_ref_points_unact`、最终 decoder 输出完全一致（max diff 0.0）。修正前后主结论基本不变（82.9%→83.0%，L0 丢失 46.1%），本报告全部使用修正后数据。</small>

## 1. Problem point, mapped to the model structure / 问题点与模型结构对应

### 1.1 Pipeline and probe points

![Model pipeline and probe points](../../figures/dota_diagnostics/fig_encoder_decoder_process_schematic.png)

Model path (`engine/deim/deim.py:31-35`):

```python
x = self.backbone(x)        # DINOv3 ViT-S/16plus
x = self.encoder(x)         # HybridEncoder -> P3/P4/P5 feature maps
x = self.decoder(x, targets) # DEIMTransformer -> 64,514-level query prediction
```

`DEIMTransformer.forward` then produces the decoder initial reference points and runs the decoder (`engine/deim/deim_decoder.py:1041-1095`). The relevant structure is:

1. **HybridEncoder output**: three feature maps (P3, P4, P5); see `engine/deim/hybrid_encoder.py:478-498`.
2. **Encoder top-k selection + reference boxes**: `engine/deim/deim_decoder.py:947-1000`:
   ```python
   anchors = self.anchors
   valid_mask = self.valid_mask
   memory = valid_mask.to(memory.dtype) * memory          # :958
   enc_outputs_logits = self.enc_score_head(memory)       # :960
   enc_topk_memory, enc_topk_logits, enc_topk_anchors = self._select_topk(
       memory, enc_outputs_logits, anchors, self.num_queries)   # :963-965
   enc_topk_bbox_unact = self.enc_bbox_head(enc_topk_memory) + enc_topk_anchors  # :967-969
   ```
   `_select_topk` (`:1002-1039`) uses `topk` of `outputs_logits.max(-1).values` (class-agnostic max score) and returns the selected memory, logits and anchors.
3. **Decoder layer 0**: `engine/deim/deim_decoder.py:304-423`:
   - layer loop starts at `:304`;
   - first-layer pre-boxes from `pre_bbox_head` at `:337-343`;
   - OBB refinement `inter_ref_bbox = distance2bbox_obb(ref_phys, distance, reg_scale)` at `:400-412`;
   - layer outputs collected at `:414-420` (scores → LQE; boxes → `dec_out_bboxes`);
   - in normal eval, the loop breaks at the final layer (`:422-423`), so the first-layer output is not exposed by the standard `model(x)` API.

**Probe points**:
- **A**: the 300 selected encoder reference boxes (`enc_topk_bbox_unact` → sigmoid → pixel), from `:967-969`.
- **B**: the same query index's decoder L0 box (`out_bboxes[0]` from the first decoder layer, after `:400-412`), collected by the analysis-only `inner.training=True` path. No weights change.

<small>结构对应：HybridEncoder 输出 P3/P4/P5；`_get_decoder_input` 用 `valid_mask*memory` + `enc_score_head` 选 300 token，`enc_bbox_head` 得到参考框；decoder 第一层用 MSDeformableAttention + FDR 得到 `inter_ref_bbox`。正常 eval 只返回最后一层，所以探针在分析脚本中让内层 decoder 收集所有层，不改权重。</small>

### 1.2 Why this is a *first-layer* question, not an encoder-only question

The encoder produce **reference boxes**, not final class-specific detections. The decoder consumes those references and refines them. Our measured transition asks: *if an encoder reference already covers a GT, does the decoder's first refinement preserve that coverage?* The answer is no for a large fraction of small GTs. This localizes the loss to the encoder→L0 interface/first refinement.

## 2. Metric definitions tied to code / 指标定义与代码对应

### 2.1 Decoder coverage (`cov@IoU0.5`)

Computed by `tools/analysis/dota_study/dota_probe_layers.py`:

- layer outputs collected at `:154-173` (inner decoder with `training=True`);
- per-layer top-300 predictions saved at `:175-196`;
- for each GT, the best IoU over the 300 top-k queries at layer ℓ is computed at `:199-228`:

```python
# tools/analysis/dota_study/dota_probe_layers.py (paraphrased, exact lines 199-228)
for layer in range(L):
    best_iou = max(poly_iou(query_box, gt_corners) for query_box in top_boxes[layer])
    row["layer_iou"].append(best_iou)
```

Definition: `cov@0.5` = fraction of GTs with best class-agnostic query IoU ≥ 0.5 at that layer. It is **not mAP**, does not use class or score ranking, and uses an oracle best query per GT.

<small>decoder coverage：分析脚本让内层 decoder 收集每层输出；每层取 top-300 预测；对每个 GT 取 300 个 query 中最好的 IoU；≥0.5 记为覆盖。它是 class-agnostic、score-agnostic 的候选覆盖，不是 mAP。</small>

### 2.2 Encoder reference coverage (`ref cov@IoU0.5`)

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

Then `xywhr_to_xyxyxyxy` converts to corners and IoU is computed against GT.

Definition: `ref cov@0.5` = fraction of GTs with best IoU over the 300 **encoder reference boxes** ≥0.5. These are anchor+regression reference boxes, not semantic detections; the selection itself is class-agnostic (`_select_topk:1010` uses `max(-1)`).

<small>encoder coverage：探针按模型真实路径（含 `valid_mask*memory`）选 top-300 token，取 `enc_bbox_head + anchor` 得到参考框；对每个 GT 取参考框最佳 IoU。参考框不是语义检测，top-k 也是 class-agnostic。</small>

### 2.3 Transition analysis

`tools/analysis/dota_study/analyze_encoder_decoder_transition.py`:

1. Align encoder rows and decoder coverage rows by `(patch, class, rounded short/long/angle/aspect)`; **64,514/64,514 matched**, no missing.
2. Select GTs with `encoder ref IoU ≥ 0.5`.
3. For those GTs, check `layer_iou[0] ≥ 0.5` (L0 covered) and `layer_iou[-1] ≥ 0.5` (final covered).
4. Report: `lost@L0`, `recovered among lost`, and per-threshold robustness (0.3/0.5/0.7).

### 2.4 Visual probe

`tools/analysis/dota_study/vis_encoder_decoder_boxes.py`:

- reproduces the encoder top-k path (same code as above);
- runs the same query index through the first decoder layer;
- draws: green GT, blue encoder reference boxes (thick = covering), red = encoder reference that lost coverage at L0, yellow = same-query L0 box.

## 3. Visual evidence of the process / 过程可视化证据

### 3.1 Schematic and representative lost cases

![Encoder to decoder process schematic](../../figures/dota_diagnostics/fig_encoder_decoder_process_schematic.png)

![Lost cases contact sheet](../../figures/dota_diagnostics/fig_evidence_lost_cases.png)

Each panel is half full patch + half zoom. Colors: **green = GT; blue = encoder top-k reference(s); red = encoder reference that covered GT; yellow = same query's L0 box**. Captions give `refIoU`, `L0IoU`, GT short side.

Representative single cases:

![Lost small-vehicle](../../figures/dota_diagnostics/evidence_examples/lost_small-vehicle_P0003__1__0___0_0.png)

![Lost bridge](../../figures/dota_diagnostics/evidence_examples/lost_bridge_P1225__1__0___2472_0.png)

![Lost ship](../../figures/dota_diagnostics/evidence_examples/lost_ship_P0019__1__2472___0_0.png)

Successful contrast (both encoder ref and L0 cover the GT):

![Success small-vehicle](../../figures/dota_diagnostics/evidence_examples/success_small-vehicle_P0003__1__0___0_25.png)

### 3.2 Aggregate transition

![Transition bar chart](../../figures/dota_diagnostics/fig_encoder_decoder_transition.png)

Corrected transition numbers (threshold 0.5; all matched):

| Group | encoder-covered GTs | covered at L0 among covered | lost at L0 | recovered among lost | covered at final |
|---|---:|---:|---:|---:|---:|
| <16 px | 25,225 | 53.9% | **46.1%** | **3.7%** | 54.8% |
| ≥16 px | 30,955 | 81.9% | 18.1% | 4.8% | 81.6% |
| all GT | 56,180 | 69.4% | 30.6% | 4.1% | 69.6% |

Threshold robustness for <16px:

| ref/L0 IoU threshold | encoder-covered | lost at L0 | recovered among lost |
|---:|---:|---:|---:|
| 0.3 | 26,751 | 32.4% | 7.0% |
| 0.5 | 25,225 | 46.1% | 3.7% |
| 0.7 | 16,715 | 53.7% | 6.0% |

The effect is present at all thresholds and is size-selective (≥16px loss 18.1% at 0.5 vs 46.1% for <16px).

<small>过程可视化：每个面板左半为完整 patch，右半为 GT 附近放大；绿色 GT、蓝色 encoder 参考框、红色为 L0 丢失的参考框、黄色为同 query 的 L0 框。转移统计（修正后）：<16px 的 25,225 个 encoder 覆盖 GT 中，53.9% L0 仍覆盖，46.1% 在 L0 丢失，仅 3.7% 后续恢复；≥16px 丢失 18.1%。阈值 0.3/0.5/0.7 下丢失率 32.4/46.1/53.7%，结论稳健且尺寸选择性明显。</small>

## 4. Why the loss is localization, not classification / 为什么是定位而非分类

Per-layer AP and error taxonomy (see all-stage report for full tables):

| Layer | mAP50 | mAP75 | cov@0.5 <16px |
|---|---:|---:|---:|
| 0 | 47.45 | 25.92 | 46.9% |
| 1 | 47.77 | 28.49 | 47.8% |
| 2 | 50.78 | 30.49 | 47.5% |
| 3 | 51.73 | 31.48 | 47.6% |
| 4 | 51.88 | 31.13 | 47.7% |
| 5 | 52.45 | 32.12 | 48.0% |

- mAP rises; coverage is flat; layer 0 already contains the coverage loss.
- Error taxonomy at final layer: TP 62.4%, localization error 29.6%, no candidate 7.7%, class error 0.3%; layer 0 is almost identical (TP 61.8%, loc 30.0%, no candidate 7.8%, class 0.4%).
- This supports a **box refinement/localization** interpretation, not a class-head interpretation.

<small>逐层 mAP 上升但 coverage 不变；错误以定位为主（29.6%），类别错误仅 0.3%；L0 与 final 的错误构成几乎相同。这支持“第一层框 refinement/定位”而不是分类头问题。</small>

## 5. Reliability of the main claim / 主结论可靠性

This section only concerns the main claim: *decoder L0 loses encoder-covered small objects*. Other module observations are not used as evidence here.

### 5.1 Measurement fidelity (experimental compliance)

- The probe path was verified against the model: encoder reference boxes vs `init_ref_points_unact` max diff **0.0**; final decoder boxes/logits vs normal `model(x)` max diff **0.0**.
- The earlier missing `valid_mask` was found and fixed; corrected numbers are used throughout. This is a positive verification of the probe implementation, not an assumption.

<small>测量口径合规性：探针的 encoder 参考框与模型真实 `init_ref_points_unact` 完全一致（max diff 0.0），最终 decoder 框/logits 与正常前向完全一致（0.0）。此前遗漏 `valid_mask` 已修复并重算。</small>

### 5.2 Query identity and geometry

- `topk_ind` order defines decoder query order; `_get_decoder_input` returns `content` and `enc_topk_bbox_unact` in the same order (`deim_decoder.py:963-998`).
- The transition uses the **same query index** at L0 (`out_bboxes[0][q]`), not the best L0 query; this avoids the “different query” confound.
- Encoder reference and L0 box are both OBB `(cx,cy,w,h,θ)`, converted to corners with the same `xywhr_to_xyxyxyxy`; geometry code is common.
- Visual inspection confirms that blue/reference and yellow/L0 are the same query (the visualization reads both from the same `topk_ind` index).

<small>query 身份一致性：`topk_ind` 顺序即 decoder query 顺序；转移统计比较同一 query 的 encoder ref 与 L0 框，而不是 L0 最佳 query，避免“换 query”混淆；可视化也按同一 index 绘制。</small>

### 5.3 Metric validity and sensitivity

- Coverage is defined consistently at encoder and decoder: best IoU vs GT, class-agnostic, threshold 0.5.
- Main conclusion is not threshold-specific: <16px loss is 32.4%/46.1%/53.7% at thresholds 0.3/0.5/0.7.
- Sample is large: 25,225 encoder-covered <16px GTs; 64,514 matched rows overall.
- The transition matching uses rounded geometry keys; all 64,514 matched; duplicate-geometry ambiguity exists but cannot plausibly create a 46% vs 18% size gap.

<small>指标与敏感性：encoder/decoder 使用同一 coverage 定义；阈值 0.3/0.5/0.7 下小目标丢失 32.4/46.1/53.7%，非阈值偶然；样本 25,225 个小目标、全量 64,514 匹配；几何 key 有重复歧义但不足以解释 46% vs 18% 的尺寸差异。</small>

### 5.4 Validity limits (must be stated)

1. **Reference boxes are not semantic detections.** Encoder coverage proves spatial candidate availability, not class feature quality. The claim "encoder has small-object class features" remains unproven (needs E1).
2. **Coverage is oracle best-query.** It ignores score/class ranking; it is not an AP. A covered query may be low-score/duplicated.
3. **No causal intervention.** We compare encoder references to decoder behavior without forcing the decoder to keep references. Causal attribution needs E2/E3.
4. **Single model/dataset.** ViT-S/1024 DOTA; not yet replicated on ViT-L/1280 or business data.
5. **Observational alignment.** Transition relies on geometry matching; though 100% matched, a query-level tracking probe (E2) would remove this residual ambiguity.

**Reliability verdict**:
- *High*: decoder L0 is where encoder-covered small GTs lose coverage, and later layers do not recover.
- *Medium*: this loss is caused by the first-layer box refinement/localization, rather than score/ranking or a metric artifact.
- *Low/unproven*: encoder class information sufficiency; causal effect on final mAP.

<small>可靠性判定：高——“encoder 覆盖的小目标在 L0 丢失且后续不恢复”；中——“由第一层框 refinement/定位导致”，因为还缺干预；低/未证——“encoder 类别信息足够”和“对最终 mAP 的因果影响”。</small>

## 6. Verification experiments, directly linked to the claim / 与主结论直接对应的验证实验

The hypothesis under test (H): *decoder L0's box refinement/localization, applied to the same encoder query, moves a covered small-object reference away from the GT.*

### E1 — Encoder class-aware AP (tests the premise “encoder has class information”)

**Goal**: measure whether the encoder stage already has class-specific small-object detections, not just spatial coverage.

**Implementation (inference only)**:
- At `deim_decoder.py:960`, compute `enc_score_head(memory)` and at `:967-969` `enc_bbox_head` reference boxes.
- Decode top-k references into `(cx,cy,w,h,θ)`; assign class = argmax `enc_score_head` at the selected token; apply sigmoid scores.
- Compute patch-level AP50/AP75 per class, using the same GT/eval code as Layer A.
- Optional stronger probe: linear classifier on encoder memory tokens inside GT (train on train split, evaluate val) to measure feature separability; this is training-free for the detector.

**Output**: `AP_enc(encoder)` vs `AP_L0` vs `AP_final`.

**Decision**:
- If `AP_enc` is low while spatial coverage is high → the premise "encoder has class features" is false; the problem is encoder classification/feature quality.
- If `AP_enc` is high and `AP_L0` is low → the decoder first layer is destroying class-aware detections; strongly supports H.

### E2 — Same-query box drift decomposition (tests H directly)

**Goal**: track the same query and measure what the first decoder layer changes.

**Implementation**:
- Reproduce encoder `topk_ind` (as in `dota_encoder_topk.py:117-128`).
- For each GT covered by encoder ref index `q`:
  - encoder box `B_ref(q)` from `enc_bbox_head(topk_memory[q]) + topk_anchors[q]`;
  - L0 box `B_l0(q)` from `out_bboxes[0][q]`;
  - final box `B_l5(q)` from `out_bboxes[-1][q]`.
- Decompose per stage: Δcenter/GT-diag, Δlog(w), Δlog(h), Δθ (mod π), long/short-side flip.
- Stratify by GT short side (<16, 16–32, ≥32) and class.
- Report: median/95th percentile drift, fraction of covered GTs whose IoU falls below 0.5, correlation between drift and size.

**Decision**:
- If L0 boxes show large center/size/angle drift specifically for small GTs while scores stay high → H (localization) confirmed.
- If boxes are stable but class scores collapse → score/ranking issue (E4).
- If encoder reference→L0 identity is not preserved → query identity issue (E5).

### E3 — Counterfactual reference intervention (strongest training-free causal test)

Three controlled variants, all inference-only:

1. **V1 — encoder-only detection**: treat encoder reference boxes + encoder class scores as detections; compute AP (also E1).
2. **V2 — reference override**: at the input of decoder layer 0, replace `init_ref_points_unact` with the encoder `enc_topk_bbox_unact` (they are already the same in the unmodified model; V2 should first *force* L0 box to equal the encoder ref, then run layers 1–5) or bypass the L0 refinement and feed `B_ref` as `ref_points_initial` into layer 1; compare AP to normal.
3. **V3 — score override**: keep normal L0 boxes but replace L0 query class scores with encoder class scores; compare AP.

**Decision matrix**:

| V1 encoder AP | V2 override AP | V3 score override | Conclusion |
|---|---|---|---|
| high | recovers | — | L0 **box refinement** is causal |
| high | no change | recovers | L0 **score/classification** is causal |
| high | no change | no change | L0 **query feature/attention** issue |
| low | — | — | encoder class features insufficient (premise false) |

### E4 — Score collapse check (tests score vs box)

For each GT covered at encoder but lost at L0, compare:
- encoder max class score at the selected token;
- L0 same-query class score (before sigmoid or after; report both);
- ranking of the query within the patch.
If encoder score is high but L0 score is low → classification/ranking; if both high but box moved → localization.

### E5 — Query identity verification

Log `topk_ind` and compare `content[q]`/`enc_topk_bbox_unact[q]` with the decoder input `init_ref_contents[q]`/`init_ref_points_unact[q]`; assert exact correspondence. This closes the residual "same query" assumption.

### E6 — Replication

Repeat E1–E3 on ViT-L/1280 (business model, network-space) or a second DOTA model. If the L0 loss is size-selective there too, the direction generalizes; otherwise it may be ViT-S/1024-specific.

<small>验证实验与主结论直接对应：E1 测 encoder 类别 AP（检验前提）；E2 跟踪同一 query 的 ref→L0→final 框漂移（直接检验定位假设）；E3 三个反事实干预（encoder 检测、覆盖 L0 参考、替换分数）区分框/分数/特征原因；E4 分数塌缩；E5 query 身份；E6 ViT-L/业务复现。决策矩阵明确每种结果对应哪种结论。</small>

## 7. What the next phase should do / 下一阶段建议

1. Run **E1 + E2 + E5** first (no training): they determine whether the premise is true and whether the mechanism is box drift.
2. Run **E3** only after E2 shows box drift; it is the causal test.
3. If E1 shows low encoder class AP, redirect to encoder feature/classification; if E2 shows score collapse, redirect to classification/ranking.
4. Only after these, consider architecture changes (P3/P4 resolution, refinement head, etc.); no training experiments before this audit.

<small>建议顺序：先 E1+E2+E5（无训练），判断前提与机制；E2 显示框漂移后再做 E3 因果验证；若 E1 显示 encoder 类别 AP 低则转向 encoder 特征/分类；若 E2 显示分数塌缩则转向分类/排序；之后才考虑结构改动。</small>

## Appendix: code reference table / 代码引用表

| Item | File:lines |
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
