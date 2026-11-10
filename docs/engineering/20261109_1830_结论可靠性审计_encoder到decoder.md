> **Superseded / 已更新**：本报告的探针路径存在 alid_mask 遗漏，且缺少结构级证据与逐例可视化；请以 [20261110_1100_encoder_decoder_首层损失_证据与验证设计.md](20261110_1100_encoder_decoder_首层损失_证据与验证设计.md) 为准。

# Reliability Audit: Encoder→Decoder Small-Object Loss

**Time / 时间**: 2026-11-09 18:30
**Subject / 主题**: audit of the conclusion "encoder can obtain small-object feature information, but the first decoder layer causes a clear mAP drop".
**Model / 模型**: `dota15_sp_ft_rep3/best_stg2.pth` (ViT-S/16plus, 1024, 16 classes, epoch 186)
**Data / 数据**: DOTA-v1.5 val, 5297 patches / 458 original images / 64,514 non-difficult GT
**Companion / 关联**: all-stage summary, visual evidence package, v1/v2 diagnostic reports.

## 1. Claim decomposition and verdict / 结论拆解与判定

The original wording combines several different claims; they must be separated:

| # | Claim | Evidence | Verdict |
|---|---|---|---|
| C1 | Encoder top-k can produce candidates that spatially cover small objects | Encoder top-k reference coverage <16px = **82.9% @IoU0.5** | **Supported with caveat** (reference boxes, class-agnostic; not semantic detections) |
| C2 | The first decoder layer loses a large fraction of encoder-covered small objects | 46.1% of encoder-covered <16px GTs lose coverage at layer 0; only 3.7% of those recover later | **Strongly supported** |
| C3 | This first-layer loss is the main reason for low small-object AP | Coverage stays flat after layer 0; errors are localization-dominated; alternative explanations (query budget, cross-attn, post-processing) weak | **Supported as working hypothesis**, not yet causal |
| C4 | Encoder has sufficient small-object **class feature information** | Not measured; encoder coverage is class-agnostic and based on reference boxes | **Not yet supported** (needs class-aware encoder probe) |
| C5 | "mAP drops after the first decoder" | Per-layer mAP50: 47.45 (L0) → 52.45 (L5); mAP75: 25.92 → 32.12 | **False as stated**; what drops is *coverage*, not mAP |

**Precise statement supported by current evidence**:
> Encoder top-k reference boxes already spatially cover most small GT objects; the **first decoder layer** loses about 46% of those encoder-covered small objects, and later layers essentially do not recover them. The resulting error is localization-dominated. This makes the first decoder layer the leading suspect for the small-object gap, but it does not yet prove that encoder semantic features are sufficient, nor that the final mAP would be higher without the decoder.

<small>原结论混在一起，需拆开：C1 encoder 参考框覆盖小目标（82.9%，有 caveat：参考框、非语义检测）；C2 decoder 第一层丢掉约 46.1% 的已覆盖小目标、后续仅恢复 3.7%，强支持；C3 作为工作假设支持但尚无因果干预；C4 “encoder 特征含足够类别信息”未测、不成立；C5 “decoder 后 mAP 下降”表述错误——mAP 实际从 47.45 升到 52.45，下降的是 coverage。</small>

## 2. Experimental setup / 实验设计

### 2.1 Model and data

| Item | Value |
|---|---|
| Checkpoint | `outputs/dota15_sp_ft_rep3/best_stg2.pth` (epoch 186) |
| Architecture | DINOv3 ViT-S/16plus, 3-level HybridEncoder, 6-layer DEIM decoder, 300 queries, 16 classes |
| Input | 1024×1024 DOTA patches (isotropic; geometry-clean) |
| Val | 5297 patches; 64,514 non-difficult GT; official val 458 original images |
| Official metric | official DOTA-v1.5 devkit, VOC07 11-pt AP@IoU0.5: **mAP50 = 50.27** |
| Diagnostic metric | patch-level VOC07 11-pt AP, difficult excluded: **mAP50 = 52.46**, mAP75 = 32.13 |

### 2.2 Metric definitions (critical for reliability)

1. **Decoding coverage** `cov@IoU0.5` at layer ℓ:
   For each GT, take the **best IoU over the 300 class-agnostic query predictions at layer ℓ**; count 1 if best IoU ≥ 0.5. This is a *candidate coverage* metric, not mAP, and it ignores score/class/ranking.
2. **Encoder reference coverage**:
   Reproduce `DEIMTransformer._get_decoder_input`: encoder memory → `enc_score_head` → top-300 tokens (`default` selection) → anchors → `enc_bbox_head(topk_memory) + topk_anchors` → sigmoid → reference boxes; compare with GT. These are **reference/anchor boxes**, not semantic detections, and they are class-agnostic in this analysis.
3. **Per-layer AP**:
   Save every decoder layer's top-300 predictions; apply the same patch-level VOC07 AP. This gives "what if we used layer ℓ directly" — not an encoder AP.
4. **Error taxonomy**:
   For each GT and layer: TP if a same-class prediction has IoU≥0.5; class error if any-class IoU≥0.5 but same-class<0.5; localization error if best any-class IoU in [0.1,0.5); no candidate if <0.1.
5. **Transition analysis**:
   Align encoder rows (64,514) with coverage rows by patch/class/rounded geometry; all 64,514 matched. For each encoder-covered GT (ref IoU≥0.5), check whether decoder layer 0 / final also covers it (IoU≥0.5).

### 2.3 Reproducibility

Scripts: `tools/analysis/dota_study/{dota_probe_layers,layerA_patch_eval,dota_encoder_topk,dota_error_taxonomy,analyze_encoder_decoder_transition,...}.py`.
Raw outputs: `out/dota_study/*` and 165 `~/cx_dir/work/dota_study/*`.

## 3. Stage-by-stage evidence / 分阶段证据

### 3.1 G0 + Layer A: where the gap is

- Official mAP50 50.27; patch-level mAP50 52.46.
- Weak classes: small-vehicle AP50 **12.25** (R 41.8%), container-crane **18.18** (R 14.3%), bridge **35.61** (AP75 5.82), ship 42.26.
- Strong controls: plane 81.82, tennis-court 85.99, storage-tank 78.52.

Inference at this stage: the gap is size/class dependent, not global; small-object classes are recall-limited, not just classification-limited.

### 3.2 Decoder coverage: flat across layers

| Layer | mAP50 | mAP75 | cov@0.5 (<16px) | cov@0.5 (all) |
|---|---:|---:|---:|---:|
| 0 | 47.45 | 25.92 | 46.9% | 62.3% |
| 1 | 47.77 | 28.49 | 47.8% | 62.6% |
| 2 | 50.78 | 30.49 | 47.5% | 62.3% |
| 3 | 51.73 | 31.48 | 47.6% | 62.3% |
| 4 | 51.88 | 31.13 | 47.7% | 62.5% |
| 5 | 52.45 | 32.12 | 48.0% | 62.7% |

Key reading:
- mAP **increases** with decoder layers (+5.0 mAP50 from L0 to L5);
- coverage is essentially flat from layer 0 onward;
- therefore decoder layers improve existing candidates but do not recover missing small-object coverage.

### 3.3 Encoder top-k reference coverage: high for small objects

| short side | n | encoder ref cov@0.5 | selected-token level (mean count of 300) |
|---|---:|---:|---:|
| <16 px | 30,381 | **82.9%** | P3-dominant |
| 16–32 px | 23,764 | 89.2% | P3-dominant |
| 32–96 px | 7,892 | 93.0% | P3-dominant |
| ≥96 px | 2,477 | 96.3% | P3-dominant |

Per-class exceptions: container-crane encoder cov@0.5 = 7.1%; bridge = 70.7%; small-vehicle 86.0%; ship 86.5%; plane 96.1%.
Selected token levels: small-vehicle ≈ 297/2/0.3 (P3/P4/P5), plane ≈ 294/5/1; bridge is an exception with more P4/P5 (≈186/88/27).

Inference: the **selected candidate reference set** is not size-starved — at least at the anchor/regression level. This is *not yet* evidence that class-discriminative features are sufficient (see C4).

### 3.4 Transition: decoder layer 0 loses 46.1% of encoder-covered small GTs

Aligned transition analysis (all 64,514 GTs matched):

| Group | encoder-covered | covered at L0 among encoder-covered | lost at L0 | lost but recovered by final | covered at final among encoder-covered |
|---|---:|---:|---:|---:|---:|
| <16 px | 25,199 | **56.3%** | **46.1%** | **3.7%** of lost | 57.6% |
| all GT | 30,928 | 83.8% | 18.1% | 4.8% of lost | 83.6% |

Interpretation:
- For small objects, nearly half of the GTs that had an encoder reference candidate are **no longer covered after layer 0**.
- Later layers recover almost none of them (3.7% of lost).
- For all GT, the loss is much smaller (18.1%) and recovery similar (4.8%).
- This is size-selective and happens by layer 0, pointing to **first-layer box refinement/localization**, not a gradual decoder drift.

Caveat: the matching uses rounded geometry and takes the first match among possible duplicates; however all 64,514 matched and the effect size is large.

![Encoder to decoder transition](../../figures/dota_diagnostics/fig_encoder_decoder_transition.png)

### 3.5 Error taxonomy: localization, not classification

Final-layer overall: **TP 62.4%, localization error 29.6%, no candidate 7.7%, class error 0.3%**.
Layer-0 overall: TP 61.8%, localization error 30.0%, no candidate 7.8%, class error 0.4% — almost identical.

| Class (final layer) | TP | loc err | no candidate | class err |
|---|---:|---:|---:|---:|
| small-vehicle | 44.7% | **47.6%** | 7.2% | 0.4% |
| container-crane | 17.9% | **60.7%** | 21.4% | 0.0% |
| bridge | 61.3% | 19.3% | 19.3% | 0.1% |
| ship | 56.4% | 33.9% | 9.5% | 0.2% |
| plane | 95.4% | 2.0% | 2.6% | 0.0% |

Inference: the dominant failure is **localization of an existing candidate**, consistent with first-layer box refinement moving small boxes away, not with class confusion.

### 3.6 Exclusion evidence / 排除性证据

| Alternative explanation | Result | Strength of exclusion |
|---|---|---|
| Query budget starvation by large objects | mean 91/300 queries overlap GT; large-object use vs small coverage corr **−0.06** | weak-to-moderate |
| Cross-attention level misallocation | weak classes also attend P3 substantially; no clear misallocation | moderate |
| Neck not providing candidates | P3 zeroing collapses mAP50 to 2.06; P4 zeroing AP75 32.14→18.69 | supports P3/P4 as support, but doesn't localize loss to decoder |
| Post-processing/threshold | best +0.26 mAP50 only | strong for "not post-processing" |
| Scale/apparent size | 0.5× loses 16.5 mAP50; worst classes match coverage weak classes | consistent with small-object issue, not a replacement for decoder-layer attribution |
| Geometry/rotation | AP75 drops on rotations but secondary | moderate |

## 4. Logic of inference / 推论逻辑

The derivation is:

1. If encoder top-k references cover a GT (spatial candidate exists), and
2. decoder layer 0 no longer covers it (best query IoU<0.5), and
3. later layers rarely recover it (3.7%), and
4. errors are localization-dominated (not classification),
then the loss is most consistent with **decoder first-layer box refinement/localization** rather than candidate generation, class head, query budget, or post-processing.

This is an **observational attribution**, not a causal proof: the encoder "coverage" is a reference-box upper bound, and the decoder could lose coverage because its refinement target/parameterization shifts boxes, because query features/classification scores select different boxes, or because our coverage metric is not aligned with the decoder's final ranking.

## 5. Reliability assessment / 可靠性评估

| Claim | Confidence | Why |
|---|---|---|
| Decoder layer 0 is where encoder-covered small GTs lose coverage | **High** (large effect, all 64,514 matched, flat later layers) | But requires accepting the encoder-reference metric as a valid "candidate exists" proxy |
| First-layer loss is a major contributor to small-object AP gap | **Medium** | No causal intervention; mAP is not measured at encoder; coverage is class-agnostic |
| Encoder has sufficient small-object **class feature** info | **Low / unproven** | No class-aware encoder AP; reference coverage is geometry/anchor based |
| "mAP drops after decoder layer 0" | **Incorrect wording** | mAP50 rises 47.45→52.45; coverage is what drops |
| Decoder layers later recover the lost objects | **Well supported** (3.7% recovery) | Strong |
| Post-processing/query budget/classification are not the main cause | **Moderate-high** | Multiple converging probes |

### Threats to validity

1. **Reference-box vs semantic detection mismatch** — encoder coverage overstates "the model knows there is a small object"; dense anchors can cover GT by chance. This is the single biggest threat to C1/C4.
2. **No encoder mAP** — the encoder has no evaluated class-specific detection output; "encoder obtains feature information" is currently an inference, not a measurement.
3. **Coverage is class-agnostic and score-agnostic** — best over 300 queries; a covered query may be low-score/duplicated and irrelevant to AP.
4. **Layer-0 comparison is not a control experiment** — comparing reference boxes to layer-0 predictions conflates refinement and query feature/score changes.
5. **Single model/dataset** — ViT-S/1024 DOTA; business target ViT-L/1280; no cross-model replication.
6. **Transition matching** — rounded geometry key; duplicate geometry ambiguity; first-match choice.
7. **No confidence intervals / significance tests** — sample sizes are large (25k small GTs), so sampling noise is small, but metric bias dominates.

## 6. Decisive follow-up experiments / 决定性验证实验

Before treating the direction as confirmed, run these (all inference-only unless stated):

1. **E1: Encoder class-aware AP.**
   Use encoder auxiliary heads (`enc_score_head`/`enc_bbox_head`) or a lightweight linear probe on encoder memory; produce class-specific encoder detections and compute AP/recall at encoder. If encoder class-aware AP is high but L0 AP is lower → decoder-side; if encoder AP is low → the premise "encoder has small-object class info" fails.

2. **E2: Per-layer box drift decomposition.**
   For each encoder-covered GT, track the *same query*: encoder reference box → L0 → L5. Decompose drift into center, width/height, angle, long/short-side flip; stratify by size/class. This distinguishes "boxes move away" from "scores/classification change".

3. **E3: Reference-box intervention.**
   - Treat encoder reference boxes + encoder class scores as predictions; compute AP.
   - Training-free: override decoder L0 reference boxes with encoder reference boxes, then continue remaining layers; compare AP. If AP recovers → first-layer refinement is causal; if not → feature/query/classification issue.

4. **E4: Score/ranking analysis at layer 0.**
   For encoder-covered GTs that are lost at L0, compare encoder class score vs L0 class score of the same query; check whether the box moved or the score collapsed.

5. **E5: Query identity / assignment check.**
   Verify query ordering across layers is preserved in our probe (index mapping); confirm the same query is tracked.

6. **E6: Replication.**
   Repeat key probes on ViT-L/1280 business model (network-space, no retraining) or on a second DOTA model; check whether the effect is architecture-general.

### Decision tree

```text
E1 encoder class-aware AP high?
├─ no  -> encoder features/selection are insufficient; do not claim "encoder knows small objects"
└─ yes
   E2/E4: L0 box drift or score collapse?
   ├─ box drift     -> first-layer localization/refinement target issue
   ├─ score collapse-> classification/ranking or query feature issue
   └─ neither       -> coverage metric artifact / query identity issue
   E3 intervention improves AP?
   ├─ yes -> causal support for first-layer refinement
   └─ no  -> look upstream at query features / encoder-decoder interface
```

## 7. Status and recommendation / 结论与建议

- The **direction "decoder first-layer small-object localization is the leading bottleneck" is justified as a working hypothesis**, with strong coverage-transition evidence.
- The stronger statements "encoder already has sufficient small-object class features" and "mAP drops after the first decoder" are **not yet supported**; the first needs E1, the second is a wording/metric error (mAP rises; coverage drops).
- Recommended next experiments: **E1 (encoder class-aware AP) + E2 (box drift) + E3 (reference-box intervention)** before architectural changes. These can be done without retraining and will convert the current observational evidence into a causal, actionable diagnosis.

<small>结论：当工作假设可以，但不能当成已证实结论。支持“decoder 首层小目标定位是主要瓶颈”的证据强（encoder 覆盖小目标 82.9%，其中 46.1% 在 L0 丢失，仅 3.7% 恢复；错误以定位为主）；但“encoder 已有足够类别特征”未测（需要 encoder 类别 AP 探针），“decoder 后 mAP 下降”表述错误（mAP 从 47.45 升到 52.45，下降的是覆盖）。建议先做 E1/E2/E3 三个无训练实验再决定结构改动。</small>

## 8. Artifacts / 产物

- Transition script: `tools/analysis/dota_study/analyze_encoder_decoder_transition.py`
- Audit figure: `figures/dota_diagnostics/fig_encoder_decoder_transition.png`
- Coverage figures: `fig_coverage_encoder_vs_decoder_size.png`, `fig_coverage_encoder_vs_decoder_class.png`
- Layer curves / error taxonomy: `fig_layer_curves.png`, `fig_error_taxonomy.png`
- Raw data: `out/dota_study/{encoder_topk_full.json,probe_full/coverage.npz,error_taxonomy.json,layerA/}`
