# Encoder→Decoder 首层小目标损失：代码级证据与验证设计（v2 中文版）

**时间**：2026-11-10 11:30（审阅后修订）
**对应审阅意见**：(1) 精确到模型结构与代码；(2) 直接展示 encoder→L0 变化过程的可视化；(3) 指标定义对应具体代码；(4) 可靠性论证只围绕主结论；(5) 推论与验证实验直接建立联系。
**模型**：`outputs/dota15_sp_ft_rep3/best_stg2.pth`（DINOv3 ViT-S/16plus，1024 输入，16 类，epoch 186）
**数据**：DOTA-v1.5 val，5297 个 patch / 64,514 个非 difficult GT
**说明**：本中文版与英文版内容一一对应；英文版：`20261110_1100_encoder_decoder_首层损失_证据与验证设计.md`。

## 0. 修正后的结论与探针修复

### 0.1 可被证据支持的精确结论

> **在 encoder top-k 阶段，选出的 300 个参考框在空间上覆盖了 83.0% 的 <16px GT。经过 decoder 第一层后，这些已被覆盖的小目标只有 53.9% 仍被覆盖；46.1% 在 L0 丢失，且丢失的只有 3.7% 能被后续层恢复。剩余错误以定位错误为主。因此 decoder 第一层是当前小目标差距的首要嫌疑点。**

**当前证据不支持的说法**：
- “decoder 第一层后 mAP 明显下降”：逐层 mAP50 是 L0 47.45 → L5 52.45，mAP **上升**；下降的是 **coverage（候选覆盖）**，不是 mAP。
- “encoder 已有足够的小目标**类别**特征信息”：当前 encoder 测量的是 class-agnostic 的参考框覆盖，没有测 encoder 类别 AP。
- “第一层损失已被证明是因果”：现有证据是观察性的；因果证明需要后文的 E1–E3。

### 0.2 发现并修复的探针问题

准备审阅材料时发现：原先手工复现的 encoder 探针漏掉了模型中的 `valid_mask * memory`（`deim_decoder.py:958`）。修正后，探针与模型真实路径完全一致：

- encoder 参考框 vs 模型 `init_ref_points_unact`：**最大差 0.0**
- 探针的最终 decoder 框/logits vs 正常 `model(x)` 输出：**最大差 0.0**

修正后主结论基本不变：<16px 的 encoder 覆盖 82.9%→**83.0%**，L0 丢失 46.1%→**46.1%**。本文全部使用修正后的数据。

## 1. 问题点与模型结构对应

### 1.1 模型路径与探针位置

![模型结构与探针位置](../../figures/dota_diagnostics/fig_encoder_decoder_process_schematic.png)

模型主路径（`engine/deim/deim.py:31-35`）：

```python
x = self.backbone(x)         # DINOv3 ViT-S/16plus
x = self.encoder(x)          # HybridEncoder -> P3/P4/P5 特征图
x = self.decoder(x, targets) # DEIMTransformer -> query 预测
```

`DEIMTransformer.forward` 负责生成 decoder 初始参考点并运行 decoder（`engine/deim/deim_decoder.py:1041-1095`）。相关结构：

1. **HybridEncoder 输出**：3 个特征图 P3/P4/P5，见 `engine/deim/hybrid_encoder.py:478-498`。
2. **Encoder top-k 选择 + 参考框**：`engine/deim/deim_decoder.py:947-1000`：
   ```python
   anchors = self.anchors
   valid_mask = self.valid_mask
   memory = valid_mask.to(memory.dtype) * memory          # :958
   enc_outputs_logits = self.enc_score_head(memory)       # :960
   enc_topk_memory, enc_topk_logits, enc_topk_anchors = self._select_topk(
       memory, enc_outputs_logits, anchors, self.num_queries)   # :963-965
   enc_topk_bbox_unact = self.enc_bbox_head(enc_topk_memory) + enc_topk_anchors  # :967-969
   ```
   `_select_topk`（`:1002-1039`）按 `outputs_logits.max(-1).values` 取 top-k（class-agnostic 最大类分数），返回选中的 memory、logits、anchors。
3. **Decoder 第一层**：`engine/deim/deim_decoder.py:304-423`：
   - 层循环从 `:304` 开始；
   - 第一层 `pre_bboxes` 来自 `pre_bbox_head`，`:337-343`；
   - OBB refinement：`inter_ref_bbox = distance2bbox_obb(ref_phys, distance, reg_scale)`，`:400-412`；
   - 每层输出收集：`:414-420`（分数经 LQE，框进 `dec_out_bboxes`）；
   - 正常 eval 在最后一层 `break`（`:422-423`），因此标准 `model(x)` 不暴露第一层输出。

**探针位置**：
- **A**：300 个 encoder 参考框（`enc_topk_bbox_unact` → sigmoid → 像素坐标），来自 `:967-969`。
- **B**：同一 query index 的 decoder L0 框（第一层输出的 `inter_ref_bbox`，`:400-412`），由分析脚本的 `inner.training=True` 路径收集；不改权重。

### 1.2 为什么这是“第一层”问题，而不是单纯 encoder 问题

Encoder 产出的是**参考框**，不是最终类别检测。Decoder 消费这些参考框并 refinement。我们测的转移问题是：

> **如果 encoder 参考框已经覆盖某个 GT，decoder 的第一次 refinement 是否仍保持覆盖？**

答案是：对小目标，很大一部分没有保持住。这把损失定位到 encoder→L0 接口/第一层 refinement。

## 2. 指标定义与代码对应

### 2.1 Decoder coverage（`cov@IoU0.5`）

由 `tools/analysis/dota_study/dota_probe_layers.py` 计算：

- 在 `:154-173` 用 `inner.training=True` 收集每一层输出；
- 在 `:175-196` 保存每层 top-300 预测；
- 在 `:199-228` 对每个 GT 计算该层 300 个 query 中的最佳 IoU：

```python
# tools/analysis/dota_study/dota_probe_layers.py（示意；实际行号 199-228）
for layer in range(L):
    best_iou = max(poly_iou(query_box, gt_corners) for query_box in top_boxes[layer])
    row["layer_iou"].append(best_iou)
```

定义：`cov@0.5` = 最佳 class-agnostic query IoU ≥ 0.5 的 GT 比例。**它不是 mAP**，不考虑类别与分数排序，是对每个 GT 取 oracle 最佳 query。

### 2.2 Encoder reference coverage（`ref cov@IoU0.5`）

由 `tools/analysis/dota_study/dota_encoder_topk.py:117-128` 计算：

```python
valid_mask = dtrans.valid_mask
if anchors.shape[0] == 1 and memory.shape[0] > 1:
    anchors = anchors.repeat(memory.shape[0], 1, 1)
memory = valid_mask.to(memory.dtype) * memory        # 与 deim_decoder.py:958 一致
logits = dtrans.enc_score_head(memory)
scores = logits.max(-1).values
_, topk_ind = torch.topk(scores, topk, dim=-1)
topk_anchors = anchors.gather(...)
topk_memory = memory.gather(...)
ref_unact = dtrans.enc_bbox_head(topk_memory) + topk_anchors
ref = torch.sigmoid(ref_unact)
```

再用 `xywhr_to_xyxyxyxy` 转四角点并和 GT 算 IoU。

定义：`ref cov@0.5` = 300 个 **encoder 参考框**中最佳 IoU ≥ 0.5 的 GT 比例。这些是 anchor+回归得到的参考框，不是语义检测；top-k 选择本身也是 class-agnostic（`_select_topk:1010` 用 `max(-1)`）。

### 2.3 转移统计

`tools/analysis/dota_study/analyze_encoder_decoder_transition.py`：

1. 按 `(patch, 类别, 四舍五入的 short/long/angle/aspect)` 对齐 encoder 行与 decoder coverage 行；**64,514/64,514 全部匹配**。
2. 选出 `encoder ref IoU ≥ 阈值` 的 GT。
3. 对这些 GT 检查 `layer_iou[0] ≥ 阈值`（L0 是否覆盖）和 `layer_iou[-1] ≥ 阈值`（最终是否覆盖）。
4. 统计 `L0 丢失率`、`丢失后恢复率`，并做 0.3/0.5/0.7 阈值敏感性。

### 2.4 可视化探针

`tools/analysis/dota_study/vis_encoder_decoder_boxes.py`：

- 按模型真实路径复现 encoder top-k 参考框；
- 把同一 query index 送入 decoder 第一层；
- 绘制：绿色 GT、蓝色 encoder 参考框（粗线为覆盖 GT 的框）、红色为在 L0 丢失的 encoder 参考框、黄色为同一 query 的 L0 框。

## 3. 过程可视化证据

### 3.1 结构示意与丢失案例

![encoder→decoder 结构与探针位置](../../figures/dota_diagnostics/fig_encoder_decoder_process_schematic.png)

![丢失案例总览](../../figures/dota_diagnostics/fig_evidence_lost_cases.png)

每个面板：左半为完整 patch，右半为 GT 附近放大。颜色：**绿=GT；蓝=encoder top-k 参考框；红=覆盖 GT 但在 L0 丢失的 encoder 参考框；黄=同一 query 的 L0 框**。标题中给出 `refIoU`、`L0IoU`、GT 短边尺寸。

单例：

![小目标丢失案例](../../figures/dota_diagnostics/evidence_examples/lost_small-vehicle_P0003__1__0___0_0.png)

![bridge 丢失案例](../../figures/dota_diagnostics/evidence_examples/lost_bridge_P1225__1__0___2472_0.png)

![ship 丢失案例](../../figures/dota_diagnostics/evidence_examples/lost_ship_P0019__1__2472___0_0.png)

成功对照（encoder 参考框和 L0 框都覆盖 GT）：

![成功案例](../../figures/dota_diagnostics/evidence_examples/success_small-vehicle_P0003__1__0___0_25.png)

### 3.2 聚合转移统计

![转移统计](../../figures/dota_diagnostics/fig_encoder_decoder_transition.png)

修正后的转移统计（阈值 0.5，全部 64,514 GT 匹配）：

| 组别 | encoder 覆盖 GT 数 | 其中 L0 仍覆盖 | L0 丢失 | 丢失后最终恢复 | final 仍覆盖 |
|---|---:|---:|---:|---:|---:|
| <16px | 25,225 | 53.9% | **46.1%** | **3.7%** | 54.8% |
| ≥16px | 30,955 | 81.9% | 18.1% | 4.8% | 81.6% |
| 全部 GT | 56,180 | 69.4% | 30.6% | 4.1% | 69.6% |

<16px 的阈值敏感性：

| ref/L0 IoU 阈值 | encoder 覆盖数 | L0 丢失率 | 丢失后恢复率 |
|---:|---:|---:|---:|
| 0.3 | 26,751 | 32.4% | 7.0% |
| 0.5 | 25,225 | 46.1% | 3.7% |
| 0.7 | 16,715 | 53.7% | 6.0% |

结论：各阈值下都存在尺寸选择性的 L0 丢失，不是阈值偶然；小目标丢失（46.1%）显著高于 ≥16px（18.1%）。

## 4. 为什么是定位问题，不是分类问题

逐层 AP 与错误构成（完整表见全阶段报告）：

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

## 5. 主结论的可靠性论证

本节只讨论主结论：**decoder L0 丢失 encoder 已覆盖的小目标**。其他模块的观察不在这里当作证据。

### 5.1 测量口径合规性

- 探针与模型真实路径做了对齐验证：encoder 参考框 vs `init_ref_points_unact` 最大差 **0.0**；最终 decoder 框/logits vs 正常前向最大差 **0.0**。
- 此前遗漏的 `valid_mask` 已发现并修复；本文全部使用修正后数据。这说明测量实现经过正向验证，而不是假设。

### 5.2 Query 身份与几何一致性

- `topk_ind` 的顺序就是 decoder query 顺序；`_get_decoder_input` 返回的 `content` 与 `enc_topk_bbox_unact` 保持同一顺序（`deim_decoder.py:963-998`）。
- 转移统计比较的是**同一 query index** 的 `out_bboxes[0][q]`，不是 L0 最佳 query，避免了“换 query”混淆。
- encoder 参考框与 L0 框都是 OBB `(cx,cy,w,h,θ)`，用同一个 `xywhr_to_xyxyxyxy` 转四角点。
- 可视化按同一 `topk_ind` index 绘制，蓝/黄框一一对应。

### 5.3 指标有效性与敏感性

- encoder 与 decoder 使用同一定义：对 GT 的最佳 IoU，class-agnostic，阈值 0.5。
- 主结论不是阈值偶然：<16px 丢失率在阈值 0.3/0.5/0.7 下为 32.4%/46.1%/53.7%。
- 样本量足够：25,225 个 encoder 覆盖的 <16px GT；全量 64,514 个 GT 全部匹配。
- 转移匹配用四舍五入几何 key；存在重复几何歧义，但不足以解释 46.1% vs 18.1% 的尺寸差异。

### 5.4 边界与限制

1. **参考框不是语义检测**：encoder 覆盖说明“空间候选存在”，不能证明“类别特征足够”；后者需要 E1。
2. **coverage 是 oracle best-query**：不看分数/类别排序，不是 AP；被覆盖的 query 也可能低分/重复。
3. **没有干预实验**：只是比较 encoder 参考框与 decoder 行为，因果性需要 E2/E3。
4. **单模型/单数据集**：ViT-S/1024 DOTA，尚未在 ViT-L/1280 或业务数据复现。
5. **观察性对齐**：转移依赖几何匹配；虽然 100% 匹配，但 query 级追踪（E2）可进一步消除残余歧义。

**可靠性判定**：
- **高**：encoder 覆盖的小目标在 decoder L0 丢失，且后续不恢复。
- **中**：该丢失由第一层框 refinement/定位导致（缺干预）。
- **低/未证**：encoder 类别信息足够；对最终 mAP 的因果影响。

## 6. 与主结论直接对应的验证实验

待检验假设 H：

> **decoder L0 的框 refinement 会把同一 query 上已经覆盖小目标的参考框移走。**

### E1 — Encoder 类别 AP（检验前提“encoder 有类别信息”）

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

### E2 — 同一 query 的框漂移分解（直接检验 H）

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

### E3 — 反事实参考框干预（最强的无训练因果检验）

三个受控变体，全部纯推理：

1. **V1 — encoder 检测**：encoder 参考框 + encoder 类别分数作为检测，算 AP（也用于 E1）。
2. **V2 — 参考框覆盖**：在 decoder L0 输入处，把 `init_ref_points_unact` 强制设为 encoder `enc_topk_bbox_unact`（正常模型二者本就相同；这里关键是强制 L0 输出参考框等于 encoder ref，或绕过 L0 refinement，把 `B_ref` 作为 `ref_points_initial` 送入第 1 层），比较 AP。
3. **V3 — 分数覆盖**：保留正常 L0 框，但把 L0 query 类别分数替换成 encoder 类别分数，比较 AP。

**判定矩阵**：

| V1 encoder AP | V2 覆盖 AP | V3 分数覆盖 AP | 结论 |
|---|---|---|---|
| 高 | 恢复 | — | L0 **框 refinement** 因果成立 |
| 高 | 不变 | 恢复 | L0 **分数/分类** 因果 |
| 高 | 不变 | 不变 | L0 **query 特征/注意力** 问题 |
| 低 | — | — | encoder 类别特征不足（前提不成立） |

### E4 — 分数塌缩检查（分数 vs 框）

对每个 encoder 覆盖但 L0 丢失的 GT，比较：
- encoder 选中 token 的最大类别分数；
- L0 同一 query 的类别分数（sigmoid 前后都记录）；
- 该 query 在 patch 内的排名。
若 encoder 分数高、L0 分数低 → 分类/排序；若两者都高但框移走 → 定位。

### E5 — Query 身份校验

记录 `topk_ind`，比较 `content[q]`/`enc_topk_bbox_unact[q]` 与 decoder 输入的 `init_ref_contents[q]`/`init_ref_points_unact[q]`，断言完全对应，消除“同一 query”残余假设。

### E6 — 复现

在 ViT-L/1280（业务模型，网络空间）或第二个 DOTA 模型上重复 E1–E3。若 L0 损失仍尺寸选择性，方向可推广；否则可能是 ViT-S/1024 特有。

## 7. 下一阶段建议

1. 先做 **E1 + E2 + E5**（无训练）：确认前提是否成立、机制是否为框漂移。
2. E2 显示框漂移后再做 **E3** 因果检验。
3. 若 E1 显示 encoder 类别 AP 低，转向 encoder 特征/分类；若 E2 显示分数塌缩，转向分类/排序。
4. 之后才考虑结构改动（P3/P4 分辨率、refinement head 等）；当前不做训练实验。

## 附录：代码引用表

| 项目 | 文件:行号 |
|---|---|
| Backbone/encoder/decoder 主路径 | `engine/deim/deim.py:31-35` |
| HybridEncoder 输出 | `engine/deim/hybrid_encoder.py:478-498` |
| Encoder top-k + 参考框 | `engine/deim/deim_decoder.py:947-1000` |
| `valid_mask * memory` | `engine/deim/deim_decoder.py:958` |
| `_select_topk`（默认 max-score top-k） | `engine/deim/deim_decoder.py:1002-1039` |
| Decoder 层循环 / L0 `inter_ref_bbox` | `engine/deim/deim_decoder.py:304-423` |
| L0 OBB refinement | `engine/deim/deim_decoder.py:400-412` |
| 层输出收集 / eval break | `engine/deim/deim_decoder.py:414-423` |
| 正常 eval 只返回最后一层 | `engine/deim/deim_decoder.py:1146-1154` |
| Encoder 探针复现 | `tools/analysis/dota_study/dota_encoder_topk.py:117-128` |
| Decoder 逐层探针 | `tools/analysis/dota_study/dota_probe_layers.py:154-186, 199-228` |
| 转移分析 | `tools/analysis/dota_study/analyze_encoder_decoder_transition.py` |
| 可视化探针 | `tools/analysis/dota_study/vis_encoder_decoder_boxes.py` |
