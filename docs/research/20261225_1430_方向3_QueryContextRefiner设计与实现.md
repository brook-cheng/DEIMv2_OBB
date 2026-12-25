# 优化方向 3：Query Context Refiner（query 内容 / 初始 reference 修正）

**时间**：2026-12-25 14:30（Asia/Shanghai）
**实现提交**：`b0adaa9`
**配置**：`configs/custom_obb/dota15/s_fz_rep3_cls6_168_d3_qrefiner.yml`
**状态**：已实现并完成本地单测与 1024 decoder smoke；待 168 GPU 训练消融。

## 1. 依据与目标

既有诊断表明：

- `enc_bbox_head` 是第一失效现场：全量 129,361 GT 上 IoU<0.5 失败率 **34.3%**，`<8px` 高达 **77.5%**（中位 IoU 0.030）；
- query 数量本身基本够用（top-100 输出已覆盖 79.0%，加到 300 只 +2.2pp），仅增 query 数的边际收益低；
- decoder 初始内容 query（top-300 token）与初始 reference box 被固定后，后续 6 层 decoder 只做残差 refinement；初始框/初始内容质量差时后层难以挽回。

方向 3 的目标因此定为：**不动 backbone / encoder / decoder 层数和 query 数量，只优化 decoder 初始 query 内容与 reference box 的质量**。

## 2. 方法：Box-Aware Query Context Refiner

实现文件：`engine/deim/query_refiner.py::QueryContextRefiner`（`@register`）。

### 2.1 输入

在 `DEIMTransformer._get_decoder_input` 的 top-k query 选择之后、decoder 之前：

- `query_content`：top-300 token 特征 `[B,300,192]`（与 baseline 一样从 encoder memory detach）；
- `ref_unact`：`enc_bbox_head(topk_memory) + topk_anchors` 的未激活 reference box `[B,300,5]`（OBB：cx,cy,w,h,θ_shift；HBB 为 4 维）；
- `memory`：query 所用的 3-level encoder memory `[B,21504,192]`（P3/P4/P5），及 `spatial_shapes=[(128,128),(64,64),(32,32)]`。

为保持 encoder 侧梯度与原路径一致，refiner 输入（memory、初始框）显式 detach；refiner 自身由主检测 decoder loss 端到端训练。

### 2.2 模块结构

1. **Box-aware local context**  
   对每个 query 的初始 reference box：
   - 得到归一化框 `(cx,cy,w,h)` 与物理角 `θ`（OBB 时由 shifted-norm θ 转换；HBB 角=0）；
   - 在框局部坐标轴上构造 3×3 采样晶格，半径：
     `rx = clamp_min(w/2, 0.5 / max(H3,W3))`、`ry = clamp_min(h/2, 0.5 / max(H3,W3))`（下界为 P3 半格，避免极小框退化成单点）；
   - 旋转回图像归一化坐标，在 P3/P4/P5 三个 memory level 上分别 `F.grid_sample`（bilinear, align_corners=False）；
   - 每个 level 在 3×3 点池化后拼接为 `K*C=576` 维局部上下文，经 `Linear(576→192)` 投影。
2. **Query content residual**  
   `q_in = LayerNorm(concat(query_content, ctx)) → Linear(384→192) → SiLU → Linear(192→192)`，输出 `delta_query`；`query_refined = query_content + delta_query`。
3. **Reference box residual**  
   `delta_box = MLP(query_refined) → 4 维`（只修正 `cx,cy,w,h` 的未激活 logits；θ 不变）；`ref_refined = ref_unact + [delta_box, 0...]`。HBB 4 维同理。
4. **零初始化 identity**  
   两个残差分支最后一层 `q_fc2`、`box_fc2` 权重和 bias 全零 → 初始 `query_refined == query_content`、`ref_refined == ref_unact`，decoder 输入与 baseline 逐元素一致（单测已断言 atol 1e-6）。随后残差层由主检测 loss 训练，不会破坏既有训练起点。

### 2.3 明确不做

- 不增加 query 数（仍 300）或按目标密度分配 query；
- 不新增 decoder 层、不增加 backbone/encoder 模块；
- 不改 P3/P4/P5 特征、不新增 anchor / 检测 level；
- 不改变 encoder aux loss、matcher、criterion 主检测 losses；
- 不替换/修改 `enc_score_head`、`enc_bbox_head` 的监督方式。

## 3. 接入方式

`DEIMTransformer.__init__` 新增：

```python
query_refiner: bool = False
query_refiner_act: str = "silu"
```

- `query_refiner=True` 时构造 `self.query_refiner = QueryContextRefiner(hidden_dim, num_levels, act=query_refiner_act)`；
- 默认 `False`：所有旧配置/既有方案路径完全不变；
- 仅作用于 `_get_decoder_input` 的 top-k query 之后；denoising queries 仍按原有逻辑在 refined top-k 之后拼接，不受影响；
- 在 `DEIMTransformer` 输出中不新增运行时 loss 键，不需要改 `det_engine` 或 `DEIMCriterion`；主检测 loss 通过 refined content/ref 反传到 refiner；
- 可与 FSQI 叠加（refiner 始终采样 query 的 3-level memory，而非 4-level decoder memory），当前先单独做方向 3 配置。

## 4. 新配置

`configs/custom_obb/dota15/s_fz_rep3_cls6_168_d3_qrefiner.yml`

- 由 baseline `s_fz_rep3_cls6_168.yml` 派生；
- 独立 `output_dir: ./outputs/dota15_cls6_s_fz_d3_qrefiner`；
- 仅新增：
  ```yaml
  DEIMTransformer:
    query_refiner: True
    query_refiner_act: silu
  ```
- 未启用 ReDHF / Resampler / PBM / ResizerNet；不改 baseline 配置。

## 5. 本地验证

新增 `test/contracts/test_direction3_query_refiner.py`，**5/5 通过**：

1. `QueryContextRefiner` 5D/4D reference box 前向 shape；零初始化严格 identity；
2. 非零残差单测：query/ref 输出变化、theta 维不变、参数与 memory 梯度有限；
3. small OBB `DEIMTransformer`：加载 baseline state dict 后，`query_refiner=True` 与 baseline 的 `pred_logits/pred_boxes` 一致（atol 1e-6）；
4. `query_refiner=True` 训练反传：主 loss 给 `q_fc2` / `box_fc2` 非零有限梯度，query 数/3-level 接口不变；
5. YAML 配置检查：仅启用 query_refiner、不启用方向 1/2 模块、baseline 默认关闭。

额外 1024 尺寸验证（CPU，hidden=192，eval）：

- `create('DEIMTransformer', cfg.global_cfg)` 成功，`query_refiner=QueryContextRefiner`；
- refiner 参数约 **0.26M**（260,356）；
- 输出 `pred_logits [1,300,16]`、`pred_boxes [1,300,5]`，前向约 0.34s；
- 回归：方案一 6/6、方案二 6/6、2-T 9/9、2-R 9/9 均通过。

## 6. 后续

1. 在 168 GPU 上用 `s_fz_rep3_cls6_168_d3_qrefiner.yml` 做一次小 batch 冒烟（参数、显存、反向、无 NaN），然后独立训练（同 baseline 配方、seed 0、独立输出）对比：
   - mAP / AP50 / AP75；
   - 六档尺度 AP（重点 `<8px` / `<16px`）；
   - 初始 reference / L0 质量是否改善（如条件允许做参考框 IoU/center 分布探针）。
2. 若方向 3 单独有效，再与已验证有效的主线方案做轻量组合实验（需单独配置/归因）。
3. 若方向 3 效果有限，优先检查：
   - 3×3 局部采样半径与参考框是否太依赖初始框；
   - query refiner 是否需要和 encoder/ref 梯度打通（当前 detach，属于低风险隔离版）。
