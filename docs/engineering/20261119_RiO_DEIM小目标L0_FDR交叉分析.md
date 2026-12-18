# RiO-DETRv2 与 DEIMv2-OBB：小目标 L0 FDR 退化交叉分析

**日期**：2026-11-19  
**问题**：DEIMv2-OBB 的 L0 FDR 在小目标上明显退化；RiO 如何处理小目标？相似结构是否可能有同类问题？  
**范围**：只读检查 DEIM L0 综合报告、RiO/DEIM OBB decoder 与配置、RiO README 和已读论文。没有加载 RiO 权重、没有运行模型/训练、没有修改模型源码。

## 1. 结论先行

1. **RiO 没有一个经论文明确验证的专用 tiny-object head。** 常规 DOTA 配置使用 stride 8/16/32 三层、300 queries；RiO 仓库另有 AI-TOD-R 配置使用 800 输入、900 queries，但仍是 stride 8/16/32。900 queries 主要增加密集图像的候选容量，不提高特征图像素分辨率。AI-TOD-R 结果表在 README 里仍被注释，RiO 正式论文没有 AI-TOD-R 尺度分桶结果，所以该配置不等于已证明能修复小目标 FDR。
2. **RiO 也可能有类似的 L0 feature-conditioned FDR 退化。** 两者都有“decoder 特征 → 首层边界分布 head → Integral 解码”的结构，理论上都可能对小目标特征产生系统偏差。当前没有 RiO checkpoint 上的同定义 L0 probe，不能判断实际发生率。
3. **最值得优先比较的结构差异，是 spatial FDR head 输入前的 cross-attention 几何。** DEIM 当前测试是 `angle_rep=3`：空间回归主流把 4D `(cx,cy,w,h)` reference 送入 cross-attention；角度感知 5D reference 在独立角度流里。RiO OBBFDR 的 spatial prediction stream 使用 5D OBB reference，按 θ / θ+90°旋转采样后再预测空间边界分布。它可能更好地为斜向目标聚合空间特征，尤其对应 DEIM lost 集中在 aspect 1.5–3、角度 60–90° 的现象；目前只是强假设，不是已证实原因。
4. **两者都有 stride-8 最细输出层，没有 P2/stride-4 head。** DEIM 的 DINOv3 patch16 不是唯一的细节来源：STA Spatial Prior Module 还从 RGB 建立原生 stride-8 卷积分支；RiO 使用 HGNetv2 原生 stride-8 特征。更准确的问题是两种低层特征及其进入 spatial cross-attention 的方式不同，而不能简单说“ViT patch16 导致小目标漏检”。
5. RiO DOTA Mosaic 存在**可能缩小小目标训练像素尺度**的风险：DOTA 方形 patch 先 ResizeOBB 到 1024，再组成 2048×2048 的 2×2 mosaic，随后整个训练流水线 ResizeOBB 到 1024；在 Mosaic 分支中，单个 patch 的目标约缩小一半。该分支 `mosaic_prob=0.5`。相对地，DEIM 本次 L0 FDR 的 `sp_ft_rep3.yml` 未启用 Mosaic，报告也明确其 DOTA 小目标实验去掉 Mosaic。此差异是重要的独立变量，但不能据配置直接断言 RiO 的 AP 受到多大损害。

## 2. L0 报告已经证明的现象

依据 [20261117_1100_L0_FDR最终综合测试报告.md](20261117_1100_L0_FDR最终综合测试报告.md)：

- 数据为 DOTA-V1.5 全量 train/val 的 1024 方形 patch，测试 inference-only；模型是 DINOv3 ViT-S/16plus、16 类、checkpoint epoch 186。
- `<16px` pre→L0 lost rate：val **47.09%**、train **49.23%**；阈值 0.3/0.5/0.7 下均明显存在。
- lost 主要在小目标：16–32px lost 26.64%，≥32px 0.56%；small-vehicle 53.91%，ship 36.98%；aspect 1.5–3 lost 41.89%，60–90° lost 32.48%。
- target/bin/5D 几何表示正常；Integral 重建误差约 1.19e-6，raw oracle 经解码 coverage 99.6%，`<16px` xywh oracle coverage 99.9%。所以不是 target 编码或 bins 理论范围导致的普遍不可表达问题。
- 实际 `dec_bbox_head[0]` 对 lost 的 w/h 分布输出出现 common-mode（约 +4.78/-2.41），kept 接近 0。特征打乱/随机化后 common-mode 大幅消失，说明它依赖真实特征内容，不是固定 bias。
- lost 与 kept 的 decoder 特征在 cross-attn/FFN 阶段已有差异；但报告未做 attention 子层受控替换，无法将原因精确归到 cross-attn、gateway 或 FFN。
- C2 local-frame 解码只提升 **0.02–0.22 个百分点**，已排除为主要修复方向。

这轮测试是 1024 网络输入空间的内部 FDR coverage，不是旧业务原图 resize 逆映射问题，也不能把 coverage 百分比直接当 AP 变化。

## 3. RiO 怎样处理小目标

### 3.1 常规 DOTA：三尺度，不含专用 stride-4 层

RiO DOTA single-scale 配置，例如 [`riov2_hgnetv2_s_dota_1.yml`](../../RiO-DETRv2/configs/rio-dota_1_ss/riov2_hgnetv2_s_dota_1.yml)：

- 1024×1024 patch；
- HGNetv2 输出 stride 8/16/32；
- 300 queries；
- 3 decoder 层（某些大模型配置层数不同）；
- `reg_max=32`，DOTA M/L 常见 `reg_scale=4`；
- OBBFDR、Rotated Deformable Attention、angle bins 36。

所以它与 DEIM 一样没有专门 P2/stride-4 detection feature。小于 16px 的目标在最细 stride-8 feature 上最多约两个 cell，极小目标可能更少。

### 3.2 AI-TOD-R：900 queries 是密集候选设置，不是高分辨率特征

[`riov2_hgnetv2_m_aitodr.yml`](../../RiO-DETRv2/configs/rio-aitodr/riov2_hgnetv2_m_aitodr.yml) 配置：

- 800×800 输入；
- 仍是 stride 8/16/32；
- `num_queries=900`，postprocessor top queries=900；
- 3 decoder 层、`reg_max=32`、M 配置 `reg_scale=4`；
- MosaicOBB、zoom-out、IoU crop 等训练增强。

这能在密集场景保留更多 encoder top-k 候选，但**不能增加小目标每个特征图所占的 cell 数，也不能直接修复已进 decoder 的 L0 FDR head 输出偏差**。RiO README 的 AI-TOD-R 结果表位于注释块；论文正式实验是 DOTA-1.0、DIOR-R、FAIR1M-2.0，没有 AI-TOD-R 的小目标分桶结果。因此目前只能把 q900 看作一个配置选择，不能当作成功证据。

### 3.3 Mosaic 与输入缩放：存在小目标尺度风险，但影响依赖数据尺寸

RiO 的 `MosaicOBB` 内部先将方形 DOTA patch resize 到 `output_size=1024`，四张 patch 拼成 2048×2048；流水线后续又 `ResizeOBB(size=[1024,1024])`。对 1024 方形 patch，mosaic 分支中单张 patch 占 mosaic 的一个象限，最后回缩后每个目标像素尺寸约为原 patch 的 **1/2**。`mosaic_prob=0.5`。

这主要影响小目标在训练中的像素尺度分布。它与 L0 report 检出的“head0 feature-conditioned common-mode”不是同一个机制，但可能提高 tiny-object 的 feature regression 难度。

DEIM 当前 L0 DOTA 配置 [`sp_ft_rep3.yml`](../../configs/custom_obb/dota15/sp_ft_rep3.yml) 没有 Mosaic；报告说明去掉 Mosaic 是为了避免切图后的小目标继续变小。因此这个 L0 实验中的问题不能怪 Mosaic，但 RiO DOTA 的 Mosaic 训练是否会造成类似/额外退化，值得单独测试。

对 AI-TOD-R，配置也启用 Mosaic；train 的最终 `ResizeOBB(size=[800,800])` 没有设置 `keep_ratio`，val 则显式使用 `keep_ratio=True,pad_to_size=True`。若 AI-TOD-R 原图或 Mosaic canvas 非方形，训练/验证可能采用不同长宽比处理。当前工作区没有该数据集的图像尺寸清单，因此这只是**条件性配置风险**，不能断言实际产生了预处理不一致。

本次 DEIM L0 DOTA-V1.5 `sp_ft_rep3.yml` 没有 Mosaic；报告说明是为避免小目标继续缩小。因此 Mosaic 不是本次 DEIM L0 lost 的直接原因。后续比较时应先统计 resize/Mosaic 前后的目标短边像素分布。

### 3.4 RiO 其他模块能否解决 spatial L0 问题

- **Angle FDR coarse-to-fine**：优化角度残差，不会直接纠正空间 w/h 分布 common-mode。
- **AngleLQE**：调分类分数，不改变 L0 box 几何。
- **Oriented Dense O2O**：加方向多样性，不直接增加像素分辨率；mosaic 下还可能缩小单个实例。
- **DINOv3 feature distillation**：RiO teacher 先对输入做 2× average-pool，再取 patch tokens，空间约为 stride 32；属于深层语义蒸馏，不是高分辨率 tiny localization 监督。
- **Local-frame decode**：目标角度会旋转 local center update；这是和 DEIM rep3 的一处不同，但 DEIM L0 报告中的 C2 local-frame 实验仅 +0.02–0.22pp，说明单改 decode frame 不足以解释/修复当前主问题。

## 4. 同类 FDR 结构对照：RiO 也可能有同类问题

| 对比项 | DEIM L0 `angle_rep=3` | RiO `RTDETRTransformerv2OBBFDR` | 对 tiny L0 风险的含义 |
|---|---|---|---|
| L0 spatial head | `dec_bbox_head[0](output + output_detach) + previous_logits` | `bbox_head[0](output + output_detach) + previous_logits` | **高度相似**；feature-conditioned common-mode 风险共享 |
| 分布 | 四个空间边界分布 + 独立角度 residual 分布 | 四个空间边界分布 + 独立角度 bins/residual | 都依赖第一层 decoder features 产生正确的 spatial logits |
| bins | `reg_max=32`、`reg_scale=4` | DOTA M/L 常用 `reg_max=32`、`reg_scale=4` | 基本同级；RiO 没有显而易见的 tiny 专用更细 bins |
| spatial attention ref | rep3 主 spatial stream 收到 4D xywh；角度流独立 | 同一 OBBFDR spatial decoder 收到 5D OBB ref，采样按 θ/θ+90°旋转 | RiO 可能有更强方向条件特征；需验证是否改善 L0 小目标 |
| spatial decode | rep3 5D `distance2bbox_obb` 的 xywh 由普通 axis-aligned distance decode 更新；angle residual 独立 | `distance2obb_local` 将中心 residual 按目标 angle 旋转到全局 | RiO 几何更新更 object-aligned，但 DEIM C2 结果显示仅 local decode 收益很小 |
| 最细 stride | 8 | 8 | 都缺少 P2；微小目标的 cell 覆盖风险共享 |
| query 数 | DOTA L0 基线约 300 | DOTA 300；AI-TOD-R 配置 900 | RiO q900 可缓解密集候选不足，不解决已选 query 的 FDR 回归错位 |
| feature source | DINOv3 ViT-S/16plus + STA/SMP 的低层 CNN prior，融合输出 stride 8/16/32 | HGNetv2 native CNN hierarchy stride 8/16/32 | inductive bias 不同，需控制 backbone 才能归因 |
| augmentation | 本次 DEIM L0 config 去掉 Mosaic | RiO DOTA/AITOD 配置 Mosaic prob 0.5 | RiO mosaic 可能把 tiny target 再缩小，需测有效尺度直方图 |

**结论**：RiO 的 FDR head 仍可能出现相同“输入特征条件化的 L0 common-mode”，因为它没有改变“首层 decoder feature 通过非线性分布 head 产生四边界 logits”的基本范式。RiO 的 5D angle-aware spatial attention 是一个可能缓解因素；它不是对 L0 feature regression failure 的保证。

## 5. 哪些解释更可能，哪些已不支持

### 有证据支持/值得优先验证

1. **spatial cross-attention 条件差异**：DEIM rep3 的空间流是 4D；RiO spatial stream 是 5D rotated sampling。它与“差异已在 cross-attn/FFN 后出现”、斜角/长宽比桶更易 lost 对应。
2. **低分辨率特征 cell 覆盖**：所有配置最细 stride8；`<16px` 目标只覆盖很少 feature cell。DEIM 有 stride8 SPM，但不能把 stride8 的信息量等同于更细 stride4。
3. **训练尺度分布**：RiO Mosaic 在 DOTA 方形 patch 上预计将象限内容缩到最终输入的一半，可能让 tiny sample 更小。
4. **query budget**：RiO AI-TOD-R q900 与 DOTA q300 的差异适合检查 encoder candidate recall，但 L0 conditional loss 说明它不是当前唯一解释。

### 当前证据不支持作为主因

- `reg_max`/Integral 数值精度不足：误差约 1e-6。
- target bin 越界或 GT FDR target common-mode：target 5D coverage 约 99.5%，端点比例 <0.4%。
- 仅靠 local-frame decode 修复：C2 只提高 0.02–0.22pp。
- angle head/LQE 可以直接修空间宽高错误：AngleLQE只改 score，angle FDR只处理方向分布。
- DINOv3 patch16 是唯一导致信息丢失的原因：DEIM 还有 stride8 Spatial Prior Module；尚需比较实际 SPM 与 HGNet 特征。

## 6. 建议的最小判别实验

### E0：RiO 是否复现相同 L0 lost

使用公开 RiO DOTA checkpoint（当前工作区只有源码，尚未执行模型测试）在相同 DOTA-V1.5 val patches 上运行与 DEIM 报告同一定义的 probe：

- pre-covered 到 L0 coverage/lost；
- `<16`, `16–32`, `>=32px`；small-vehicle、ship；aspect 1.5–3 与角度 60–90°；
- head0 spatial logits、Integral distance、w/h mode、feature norm；
- target/oracle coverage。

若 RiO 同样出现 feature-dependent common-mode，说明是共享 FDR-head 风险；若显著较低，再看 5D attention、backbone、Mosaic 三者，不能仅凭 RiO overall AP 归因。

### E1：只测试 DEIM spatial attention 是否需要 angle conditioning

在 DEIM rep3 中保留 decoder weights/heads/criterion，仅给 spatial decoder layer 的 deformable attention 提供 detached 5D reference，使其使用现成的 θ/θ+90° offset rotation；位置 query embedding仍只编码 xywh。对固定数据跑 inference-only feature probe可先看 L0 raw logits/coverage变化，但因为此时输入几何分布变了，必须再用训练短程对照验证。

可加 GT-angle oracle 做诊断上界：

- no-angle 4D current；
- predicted angle 5D；
- GT angle 5D（只作上界，不是部署策略）。

如果 GT angle 有明显收益、pred angle 无收益，问题可能是 early angle reference 不可靠；如果二者都无收益，优先转向 feature/head 尺度或训练尺度分布。

### E2：区分 feature resolution 与 query capacity

- 查询：在 encoder 输出上计算 top-300 / top-900 的 small-object candidate recall，不立即改 decoder/training。
- 特征：若候选已足够，再比较 stride8 现有 SPM 与加入 stride4/P2 或局部高分辨率 crop 的 L0 coverage。
- 训练尺度：按实际 Mosaic 前后标注像素尺寸统计 `<16px` 占比，比较 no-mosaic 与 mosaic 数据路径；不要只按原始 patch 算尺寸。

### E3：控制实验的必要纪律

一次只改一个因素；数据、target、FDR support、阈值、checkpoint 固定。先看 coverage/feature probe，再看 AP。RiO DOTA v1.0 overall AP 与 DEIM DOTA v1.5 overall AP不可直接比较；最好同一 DOTA v1.5 patch/同类 GT 口径。

## 7. 总结

**RiO 对小目标的代码策略主要是“密集场景用更多 query（AI-TOD-R q900）、多尺度 patch/augmentation、普通 stride8/16/32 OBBFDR 和 object-aligned attention”，不是新增 P2 或 tiny 专用 FDR head。**

**RiO 与 DEIM 的 L0 FDR head 结构足够相似，所以同类 feature-conditioned common-mode 完全可能发生；现有论文不能排除。** RiO 相对 DEIM rep3 的关键可测差异是：其 spatial FDR feature 在 5D 角度旋转 attention 中产生，而 DEIM rep3 的 spatial stream是4D、角度另走一条流。另一方面，RiO 的 DOTA/AITOD Mosaic 可能缩小训练目标，且没有公开的 tiny-bin 对照结果。

最有效的下一步不是先移植 RiO 全套，而是：

1. 同一 DOTA-V1.5 数据复现 RiO L0 probe，检查它是否也有 lost common-mode；
2. 对 DEIM 做 spatial cross-attention 4D vs 5D angle-conditioned 的单变量 probe；
3. 分离 encoder query recall、L0 head coverage、有效 Mosaic 尺度三条链路。

本分析为源码机制对照和实验假设，不等同于 RiO 在小目标上已经优于 DEIM 的结论。
