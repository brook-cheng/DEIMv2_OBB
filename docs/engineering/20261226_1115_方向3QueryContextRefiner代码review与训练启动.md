# 方向3 v1 QueryContextRefiner：review、168 GPU 冒烟与正式训练启动

**时间**：2026-12-26 11:05–11:15（Asia/Shanghai）
**对象**：`dev_sod @ d7f8a07`（含方向3实现 `b0adaa9` / 文档 `b9d811a`；本地与 168 一致）

## 1. Review

实现：`engine/deim/query_refiner.py::QueryContextRefiner`（`@register`），在 `DEIMTransformer._get_decoder_input` 的 top-k 选择之后、进入 decoder 层之前调用：

- 输入：`content`（top-k query memory；`learn_query_content=False` 时为 `enc_topk_memory.detach()`）、`enc_topk_bbox_unact.detach()`、`memory.detach()`（3-level P3/P4/P5）、`spatial_shapes`；
- 对每个 query 的初始参考框：按当前参考框的 `(cx,cy,w,h,theta)` 从 P3/P4/P5 各采 3×3 旋转局部网格（中心+8 方向，坐标 clamp 到 [-1,1]），拼接后 `ctx_proj Linear(3C→C)`；
- query 内容残差：`LayerNorm(cat[content, ctx]) → fc1 → SiLU → fc2`，`q_fc2` 零初始化 → 初始 delta=0；
- 框残差：`fc1 → SiLU → box_fc2(→4)`，`box_fc2` 零初始化；只更新参考框 `[..., :4]` 的未激活 logits，角度维保持原值；
- 参考框几何用于采样时始终 `.detach()`；encoder memory/content 在进入 refiner 前已 detach → refiner 只通过 decoder loss 训练自身参数，不向 enc 分支回传梯度（by design）；
- `enc_topk_bboxes_list`/`enc_topk_logits_list`（encoder aux 输出）在 refiner 调用前已由原 `enc_topk_bbox_unact` 计算，因此 encoder aux 监督仍监督原 encoder 头，不受 refiner 改写；refiner 只影响送入 decoder 的初始 content/reference；
- `query_refiner` 默认 False/None，仅 `DEIMTransformer.query_refiner=True` 时构造；`query_refiner_act` 可配。与原仓其它方向（resampler/redhf/PBM）互不启用；
- 配置 `s_fz_rep3_cls6_168_d3_qrefiner.yml` 与 baseline `s_fz_rep3_cls6_168.yml` 相比只有：`output_dir: ./outputs/dota15_cls6_s_fz_d3_qrefiner`、`DEIMTransformer.query_refiner: True`、`query_refiner_act: silu` 及头部注释；其余模型/数据/优化器/训练配方不变（batch 6、50 epoch、seed 0）。

潜在注意点（不阻塞）：
- 零初始化导致首步 `query_refiner` 仅最后两层（`q_fc2`/`box_fc2` 等）有非零梯度，更新一步后其余层才获得梯度（实测 bs1 时 4/12 参数非零，bs6 下一步前全部 12/12 非零）；这是零初始化残差的预期行为。
- `refined_ref[..., :4] = ref_unact[..., :4] + delta_box` 为对 `clone()` 的 slice 赋值，已在单测和冒烟中完成反传，无问题。
- 该 refiner 只在 decoder 前生效，不会改变 encoder 的输出/编码器辅助损失的定义。

## 2. 测试

### 2.1 168 单元测试（deimv2 环境，CPU；无 pytest，手工 runner）

- 方向3 `test_direction3_query_refiner.py`：**5/5 PASS**
- ReDHF 回归：10/10 PASS
- 2-T 回归：9/9 PASS
- 方案一/二回归：6/6 + 6/6 PASS
- **合计 36 passed / 0 failed**

### 2.2 GPU 冒烟（168 GPU0 4080S 32GB，当时空闲）

| 项 | 结果 |
|---|---|
| 模型 | decoder `query_refiner_enabled=True`、`QueryContextRefiner`；resampler=None、redhf=None |
| 参数 | **all 36.870M / trainable 15.269M**；query_refiner **260,356**（0.2604M）；decoder 7.754M |
| 合成 bs=1 | 1.89s，loss=148.135 有限，peak_alloc 2,372 MiB / reserved 2,598 MiB；qrefiner 12 参数梯度 finite=12，nonzero=4（初始化预期） |
| 合成 bs=6 | 0.85s，loss=142.388，peak_alloc **14,640 MiB** / reserved **15,712 MiB**；下一步前 qrefiner 梯度 12/12 非零 |
| 真实 dataloader bs=6 | batch (6,3,1024,1024)，0.86s，loss=139.456 有限，peak_alloc 14,696 MiB / reserved 15,742 MiB；qrefiner 12/12 参数有有限梯度 |
| Eval | 输出 keys [pred_boxes,pred_logits]；pred_boxes (6,300,5) 有限，范围 [0.0116, 0.9883] |
| PostProcessor(deploy) / model.deploy() | 正常（tuple labels/boxes/scores），deploy 后前向有限 |

**结论**：功能正确、显存仅 ~15.7GB reserved（bs6，32GB 卡足够），无需改为 bs4；可与 baseline 保持同一 bs6 配方。

## 3. 正式训练启动

| 项 | 值 |
|---|---|
| 启动时间 | **2026-12-26 11:12:43**（168 时间） |
| tmux 会话 | **`d3_qrefiner`**（remain-on-exit） |
| GPU | **GPU0，RTX 4080 SUPER 32GB**（UUID `GPU-46e7fddf-…`），单卡 bs6 |
| 命令 | `CUDA_VISIBLE_DEVICES=<GPU0 UUID> python tools/train/train.py -c ./configs/custom_obb/dota15/s_fz_rep3_cls6_168_d3_qrefiner.yml --device cuda:0 --seed=0` |
| 配置 | `s_fz_rep3_cls6_168_d3_qrefiner.yml`（baseline + query_refiner=True），50 epoch、seed0、stop_epoch20、total_batch_size 6 |
| 输出目录 | `outputs/dota15_cls6_s_fz_d3_qrefiner` |
| 日志 | `outputs/dota15_cls6_s_fz_d3_qrefiner/train.log` |
| 可训练参数 | 15,268,578（与冒烟一致） |

**状态（11:15）**：Epoch 0：42/1390，约 1.06–1.07 it/s（≈0.93 s/it），total loss ≈150，无报错；GPU0 约 16.0GB/32.8GB。  
**预计**：~22–26 分钟/epoch（含验证），50 epoch 约 20–23 小时，预计 **12-27 上午 10:00–11:30 前后**完成（待校准）。

同时 `d2_redhf`（ReDHF，bs4 DDP，GPU1+GPU2）仍正常运行（11:14 为 Epoch 27 93%），未受影响；`d1_sch1`/`d1_sch2`/`d2_tinyformer` 均已结束。

## 4. 产物
- 本机脚本：`tools/analysis/dota_study/smallobj_subset/{check_168_before_d3.sh,run_d3_tests_168.py,smoke_d3_qrefiner_168.py}`
- 168 日志：`/tmp/d3_smoke_out.log`
- 训练日志：`outputs/dota15_cls6_s_fz_d3_qrefiner/train.log`
