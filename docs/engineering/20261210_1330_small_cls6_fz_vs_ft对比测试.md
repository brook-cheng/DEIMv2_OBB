# small_cls6：fz（冻结骨干）vs ft（微调骨干）对比测试

**时间**：2026-12-10 13:17–13:22（Asia/Shanghai）
**目的**：在与 ft 完全相同的 `small_cls6` 验证集和评估口径下，评估 fz 模型（冻结 DINOv3 backbone），与 ft 模型及全类模型对比，判断骨干微调对小目标检测的作用。
**性质**：纯推理评估，无训练、无权重改动。

## 1. 测试条件

| 项 | 值 |
|---|---|
| 数据集 | `/data/cx_dir/project_data/model_test/small_cls6/val_1024`（2,525 图） |
| 评估脚本 | `/tmp/smallobj_eval/eval_checkpoint_ap.py`（与 ft/全类评估完全相同） |
| 设备 | 168 服务器，空闲 RTX 4090 D 48G（UUID `GPU-3f1cb04c-...`） |
| 推理耗时 | fz 219s（ft 195s、全类 241s） |

## 2. 被测模型

| 模型 | 配置 | checkpoint | 说明 |
|---|---|---|---|
| **ft** | `sp_ft_rep3_cls6_168.yml` | `outputs/dota15_cls6/last_with_meta.pth` | `finetune: True`，epoch 49，bs8 |
| **fz** | `sp_fz_rep3_cls6_168.yml` | `outputs/dota15_cls6_sp_fz/last.pth` | `finetune: False`（冻结 backbone），epoch 49，bs12，权重自带 meta |
| 全类（参考） | `sp_ft_rep3.yml` | `outputs/dota15_sp_ft_rep3/best_stg2.pth` | 全量 16 类数据训练，仅作参考 |

> [!note] 配置差异提醒
> fz 与 ft 除 `finetune` 外还有两处不同：`total_batch_size`（fz=12 vs ft=8）、`warmup_iter`（5 vs 20）。因此这不是严格的单变量对照，但主变量（backbone 是否微调）明确，结论方向仍可信。

## 3. 结果

### 3.1 总体

| 模型 | AP50 | AP75 | mAP50-95 |
|---|---|---|---|
| ft（微调骨干） | **0.4654** | **0.4004** | **0.3424** |
| fz（冻结骨干） | 0.4470 | 0.3781 | 0.3267 |
| 全类（参考） | 0.4472 | 0.2985 | 0.2693 |

### 3.2 六档 AP50

| 短边 | ft | fz | fz − ft | 全类（参考） |
|---|---|---|---|---|
| <8px | **0.2165** | 0.1948 | −0.0218 | 0.0486 |
| [8,12) | **0.6823** | 0.6374 | −0.0449 | 0.2080 |
| [12,16) | **0.7311** | 0.6295 | **−0.1016** | 0.2374 |
| [16,24) | **0.6828** | 0.6608 | −0.0221 | 0.3549 |
| [24,32) | **0.6092** | 0.5529 | −0.0564 | 0.4566 |
| ≥32 | 0.5384 | **0.5877** | **+0.0494** | 0.5247 |

## 4. 结论

1. **微调 backbone 对 `<32px` 小目标有明确收益**：ft 在全部 `<32px` 档均优于 fz，总体 AP50 高 1.8pp，AP75 高 2.2pp，mAP50-95 高 1.6pp；`[12,16)` 档差距最大（10.2pp）。
2. **冻结 backbone 在 ≥32px 档反而更好**（+4.9pp）：这与"冻结保留预训练权重、大目标表征更稳"的直觉一致，但本子集 ≥32px 只有 1,244 个框，统计可信度有限。
3. **两者都远优于全类模型**（在小目标档），说明 `small_cls6` 数据的针对性训练是主要收益来源；骨干微调在此基础上再带来一层提升。
4. **对 baseline 的影响**：ft 模型仍是最适合作为小目标消融 baseline 的起点（小目标 AP 最高）。若后续结构改动想隔离"骨干变化"的影响，fz 可作为对照点之一。

## 5. 产物

- 评估结果（168）：`out/dota_study/q_supplement/ap_cls6_fz_sixbins.json`
- 对比脚本：`tools/analysis/dota_study/smallobj_subset/compare_fz_ft.py`、`eval_fz.sh`

## 6. 关联
- [small_cls6 双模型对比测试](20261209_1730_small_cls6双模型对比测试.md)
- [DOTA15 小目标类别子集构建说明](20261204_1720_DOTA15小目标类别子集构建说明.md)
