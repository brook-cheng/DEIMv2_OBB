# small-vehicle 与 ship 两类专项指标提取

- 成文时间：2026-12-31 14:00（Asia/Shanghai）
- 数据来源：`out/dota_study/q_supplement/ap_ap_cls6_90ep_<model>_<ckpt>_sixbins.json`（14 份官方 AP JSON）
- 配套数据：[two_class_tables.md](<assets/20261231_1400_two_class_metrics/two_class_tables.md>)、[two_class_metrics.json](<assets/20261231_1400_two_class_metrics/two_class_metrics.json>)
- 取数脚本：[extract_two_class_metrics.py](<../../tools/analysis/dota_study/failure_chain_90ep/extract_two_class_metrics.py>)
- 范围：baseline `s_fz`、`d1_sch1`、`d1_sch2`、`d2_tinyformer`、`d3_qrefiner`、`d5_dpgs`（均 90 epoch），以及 100 epoch 的 YOLO11x-OBB 外部参照；仅重排官方结果，**不重新推理、不训练**。

## 0. 口径

1. **分类别指标**取自官方 JSON 的 `overall.per_class["small-vehicle"]` 与 `overall.per_class["ship"]` 中的 `AP50`、`AP75`、`AP50_95`（即 mAP50-95）、`precision`、`recall`、`f1`。这些是该类别在官方六类评测中的分类别结果，单位为 %。
2. **两类宏平均（two-class macro）**是本报告对上述两个类别的指标做等权算术平均，用于回答“只看这两类时的平均表现”。它不是官方 `overall`；官方 `overall` 为六类宏平均，也不是按 GT 数量加权的微平均。
3. **分档 AP50** 取自同文件 `by_size[*].per_class_mAP50`，只对 GT 短边落入该档的同类 GT 计算。它与“整体分类别 AP50”是两套不同的匹配/忽略范围，**不能按档位加权还原整体 AP50，也不能把整体差值按档位直接拆分**。
4. **YOLO11x-OBB 为外部参照**（100 epoch），其 `best` 与 baseline `best2` 对照、`last` 与 baseline `last` 对照；训练轮次与协议不同，不能视为同预算对照实验。
5. 以下均为官方 JSON 的**点估计**；本轮未对这两类单独重做 cluster bootstrap 或 FDR 检验。此前六类整体/尺寸档的配对 bootstrap 与 BH-FDR 见 [90-epoch 失效链与机制签名深度诊断报告](<20261230_2030_90epoch已完成方案失效链与机制签名深度诊断报告.md>)，不能把本页差值直接当作统计显著性结论。
6. 验证集 non-difficult GT 中，small-vehicle 短边分档支撑为 `<8`: 2,123、`[8,12)`: 7,236、`[12,16)`: 3,150、`[16,24)`: 5,751、`[24,32)`: 223、`>=32`: **2**；ship 为 443 / 4,124 / 8,569 / 4,924 / 1,815 / 895。`small-vehicle >=32` 与 `[24,32)` 的支撑很弱，相关分档数值只作记录，不单独下结论。

## 1. 结论摘要

- **baseline 在 small-vehicle 上仍是 DEIM 方案中最高的点估计**：`last` AP50 59.62、AP75 44.85、mAP50-95 38.68；`best2` AP50 59.65、AP75 44.72、mAP50-95 38.65。五个结构方案在 `last` 和 `best2` 两个检查点上，small-vehicle 的 AP50/AP75/mAP 均低于 baseline。
- **ship 上仅 `d5_dpgs last` 高于 baseline**：AP50 83.44 vs 81.73（+1.71pp）、AP75 78.45 vs 76.95（+1.49pp）、mAP50-95 65.52 vs 64.47（+1.05pp）。但 `d5_dpgs best2` 的 ship AP50 仅 81.51 vs 81.50（+0.02pp，基本持平），且 d5 的 small-vehicle 在两个检查点都低于 baseline（`last` −1.15pp、`best2` −1.36pp AP50）。
- 以“两类等权宏平均 AP50”衡量：`d5_dpgs last` 为 70.95，较 baseline `last` 的 70.68 高 **+0.28pp**；`d5_dpgs best2` 为 69.90，较 baseline `best2` 的 70.57 低 **−0.67pp**。其余四个方案在 `last`/`best2` 的两类宏平均 AP50 均低于 baseline（d2 −3.74/−4.33pp，d3 −1.03/−1.10pp，d1_sch2 −1.09/−1.18pp，d1_sch1 −0.81/−0.61pp）。
- **YOLO11x-OBB 在两类整体指标上明显高于 baseline**（外部 100ep 参照）：`best` 的 small-vehicle AP50 69.77（+10.12pp）、ship AP50 87.90（+6.40pp），两类宏平均 78.83（+8.26pp）；`last` 为 small 68.91（+9.29pp）、ship 86.05（+4.32pp），两类宏平均 77.48（+6.80pp）。
- **分档 AP50 与整体 AP 的排序不完全一致**。例如 YOLO `best` 的 ship 整体 AP50 比 baseline `best2` 高 6.40pp，但 ship 在六个尺寸档内的分档 AP50 均低于 baseline `best2`；small-vehicle 的 YOLO 优势集中在 `<16px` 分档，在 `[16,24)` 与 `[24,32)` 分档则低于 baseline。该现象来自两套 AP 口径的匹配/忽略范围不同，应分别报告、分别解释。

## 2. 主指标：分类别 overall 与两类宏平均

### 2.1 `last` 检查点（%）

| 模型 | small AP50 | small AP75 | small mAP50-95 | ship AP50 | ship AP75 | ship mAP50-95 | 两类 AP50 | 两类 AP75 | 两类 mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline `s_fz` | 59.62 | 44.85 | 38.68 | 81.73 | 76.95 | 64.47 | 70.68 | 60.90 | 51.57 |
| `d1_sch1` LtR | 58.60 | 44.26 | 38.21 | 81.12 | 76.92 | 64.17 | 69.86 | 60.59 | 51.19 |
| `d1_sch2` LtD | 59.17 | 44.32 | 38.41 | 80.00 | 75.28 | 63.12 | 69.58 | 59.80 | 50.77 |
| `d2_tinyformer` PBM | 56.76 | 42.89 | 36.87 | 77.12 | 72.91 | 60.97 | 66.94 | 57.90 | 48.92 |
| `d3_qrefiner` QCR | 58.42 | 44.15 | 38.16 | 80.87 | 76.48 | 63.91 | 69.65 | 60.32 | 51.04 |
| `d5_dpgs` DPGS | 58.47 | 44.30 | 38.16 | 83.44 | 78.45 | 65.52 | 70.95 | 61.37 | 51.84 |
| YOLO11x-OBB（外部参照） | 68.91 | 51.66 | 44.99 | 86.05 | 79.61 | 68.39 | 77.48 | 65.64 | 56.69 |

### 2.2 `best2` / YOLO `best` 检查点（%）

| 模型 | small AP50 | small AP75 | small mAP50-95 | ship AP50 | ship AP75 | ship mAP50-95 | 两类 AP50 | 两类 AP75 | 两类 mAP50-95 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline `s_fz` best2 | 59.65 | 44.72 | 38.65 | 81.50 | 76.85 | 64.44 | 70.57 | 60.78 | 51.55 |
| `d1_sch1` LtR best2 | 58.72 | 44.33 | 38.34 | 81.21 | 77.13 | 64.35 | 69.97 | 60.73 | 51.35 |
| `d1_sch2` LtD best2 | 59.22 | 44.28 | 38.32 | 79.56 | 74.58 | 62.49 | 69.39 | 59.43 | 50.40 |
| `d2_tinyformer` PBM best2 | 54.87 | 41.46 | 35.80 | 77.63 | 73.83 | 61.47 | 66.25 | 57.65 | 48.64 |
| `d3_qrefiner` QCR best2 | 57.95 | 43.90 | 37.96 | 80.99 | 76.88 | 64.35 | 69.47 | 60.39 | 51.15 |
| `d5_dpgs` DPGS best2 | 58.29 | 44.42 | 38.24 | 81.51 | 77.96 | 64.88 | 69.90 | 61.19 | 51.56 |
| YOLO11x-OBB（外部参照） best | 69.77 | 52.68 | 45.86 | 87.90 | 80.98 | 69.50 | 78.83 | 66.83 | 57.68 |

### 2.3 相对 baseline 的差值（同检查点；pp）

| 模型 | ckpt | small ΔAP50 | small ΔAP75 | small ΔmAP | ship ΔAP50 | ship ΔAP75 | ship ΔmAP | 两类 ΔAP50 | 两类 ΔAP75 | 两类 ΔmAP |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `d1_sch1` LtR | last | -1.02 | -0.59 | -0.47 | -0.61 | -0.03 | -0.29 | -0.81 | -0.31 | -0.38 |
| `d1_sch1` LtR | best2 | -0.93 | -0.40 | -0.31 | -0.28 | +0.28 | -0.09 | -0.61 | -0.06 | -0.20 |
| `d1_sch2` LtD | last | -0.46 | -0.53 | -0.27 | -1.73 | -1.67 | -1.35 | -1.09 | -1.10 | -0.81 |
| `d1_sch2` LtD | best2 | -0.43 | -0.44 | -0.33 | -1.93 | -2.26 | -1.96 | -1.18 | -1.35 | -1.14 |
| `d2_tinyformer` PBM | last | -2.87 | -1.95 | -1.81 | -4.61 | -4.04 | -3.50 | -3.74 | -3.00 | -2.66 |
| `d2_tinyformer` PBM | best2 | -4.78 | -3.26 | -2.85 | -3.87 | -3.02 | -2.97 | -4.33 | -3.14 | -2.91 |
| `d3_qrefiner` QCR | last | -1.20 | -0.70 | -0.52 | -0.86 | -0.47 | -0.55 | -1.03 | -0.58 | -0.54 |
| `d3_qrefiner` QCR | best2 | -1.70 | -0.83 | -0.69 | -0.51 | +0.03 | -0.10 | -1.10 | -0.40 | -0.39 |
| `d5_dpgs` DPGS | last | -1.15 | -0.55 | -0.52 | +1.71 | +1.49 | +1.05 | +0.28 | +0.47 | +0.27 |
| `d5_dpgs` DPGS | best2 | -1.36 | -0.30 | -0.41 | +0.02 | +1.11 | +0.44 | -0.67 | +0.40 | +0.02 |
| YOLO11x-OBB（外部参照） | last | +9.29 | +6.81 | +6.31 | +4.32 | +2.66 | +3.92 | +6.80 | +4.74 | +5.12 |
| YOLO11x-OBB（外部参照） | best | +10.12 | +7.96 | +7.21 | +6.40 | +4.13 | +5.05 | +8.26 | +6.04 | +6.13 |

## 3. 分类别分尺寸档 AP50（%）

### 3.1 small-vehicle（验证集 non-difficult GT 数：2,123 / 7,236 / 3,150 / 5,751 / 223 / 2）

| 模型 | ckpt | <8 | [8,12) | [12,16) | [16,24) | [24,32) | >=32 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline `s_fz` | last | 20.27 | 44.10 | 54.76 | 76.43 | 25.55 | 0.00 |
| baseline `s_fz` | best2 | 20.08 | 43.92 | 54.65 | 76.18 | 25.46 | 0.00 |
| `d1_sch1` | last | 19.56 | 45.39 | 55.89 | 76.37 | 20.61 | 0.00 |
| `d1_sch1` | best2 | 19.70 | 45.28 | 56.40 | 76.33 | 19.93 | 0.00 |
| `d1_sch2` | last | 21.45 | 48.02 | 56.93 | 75.24 | 18.23 | 0.00 |
| `d1_sch2` | best2 | 21.64 | 48.38 | 57.59 | 76.07 | 19.01 | 0.00 |
| `d2_tinyformer` | last | 20.04 | 44.19 | 57.57 | 77.12 | 18.48 | 0.00 |
| `d2_tinyformer` | best2 | 20.45 | 46.66 | 57.23 | 77.66 | 20.41 | 0.00 |
| `d3_qrefiner` | last | 20.22 | 43.71 | 55.52 | 76.16 | 20.16 | 0.00 |
| `d3_qrefiner` | best2 | 20.50 | 43.84 | 55.94 | 76.98 | 20.16 | 0.00 |
| `d5_dpgs` | last | 20.90 | 44.38 | 54.73 | 74.66 | 14.79 | 0.00 |
| `d5_dpgs` | best2 | 21.17 | 44.85 | 58.15 | 76.89 | 18.02 | 0.00 |
| YOLO11x-OBB | last | 21.63 | 47.99 | 52.33 | 73.23 | 17.18 | 0.00 |
| YOLO11x-OBB | best | 21.38 | 48.15 | 56.64 | 74.03 | 16.77 | 0.00 |

### 3.2 ship（验证集 non-difficult GT 数：443 / 4,124 / 8,569 / 4,924 / 1,815 / 895）

| 模型 | ckpt | <8 | [8,12) | [12,16) | [16,24) | [24,32) | >=32 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline `s_fz` | last | 14.22 | 73.22 | 86.24 | 91.52 | 90.77 | 83.59 |
| baseline `s_fz` | best2 | 14.90 | 73.31 | 86.27 | 91.77 | 90.54 | 83.93 |
| `d1_sch1` | last | 14.93 | 72.65 | 86.05 | 90.95 | 90.18 | 83.82 |
| `d1_sch1` | best2 | 15.07 | 72.60 | 85.97 | 90.97 | 90.06 | 83.89 |
| `d1_sch2` | last | 14.94 | 74.77 | 87.81 | 92.21 | 91.15 | 85.66 |
| `d1_sch2` | best2 | 14.26 | 75.31 | 87.85 | 92.59 | 91.09 | 86.09 |
| `d2_tinyformer` | last | 12.31 | 74.06 | 86.92 | 90.57 | 90.53 | 85.57 |
| `d2_tinyformer` | best2 | 12.29 | 75.39 | 87.10 | 91.47 | 91.08 | 85.39 |
| `d3_qrefiner` | last | 17.83 | 73.37 | 86.27 | 91.56 | 91.50 | 85.83 |
| `d3_qrefiner` | best2 | 17.78 | 73.24 | 86.45 | 91.70 | 91.93 | 85.64 |
| `d5_dpgs` | last | 15.07 | 73.53 | 86.48 | 91.35 | 90.84 | 84.89 |
| `d5_dpgs` | best2 | 13.45 | 75.08 | 87.56 | 92.94 | 92.40 | 85.31 |
| YOLO11x-OBB | last | 12.85 | 67.19 | 82.55 | 88.85 | 87.90 | 77.96 |
| YOLO11x-OBB | best | 12.85 | 66.66 | 83.20 | 88.91 | 86.56 | 75.54 |

## 4. 数据解读

### 4.1 两类本身的难度与支撑不对称

- baseline `last` 的 ship AP50/AP75/mAP50-95 为 81.73/76.95/64.47，small-vehicle 为 59.62/44.85/38.68；两类宏平均为 70.68/60.90/51.57。small-vehicle 是两者中更弱的一类，且在 `<8` 与 `[8,12)` 档的 AP50 仅 20.27/44.10，`[16,24)` 档反而达到 76.43。
- small-vehicle 的验证集 GT 支撑主要集中在 `[8,12)`（7,236）与 `[16,24)`（5,751）；`[24,32)` 只有 223 个 GT、`>=32` 只有 2 个 GT，所以表 3.1 后两档的 0.00 不能解读为“该模型在大尺寸小汽车上全部失败”，只能说明该档支撑不足且无命中。ship 的 GT 支撑主要在 `[12,16)`（8,569）、`[16,24)`（4,924）与 `[8,12)`（4,124），分档估计相对稳定。

### 4.2 五个结构方案相对 baseline

- **没有任何 DEIM 方案在两个检查点上提高 small-vehicle 的任一主指标**；`last` AP50 最接近 baseline 的是 `d1_sch2`（59.17 vs 59.62，−0.46pp），但 AP75/mAP 也低于 baseline。`d2_tinyformer` 在 small-vehicle 上降幅最大（`last` AP50 −2.87pp、best2 −4.78pp），在 ship 上也下降（−4.61/−3.87pp）。
- **ship 只有 `d5_dpgs last` 高于 baseline**：AP50 +1.71pp、AP75 +1.49pp、mAP +1.05pp；其 Precision/Recall/F1 为 89.82/78.94/84.03，baseline `last` 为 87.63/78.61/82.88。`d5_dpgs best2` 的 ship 仅 AP50 +0.02pp、AP75 +1.11pp、mAP +0.44pp，未在两个检查点同向超过 baseline。与此同时，d5 的 small-vehicle recall 较低（`last` 53.40 vs baseline 57.41，Precision 79.48 vs 77.25）；两类的等权宏平均 AP50 在 `last` 仅 +0.28pp，在 `best2` 为 −0.67pp。
- `d1_sch2` 在分档 AP50 上对 small-vehicle 的 `<8`（21.45 vs 20.27，last）和 `[8,12)`（48.02 vs 44.10，last）有较高的点估计，但其整体 small-vehicle AP50 仍低 −0.46pp，ship 则低 −1.73/−1.93pp；`d1_sch2` 在 six-bin `<8` 整体上的收益不能等价为“small-vehicle 整体变好”。
- 以“两类等权宏平均 AP50”排序，`last` 为：d5 70.95、baseline 70.68、d1_sch1 69.86、d3 69.65、d1_sch2 69.58、d2 66.94；`best2` 为：baseline 70.57、d1_sch1 69.97、d5 69.90、d3 69.47、d1_sch2 69.39、d2 66.25。也就是说，两类平均下 d5 `last` 仅比 baseline 高 0.28pp，而 `best2` 还低 0.67pp，不能作为稳定超过 baseline 的证据。

### 4.3 YOLO11x-OBB 外部参照

- YOLO `best` 的 small-vehicle AP50/AP75/mAP 为 69.77/52.68/45.86，较 baseline `best2` 高 +10.12/+7.96/+7.21pp；ship 为 87.90/80.98/69.50，较 baseline `best2` 高 +6.40/+4.13/+5.05pp。两类宏平均 AP50/AP75/mAP 为 78.83/66.83/57.68，较 baseline `best2` 高 +8.26/+6.04/+6.13pp；`last` 的宏平均提升为 +6.80/+4.74/+5.12pp。
- **分档与整体口径差异**：YOLO `best` 的 small-vehicle 分档 AP50 在 `<8`、`[8,12)`、`[12,16)` 分别高于 baseline `best2`（21.38 vs 20.08、48.15 vs 43.92、56.64 vs 54.65），但在 `[16,24)`（74.03 vs 76.18）与 `[24,32)`（16.77 vs 25.46）低于 baseline；ship 的六个分档 AP50 则全部低于 baseline `best2`。尽管 ship 的分档 AP50 较低，YOLO `best` 的 ship 整体 AP50 仍为 87.90 vs 81.50。解释时应区分：整体分类别 AP50 在同一类别的全部 GT 上排序，分档 AP50 仅在同一档 GT 上计算且忽略档外 GT，两者不是可加分解关系。
- YOLO 为 100 epoch 外部参照，任务预算与训练配置和 90 epoch DEIM 不同，只能作为能力上界参照，不用于证明任何 DEIM 结构改动的因果效果。

## 5. 文件与复现

- 完整分类别表（含 Precision/Recall/F1、两类宏平均、差值、分档 AP50）：[two_class_tables.md](<assets/20261231_1400_two_class_metrics/two_class_tables.md>)
- 机器可读数据：[two_class_metrics.json](<assets/20261231_1400_two_class_metrics/two_class_metrics.json>)
- 复现命令（仅读取官方 JSON）：

```bash
bash out/dota_study/90ep_chain/run_py.sh tools/analysis/dota_study/failure_chain_90ep/extract_two_class_metrics.py
```

输出目录 `docs/engineering/assets/20261231_1400_two_class_metrics/`。本页数据与生成脚本同源，未修改官方 AP JSON 或任何权重。
