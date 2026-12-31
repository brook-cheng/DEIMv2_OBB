# small-vehicle 与 ship 官方分类别指标（自动汇总）

来源：`out/dota_study/q_supplement/ap_ap_cls6_90ep_<model>_<ckpt>_sixbins.json` 的 `overall.per_class` 与 `by_size[*].per_class_mAP50`；仅重排官方结果，不重新推理。AP 数值单位为 %；two-class macro 为两类 AP 的算术平均（非按 GT 数加权）。

## small-vehicle 分类别主指标（%）

| 模型 | ckpt | AP50 | AP75 | mAP50-95 | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline s_fz | last | 59.62 | 44.85 | 38.68 | 77.25 | 57.41 | 65.87 |
| baseline s_fz | best2 | 59.65 | 44.72 | 38.65 | 79.13 | 55.86 | 65.49 |
| d1_sch1 LtR | last | 58.60 | 44.26 | 38.21 | 77.82 | 55.04 | 64.47 |
| d1_sch1 LtR | best2 | 58.72 | 44.33 | 38.34 | 77.84 | 55.03 | 64.48 |
| d1_sch2 LtD | last | 59.17 | 44.32 | 38.41 | 79.98 | 54.08 | 64.53 |
| d1_sch2 LtD | best2 | 59.22 | 44.28 | 38.32 | 78.32 | 55.13 | 64.71 |
| d2_tinyformer PBM | last | 56.76 | 42.89 | 36.87 | 73.36 | 54.88 | 62.79 |
| d2_tinyformer PBM | best2 | 54.87 | 41.46 | 35.80 | 68.84 | 55.72 | 61.59 |
| d3_qrefiner QCR | last | 58.42 | 44.15 | 38.16 | 78.81 | 54.27 | 64.28 |
| d3_qrefiner QCR | best2 | 57.95 | 43.90 | 37.96 | 76.00 | 55.85 | 64.38 |
| d5_dpgs DPGS | last | 58.47 | 44.30 | 38.16 | 79.48 | 53.40 | 63.88 |
| d5_dpgs DPGS | best2 | 58.29 | 44.42 | 38.24 | 78.83 | 53.07 | 63.43 |
| YOLO11x-OBB (100ep) | last | 68.91 | 51.66 | 44.99 | 87.97 | 62.22 | 72.89 |
| YOLO11x-OBB (100ep) | best | 69.77 | 52.68 | 45.86 | 85.34 | 66.29 | 74.62 |

## small-vehicle 分尺寸档 AP50（%）与验证集 non-difficult GT 支撑（n）

| 模型 | ckpt | <8 | [8,12) | [12,16) | [16,24) | [24,32) | >=32 |
|---|---|---:|---:|---:|---:|---:|---:|
| **GT 数（non-difficult）** | — | 2123 | 7236 | 3150 | 5751 | 223 | 2 |
| baseline s_fz | last | 20.27 | 44.10 | 54.76 | 76.43 | 25.55 | 0.00 |
| baseline s_fz | best2 | 20.08 | 43.92 | 54.65 | 76.18 | 25.46 | 0.00 |
| d1_sch1 LtR | last | 19.56 | 45.39 | 55.89 | 76.37 | 20.61 | 0.00 |
| d1_sch1 LtR | best2 | 19.70 | 45.28 | 56.40 | 76.33 | 19.93 | 0.00 |
| d1_sch2 LtD | last | 21.45 | 48.02 | 56.93 | 75.24 | 18.23 | 0.00 |
| d1_sch2 LtD | best2 | 21.64 | 48.38 | 57.59 | 76.07 | 19.01 | 0.00 |
| d2_tinyformer PBM | last | 20.04 | 44.19 | 57.57 | 77.12 | 18.48 | 0.00 |
| d2_tinyformer PBM | best2 | 20.45 | 46.66 | 57.23 | 77.66 | 20.41 | 0.00 |
| d3_qrefiner QCR | last | 20.22 | 43.71 | 55.52 | 76.16 | 20.16 | 0.00 |
| d3_qrefiner QCR | best2 | 20.50 | 43.84 | 55.94 | 76.98 | 20.16 | 0.00 |
| d5_dpgs DPGS | last | 20.90 | 44.38 | 54.73 | 74.66 | 14.79 | 0.00 |
| d5_dpgs DPGS | best2 | 21.17 | 44.85 | 58.15 | 76.89 | 18.02 | 0.00 |
| YOLO11x-OBB (100ep) | last | 21.63 | 47.99 | 52.33 | 73.23 | 17.18 | 0.00 |
| YOLO11x-OBB (100ep) | best | 21.38 | 48.15 | 56.64 | 74.03 | 16.77 | 0.00 |

## ship 分类别主指标（%）

| 模型 | ckpt | AP50 | AP75 | mAP50-95 | Precision | Recall | F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline s_fz | last | 81.73 | 76.95 | 64.47 | 87.63 | 78.61 | 82.88 |
| baseline s_fz | best2 | 81.50 | 76.85 | 64.44 | 88.19 | 78.23 | 82.91 |
| d1_sch1 LtR | last | 81.12 | 76.92 | 64.17 | 88.40 | 77.87 | 82.80 |
| d1_sch1 LtR | best2 | 81.21 | 77.13 | 64.35 | 88.46 | 77.83 | 82.80 |
| d1_sch2 LtD | last | 80.00 | 75.28 | 63.12 | 88.48 | 75.68 | 81.58 |
| d1_sch2 LtD | best2 | 79.56 | 74.58 | 62.49 | 87.33 | 75.53 | 81.01 |
| d2_tinyformer PBM | last | 77.12 | 72.91 | 60.97 | 83.18 | 74.39 | 78.54 |
| d2_tinyformer PBM | best2 | 77.63 | 73.83 | 61.47 | 81.11 | 75.01 | 77.94 |
| d3_qrefiner QCR | last | 80.87 | 76.48 | 63.91 | 87.23 | 77.74 | 82.21 |
| d3_qrefiner QCR | best2 | 80.99 | 76.88 | 64.35 | 86.47 | 78.26 | 82.16 |
| d5_dpgs DPGS | last | 83.44 | 78.45 | 65.52 | 89.82 | 78.94 | 84.03 |
| d5_dpgs DPGS | best2 | 81.51 | 77.96 | 64.88 | 88.18 | 77.44 | 82.46 |
| YOLO11x-OBB (100ep) | last | 86.05 | 79.61 | 68.39 | 95.66 | 83.53 | 89.19 |
| YOLO11x-OBB (100ep) | best | 87.90 | 80.98 | 69.50 | 94.38 | 85.12 | 89.51 |

## ship 分尺寸档 AP50（%）与验证集 non-difficult GT 支撑（n）

| 模型 | ckpt | <8 | [8,12) | [12,16) | [16,24) | [24,32) | >=32 |
|---|---|---:|---:|---:|---:|---:|---:|
| **GT 数（non-difficult）** | — | 443 | 4124 | 8569 | 4924 | 1815 | 895 |
| baseline s_fz | last | 14.22 | 73.22 | 86.24 | 91.52 | 90.77 | 83.59 |
| baseline s_fz | best2 | 14.90 | 73.31 | 86.27 | 91.77 | 90.54 | 83.93 |
| d1_sch1 LtR | last | 14.93 | 72.65 | 86.05 | 90.95 | 90.18 | 83.82 |
| d1_sch1 LtR | best2 | 15.07 | 72.60 | 85.97 | 90.97 | 90.06 | 83.89 |
| d1_sch2 LtD | last | 14.94 | 74.77 | 87.81 | 92.21 | 91.15 | 85.66 |
| d1_sch2 LtD | best2 | 14.26 | 75.31 | 87.85 | 92.59 | 91.09 | 86.09 |
| d2_tinyformer PBM | last | 12.31 | 74.06 | 86.92 | 90.57 | 90.53 | 85.57 |
| d2_tinyformer PBM | best2 | 12.29 | 75.39 | 87.10 | 91.47 | 91.08 | 85.39 |
| d3_qrefiner QCR | last | 17.83 | 73.37 | 86.27 | 91.56 | 91.50 | 85.83 |
| d3_qrefiner QCR | best2 | 17.78 | 73.24 | 86.45 | 91.70 | 91.93 | 85.64 |
| d5_dpgs DPGS | last | 15.07 | 73.53 | 86.48 | 91.35 | 90.84 | 84.89 |
| d5_dpgs DPGS | best2 | 13.45 | 75.08 | 87.56 | 92.94 | 92.40 | 85.31 |
| YOLO11x-OBB (100ep) | last | 12.85 | 67.19 | 82.55 | 88.85 | 87.90 | 77.96 |
| YOLO11x-OBB (100ep) | best | 12.85 | 66.66 | 83.20 | 88.91 | 86.56 | 75.54 |

## 两类宏平均与相对 baseline 的差值

| 模型 | ckpt | 对照 baseline | 两类 AP50 | 两类 AP75 | 两类 mAP50-95 | ΔAP50 pp | ΔAP75 pp | ΔmAP pp |
|---|---|---|---:|---:|---:|---:|---:|---:|
| baseline s_fz | last | baseline last | 70.68 | 60.90 | 51.57 | +0.00 | +0.00 | +0.00 |
| baseline s_fz | best2 | baseline best2 | 70.57 | 60.78 | 51.55 | +0.00 | +0.00 | +0.00 |
| d1_sch1 LtR | last | baseline last | 69.86 | 60.59 | 51.19 | -0.81 | -0.31 | -0.38 |
| d1_sch1 LtR | best2 | baseline best2 | 69.97 | 60.73 | 51.35 | -0.61 | -0.06 | -0.20 |
| d1_sch2 LtD | last | baseline last | 69.58 | 59.80 | 50.77 | -1.09 | -1.10 | -0.81 |
| d1_sch2 LtD | best2 | baseline best2 | 69.39 | 59.43 | 50.40 | -1.18 | -1.35 | -1.14 |
| d2_tinyformer PBM | last | baseline last | 66.94 | 57.90 | 48.92 | -3.74 | -3.00 | -2.66 |
| d2_tinyformer PBM | best2 | baseline best2 | 66.25 | 57.65 | 48.64 | -4.33 | -3.14 | -2.91 |
| d3_qrefiner QCR | last | baseline last | 69.65 | 60.32 | 51.04 | -1.03 | -0.58 | -0.54 |
| d3_qrefiner QCR | best2 | baseline best2 | 69.47 | 60.39 | 51.15 | -1.10 | -0.40 | -0.39 |
| d5_dpgs DPGS | last | baseline last | 70.95 | 61.37 | 51.84 | +0.28 | +0.47 | +0.27 |
| d5_dpgs DPGS | best2 | baseline best2 | 69.90 | 61.19 | 51.56 | -0.67 | +0.40 | +0.02 |
| YOLO11x-OBB (100ep) | last | baseline last | 77.48 | 65.64 | 56.69 | +6.80 | +4.74 | +5.12 |
| YOLO11x-OBB (100ep) | best | baseline best2 | 78.83 | 66.83 | 57.68 | +8.26 | +6.04 | +6.13 |

## 分类别相对 baseline 差值（pp）

| 模型 | ckpt | 对照 baseline | small ΔAP50 | small ΔAP75 | small ΔmAP | ship ΔAP50 | ship ΔAP75 | ship ΔmAP |
|---|---|---|---:|---:|---:|---:|---:|---:|
| baseline s_fz | last | baseline last | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| baseline s_fz | best2 | baseline best2 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 | +0.00 |
| d1_sch1 LtR | last | baseline last | -1.02 | -0.59 | -0.47 | -0.61 | -0.03 | -0.29 |
| d1_sch1 LtR | best2 | baseline best2 | -0.93 | -0.40 | -0.31 | -0.28 | +0.28 | -0.09 |
| d1_sch2 LtD | last | baseline last | -0.46 | -0.53 | -0.27 | -1.73 | -1.67 | -1.35 |
| d1_sch2 LtD | best2 | baseline best2 | -0.43 | -0.44 | -0.33 | -1.93 | -2.26 | -1.96 |
| d2_tinyformer PBM | last | baseline last | -2.87 | -1.95 | -1.81 | -4.61 | -4.04 | -3.50 |
| d2_tinyformer PBM | best2 | baseline best2 | -4.78 | -3.26 | -2.85 | -3.87 | -3.02 | -2.97 |
| d3_qrefiner QCR | last | baseline last | -1.20 | -0.70 | -0.52 | -0.86 | -0.47 | -0.55 |
| d3_qrefiner QCR | best2 | baseline best2 | -1.70 | -0.83 | -0.69 | -0.51 | +0.03 | -0.10 |
| d5_dpgs DPGS | last | baseline last | -1.15 | -0.55 | -0.52 | +1.71 | +1.49 | +1.05 |
| d5_dpgs DPGS | best2 | baseline best2 | -1.36 | -0.30 | -0.41 | +0.02 | +1.11 | +0.44 |
| YOLO11x-OBB (100ep) | last | baseline last | +9.29 | +6.81 | +6.31 | +4.32 | +2.66 | +3.92 |
| YOLO11x-OBB (100ep) | best | baseline best2 | +10.12 | +7.96 | +7.21 | +6.40 | +4.13 | +5.05 |
