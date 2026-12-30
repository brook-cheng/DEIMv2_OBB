# 机制探针汇总（冻结权重，纯推理）

## 1. d5 DPGS：无 quota (r=0, flag disabled) vs 官方 r=0.25

- patches=2525, GT=49376, elapsed=692.2s, cf={'before': 0.25, 'after': 0.0, 'tiny_query_quota_enabled': False, 'r0_interpretation': 'explicit no-quota path'}

| scope | n GT | r=0 E cov % | r=.25 E cov % | Δ (pp) [95% CI] | rescued | harmed | net | rescued final TP% | harmed final TP% | both final TP% | neither final TP% |
|---|---|---|---|---|---|---|---|---|---|---|---|
| <8 | 2927 | 84.25 | 84.28 | +0.03 [+0.00,+0.13] | 1 (0.03%) | 0 (0.00%) | 1 | 0.0 | nan | 95.5 | 18.7 |
| [8,12) | 13297 | 92.78 | 92.84 | +0.06 [+0.02,+0.12] | 8 (0.06%) | 0 (0.00%) | 8 | 50.0 | nan | 98.5 | 7.5 |
| [12,16) | 13243 | 91.42 | 91.46 | +0.04 [+0.01,+0.09] | 5 (0.04%) | 0 (0.00%) | 5 | 40.0 | nan | 99.1 | 3.5 |
| [16,24) | 14310 | 93.37 | 93.42 | +0.06 [+0.01,+0.13] | 8 (0.06%) | 0 (0.00%) | 8 | 37.5 | nan | 98.6 | 2.4 |
| [24,32) | 4355 | 95.61 | 95.66 | +0.05 [+0.00,+0.13] | 2 (0.05%) | 0 (0.00%) | 2 | 0.0 | nan | 98.0 | 3.2 |
| >=32 | 1244 | 95.50 | 95.74 | +0.24 [+0.00,+0.54] | 3 (0.24%) | 0 (0.00%) | 3 | 0.0 | nan | 97.4 | 20.8 |
| all | 49376 | 92.40 | 92.45 | +0.05 [+0.03,+0.09] | 27 (0.05%) | 0 (0.00%) | 27 | 33.3 | nan | 98.4 | 6.4 |

Selection（无 quota vs 官方 quota，每 patch 300 query）：

- Jaccard mean=0.6323, median=0.6349; 被配额替换比例=28.67% (≈86.0 token/patch)
- P3 token 数/patch: 无 quota 274.7 → 官方 242.9
- tiny-prior 数/patch: r=0 188.7 → 官方 242.9; quota group1=75.0
- 无 quota 下 GT 内选中 token 中心数/GT: mean=1.515, zero fraction=6.88% (overall), `<8` mean=1.076, zero=15.27%

## 2. d1_sch2 ResamplerNet 密度探针（378 个确定性抽样 patch，328 个含 GT 参与统计）

- n_patches=328, sample=first sorted patch per orig_id + first bin0 patch, elapsed=44.2s, visual_written=True

| stat | n | mean | median | p25 | p75 |
|---|---|---|---|---|---|
| n_gt | 328 | 28.7470 | 7.0000 | 2.0000 | 32.0000 |
| spearman | 328 | 0.1503 | 0.1207 | -0.0327 | 0.3293 |
| top5_overlap | 328 | 0.2170 | 0.1777 | 0.0846 | 0.3129 |
| center_ratio_mean | 328 | 1.0413 | 1.0418 | 1.0186 | 1.0595 |
| center_ratio_bin0_mean | 68 | 1.0366 | 1.0348 | 1.0214 | 1.0483 |
| density_entropy_norm | 328 | 1.0000 | 1.0000 | 1.0000 | 1.0000 |
| peak_uniform_ratio | 328 | 1.1121 | 1.1196 | 1.0909 | 1.1401 |
| mean_zoom | 328 | 1.0123 | 1.0123 | 1.0120 | 1.0125 |
| frac_zoom_gt1 | 328 | 0.0441 | 0.0267 | 0.0081 | 0.0609 |
| warp_gain_mean | 328 | 1.0972 | 1.0071 | 1.0011 | 1.0181 |

## 3. d1_sch1 ResizerNet 高频/对比度探针（全量 2,525 patches）

- n_patches=2525, patches_with_small_gt=1420, elapsed=231.1s
- note: ResizerNet only; x_out=resampler(x_in); small=GT short<16 dilated 5x5; bg=outside all GT dilated 5x5; Laplacian 3x3 energy in normalized grayscale input space

| stat | n | mean | median | p25 | p75 |
|---|---|---|---|---|---|
| rel_resid | 2050 | 0.5510 | 0.5002 | 0.3317 | 0.7022 |
| mean_abs_resid | 2050 | 0.3393 | 0.3541 | 0.2780 | 0.4138 |
| hf_small_in | 1420 | 1.1522 | 1.0095 | 0.1672 | 1.8527 |
| hf_small_out | 1420 | 1.0357 | 0.9497 | 0.2248 | 1.6247 |
| ratio_small | 1420 | 1.1487 | 0.9564 | 0.8757 | 1.2264 |
| hf_bg_in | 1420 | 0.1928 | 0.1586 | 0.0668 | 0.2727 |
| hf_bg_out | 1420 | 0.1954 | 0.1675 | 0.0801 | 0.2732 |
| ratio_bg | 1420 | 1.1262 | 1.0368 | 0.9589 | 1.2165 |
| contrast_in | 1420 | 6.5794 | 4.8183 | 2.8105 | 8.1815 |
| contrast_out | 1420 | 6.0437 | 4.5713 | 2.7872 | 7.6038 |
| contrast_ratio | 1420 | 1.0213 | 0.9306 | 0.8546 | 1.0212 |
| resid_small | 1420 | 0.4034 | 0.4191 | 0.3803 | 0.4444 |
| resid_bg | 2050 | 0.3370 | 0.3526 | 0.2694 | 0.4137 |

visual_picks: {"bin3": {"patch": "P0003__1__0___0", "short": 16.031219482421875}, "bin1": {"patch": "P0019__1__3296___2703", "short": 10.198039054870605}, "bin0": {"patch": "P0019__1__4120___2472", "short": 6.082762718200684}}
