#!/usr/bin/env python3
"""Summarize the three frozen-weight mechanism probes into markdown/JSON."""
from __future__ import annotations
import json
from pathlib import Path

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
OUT = REPO / "out/dota_study/90ep_chain"
LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]


def main():
    d5 = json.loads((OUT / "probes/d5_rescue.json").read_text())
    dens = json.loads((OUT / "probes/d1_sch2_density.json").read_text())
    hf = json.loads((OUT / "probes/d1_sch1_hf.json").read_text())
    lines = ["# 机制探针汇总（冻结权重，纯推理）", ""]

    lines += ["## 1. d5 DPGS：无 quota (r=0, flag disabled) vs 官方 r=0.25", "",
              f"- patches={d5['n_patches']}, GT={d5['n_gt']}, elapsed={d5['elapsed_s']:.1f}s, cf={d5['cf_info']}",
              "",
              "| scope | n GT | r=0 E cov % | r=.25 E cov % | Δ (pp) [95% CI] | rescued | harmed | net | rescued final TP% | harmed final TP% | both final TP% | neither final TP% |",
              "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab in LABELS + ["all"]:
        s = d5["gt_e_coverage"][lab]
        o = s["outcomes"]
        def tp(n):
            v = o[n]["final_TP_rate"]
            return "nan" if v is None else f"{100*v:.1f}"
        lines.append(
            f"| {lab} | {s['n_gt']} | {100*s['base_cov_rate']:.2f} | {100*s['official_cov_rate']:.2f} | "
            f"{100*s['delta_cov']:+.2f} [{100*s['delta_cov_ci95'][0]:+.2f},{100*s['delta_cov_ci95'][1]:+.2f}] | "
            f"{s['rescued']} ({100*s['rescued_rate']:.2f}%) | {s['harmed']} ({100*s['harmed_rate']:.2f}%) | {s['net_rescue']} | "
            f"{tp('rescued')} | {tp('harmed')} | {tp('both')} | {tp('neither')} |")
    sel = d5["selection"]
    lines += ["", "Selection（无 quota vs 官方 quota，每 patch 300 query）：", "",
              f"- Jaccard mean={sel['jaccard_mean']:.4f}, median={sel['jaccard_median']:.4f}; 被配额替换比例={100*sel['delta_fraction_mean']:.2f}% (≈{sel['rescue_tokens_mean']:.1f} token/patch)",
              f"- P3 token 数/patch: 无 quota {sel['base_P3_per_patch_mean']:.1f} → 官方 {sel['official_P3_per_patch_mean']:.1f}",
              f"- tiny-prior 数/patch: r=0 {sel['base_tiny_prior_per_patch_mean']:.1f} → 官方 {sel['official_tiny_prior_per_patch_mean']:.1f}; quota group1={sel['official_quota_group1_per_patch_mean']:.1f}",
              f"- 无 quota 下 GT 内选中 token 中心数/GT: mean={d5['base_selected_centers_in_gt_mean']:.3f}, zero fraction={100*d5['base_selected_centers_zero_frac']:.2f}% (overall), `<8` mean={d5['base_selected_centers_mean_b0']:.3f}, zero={100*d5['base_selected_centers_zero_frac_b0']:.2f}%",
              ""]

    lines += ["## 2. d1_sch2 ResamplerNet 密度探针（378 个确定性抽样 patch，328 个含 GT 参与统计）", "",
              f"- n_patches={dens['n_patches']}, sample={dens['sample']}, elapsed={dens['elapsed_s']:.1f}s, visual_written={dens.get('visual_written')}",
              "", "| stat | n | mean | median | p25 | p75 |", "|---|---|---|---|---|---|"]
    for k, v in dens["stats"].items():
        lines.append(f"| {k} | {v['n']} | {v['mean']:.4f} | {v['median']:.4f} | {v['p25']:.4f} | {v['p75']:.4f} |")
    lines += [""]

    lines += ["## 3. d1_sch1 ResizerNet 高频/对比度探针（全量 2,525 patches）", "",
              f"- n_patches={hf['n_patches']}, patches_with_small_gt={hf['n_patches_with_small_gt']}, elapsed={hf['elapsed_s']:.1f}s",
              f"- note: {hf['note']}",
              "", "| stat | n | mean | median | p25 | p75 |", "|---|---|---|---|---|---|"]
    for k, v in hf["stats"].items():
        if v is None:
            continue
        lines.append(f"| {k} | {v['n']} | {v['mean']:.4f} | {v['median']:.4f} | {v['p25']:.4f} | {v['p75']:.4f} |")
    if hf.get("visual_picks"):
        lines += ["", "visual_picks: " + json.dumps(hf["visual_picks"], ensure_ascii=False)]
    lines += [""]
    (OUT / "probes_summary.md").write_text("\n".join(lines), encoding="utf-8")
    payload = {"d5_rescue": d5, "d1_sch2_density": dens, "d1_sch1_hf": hf}
    (OUT / "probes_summary.json").write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines))
    print("PROBES_SUMMARY_DONE")


if __name__ == "__main__":
    main()
