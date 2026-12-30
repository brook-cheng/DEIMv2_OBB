#!/usr/bin/env python3
"""Write M1 baseline anchor json + markdown from aggregate summary (no inference)."""
from __future__ import annotations
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
OUT = REPO / "out/dota_study/90ep_chain"
BINS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
GROUPS = {"<16": ["<8", "[8,12)", "[12,16)"], ">=32": [">=32"]}


def pct(x):
    return None if x is None else f"{100*x:.2f}%"


def main():
    summary = json.loads((OUT / "aggregates/summary.json").read_text())
    s = summary["sfz"]["last"]
    ref_path = REPO / "out/dota_study/q_supplement/ap_ap_cls6_90ep_sfz_last_sixbins.json"
    ref = json.loads(ref_path.read_text()) if ref_path.exists() else None

    funnel = s["funnel"]
    # compact rows
    fn_keys = ["E", "pre", "L0", "L1", "L2", "L3", "L4", "L5", "final"]
    fn = {}
    for k in fn_keys:
        r = funnel.get(k)
        if r is None:
            continue
        row = {"covered_rate": r.get("covered_rate"), "mean_iou": r.get("mean_iou"),
               "by_bin": {}, "by_group": {}}
        for b in BINS:
            row["by_bin"][b] = dict(r.get("by_bin", {}).get(b, {}))
        for g, bl in GROUPS.items():
            row["by_group"][g] = {"covered_rate": r.get(f"covered_rate_{g}"),
                                   "mean_iou": r.get(f"mean_iou_{g}"),
                                   "n": r.get(f"n_{g}")}
        if "survival_rate" in r:
            row["survival_rate"] = r.get("survival_rate")
            row["same_q_rate"] = r.get("same_q_rate")
        if "nmod_covered_rate" in r:
            row["nmod_covered_rate"] = r.get("nmod_covered_rate")
            row["nmod_mean_iou"] = r.get("nmod_mean_iou")
        fn[k] = row

    anchor = {
        "model": "sfz", "checkpoint": "last", "epoch": 89,
        "n_patches": s["n_patches"], "n_gt": s["n_gt"],
        "bin_counts": s["bin_counts"],
        "official_polygon_AP_definition": "exact convex polygon IoU@0.5, greedy score-order matching by class; six-bin GT=non-difficult only",
        "funnel": fn,
        "token_support": s["token_support"],
        "selection": s["selection"],
        "gt_final_outcomes": s["gt_final_outcomes"],
        "pred_outcomes": s["pred_outcomes"],
        "query_final_outcomes": s["query_final_outcomes"],
        "reference_overall_probIoU_AP": ref.get("overall") if ref else None,
        "reference_by_size_probIoU_AP": ref.get("by_size") if ref else None,
        "definitions": {
            "E": "selected 300 encoder top-k queries after enc_bbox_head (not all encoder tokens)",
            "pre": "decoder initial reference boxes (before 6 decoder layers)",
            "L0": "decoder layer 1 output boxes (before final head)",
            "final": "last decoder layer output (official top-300 predictions)",
            "covered": "max exact polygon IoU >= 0.5 against any query at that stage, any class",
            "TP": "greedy score-order same-class match IoU>=0.5; CLASS: different class IoU>=0.5; LOC: any class IoU>=0.1; MISS: otherwise",
            "p_outcome": "top-300 official predictions; TP/CLASS/LOC as above; DUP when matching same-class GT already matched; BG: ≤0.1; BELOW score<0.01",
            "high_bg": "BG prediction with score>=0.5",
        },
    }
    (OUT / "baseline_anchor.json").write_text(json.dumps(anchor, ensure_ascii=False, indent=1, default=float))

    lines = []
    lines.append("# M1 基线锚点：baseline s_fz last（90 epoch，全量 2,525 patches，exact polygon funnel）\n")
    lines.append(f"- GT: {s['n_gt']} 个非 difficult 目标；六档 {s['bin_counts']}")
    lines.append("- E 是 **top-k 选中的 300 个 encoder query** 的 enc_bbox_head 输出，不是全部 encoder token；因此 92.17% E 覆盖率不能与历史“全 encoder 34.3% 失败率”相减比较（口径不同）。")
    lines.append("- funnel 的 covered 是“任意 query、任意类别精确多边形 IoU≥0.5”；g_final_outcome 的 TP/CLASS/LOC/MISS 用贪心同类匹配，两者定义不同。正式 overall AP 为 ProbIoU 宏平均，见 90-epoch 消融报告；本漏斗不直接等于官方 AP。")
    lines.append("\n## 1. Funnel（covered_rate / mean_iou）\n")
    lines.append("| 阶段 | 全部 cov | mean IoU | <8 cov | [8,12) | [12,16) | [16,24) | [24,32) | >=32 |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for k in fn_keys:
        r = fn[k]
        bs = [r["by_bin"][b]["covered_rate"] for b in BINS]
        lines.append(f"| {k} | {pct(r['covered_rate'])} | {r['mean_iou']:.4f} | " + " | ".join(pct(x) for x in bs) + " |")
    lines.append("\n## 2. Token support（selected-centres）\n")
    ts = s["token_support"]
    lines.append(f"- ViT/16 centers in GT: mean {ts['vit_centers_in_gt_mean']:.3f}; zero frac {pct(ts['vit_centers_zero_frac'])}; tokens intersect GT mean {ts['vit_tokens_intersect_mean']:.2f}; nearest token dist mean {ts['best_token_dist_px_mean']:.2f}px")
    lines.append(f"- selected-center coverage: {ts['selected_centers_in_gt_mean_per_gt']:.3f}/GT; total {ts['selected_centers_in_gt_total']}")
    lines.append("| bin | n | ViT centers | zero frac | selected centers |")
    lines.append("|---|---:|---:|---:|---:|")
    for b in BINS:
        x = ts["by_bin"][b]
        lines.append(f"| {b} | {x['n']} | {x['vit_centers_in_gt_mean']:.3f} | {pct(x['vit_centers_zero_frac'])} | {x['selected_centers_in_gt_mean']:.3f} |")
    lines.append("\n## 3. Selection composition\n")
    sel = s["selection"]
    lines.append(f"- level fractions: P3 {pct(sel['level_fraction']['0'])} / P4 {pct(sel['level_fraction']['1'])} / P5 {pct(sel['level_fraction']['2'])}")
    lines.append(f"- tiny-prior fraction: {pct(sel['tiny_prior_fraction'])} ({sel['tiny_prior_count_per_patch']:.2f}/patch); tiny_mask quota count: {sel['tiny_mask_count_per_patch']:.2f}/patch; base_selected: {sel['base_selected_count_per_patch']:.2f}/patch")
    lines.append(f"- encoder score mean {sel['enc_score_mean']:.3f}, median {sel['enc_score_median']:.3f}; max class prob mean {sel['enc_max_prob_mean']:.3f}")
    lines.append("\n## 4. GT final outcomes (greedy matching, exact polygon IoU)\n")
    lines.append("| outcome | count | rate | " + " | ".join(BINS) + " |")
    lines.append("|---|---:|---:|" + "|".join(["---:"] * 6) + "|")
    for n in ("TP", "CLASS", "LOC", "MISS"):
        g = s["gt_final_outcomes"][n]
        vals = [pct(g["by_bin"][b]["rate"]) for b in BINS]
        lines.append(f"| {n} | {g['count']} | {pct(g['rate'])} | " + " | ".join(vals) + " |")
    lines.append("\n## 5. Predictions (official top-300)\n")
    pr = s["pred_outcomes"]
    lines.append("| outcome | count | per patch |")
    lines.append("|---|---:|---:|")
    for n in ("TP", "CLASS", "LOC", "DUP", "BG", "BELOW"):
        lines.append(f"| {n} | {pr[n]['count']} | {pr[n]['per_patch']:.2f} |")
    lines.append(f"\n- high_bg (score>=0.5 BG): {pr['high_bg']['count']} ({pr['high_bg']['per_patch']:.2f}/patch); eligible(score>=0.01): {pr['eligible_per_patch']:.2f}/patch; score>=0.5 count {pr['score_ge_0.5']['count']}; eligible score mean {pr['score_mean']:.4f}")
    lines.append("\n## 6. Mechanism anchor summary (baseline has no scheme mechanism)")
    lines.append("- baseline no resampler/qrefiner/quota; mechanism scalar means are absent (expected).")
    lines.append("\n## 7. Official reference (ProbIoU macro AP; from 90ep ablation JSON)\n")
    if ref:
        ov = ref["overall"]
        lines.append(f"- overall AP50 {100*ov['AP50']:.2f}, AP75 {100*ov['AP75']:.2f}, mAP50-95 {100*ov['mAP50_95']:.2f}, P {100*ov['precision']:.2f}, R {100*ov['recall']:.2f}, F1 {100*ov['f1']:.2f}")
        lines.append("| bin | n_gt | mAP50 | mAP50-95 |")
        lines.append("|---|---:|---:|---:|")
        for b in BINS:
            x = ref["by_size"][b]
            lines.append(f"| {b} | {x['n_gt']} | {100*x.get('mAP50', float('nan')):.2f} | {100*x.get('mAP50_95', float('nan')):.2f} |")
    (OUT / "m1_anchor.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("wrote baseline_anchor.json and m1_anchor.md")


if __name__ == "__main__":
    main()
