import json
import sys

path = sys.argv[1] if len(sys.argv) > 1 else "out/dota_study/90ep_chain/aggregates/summary.json"
s = json.load(open(path, encoding="utf-8"))
for m, cks in s.items():
    for ck, r in cks.items():
        print("=====", m, ck, "checks", r["checks"])
        print("n_gt", r["n_gt"], "bins", r["bin_counts"])
        print("GT final:", {k: round(v["rate"], 4) for k, v in r["gt_final_outcomes"].items()})
        print("GT final <8:", {k: round(v["by_bin"]["<8"]["rate"], 4) for k, v in r["gt_final_outcomes"].items()})
        print("token:", {k: round(v, 4) if isinstance(v, float) else v for k, v in r["token_support"].items() if k != "by_bin"})
        print("selection:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r["selection"].items() if k not in ("enc_score_mean", "enc_score_median", "enc_max_prob_mean")})
        for st in ("E", "R", "pre", "L0", "L5", "final"):
            f = r["funnel"][st]
            print(st, "cov_all", round(f["covered_rate"], 4), "iou_all", round(f["mean_iou"], 4),
                  "cov<8", round(f["covered_rate_<8"], 4), "iou<8", round(f["mean_iou_<8"], 4),
                  "cov[8,16)", round(f["covered_rate_[8,16)"], 4),
                  "surv", round(f.get("survival_rate", float("nan")), 4) if "survival_rate" in f else None,
                  "surv<8", round(f.get("survival_rate_<8", float("nan")), 4) if "survival_rate_<8" in f else None)
        print("pred:", {k: (round(v["per_patch"], 2) if isinstance(v, dict) and "per_patch" in v else v) for k, v in r["pred_outcomes"].items() if k not in ("score_ge_0.5", "score_mean")})
        print("mech:", {k: round(v["mean"], 4) for k, v in list(r["mechanism_scalars"].items())[:12]})
        if "d1_sch2_gt_mechanism" in r:
            sm = r["d1_sch2_gt_mechanism"]
            print("sch2:", {k: (round(sm[k]["mean"], 4), round(sm[k]["median"], 4)) for k in ("g_size_gain", "g_mag_center", "g_detJ", "g_zoom_center", "g_density_center_ratio", "g_warped_area_ratio")})
            print("sch2_nmod:", r["d1_sch2_nmod"])
        if "d3_query_mechanism" in r:
            print("d3:", {k: round(v["mean"], 4) for k, v in r["d3_query_mechanism"].items()})
        if "d5_group_mechanism" in r:
            print("d5:", json.dumps(r["d5_group_mechanism"], ensure_ascii=False))
