import json
from pathlib import Path

R = Path(__file__).resolve().parents[4] / "out/dota_study/90ep_chain"
ap = json.loads((R / "aggregates/ap_bootstrap.json").read_text())
ch = json.loads((R / "aggregates/bootstrap.json").read_text())
bh = json.loads((R / "aggregates/bh_fdr.json").read_text())
sm = json.loads((R / "aggregates/summary.json").read_text())
mods = ["d1_sch1", "d1_sch2", "d2_tinyformer", "d3_qrefiner", "d5_dpgs"]
print("=== AP selected primary ===")
for m in mods:
    for ck in ["last", "best2"]:
        key = f"{m}__{ck}__vs__sfz"
        d = ap[key]
        for met in ["overall_AP50", "overall_mAP50_95", "size_AP50_<8", "size_AP50_[24,32)", "size_AP50_>=32"]:
            e = d[met]
            q = bh["ap"].get(f"{key}::{met}", {}).get("q")
            print(f"{m:14s} {ck:5s} {met:18s} diff={100*e['point_diff']:+.2f}pp CI=[{100*e['ci95_diff'][0]:+.2f},{100*e['ci95_diff'][1]:+.2f}] q={q:.4f}" if q is not None else f"{m} {ck} {met} q=None")
print("\n=== q<=0.10 AP ===")
for t in bh["ap_family"]["summary"]["q_le_0.10"]:
    print(t, bh["ap"][t]["q"], bh["ap"][t]["point_diff"])
print("\n=== nominal CI exclude zero AP ===")
for t in bh["ap_family"]["summary"]["ci_excl_zero"]:
    e = bh["ap"][t]
    print(f"{t} diff={100*e['point_diff']:+.2f}pp q={e['q']:.4f}")
print("\n=== chain selected ===")
for m in mods:
    for ck in ["last", "best2"]:
        key = f"{m}__{ck}__vs__sfz"
        d = ch.get(key, {})
        for met in ["cov_E_all", "cov_E_b0", "cov_E_b1", "cov_final_all", "cov_final_b0",
                    "gtout_TP_b0", "pred_high_bg_per_patch", "P3_selected_frac", "tok_centers_in_gt",
                    "final_lost_given_L0", "recovery_TP_after_Efail"]:
            e = d.get(met)
            if not e or e.get("point_diff") is None:
                continue
            q = bh["funnel"].get(f"{key}::{met.replace('gtout_TP_b0','cov_final_b0')}", {}).get("q")
            print(f"{m:14s} {ck:5s} {met:24s} {e['point_model']:.4f} vs {e['point_base']:.4f} diff={e['point_diff']:+.4f} CI=[{e['ci95_diff'][0]:+.4f},{e['ci95_diff'][1]:+.4f}]")
print("\n=== query final outcomes (summary) ===")
for m in ["sfz"] + mods:
    for ck in ["last", "best2"]:
        q = sm[m][ck]["query_final_outcomes"]
        print(m, ck, {k: (v.get("count"), round(v.get("rate", 0) or 0, 4)) for k, v in q.items()})
print("\n=== mechanism scalars last ===")
for m in mods:
    ms = sm[m]["last"].get("mechanism_scalars", {})
    print(m, {k: round(v["mean"], 4) for k, v in ms.items() if k in
              ["m_mean_abs_resid", "m_rms_resid", "m_grad_in", "m_grad_out",
               "m_sch2_entropy_norm", "m_sch2_peak_uniform_ratio", "m_sch2_mean_zoom",
               "m_sch2_frac_zoom_gt_1", "m_sch2_frac_zoom_lt_1", "m_sch2_frac_fold",
               "m_pbm_f2_share", "m_pbm_f2_over_base", "m_pbm_p3_cat_rms", "m_pbm_p3_out_rms",
               "m_qref_delta_c_rms_mean", "m_qref_pre_c_rms_mean", "m_qref_delta_c_rel",
               "m_qref_delta_center_px", "m_qref_delta_wh_px", "m_qref_delta_angle_deg",
               "m_qref_pre_post_iou_mean"]})
print("\n=== task corpus counts ===")
p = R / "aggregates/query_traj_summary.json"
print("query_traj exists", p.exists())
