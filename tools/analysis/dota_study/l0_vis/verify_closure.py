"""Closure verification for the review 20261120_0929 correction round.

Checks the minimum acceptance evidence required by the review (section 5) and by
the correction spec docs/engineering/20261120_1050_L0诊断编码审核I01-I08修正规格.md:

  A1  V5 no-intervention IoU recomputed from the NPZ boxes against the ORIGINAL
      GT quads equals the saved ``il``/``ip`` (max |diff| <= 1e-5) and the
      coverage@0.5 decisions do not flip.
  A2  V5 baseline coverage in the JSON equals the recomputed coverage.
  A3  V5 delta point estimates in the JSON equal the direct original-sample
      mean(delta) computed from ``v5_iou.npz``; the point estimate is independent
      of the bootstrap seed.
  A4  Kept-CI unit regression: a synthetic delta with mean -0.5pp and CI lower
      -4pp must FAIL step 2; with CI lower -1.5pp it must PASS.
  A5  The four admission steps recomputed from the JSON numbers (via the shared
      ``admission_decision``) match the stored ``steps``/``verdict``.
  A6  V3 normalized sensitivity relation (per_raw_unit == per_t / sigma) and the
      per-row response range ordering (max >= p99 >= p95 >= median).
  A7  V4 per-head attention metrics recomputed from the NPZ match the JSON.
  A8  C01 layers are present, row counts are consistent, and the layer-C
      round-trip IoU evidence exists (median >= 0.9 for in-support rows).
  A9  Required JSON keys are present (no hand-written partial results).

Outputs: verify_closure.json
Exit code: 0 if every check passes, 1 otherwise.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from common import (
    OUT_DIR, admission_decision, cluster_bootstrap_mean, iou_boxes_vs_quads,
    load_frozen_config, load_val_unified, make_sets, orig_ids, save_json,
)

FAILS: list[str] = []
PASSES: list[str] = []


def check(name: str, ok: bool, detail="") -> None:
    line = f"{'PASS' if ok else 'FAIL'} {name}" + (f"  [{detail}]" if detail else "")
    print(line)
    (PASSES if ok else FAILS).append(name)
    if not ok:
        print(f"  -> {detail}")


def load_json(name: str):
    p = OUT_DIR / name
    if not p.exists():
        return None
    return json.loads(p.read_text(encoding="utf-8"))


def cov05(iou):
    return (np.asarray(iou) >= 0.5).astype(np.float64)


def cov075(iou):
    return (np.asarray(iou) >= 0.75).astype(np.float64)


def main() -> int:
    cfg = load_frozen_config()
    thr = {
        "delta_gain_pp": cfg["v5"]["thresholds"]["delta_gain_pp"],
        "delta_keep_pp": cfg["v5"]["thresholds"]["delta_keep_pp"],
        "kept_ci_lower_pp": cfg["v5"]["thresholds"]["kept_ci_lower_pp"],
        "delta_quality_pp": cfg["v5"]["thresholds"]["delta_quality_pp"],
    }
    z = load_val_unified()
    sets = make_sets(z)
    pre = sets["pre"]
    idx = np.where(pre)[0]
    n_pre = int(pre.sum())
    gt_corners = z["gt_corners"][pre].reshape(-1, 4, 2).astype(np.float64)
    il = z["il"][pre].astype(np.float64)
    ip = z["ip"][pre].astype(np.float64)
    lost_m = sets["lost"][idx]
    kept_m = sets["kept"][idx]
    groups = orig_ids(z["patch"])[idx]

    # ------------------------------------------------------------------ A1
    iou_l0 = iou_boxes_vs_quads(z["l0_box"][pre], gt_corners)
    iou_pre = iou_boxes_vs_quads(z["pre_box"][pre], gt_corners)
    d_l0 = float(np.max(np.abs(iou_l0 - il)))
    d_pre = float(np.max(np.abs(iou_pre - ip)))
    flips_l0 = int(((iou_l0 >= 0.5) != (il >= 0.5)).sum())
    flips_pre = int(((iou_pre >= 0.5) != (ip >= 0.5)).sum())
    check("A1.l0_iou_recompute_vs_saved", d_l0 <= 1e-5, f"max|diff|={d_l0:.3e}")
    check("A1.pre_iou_recompute_vs_saved", d_pre <= 1e-5, f"max|diff|={d_pre:.3e}")
    check("A1.no_coverage_flip_at_0.5", flips_l0 == 0 and flips_pre == 0,
          f"flips_l0={flips_l0} flips_pre={flips_pre}")

    # V5 arrays
    v5iou_path = OUT_DIR / "v5_iou.npz"
    v5m = load_json("v5_metrics.json")
    check("A9.v5_metrics_present", v5m is not None)
    v5z = None
    if v5iou_path.exists():
        v5z = np.load(v5iou_path)
    check("A9.v5_iou_npz_present", v5z is not None)
    label2key = {
        "I1_readout_shift": "I1_readout_shift",
        "I2_l2_normalize": "I2_l2_normalize",
        "I3_zero_topk16": "I3_zero_topk16",
    }
    if v5z is not None and v5m is not None:
        check("A1.v5_row_mapping_matches_pre_covered",
              "row_idx" in v5z and np.array_equal(v5z["row_idx"], idx),
              f"len={len(v5z['row_idx']) if 'row_idx' in v5z else 'missing'}")
        check("A1.v5_iou_l0_matches_recompute",
              "iou_l0" in v5z and float(np.max(np.abs(v5z["iou_l0"] - iou_l0))) <= 1e-6,
              f"max|diff|={float(np.max(np.abs(v5z['iou_l0'] - iou_l0))) if 'iou_l0' in v5z else 'missing':.3e}")
        fb = np.where(lost_m, iou_pre, iou_l0)
        check("A1.v5_fallback_mapping",
              "fallback" in v5z and float(np.max(np.abs(v5z["fallback"] - fb))) <= 1e-9,
              "fallback = lost->pre, kept->L0")
        # A2 baseline coverage
        base = v5m.get("baseline_coverage", {})
        check("A2.baseline_cov05_L0",
              abs(base.get("L0@0.5_overall", -1) - float(cov05(iou_l0).mean())) <= 1e-12,
              f"json={base.get('L0@0.5_overall')} recomputed={cov05(iou_l0).mean():.6f}")
        check("A2.baseline_cov075_L0",
              abs(base.get("L0@0.75_overall", -1) - float(cov075(iou_l0).mean())) <= 1e-12,
              f"json={base.get('L0@0.75_overall')} recomputed={cov075(iou_l0).mean():.6f}")
        check("A2.baseline_cov075_lost_fallback",
              abs(base.get("fallback@0.75_lost", -1) - float(cov075(fb[lost_m]).mean())) <= 1e-12,
              f"json={base.get('fallback@0.75_lost')} recomputed={cov075(fb[lost_m]).mean():.6f}")
        # A3 point estimates
        for name, key in label2key.items():
            if name not in v5z.files:
                check(f"A3.{name}_array", False, "missing intervention array")
                continue
            iou = v5z[name]
            d_over = cov05(iou) - cov05(iou_l0)
            d_kept = cov05(iou[kept_m]) - cov05(iou_l0[kept_m])
            d_lost75 = cov075(iou[lost_m]) - cov075(fb[lost_m])
            blocks = {
                "overall": (v5m["interventions"][name]["delta_vs_L0@0.5_overall_pp"], d_over, groups),
                "kept": (v5m["interventions"][name]["delta_vs_L0@0.5_kept_pp"], d_kept, groups[kept_m]),
                "lost75": (v5m["interventions"][name]["delta_vs_fallback@0.75_lost_pp"], d_lost75, groups[lost_m]),
            }
            for bname, (blk, d, g) in blocks.items():
                est1, _, _, _ = cluster_bootstrap_mean(d, g, n_iter=200, seed=1)
                est2, _, _, _ = cluster_bootstrap_mean(d, g, n_iter=200, seed=2)
                ok = (abs(blk["mean"] - float(np.mean(d)) * 100) <= 1e-9
                      and abs(est1 - est2) <= 0.0
                      and abs(blk["mean"] - est1 * 100) <= 1e-9)
                check(f"A3.{name}.{bname}_point_estimate",
                      ok, f"json={blk['mean']:.6f}pp direct={np.mean(d)*100:.6f}pp")

        # A4 kept-CI unit regression
        fail_case = admission_decision(
            {"mean": 0.0, "ci_lo": -0.1}, {"mean": -0.5, "ci_lo": -4.0},
            {"mean": 0.0, "ci_lo": -0.1}, 0.3, thr)
        pass_case = admission_decision(
            {"mean": 0.0, "ci_lo": -0.1}, {"mean": -0.5, "ci_lo": -1.5},
            {"mean": 0.0, "ci_lo": -0.1}, 0.3, thr)
        check("A4.kept_ci_unit_fail_case", fail_case["steps"]["step2_keep"] is False,
              "mean=-0.5pp, ci_lo=-4.0pp -> step2 False")
        check("A4.kept_ci_unit_pass_case", pass_case["steps"]["step2_keep"] is True,
              "mean=-0.5pp, ci_lo=-1.5pp -> step2 True")
        # A5 recompute steps from JSON
        for name in v5m.get("interventions", {}):
            blk = v5m["interventions"][name]
            step4 = blk.get("step4_detail", {}).get("max_single_group_share")
            dec = admission_decision(
                blk["delta_vs_L0@0.5_overall_pp"], blk["delta_vs_L0@0.5_kept_pp"],
                blk["delta_vs_fallback@0.75_lost_pp"], step4, thr)
            same = (dec["steps"] == blk["steps"] and dec["admitted"] == blk["admitted"]
                    and dec["verdict"] == blk["verdict"])
            check(f"A5.{name}_steps_recomputed", same,
                  f"json={blk['steps']} recomputed={dec['steps']}")
        check("A9.v5_unit_fields",
              all(k in v5m.get("fitted_params", {}) for k in ("sigma",))
              and "fit_set_primary" in json.dumps(v5m.get("fitted_params", {}), ensure_ascii=False),
              "I1 unit/fit-set fields present")

    # ------------------------------------------------------------------ A6
    v3m = load_json("v3_metrics.json")
    check("A9.v3_metrics_present", v3m is not None)
    if v3m is not None:
        sigma = float(v3m.get("sigma", float("nan")))
        ok_units, ok_order, detail = True, True, []
        for dname, d in v3m.get("directions", {}).items():
            for mode in ("mode_w", "mode_h"):
                s = d.get("sensitivity", {}).get(mode, {})
                slopes = s.get("slopes", {})
                per_t = slopes.get("median_abs_slope_per_t")
                per_raw = slopes.get("median_abs_slope_per_raw_unit")
                if per_t is None or per_raw is None:
                    ok_units = False
                    detail.append(f"{dname}/{mode}: missing slope units")
                    continue
                if abs(per_raw - per_t / sigma) > 1e-12 * max(1.0, abs(per_raw)):
                    ok_units = False
                    detail.append(f"{dname}/{mode}: {per_raw} != {per_t}/{sigma}")
                for t, st in s.get("per_row", {}).items():
                    vals = [st.get("median_abs"), st.get("p95_abs"), st.get("p99_abs"),
                            st.get("max_abs")]
                    if any(v is None for v in vals) or not (vals[3] >= vals[2] >= vals[1] >= vals[0]):
                        ok_order = False
                        detail.append(f"{dname}/{mode}/t={t}: bad ordering {vals}")
        check("A6.v3_normalized_sensitivity_units", ok_units, "; ".join(detail[:4]))
        check("A6.v3_per_row_range_ordering", ok_order, "; ".join(detail[4:8]))

    # ------------------------------------------------------------------ A7
    v4m = load_json("v4_metrics.json")
    check("A9.v4_metrics_present", v4m is not None)
    if v4m is not None:
        meta = json.loads((OUT_DIR / "l0_vis_val_full.npz.meta.json").read_text(encoding="utf-8"))
        H = int(meta["attn_geometry"]["n_heads"])
        P = int(sum(meta["attn_geometry"]["num_points_list"]))
        s_w = z["s_w"][pre].reshape(n_pre, H, P).astype(np.float64)
        loc = z["s_loc"][pre].reshape(n_pre, H, P, 2).astype(np.float64) * 1024.0
        from common import points_in_quad
        inside = np.zeros((n_pre, H, P), dtype=bool)
        for i in range(n_pre):
            inside[i] = points_in_quad(loc[i].reshape(-1, 2), gt_corners[i]).reshape(H, P)
        wsum = s_w.sum(axis=(0, 2))
        pooled = (s_w * inside).sum(axis=(0, 2)) / np.clip(wsum, 1e-12, None)
        ratio = inside.mean(axis=(0, 2))
        hm = v4m.get("head_metrics", {})
        if "pooled_mass_inside" in hm:
            err = float(np.max(np.abs(np.asarray(hm["pooled_mass_inside"]) - pooled)))
            err_r = float(np.max(np.abs(np.asarray(hm.get("inside_ratio", ratio)) - ratio)))
            check("A7.v4_head_pooled_mass_recompute", err <= 1e-9, f"max|diff|={err:.3e}")
            check("A7.v4_head_inside_ratio_recompute", err_r <= 1e-9, f"max|diff|={err_r:.3e}")
        else:
            check("A7.v4_head_metrics_present", False, "head_metrics.pooled_mass_inside missing")

    # ------------------------------------------------------------------ A8
    c01 = load_json("c01_target_layers.json")
    check("A9.c01_present", c01 is not None)
    if c01 is not None:
        layers = c01.get("layers", {})
        need = {"A_raw_continuous_collect", "B_dataset_representation",
                "C_training_encoded_target", "D_matched_representation_effect"}
        check("A8.c01_layers_present", need.issubset(set(layers)), f"layers={list(layers)}")
        check("A8.c01_n_rows", c01.get("n_rows") == n_pre, f"n_rows={c01.get('n_rows')} expected={n_pre}")
        c = layers.get("C_training_encoded_target", {})
        rt = c.get("roundtrip", {})
        med = rt.get("median_iou")
        check("A8.c01_layerC_roundtrip", med is not None and med >= 0.9,
              f"median_iou={med}")
        check("A8.c01_layerC_support_stats",
              "support" in c and "frac_rows_any_dim_outside" in c["support"],
              "support statistics present")

    # ------------------------------------------------------------------ A9 schema
    v1m = load_json("v1_metrics.json")
    v1x = load_json("v1_extra.json")
    v2m = load_json("v2_metrics.json")
    v2x = load_json("v2_extra.json")
    check("A9.v1_metrics_present", v1m is not None)
    if v1m is not None:
        check("A9.v1_stat_names",
              all(k in v1m for k in ("bin_median_mean_werr", "bin_equal_mean_werr",
                                     "sample_weighted_mean_werr")),
              "bin_median_mean / bin_equal_mean / sample_weighted_mean")
        labs = v1m.get("aspect_bin_labels", [])
        check("A9.v1_bin_labels_float",
              len(labs) == 5 and "[1,1)" not in labs and "[1,1.5)" in labs,
              f"labels={labs}")
    check("A9.v1_extra_present", v1x is not None and "per_class_summary" in (v1x or {}))
    check("A9.v2_metrics_present", v2m is not None)
    if v2m is not None:
        check("A9.v2_success_components",
              all("success_components" in v2m[d] for d in v2m),
              "near-constant included in success rule")
        check("A9.v2_point_estimate_rule",
              all("point_estimate_rule" in v2m[d].get("paired_delta_vs_best_base", {})
                  for d in v2m),
              "mean of original-sample paired delta")
    check("A9.v2_extra_present", v2x is not None and "grouped" in (v2x or {}))
    v2d = OUT_DIR / "v2_deltas.npz"
    check("A9.v2_deltas_npz_present", v2d.exists())
    if v2d.exists() and v2m is not None:
        dz = np.load(v2d)
        for dim in ("mode_w", "mode_h"):
            if f"delta_{dim}" in dz.files:
                est = float(np.mean(dz[f"delta_{dim}"]))
                check(f"A3.v2_{dim}_point_estimate",
                      abs(v2m[dim]["paired_delta_vs_best_base"]["mean"] - est) <= 1e-9,
                      f"json={v2m[dim]['paired_delta_vs_best_base']['mean']:.6f} direct={est:.6f}")
    check("A9.v5_groups_present", (OUT_DIR / "v5_groups.json").exists())

    payload = {"pass": len(FAILS) == 0, "n_pass": len(PASSES), "n_fail": len(FAILS),
               "fails": FAILS, "passes": PASSES}
    save_json(payload, "verify_closure.json")
    print(f"\n=== closure: {len(PASSES)} pass, {len(FAILS)} fail ===")
    if FAILS:
        print("FAILED checks: " + "; ".join(FAILS))
        return 1
    print("ALL CLOSURE CHECKS PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
