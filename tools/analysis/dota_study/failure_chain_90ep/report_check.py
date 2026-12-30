#!/usr/bin/env python3
"""Final integrity checks for the 90-epoch failure-chain report deliverable."""
from __future__ import annotations
import json
import re
import sys
from pathlib import Path

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
OUT = REPO / "out/dota_study/90ep_chain"
DOCS = REPO / "docs/engineering"
ASSETS = DOCS / "assets/20261230_90ep_chain"
REPORT = DOCS / "20261230_2030_90epoch已完成方案失效链与机制签名深度诊断报告.md"
MODELS = ["sfz", "d1_sch1", "d1_sch2", "d2_tinyformer", "d3_qrefiner", "d5_dpgs"]
EXPECT_BINS = [2927, 13297, 13243, 14310, 4355, 1244]
LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
ARMS = ["d1_sch1_bypass", "d1_sch2_alpha0", "d1_sch2_alpha050", "d1_sch2_alpha1",
        "d2_zero_f2", "d3_s0", "d3_s050", "d3_s1", "d5_r0", "d5_r0125",
        "d5_r025", "d5_r050"]


def main():
    errs, warns, checks = [], [], {}

    def ck(name, ok, detail=""):
        checks[name] = {"ok": bool(ok), "detail": detail}
        if not ok:
            errs.append(f"{name}: {detail}")

    # 1) 12 ckpt shards + manifests
    man_ok = True
    man_detail = {}
    for m in MODELS:
        for ck_ in ("last", "best2"):
            d = OUT / "shards" / m / ck_
            mf = d / "manifest.json"
            done = d / "_DONE"
            if not mf.exists() or not done.exists():
                man_ok = False
                man_detail[f"{m}/{ck_}"] = "missing manifest/_DONE"
                continue
            man = json.loads(mf.read_text())
            shards = man.get("shards", [])
            sh_ok = len(shards) == man.get("n_shards") and all((d / s).exists() for s in shards)
            ok = (man.get("n_patches") == 2525 and man.get("n_gt_valid") == 49376 and sh_ok)
            man_detail[f"{m}/{ck_}"] = {"n_patches": man.get("n_patches"),
                                        "n_gt_valid": man.get("n_gt_valid"),
                                        "shards": len(shards), "shards_exist": sh_ok}
            if not ok:
                man_ok = False
    ck("shards_12_manifests", man_ok, str(man_detail))

    # 2) aggregate summary + meta
    summary = json.loads((OUT / "aggregates/summary.json").read_text())
    boot = json.loads((OUT / "aggregates/bootstrap.json").read_text())
    bmeta = json.loads((OUT / "aggregates/bootstrap_meta.json").read_text())
    apboot = json.loads((OUT / "aggregates/ap_bootstrap.json").read_text())
    bfdr = json.loads((OUT / "aggregates/bh_fdr.json").read_text())
    qtraj = json.loads((OUT / "aggregates/query_traj_summary.json").read_text())
    ck("aggregate_models", all(m in summary and set(summary[m]) == {"last", "best2"} for m in MODELS),
       f"models={list(summary)}")
    agg_ok = True
    agg_bad = []
    for m in MODELS:
        for ck_ in ("last", "best2"):
            r = summary[m][ck_]
            b = r["bin_counts"]
            bins_list = [b[l] for l in LABELS] if isinstance(b, dict) else list(b)
            ok = (r["n_patches"] == 2525 and r["n_gt"] == 49376 and bins_list == EXPECT_BINS
                  and all(r["checks"].values()))
            if not ok:
                agg_ok = False
                agg_bad.append((m, ck_, r.get("n_gt"), bins_list, r.get("checks")))
    ck("aggregate_checks_and_bins", agg_ok, str(agg_bad))
    ck("cluster_bootstrap", bmeta.get("n_clusters") == 377 and bmeta.get("n_boot") == 2000
       and bmeta.get("n_patches") == 2525 and bmeta.get("rng_seed") == 20261230, str(bmeta))
    ck("ap_bootstrap_keys", len(apboot) == 10 and all(("__last__" in k or "__best2__" in k) for k in apboot),
       f"n={len(apboot)}")
    ck("bh_fdr_present", "families" in bfdr or len(bfdr) > 0, f"top={list(bfdr)}")

    # 3) CF 12 arms full-val
    cf_ok = True
    cf_detail = {}
    for arm in ARMS:
        f = OUT / "cf" / f"cf_{arm}.json"
        if not f.exists():
            cf_ok = False
            cf_detail[arm] = "MISSING"
            continue
        j = json.loads(f.read_text())
        o = j.get("overall", {})
        bs = j.get("by_size", {})
        ec = j.get("e_coverage", {})
        ok = (j.get("n_patches") == 2525 and all(k in o for k in ("AP50", "AP75", "mAP50_95"))
              and all(l in bs for l in LABELS) and all(l in ec.get("by_bin", {}) for l in LABELS))
        cf_detail[arm] = {"n_patches": j.get("n_patches"), "AP50": o.get("AP50"),
                          "ok": ok}
        if not ok:
            cf_ok = False
    ck("cf_12_arms_full_val", cf_ok, str(cf_detail))

    # 4) probes 3 JSONs
    d5 = json.loads((OUT / "probes/d5_rescue.json").read_text())
    dens = json.loads((OUT / "probes/d1_sch2_density.json").read_text())
    hf = json.loads((OUT / "probes/d1_sch1_hf.json").read_text())
    ck("probe_d5_shape", d5.get("n_patches") == 2525 and d5.get("n_gt") == 49376
       and all(l in d5.get("gt_e_coverage", {}) for l in LABELS + ["all"]), str(d5.get("n_patches")))
    ck("probe_density_shape", dens.get("n_patches", 0) >= 300 and "stats" in dens, str(dens.get("n_patches")))
    ck("probe_hf_shape", hf.get("n_patches") == 2525 and "stats" in hf, str(hf.get("n_patches")))

    # 5) report/assets links
    report = REPORT.read_text(encoding="utf-8")
    links = re.findall(r"\]\(<([^>]+)>\)", report)
    missing_links = [l for l in links if not (REPORT.parent / l).exists()]
    ck("report_links", not missing_links, f"n={len(links)} missing={missing_links}")
    for bad in ("待完成", "待填", "to be filled", "fig05_mech??", "used? |"):
        ck(f"report_no_placeholder_{bad}", bad not in report, "found")
    for token in ("C1", "C2", "C3", "C4", "−6.63", "q=0.0013", "49,376", "2,525", "377",
                  "B=2000", "20261230", "BH-FDR"):
        ck(f"report_contains_{token}", token in report, "missing")
    figs = ["fig01_overall_ap_ci.png", "fig02_size_ap50_ci.png", "fig03_funnel_by_bin.png",
            "fig04_funnel_delta_ci.png", "fig05_mechanism_overview.png", "fig06_gt_outcomes.png",
            "fig07_pred_errors.png", "fig08_d3_refiner.png", "fig09_sch2_mechanism.png",
            "fig10_selection_levels.png", "fig11_d5_rescue.png", "fig12_counterfactual_dose.png"]
    missing_figs = [f for f in figs if not (ASSETS / f).exists()]
    ck("figures_12_present", not missing_figs, str(missing_figs))
    ck("final_tables_present", (OUT / "final_tables.md").exists(), "")
    ck("cf_table_present", (OUT / "cf_table.md").exists(), "")
    # report must cite all 12 figure files
    uncited = [f for f in figs if f not in report]
    ck("report_cites_all_figures", not uncited, str(uncited))

    # 6) deliverable JSON copies in docs assets
    copies = ["summary.json", "bootstrap_meta.json", "bh_fdr.json", "ap_bootstrap.json",
              "conditional.json", "query_traj_summary.json", "cf_table.json",
              "d5_rescue.json", "d1_sch2_density.json", "d1_sch1_hf.json"]
    miss_copies = [c for c in copies if not (ASSETS / c).exists()]
    ck("deliverable_copies_present", not miss_copies, str(miss_copies))

    res = {"ok": not errs, "n_checks": len(checks), "n_fail": len(errs),
           "errors": errs, "warnings": warns, "checks": checks,
           "summary": {"n_models": len(MODELS), "n_cf_arms": len(ARMS),
                       "n_clusters": bmeta.get("n_clusters"), "n_boot": bmeta.get("n_boot")}}
    outp = OUT / "logs/report_check.json"
    outp.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("ok", "n_checks", "n_fail", "errors", "summary")},
                     ensure_ascii=False, indent=1))
    print("REPORT_CHECK", "PASS" if res["ok"] else "FAIL")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
