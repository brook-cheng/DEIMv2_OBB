#!/usr/bin/env python3
"""Compact counterfactual table with deltas vs same-model official last."""
from __future__ import annotations
import json
from pathlib import Path

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
OUT = REPO / "out/dota_study/90ep_chain"
Q = REPO / "out/dota_study/q_supplement"
ARMS = [
    ("d1_sch1_bypass", "d1_sch1", "bypass_resizer", "—"),
    ("d1_sch2_alpha0", "d1_sch2", "sch2_grid_alpha", "0"),
    ("d1_sch2_alpha050", "d1_sch2", "sch2_grid_alpha", "0.5"),
    ("d1_sch2_alpha1", "d1_sch2", "sch2_grid_alpha", "1"),
    ("d2_zero_f2", "d2_tinyformer", "zero_f2", "—"),
    ("d3_s0", "d3_qrefiner", "d3_scale", "0"),
    ("d3_s050", "d3_qrefiner", "d3_scale", "0.5"),
    ("d3_s1", "d3_qrefiner", "d3_scale", "1"),
    ("d5_r0", "d5_dpgs", "d5_ratio", "0"),
    ("d5_r0125", "d5_dpgs", "d5_ratio", "0.125"),
    ("d5_r025", "d5_dpgs", "d5_ratio", "0.25"),
    ("d5_r050", "d5_dpgs", "d5_ratio", "0.5"),
]


def main():
    summ = json.loads((OUT / "aggregates/summary.json").read_text())
    rows = []
    raw = []
    for name, model, mode, dose in ARMS:
        f = OUT / "cf" / f"cf_{name}.json"
        if not f.exists():
            continue
        j = json.loads(f.read_text())
        o = j["overall"]
        ref = json.loads((Q / f"ap_ap_cls6_90ep_{model}_last_sixbins.json").read_text())
        ro = ref["overall"]
        ef = summ[model]["last"]["funnel"]["E"]
        e_cov = j["e_coverage"]
        e_cov_all = e_cov.get("coverage")
        e_cov_b0 = e_cov.get("by_bin", {}).get("<8", {}).get("coverage")
        base_b0 = ef.get("by_bin", {}).get("<8", {}).get("covered_rate")
        base_b1 = ef.get("by_bin", {}).get("[8,12)", {}).get("covered_rate")
        cf_b1 = e_cov.get("by_bin", {}).get("[8,12)", {}).get("coverage")
        rows.append([name, model, mode, dose,
                     f"{100*o['AP50']:.2f}", f"{100*(o['AP50']-ro['AP50']):+.2f}",
                     f"{100*o['AP75']:.2f}", f"{100*(o['AP75']-ro['AP75']):+.2f}",
                     f"{100*o['mAP50_95']:.2f}", f"{100*(o['mAP50_95']-ro['mAP50_95']):+.2f}",
                     f"{100*e_cov_all:.2f}", f"{100*(e_cov_all-ef['covered_rate_all']):+.2f}",
                     f"{100*e_cov_b0:.2f}", f"{100*(e_cov_b0-base_b0):+.2f}",
                     f"{100*cf_b1:.2f}", f"{100*(cf_b1-base_b1):+.2f}"])
        raw.append({"name": name, "model": model, "mode": mode, "dose": dose,
                    "overall": o, "e_coverage": e_cov, "ref_overall": ro,
                    "ref_E": ef})
    header = ["arm", "model", "mode", "dose", "AP50", "ΔAP50", "AP75", "ΔAP75",
              "mAP50-95", "ΔmAP", "E cov", "ΔE", "E<8", "ΔE<8", "E[8,12)", "ΔE[8,12)"]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(["---"] * len(header)) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(r) + " |")
    (OUT / "cf_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (OUT / "cf_table.json").write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(lines))
    print(f"CF_READY {len(rows)}/{len(ARMS)}")


if __name__ == "__main__":
    main()
