#!/usr/bin/env python3
"""Benjamini-Hochberg FDR q-values for pre-registered primary contrasts.

The bootstrap JSON files store point_diff and bootstrap SD (not raw draws);
p-values are therefore normal-approximation two-sided p from z=diff/sd.  Nominal
95% percentile CIs are reported alongside q; this approximation is disclosed in
the report.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
OUT = REPO / "out/dota_study/90ep_chain"


def bh(entries):
    """entries: list of (name, p). Returns dict name->(p,q)."""
    valid = [(n, p) for n, p in entries if p is not None and np.isfinite(p)]
    if not valid:
        return {}
    order = sorted(range(len(valid)), key=lambda i: valid[i][1])
    m = len(valid)
    q = [None] * m
    prev = 1.0
    for rank in range(m - 1, -1, -1):
        i = order[rank]
        p = valid[i][1]
        val = min(prev, p * m / (rank + 1))
        q[i] = val
        prev = val
    return {valid[i][0]: {"p": float(valid[i][1]), "q": float(q[i])} for i in range(m)}


def p_norm(diff, sd):
    if diff is None or sd is None:
        return None
    if not (np.isfinite(diff) and np.isfinite(sd)) or sd <= 0:
        return None
    try:
        from scipy.stats import norm
        z = abs(float(diff)) / float(sd)
        return float(2.0 * norm.sf(z))
    except Exception:
        z = abs(float(diff)) / float(sd)
        return float(np.clip(2.0 * (1.0 - 0.5 * (1.0 + np.vectorize(np.math.erf)(z / np.sqrt(2.0)))) if hasattr(np, "math") else 2.0, 0, 1))


def main():
    ap = json.loads((OUT / "aggregates/ap_bootstrap.json").read_text())
    ch = json.loads((OUT / "aggregates/bootstrap.json").read_text())
    ap_primary = ["overall_AP50", "overall_AP75", "overall_mAP50_95",
                  "size_AP50_<8", "size_AP50_[8,12)", "size_AP50_[12,16)",
                  "size_AP50_[16,24)", "size_AP50_[24,32)", "size_AP50_>=32"]
    ap_entries = []
    ap_meta = {}
    for key, metrics in ap.items():
        if "__vs__" not in key:
            continue
        for name in ap_primary:
            e = metrics.get(name)
            if not e:
                continue
            sd = e.get("boot_diff_sd")
            if sd is None and e.get("ci95_diff"):
                lo, hi = e["ci95_diff"]
                sd = (float(hi) - float(lo)) / (2.0 * 1.959963984540054)
            p = p_norm(e.get("point_diff"), sd)
            tag = f"{key}::{name}"
            ap_entries.append((tag, p))
            ap_meta[tag] = {
                "point_model": e.get("point_model"), "point_base": e.get("point_base"),
                "point_diff": e.get("point_diff"), "ci95_diff": e.get("ci95_diff"),
                "boot_diff_sd": sd,
                "sd_source": "stored" if e.get("boot_diff_sd") is not None else "derived from percentile CI width",
                "excludes_zero": bool(e.get("ci95_diff") and (e["ci95_diff"][0] > 0 or e["ci95_diff"][1] < 0)),
                "p_norm": p,
            }
    ap_q = bh(ap_entries)
    for tag, q in ap_q.items():
        ap_meta[tag].update(q)
    # funnel primary family: E/pre/final coverage overall + bins 0..5
    funnel_names = []
    for st in ["E", "R", "pre", "L0", "L5", "final"]:
        for sc in ["all"] + [f"b{i}" for i in range(6)]:
            funnel_names.append(f"cov_{st}_{sc}")
    ch_entries = []
    ch_meta = {}
    for key, metrics in ch.items():
        if "__vs__" not in key:
            continue
        for name in funnel_names:
            e = metrics.get(name)
            if not e or e.get("point_diff") is None:
                continue
            p = p_norm(e.get("point_diff"), e.get("boot_diff_sd"))
            tag = f"{key}::{name}"
            ch_entries.append((tag, p))
            ch_meta[tag] = {
                "point_model": e.get("point_model"), "point_base": e.get("point_base"),
                "point_diff": e.get("point_diff"), "ci95_diff": e.get("ci95_diff"),
                "boot_diff_sd": e.get("boot_diff_sd"),
                "excludes_zero": bool(e.get("ci95_diff") and (e["ci95_diff"][0] > 0 or e["ci95_diff"][1] < 0)),
                "p_norm": p,
            }
    ch_q = bh(ch_entries)
    for tag, q in ch_q.items():
        ch_meta[tag].update(q)
    def summarize(meta, qmax=0.10):
        sig_nominal = [t for t, v in meta.items() if v.get("excludes_zero")]
        sig_q = [t for t, v in meta.items() if v.get("q") is not None and v["q"] <= qmax]
        return {"n_tests": len(meta), "n_ci_excl_zero": len(sig_nominal),
                "ci_excl_zero": sorted(sig_nominal),
                "n_q_le_0.10": len(sig_q), "q_le_0.10": sorted(sig_q)}
    res = {
        "method": "two-sided normal approximation from point_diff / bootstrap SD; BH-FDR across family; nominal 95% percentile CIs used for excludes_zero",
        "ap_family": {"n": len(ap_meta), "summary": summarize(ap_meta)},
        "funnel_family": {"n": len(ch_meta), "summary": summarize(ch_meta)},
        "ap": ap_meta, "funnel": ch_meta,
    }
    (OUT / "aggregates/bh_fdr.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print("AP tests", len(ap_meta), "CI_excl", len(res["ap_family"]["summary"]["ci_excl_zero"]),
          "q<=.10", res["ap_family"]["summary"]["q_le_0.10"])
    print("FUNNEL tests", len(ch_meta), "CI_excl", len(res["funnel_family"]["summary"]["ci_excl_zero"]),
          "q<=.10", res["funnel_family"]["summary"]["q_le_0.10"])


if __name__ == "__main__":
    main()
