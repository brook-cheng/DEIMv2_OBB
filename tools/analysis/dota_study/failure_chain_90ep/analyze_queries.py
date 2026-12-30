#!/usr/bin/env python3
"""Query-level trajectory summary from collected shards (CPU, frozen data)."""
from __future__ import annotations
import argparse, json
from pathlib import Path
import numpy as np

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
OUT = REPO / "out/dota_study/90ep_chain"
MODELS = ["sfz", "d1_sch1", "d1_sch2", "d2_tinyformer", "d3_qrefiner", "d5_dpgs"]
CKPTS = ["best2", "last"]
STAGES = ["E", "R", "pre", "L0", "L1", "L2", "L3", "L4", "L5", "final"]
LEVELS = ["P3", "P4", "P5"]
OUT_CODES = {1: "TP", 2: "CLASS", 3: "LOC", 4: "DUP", 5: "BG", -1: "none"}


def run_summary(sd: Path):
    acc = {k: [] for k in ["best_E", "best_R", "best_pre", "best_L0", "best_L1", "best_L2",
                           "best_L3", "best_L4", "best_L5", "best_final"]}
    qout, qlev, qgrp, qscore = [], [], [], []
    for fn in sorted(sd.glob("shard_*.npz")):
        z = np.load(fn)
        for st in ["E", "R", "pre", "L0", "L1", "L2", "L3", "L4", "L5", "final"]:
            k = f"q_best_iou_{st}"
            if k in z.files:
                acc["best_" + st].append(z[k].astype(np.float32))
        qout.append(z["q_outcome_final"].astype(np.int8))
        qlev.append(z["q_source_level"].astype(np.int8))
        qgrp.append(z["q_group"].astype(np.int8))
        qscore.append(z["q_score_final"].astype(np.float32))
    cat = lambda k: np.concatenate(acc[k]) if acc[k] else np.zeros((0,), np.float32)
    qout = np.concatenate(qout); qlev = np.concatenate(qlev)
    qgrp = np.concatenate(qgrp); qscore = np.concatenate(qscore)
    n = len(qout)
    res = {"n_queries": int(n), "stages": {}, "final_outcomes": {}, "by_level": {},
           "by_group": {}}
    for st in STAGES:
        b = cat("best_" + st)
        if b.size == 0:
            continue
        cov = b >= 0.5
        res["stages"][st] = {
            "covered_any_gt_ge_0.5": int(cov.sum()),
            "covered_rate": float(cov.mean()) if n else None,
            "mean_best_iou": float(b.mean()) if n else None,
        }
    for code, name in OUT_CODES.items():
        m = qout == code
        res["final_outcomes"][name] = {"count": int(m.sum()), "rate": float(m.mean()) if n else None}
    bE = cat("best_E"); bF = cat("best_final")
    covE = bE >= 0.5; covF = bF >= 0.5
    res["E_to_final"] = {
        "E_cov_final_cov": int((covE & covF).sum()),
        "E_cov_final_fail": int((covE & ~covF).sum()),
        "E_fail_final_cov": int((~covE & covF).sum()),
        "E_fail_final_fail": int((~covE & ~covF).sum()),
        "final_recovery_rate_given_E_fail": float(covF[~covE].mean()) if (~covE).any() else None,
        "final_survival_rate_given_E_cov": float(covF[covE].mean()) if covE.any() else None,
    }
    tp = qout == 1
    for li, name in enumerate(LEVELS):
        m = qlev == li
        res["by_level"][name] = {"n": int(m.sum()),
            "E_cov_rate": float((bE[m] >= 0.5).mean()) if m.any() else None,
            "final_cov_rate": float((bF[m] >= 0.5).mean()) if m.any() else None,
            "final_TP_rate": float(tp[m].mean()) if m.any() else None,
            "mean_score_final": float(qscore[m].mean()) if m.any() else None}
    for g in np.unique(qgrp):
        m = qgrp == g
        res["by_group"][str(int(g))] = {"n": int(m.sum()),
            "E_cov_rate": float((bE[m] >= 0.5).mean()) if m.any() else None,
            "final_cov_rate": float((bF[m] >= 0.5).mean()) if m.any() else None,
            "final_TP_rate": float(tp[m].mean()) if m.any() else None}
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-root", default="/home/cx/chain_cache/shards")
    ap.add_argument("--out", default=str(OUT / "aggregates/query_traj_summary.json"))
    args = ap.parse_args()
    root = Path(args.shard_root)
    allres = {}
    for m in MODELS:
        allres[m] = {}
        for ck in CKPTS:
            sd = root / m / ck
            if not (sd / "_DONE").exists():
                print(f"[q] skip {m}/{ck}: no _DONE", flush=True)
                continue
            allres[m][ck] = run_summary(sd)
            r = allres[m][ck]
            print(f"[q] {m}/{ck} n={r['n_queries']} E_cov={r['stages']['E']['covered_rate']:.4f} "
                  f"final_cov={r['stages']['final']['covered_rate']:.4f} "
                  f"TP={r['final_outcomes']['TP']['rate']:.4f}", flush=True)
    Path(args.out).write_text(json.dumps(allres, ensure_ascii=False, indent=1), encoding="utf-8")
    print("QUERY_TRAJ_DONE", flush=True)


if __name__ == "__main__":
    main()
