#!/usr/bin/env python3
"""Conditional failure-chain transitions per GT with paired orig_id cluster
bootstrap (B=2000, seed=20261230).  Reads frozen-checkpoint shards; no GPU.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
OUT = REPO / "out/dota_study/90ep_chain"
MODELS = ["sfz", "d1_sch1", "d1_sch2", "d2_tinyformer", "d3_qrefiner", "d5_dpgs"]
CKPTS = ["last", "best2"]
BIN_LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
NB = 2000
SEED = 20261230


def load_shards(model, ck, gtot):
    sd = OUT / "shards" / model / ck
    keys = ["g_iou_E", "g_iou_R", "g_iou_pre", "g_iou_L0", "g_iou_final", "g_final_outcome"]
    acc = {k: np.full(gtot, np.nan if k.startswith("g_iou") else -1, dtype=np.float32) for k in keys}
    got = np.zeros(gtot, bool)
    for fn in sorted(sd.glob("shard_*.npz")):
        z = np.load(fn)
        gid = z["g_global_gt_id"].astype(np.int64)
        m = gid < gtot
        for k in keys:
            if k in z.files:
                acc[k][gid[m]] = z[k][m]
        got[gid[m]] = True
    if not got.all():
        raise RuntimeError(f"{model}/{ck}: missing gt rows {int((~got).sum())}")
    return acc


def main():
    base = np.load(OUT / "gt_base.npz")
    stems = [str(x) for x in base["patches"]]
    offsets = base["gt_offsets"]
    nP = len(stems)
    gtot = int(offsets[nP])
    g_bin6 = np.asarray(base["g_bin6"][:gtot], np.int16)
    patch_of_gt = np.zeros(gtot, dtype=np.int64)
    for p in range(nP):
        patch_of_gt[int(offsets[p]):int(offsets[p + 1])] = p
    orig_ids = [s.split("__")[0] for s in stems]
    uniq = sorted(set(orig_ids)); cid = {x: i for i, x in enumerate(uniq)}
    cluster = np.asarray([cid[x] for x in orig_ids], np.int64); C = len(uniq)
    rng = np.random.default_rng(SEED)
    samp = rng.integers(0, C, size=(NB, C))
    scopes = {
        "all": np.ones(gtot, bool),
        "<8": g_bin6 == 0,
        "[8,16)": np.isin(g_bin6, [0, 1, 2]),
        "[16,32)": np.isin(g_bin6, [3, 4]),
        **{lab: g_bin6 == b for b, lab in enumerate(BIN_LABELS)},
    }
    out = {}
    for m in MODELS:
        for ck in CKPTS:
            d = load_shards(m, ck, gtot)
            covE = d["g_iou_E"] >= 0.5
            covR = d["g_iou_R"] >= 0.5
            covP = d["g_iou_pre"] >= 0.5
            covL = d["g_iou_L0"] >= 0.5
            covF = d["g_iou_final"] >= 0.5
            tp = d["g_final_outcome"] == 0
            metrics = {
                "enc_fail": (~covE, np.ones(gtot, bool)),
                "R_drop_given_E": (~covR, covE),
                "pre_drop_given_R": (~covP, covR),
                "L0_drop_given_pre": (~covL, covP),
                "final_lost_given_L0": (~covF, covL),
                "final_lost_given_E": (~covF, covE),
                "final_fail": (~covF, np.ones(gtot, bool)),
                "final_TP": (tp, np.ones(gtot, bool)),
                "TP_given_final_cov": (tp, covF),
                "TP_given_E_cov": (tp, covE),
                "recovery_pre_after_Efail": (covP, ~covE),
                "recovery_L0_after_prefail": (covL, ~covP),
                "recovery_final_after_L0fail": (covF, ~covL),
                "recovery_TP_after_Efail": (tp, ~covE),
                "pre_cov_given_Efail": (covP, ~covE),
            }
            res = {}
            for name, (num_gt, den_gt) in metrics.items():
                res[name] = {}
                for scope, gm in scopes.items():
                    den = den_gt & gm
                    num = num_gt & den
                    D = float(den.sum()); N = float(num.sum())
                    if D == 0:
                        res[name][scope] = {"num": 0, "den": 0, "rate": None, "ci95": None}
                        continue
                    rate = N / D
                    # per-patch -> cluster sums
                    cden = np.bincount(cluster, weights=np.bincount(
                        patch_of_gt, weights=den.astype(np.float64), minlength=nP), minlength=C)
                    cnum = np.bincount(cluster, weights=np.bincount(
                        patch_of_gt, weights=num.astype(np.float64), minlength=nP), minlength=C)
                    sden = cden[samp].sum(1)
                    ok = sden > 0
                    rr = cnum[samp].sum(1)[ok] / sden[ok]
                    lo, hi = np.percentile(rr, [2.5, 97.5]) if rr.size else (np.nan, np.nan)
                    res[name][scope] = {"num": int(N), "den": int(D), "rate": float(rate),
                                        "ci95": [float(lo), float(hi)], "n_boot_ok": int(rr.size)}
            out[f"{m}__{ck}"] = res
            print(f"[cond] {m}/{ck}: E_fail={res['enc_fail']['all']['rate']:.4f} "
                  f"pre_drop|E={res['pre_drop_given_R']['all']['rate']:.4f} "
                  f"L0_drop|pre={res['L0_drop_given_pre']['all']['rate']:.4f} "
                  f"final_lost|L0={res['final_lost_given_L0']['all']['rate']:.4f}", flush=True)
    (OUT / "aggregates" / "conditional.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("CONDITIONAL_DONE", flush=True)


if __name__ == "__main__":
    main()
