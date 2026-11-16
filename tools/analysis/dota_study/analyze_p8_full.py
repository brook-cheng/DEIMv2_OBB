"""Analyze full val/train P8/P9 results and produce report tables/JSON."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/full_20261116")
OUT = ROOT / "summary_full.json"


def load(*names):
    rows = []
    patches = set()
    for n in names:
        r = json.loads((ROOT / n).read_text())
        rows += r
        patches |= {x["patch"] for x in r}
    return rows, patches


def b(s):
    return "<16" if s < 16 else "16-32" if s < 32 else "32-96" if s < 96 else ">=96"


def med(v):
    return float(np.nanmedian(v)) if len(v) else float("nan")


def pct(a, b_):
    return 100.0 * a / b_ if b_ else 0.0


def coverage_sets(rows, t):
    enc = [r for r in rows if r["ie"] >= t]
    pre = [r for r in enc if r["ip"] >= t]
    l0 = [r for r in pre if r["il"] >= t]
    fin = [r for r in pre if r["if"] >= t]
    return enc, pre, l0, fin


def summarize(name, rows):
    print(f"\n===== {name}: rows={len(rows)} patches={len({r['patch'] for r in rows})} =====")
    out = {"name": name, "rows": len(rows), "patches": len({r["patch"] for r in rows})}
    for t in (0.3, 0.5, 0.7):
        enc, pre, l0, fin = coverage_sets(rows, t)
        lost = [r for r in pre if r["il"] < t]
        kept = [r for r in pre if r["il"] >= t]
        print(f"t={t}: C_enc={len(enc)} C_pre={len(pre)} C_l0={len(l0)} "
              f"pre->L0_lost={len(lost)} ({pct(len(lost),len(pre)):.2f}%) "
              f"L0->final_kept={pct(len(fin),len(pre)):.2f}%")
        out[f"t{t}"] = {"C_enc": len(enc), "C_pre": len(pre), "C_l0": len(l0),
                        "lost": len(lost), "kept": len(kept),
                        "pre_cov_in_enc": pct(len(pre), len(enc)),
                        "l0_cov_in_pre": pct(len(l0), len(pre)),
                        "lost_rate_in_pre": pct(len(lost), len(pre)),
                        "final_cov_in_pre": pct(len(fin), len(pre))}

    # P8a at .5
    enc, pre, l0, fin = coverage_sets(rows, 0.5)
    lost = [r for r in pre if r["il"] < 0.5]
    kept = [r for r in pre if r["il"] >= 0.5]
    print("\nP8a (pre-covered, t=.5): lost/kept n and component medians")
    p8a = {}
    for grp, sub in [("all", pre), ("<16", [r for r in pre if r["short"] < 16]),
                     ("16-32", [r for r in pre if 16 <= r["short"] < 32]),
                     ("32-96", [r for r in pre if 32 <= r["short"] < 96]),
                     (">=96", [r for r in pre if r["short"] >= 96])]:
        l = [r for r in sub if r["il"] < 0.5]
        k = [r for r in sub if r["il"] >= 0.5]
        d = {"n_lost": len(l), "n_kept": len(k)}
        for key, fld in [("dc", "dc"), ("ab_logw", "logw"), ("ab_logh", "logh"), ("dtheta", "dtheta")]:
            d[f"lost_{key}"] = med([abs(r[fld]) if key != "dc" else r[fld] for r in l])
            d[f"kept_{key}"] = med([abs(r[fld]) if key != "dc" else r[fld] for r in k])
        p8a[grp] = d
        print(f"  {grp:6s} lost={len(l):6d} kept={len(k):6d} "
              f"lost |logw|={d['lost_ab_logw']:.4f} |logh|={d['lost_ab_logh']:.4f} "
              f"kept |logw|={d['kept_ab_logw']:.4f} |logh|={d['kept_ab_logh']:.4f}")
    out["P8a"] = p8a

    # P8b at .5, C_enc denominator
    print("\nP8b (C_enc, t=.5) counterfactual coverage")
    p8b = {}
    modes = ["pre", "l0", "pre_xywh_l0_angle", "l0_xywh_pre_angle"]
    for grp, sub in [("all", enc), ("<16", [r for r in enc if r["short"] < 16]),
                     ("16-32", [r for r in enc if 16 <= r["short"] < 32]),
                     ("32-96", [r for r in enc if 32 <= r["short"] < 96]),
                     (">=96", [r for r in enc if r["short"] >= 96])]:
        d = {"n": len(sub)}
        for m in modes:
            d[m] = pct(sum(r["cf"].get(m, 0.0) >= 0.5 for r in sub), len(sub))
        p8b[grp] = d
        print(f"  {grp:6s} n={len(sub):6d} " + " ".join(f"{m}={d[m]:5.1f}" for m in modes))
    out["P8b"] = p8b

    # P8c: distance lost/kept
    print("\nP8c distance means (lost/kept)")
    p8c = {}
    for grp, sub in [("all", pre), ("<16", [r for r in pre if r["short"] < 16]),
                     (">=16", [r for r in pre if r["short"] >= 16])]:
        l = np.array([r["dist"] for r in sub if r["il"] < 0.5 and r.get("dist")], dtype=np.float64)
        k = np.array([r["dist"] for r in sub if r["il"] >= 0.5 and r.get("dist")], dtype=np.float64)
        d = {"n_lost": int(len(l)), "n_kept": int(len(k))}
        if len(l):
            d["lost_mean"] = l.mean(0).round(4).tolist(); d["lost_std"] = l.std(0).round(4).tolist()
        if len(k):
            d["kept_mean"] = k.mean(0).round(4).tolist(); d["kept_std"] = k.std(0).round(4).tolist()
        p8c[grp] = d
        if len(l):
            print(f"  {grp:6s} lost mean={d['lost_mean']} kept mean={d.get('kept_mean')}")
    out["P8c"] = p8c

    # P9 scores
    print("\nP9 scores (C_enc / C_pre)")
    p9 = {}
    for grp, sub in [("C_enc", enc), ("C_pre", pre), ("C_enc_<16", [r for r in enc if r["short"] < 16]),
                     ("C_pre_<16", [r for r in pre if r["short"] < 16])]:
        d = {"n": len(sub)}
        for k in ["pre_score", "l0_score", "fin_score"]:
            d[k] = float(np.mean([r[k] for r in sub])) if sub else float("nan")
        p9[grp] = d
        print(f"  {grp:10s} n={len(sub):6d} pre={d['pre_score']:.4f} L0={d['l0_score']:.4f} final={d['fin_score']:.4f}")
    out["P9"] = p9
    return out


def main():
    val, vp = load("p8_p9_val_shard0.json", "p8_p9_val_shard1.json")
    tr, tp = load("p8_p9_trainfull_shard0.json", "p8_p9_trainfull_shard1.json")
    print("val", len(val), "patches", len(vp), "train", len(tr), "patches", len(tp))
    summary = {"val": summarize("val", val), "train": summarize("train", tr)}
    OUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
