"""Compare patch-level/stratified AP and official mAP50 across inference variants.

Inputs (all produced by eval_patch.py / run_official.py / run_*.py meta.json):
  out/dota_study/smallobj_infer/eval_<name>.json
  out/dota_study/smallobj_infer/official_<name>.json
  out/dota_study/smallobj_infer/<name>/meta.json (optional, for latency)

Outputs:
  out/dota_study/smallobj_infer/compare.json
  out/dota_study/smallobj_infer/compare.md
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import OUT_ROOT, save_json

METHODS = ["baseline", "cqtr", "cqtr_control", "vicrop", "vicrop_control"]
LABELS = {
    "baseline": "P0 baseline (single pass)",
    "cqtr": "CQTR (5 views + trajectory reliability)",
    "cqtr_control": "C1 control (5 views, simple fusion)",
    "vicrop": "ViCrop (full + 2 entropy windows)",
    "vicrop_control": "C2 control (full + 2 fixed windows)",
}
BINS = ["<16", "16-32", "32-96", ">=96"]


def load(name: str):
    out = {}
    p = OUT_ROOT / f"eval_{name}.json"
    if p.exists():
        out["patch_eval"] = json.loads(p.read_text(encoding="utf-8"))
    p = OUT_ROOT / f"official_{name}.json"
    if p.exists():
        out["official"] = json.loads(p.read_text(encoding="utf-8"))
    meta_name = name[:-len("_control")] if name.endswith("_control") else name
    p = OUT_ROOT / meta_name / "meta.json"
    if p.exists():
        out["meta"] = json.loads(p.read_text(encoding="utf-8"))
    return out


def elapsed_of(meta: dict):
    if not meta:
        return None
    for key in ("elapsed_s",):
        if meta.get(key):
            return meta[key]
    for block in ("runtime", "timing"):
        blk = meta.get(block) or {}
        for key in ("elapsed_s", "wall_s", "total_s"):
            if blk.get(key):
                return blk[key]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", default=",".join(METHODS))
    ap.add_argument("--out", default=str(OUT_ROOT))
    args = ap.parse_args()
    names = [s.strip() for s in args.methods.split(",") if s.strip()]
    out_root = Path(args.out)

    data = {n: load(n) for n in names}
    base = data.get("baseline", {})
    base_overall = base.get("patch_eval", {}).get("overall", {})
    base_strat = base.get("patch_eval", {}).get("stratified_by_gt_short_side", {})
    base_meta = base.get("meta", {})
    base_sec = base_meta.get("elapsed_s")

    table = {}
    for n in names:
        d = data[n]
        pe = d.get("patch_eval", {})
        ov = pe.get("overall", {})
        st = pe.get("stratified_by_gt_short_side", {})
        meta = d.get("meta", {})
        sec = elapsed_of(meta)
        row = {
            "label": LABELS.get(n, n),
            "patch_overall": {k: ov.get(k) for k in
                              ("AP50", "AP75", "mAP50_95", "precision", "recall")},
            "delta_vs_baseline": {
                k: (ov.get(k) - base_overall.get(k))
                if (k in ov and k in base_overall) else None
                for k in ("AP50", "AP75", "mAP50_95")},
            "stratified": {b: {k: st.get(b, {}).get(k) for k in ("mAP50", "mAP75", "mAP50_95", "n_gt")} for b in BINS},
            "stratified_delta_AP50": {
                b: (st.get(b, {}).get("mAP50") - base_strat.get(b, {}).get("mAP50"))
                if (st.get(b, {}).get("mAP50") is not None
                    and base_strat.get(b, {}).get("mAP50") is not None) else None
                for b in BINS},
            "stratified_delta_AP75": {
                b: (st.get(b, {}).get("mAP75") - base_strat.get(b, {}).get("mAP75"))
                if (st.get(b, {}).get("mAP75") is not None
                    and base_strat.get(b, {}).get("mAP75") is not None) else None
                for b in BINS},
            "official_mAP50": d.get("official", {}).get("mAP50"),
            "official_delta_vs_baseline": (
                d.get("official", {}).get("mAP50") - base.get("official", {}).get("mAP50")
                if (d.get("official", {}).get("mAP50") is not None
                    and base.get("official", {}).get("mAP50") is not None) else None),
            "elapsed_s": sec,
            "latency_ratio_vs_baseline": (sec / base_sec) if (sec and base_sec) else None,
            "n_images": meta.get("images"),
            "params_frozen": meta.get("frozen_parameters", meta.get("params_frozen")),
        }
        table[n] = row

    payload = {
        "baseline": "P0 harness baseline (patch AP + stratified AP + official mAP50)",
        "methods": names,
        "labels": LABELS,
        "metrics": table,
        "note": ("patch-level AP uses ProbIoU matching; stratified AP is per GT-short-side bin with "
                 "COCO-like ignore; official mAP50 is the DOTA_devkit merged-image chain. "
                 "Deltas are vs baseline only; no val tuning."),
    }
    save_json(payload, out_root / "compare.json")

    lines = ["| method | patch AP50 | dAP50 | patch AP75 | dAP75 | mAP50-95 | d | AP50<16 | d<16 | AP50 16-32 | d16-32 | AP50 32-96 | d32-96 | AP50 >=96 | d>=96 | official mAP50 | d | latency x |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in names:
        r = table[n]
        po = r["patch_overall"]
        sd50 = r["stratified_delta_AP50"]
        sd75 = r["stratified_delta_AP75"]
        st = r["stratified"]
        lines.append(
            f"| {n} | {po.get('AP50'):.4f} | {r['delta_vs_baseline'].get('AP50') or 0:+.4f} "
            f"| {po.get('AP75'):.4f} | {r['delta_vs_baseline'].get('AP75') or 0:+.4f} "
            f"| {po.get('mAP50_95'):.4f} | {r['delta_vs_baseline'].get('mAP50_95') or 0:+.4f} "
            f"| {(st['<16'].get('mAP50') or 0):.4f} | {(sd50['<16'] or 0):+.4f} "
            f"| {(st['16-32'].get('mAP50') or 0):.4f} | {(sd50['16-32'] or 0):+.4f} "
            f"| {(st['32-96'].get('mAP50') or 0):.4f} | {(sd50['32-96'] or 0):+.4f} "
            f"| {(st['>=96'].get('mAP50') or 0):.4f} | {(sd50['>=96'] or 0):+.4f} "
            f"| {(r['official_mAP50'] or 0):.2f} | {(r['official_delta_vs_baseline'] or 0):+.2f} "
            f"| {(r['latency_ratio_vs_baseline'] or 0):.2f} |")
    (out_root / "compare.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwrote {out_root / 'compare.json'} and compare.md")


if __name__ == "__main__":
    main()
