"""Q3: stratified AP under the survey's AP_vt/AP_t/AP_s/AP_m naming + finer bins.

Light supplement (plan Q3): no new inference. Reuses the EXISTING baseline
predictions (out/dota_study/smallobj_infer/baseline/preds.jsonl) and the reviewed
evaluator in eval_patch.py, which is NOT modified: the module-level bin constants
are swapped in-process before calling eval_stratified().

Two outputs:
  1. AP at the Q1/Q4-aligned 6 size bins (<8, [8,12), [12,16), [16,24), [24,32),
     >=32) so AP is directly comparable with the token/angle curves;
  2. the survey naming map AP_vt (<16) / AP_t (16-32) / AP_s (32-96) /
     AP_m (>=96) read from the existing eval_baseline.json (no recompute), plus an
     explicit record that the survey's "AP_vt ~= 0" premise is FALSE on DOTA val.

Outputs: out/dota_study/q_supplement/q3_ap_by_size.json
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/smallobj_infer"))
import eval_patch as ep  # noqa: E402

OUT = REPO / "out/dota_study/q_supplement"
PREDS = REPO / "out/dota_study/smallobj_infer/baseline/preds.jsonl"
BASELINE_JSON = REPO / "out/dota_study/smallobj_infer/eval_baseline.json"
CONF = 0.01

NEW_BINS = [(0.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 24.0),
            (24.0, 32.0), (32.0, 1e9)]
NEW_LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]


def save_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float),
                    encoding="utf-8")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    classes = ep.load_classes()
    preds = ep.read_jsonl(PREDS)
    print(f"baseline preds: {len(preds)} patches")

    # swap bins in-process; the reviewed script on disk is untouched
    ep.SIZE_BINS = list(NEW_BINS)
    ep.SIZE_BIN_LABELS = list(NEW_LABELS)
    fine = ep.eval_stratified(preds, classes, CONF)

    base = json.loads(BASELINE_JSON.read_text(encoding="utf-8"))
    legacy = base["stratified_by_gt_short_side"]
    name_map = {"AP_vt": "<16", "AP_t": "16-32", "AP_s": "32-96", "AP_m": ">=96"}
    survey_named = {}
    for ap_name, lab in name_map.items():
        r = legacy.get(lab, {})
        survey_named[ap_name] = {
            "bin": lab,
            "n_gt": r.get("n_gt"),
            "mAP50": r.get("mAP50"),
            "mAP75": r.get("mAP75"),
            "mAP50_95": r.get("mAP50_95"),
        }

    res = {
        "method": "baseline (single pass, frozen checkpoint)",
        "preds_file": str(PREDS),
        "conf_thresh": CONF,
        "note": ("patch-level AP; ProbIoU matching; COCO-like ignore of predictions matched to "
                 "out-of-range GT (>=0.5, same class); sizes = GT short side px on the 1024 canvas"),
        "fine_bins": {
            "bins_px": [list(b) for b in NEW_BINS],
            "labels": NEW_LABELS,
            "stratified": fine,
        },
        "survey_naming_map": {
            "definition": {
                "AP_vt": "very tiny, GT short side < 16 px",
                "AP_t": "tiny, 16-32 px",
                "AP_s": "small, 32-96 px",
                "AP_m": "medium, >= 96 px",
            },
            "source": "eval_baseline.json stratified_by_gt_short_side (no recompute)",
            "values": survey_named,
            "premise_check": {
                "survey_premise": "若 AP_vt ~= 0 则先别调角度",
                "dota_val_AP_vt_mAP50": survey_named["AP_vt"]["mAP50"],
                "premise_holds": False,
                "explanation": ("AP_vt is not ~0 on DOTA val (<16px mAP50 > 0.15). "
                                "'找回能力接近 0' only holds in the coverage sense, "
                                "not in AP; see 20261106_1505 and 20261109_1600."),
            },
        },
    }
    save_json(OUT / "q3_ap_by_size.json", res)

    print("\n=== Q3 fine-bin AP (baseline, existing preds) ===")
    for lab in NEW_LABELS:
        r = fine.get(lab, {})
        if r.get("skipped") or r.get("n_gt", 0) == 0:
            print(f"  {lab:10s} no GT")
            continue
        print(f"  {lab:10s} n_gt={r['n_gt']:6d} AP50={r['mAP50']:.4f} "
              f"AP75={r['mAP75']:.4f} mAP50-95={r['mAP50_95']:.4f}")
    print("\n=== survey naming (existing eval_baseline.json) ===")
    for k, v in survey_named.items():
        print(f"  {k:7s} ({v['bin']:6s}) mAP50={v['mAP50']:.4f} mAP75={v['mAP75']:.4f}")
    print("\npremise AP_vt ~= 0 ->", res["survey_naming_map"]["premise_check"]["premise_holds"])
    print("wrote", OUT / "q3_ap_by_size.json")


if __name__ == "__main__":
    main()
