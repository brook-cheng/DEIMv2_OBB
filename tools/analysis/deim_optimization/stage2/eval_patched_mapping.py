from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from eval_five_views import (  # noqa: E402
    DATA, compute_ap_for_class, geometry_stats, hull, load_classes, load_preds,
    parse_label_file, pr_at_threshold, xywhr_to_xyxyxyxy,
)

ROOT = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(ROOT))
from engine.deim.obb_geometry import inverse_obb_to_source  # noqa: E402

OUT = ROOT / "out" / "deim_optimization" / "stage2"


def main():
    classes = load_classes()
    preds = load_preds(OUT / "preds" / "preds_val.jsonl")
    dets_by_cls = {i: [] for i in range(len(classes))}
    gts_by_cls = {i: {} for i in range(len(classes))}
    for name, rec in preds.items():
        lp = DATA / "labels" / "val" / (Path(name).stem + ".txt")
        if not lp.exists():
            continue
        w, h = float(rec["src_w"]), float(rec["src_h"])
        for cls, poly in parse_label_file(lp, w, h):
            gts_by_cls[cls].setdefault(name, []).append(hull(poly))
        net = torch.tensor(rec["boxes"], dtype=torch.float32)
        src_boxes = inverse_obb_to_source(net, w, h, 1280.0, 1280.0).numpy()
        for lab, box, sc in zip(rec["labels"], src_boxes, rec["scores"]):
            if sc < 1e-6:
                continue
            dets_by_cls[int(lab)].append((name, float(sc), hull(xywhr_to_xyxyxyxy(
                torch.tensor(box[None, :], dtype=torch.float64))[0].numpy())))

    ap50s, ap75s, ap95s = [], [], []
    per = {}
    for ci, cname in enumerate(classes):
        gts = gts_by_cls[ci]
        npos = sum(len(v) for v in gts.values())
        dets = sorted(dets_by_cls[ci], key=lambda x: -x[1])
        apd = compute_ap_for_class(dets, gts, npos)
        vals = [apd[k] for k in sorted(apd)]
        ap50 = apd.get(0.5, float("nan"))
        ap75 = apd.get(0.75, float("nan"))
        ap = float(np.nanmean(vals)) if vals else float("nan")
        pr = pr_at_threshold(dets, gts, npos, 0.25)
        per[cname] = {"n_gt": npos, "ap50": ap50, "ap75": ap75, "ap50_95": ap,
                      "p_0.25": pr["precision"], "r_0.25": pr["recall"]}
        for v, lst in [(ap50, ap50s), (ap75, ap75s), (ap, ap95s)]:
            if not math.isnan(v):
                lst.append(v)
        print(f"{cname:30s} gt={npos:5d} ap50={ap50:.4f} ap75={ap75:.4f} ap={ap:.4f}")
    overall = {"mAP50": float(np.mean(ap50s)), "mAP75": float(np.mean(ap75s)),
               "mAP50_95": float(np.mean(ap95s))}
    print("OVERALL (patched inverse_obb_to_source):", overall)
    (OUT / "eval_patched_mapping.json").write_text(
        json.dumps({"overall": overall, "per_class": per}, ensure_ascii=False, indent=2),
        encoding="utf-8")


if __name__ == "__main__":
    main()
