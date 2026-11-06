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
    DATA, compute_ap_for_class, hull, load_classes, load_preds, parse_label_file,
    pr_at_threshold, xywhr_to_xyxyxyxy,
)

ROOT = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(ROOT))
from engine.deim.obb_geometry import inverse_obb_to_source  # noqa: E402

OUT = ROOT / "out" / "deim_optimization" / "stage2"

NEAR_SQUARE = {"jyz_pin", "jyz_shackle", "jyz_strain"}


def old_map(net, w, h, img_w=1280.0, img_h=1280.0):
    b = net.clone()
    b[:, 0] *= w / 1280.0
    b[:, 1] *= h / 1280.0
    b[:, 2] *= w / 1280.0
    b[:, 3] *= h / 1280.0
    return b


def eval_view(preds, gts_by_img, mapping, classes):
    dets_by_cls = {i: [] for i in range(len(classes))}
    for name, rec in preds.items():
        lp = DATA / "labels" / "val" / (Path(name).stem + ".txt")
        if not lp.exists():
            continue
        w, h = float(rec["src_w"]), float(rec["src_h"])
        net = torch.tensor(rec["boxes"], dtype=torch.float32)
        src = mapping(net, w, h, 1280.0, 1280.0).numpy()
        for lab, box, sc in zip(rec["labels"], src, rec["scores"]):
            if sc < 1e-6:
                continue
            poly = xywhr_to_xyxyxyxy(torch.tensor(box[None, :], dtype=torch.float64))[0].numpy()
            dets_by_cls[int(lab)].append((name, float(sc), hull(poly)))
    per = {}
    aps = {0.5: [], 0.75: [], "5095": []}
    for ci, cname in enumerate(classes):
        gts = {img: v for img, v in gts_by_img[ci].items()}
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
        if not math.isnan(ap50):
            aps[0.5].append(ap50)
        if not math.isnan(ap75):
            aps[0.75].append(ap75)
        if not math.isnan(ap):
            aps["5095"].append(ap)
    return {"per_class": per,
            "overall": {"mAP50": float(np.mean(aps[0.5])),
                        "mAP75": float(np.mean(aps[0.75])),
                        "mAP50_95": float(np.mean(aps["5095"]))}}


def main():
    classes = load_classes()
    preds = load_preds(OUT / "preds" / "preds_val.jsonl")
    gts = {i: {} for i in range(len(classes))}
    for name, rec in preds.items():
        lp = DATA / "labels" / "val" / (Path(name).stem + ".txt")
        if not lp.exists():
            continue
        w, h = float(rec["src_w"]), float(rec["src_h"])
        for cls, poly in parse_label_file(lp, w, h):
            gts[cls].setdefault(name, []).append(hull(poly))
    before = eval_view(preds, gts, old_map, classes)
    after = eval_view(preds, gts, inverse_obb_to_source, classes)

    lines = [
        "| class | GT | before mAP50 | after mAP50 | delta | before mAP50-95 | after mAP50-95 | delta |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c in classes:
        b = before["per_class"][c]; a = after["per_class"][c]
        lines.append(f"| {c} | {b['n_gt']} | {b['ap50']:.4f} | {a['ap50']:.4f} | "
                     f"{a['ap50']-b['ap50']:+.4f} | {b['ap50_95']:.4f} | {a['ap50_95']:.4f} | "
                     f"{a['ap50_95']-b['ap50_95']:+.4f} |")
    table = "\n".join(lines)
    payload = {"before": before, "after": after, "table": table,
               "near_square_classes": sorted(NEAR_SQUARE)}
    (OUT / "eval_before_after.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                                               encoding="utf-8")
    print("BEFORE:", before["overall"])
    print("AFTER :", after["overall"])
    print(table)


if __name__ == "__main__":
    main()
