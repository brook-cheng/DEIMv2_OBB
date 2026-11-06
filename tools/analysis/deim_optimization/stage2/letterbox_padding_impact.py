from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "tools" / "analysis" / "deim_optimization" / "stage2"))
sys.path.insert(0, str(HERE))
from eval_five_views import DATA, box_to_poly, load_classes, parse_label_file, poly_to_box  # noqa: E402
from engine.deim.obb_geometry import affine_obb  # noqa: E402

OUT = HERE.parents[3] / "out" / "deim_optimization" / "stage2"
DST = 1280.0


def main():
    classes = load_classes()
    rows = []
    pad_fracs = []
    for lp in sorted((DATA / "labels" / "val").glob("*.txt")):
        cands = list((DATA / "images" / "val").glob(lp.stem + ".*"))
        if not cands:
            continue
        from PIL import Image
        with Image.open(cands[0]) as im:
            w, h = im.size
        aspect = min(w, h) / max(w, h)
        pad_fracs.append(1.0 - aspect)
        gain = DST / max(w, h)
        sx, sy = DST / w, DST / h
        for cls, poly in parse_label_file(lp, w, h):
            box = poly_to_box(poly)  # source rectangle (labels are rectangles)
            w_src, h_src = float(box[2]), float(box[3])
            # letterbox: uniform gain, padding does not change object size
            short_lb = min(w_src, h_src) * gain
            area_lb = w_src * h_src * gain * gain
            # square stretch: anisotropic transform + repo refit
            net = affine_obb(torch.tensor(box[None, :], dtype=torch.float64), sx=sx, sy=sy)
            w_st, h_st = float(net[0, 2]), float(net[0, 3])
            short_st = min(w_st, h_st)
            area_st = w_st * h_st
            rows.append({"cls": cls, "short_lb": short_lb, "short_st": short_st,
                         "area_lb": area_lb, "area_st": area_st})

    def stats(v):
        a = np.asarray(v, dtype=np.float64)
        return {"n": int(a.size), "median": float(np.median(a)),
                "below12_pct": float(100 * (a < 12).mean()),
                "below16_pct": float(100 * (a < 16).mean()),
                "below24_pct": float(100 * (a < 24).mean()),
                "below32_pct": float(100 * (a < 32).mean()),
                "below256_pct": float(100 * (a < 256).mean()),
                "below1024_pct": float(100 * (a < 1024).mean())}

    out = {
        "n_boxes": len(rows),
        "n_images": len(pad_fracs),
        "padding_fraction": {"median": float(np.median(pad_fracs)),
                             "p05": float(np.percentile(pad_fracs, 5)),
                             "p95": float(np.percentile(pad_fracs, 95))},
        "overall": {
            "letterbox_shortside": stats([r["short_lb"] for r in rows]),
            "stretch_shortside": stats([r["short_st"] for r in rows]),
            "letterbox_area": stats([r["area_lb"] for r in rows]),
            "stretch_area": stats([r["area_st"] for r in rows]),
        },
        "per_class": {},
    }
    byc = defaultdict(list)
    for r in rows:
        byc[classes[r["cls"]]].append(r)
    for cname, rs in byc.items():
        out["per_class"][cname] = {
            "n": len(rs),
            "letterbox_shortside": stats([r["short_lb"] for r in rs]),
            "stretch_shortside": stats([r["short_st"] for r in rs]),
            "letterbox_area": stats([r["area_lb"] for r in rs]),
            "stretch_area": stats([r["area_st"] for r in rs]),
        }
    (OUT / "letterbox_padding_impact.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")

    print(f"images={len(pad_fracs)}, boxes={len(rows)}")
    print(f"padding fraction: median={out['padding_fraction']['median']:.3f} "
          f"p05={out['padding_fraction']['p05']:.3f} p95={out['padding_fraction']['p95']:.3f}")
    print("\nshort side (px) and area (px^2): letterbox vs square-stretch")
    for k in ["overall"]:
        lb = out["overall"]["letterbox_shortside"]; st = out["overall"]["stretch_shortside"]
        print(f"  short side  LB median={lb['median']:.1f} <16px={lb['below16_pct']:.1f}% <24px={lb['below24_pct']:.1f}%  |  "
              f"ST median={st['median']:.1f} <16px={st['below16_pct']:.1f}% <24px={st['below24_pct']:.1f}%")
        la = out["overall"]["letterbox_area"]; sa = out["overall"]["stretch_area"]
        print(f"  area        LB median={la['median']:.0f} <256={la['below256_pct']:.1f}% <1024={la['below1024_pct']:.1f}%  |  "
              f"ST median={sa['median']:.0f} <256={sa['below256_pct']:.1f}% <1024={sa['below1024_pct']:.1f}%")
    print("\nper class (short side median / <16px% / area<1024%):")
    for cname, v in out["per_class"].items():
        lb = v["letterbox_shortside"]; st = v["stretch_shortside"]
        la = v["letterbox_area"]; sa = v["stretch_area"]
        print(f"  {cname:30s} n={v['n']:5d}  LB {lb['median']:5.1f}/{lb['below16_pct']:5.1f}%/{la['below1024_pct']:5.1f}%  "
              f"| ST {st['median']:5.1f}/{st['below16_pct']:5.1f}%/{sa['below1024_pct']:5.1f}%")
    print("written", OUT / "letterbox_padding_impact.json")


if __name__ == "__main__":
    main()
