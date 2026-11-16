"""Analyze threshold .3/.5/.7 FDR probe (rows saved with ie>=0.3)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/mnt/d/cx/thired/deimv2_daod")
from engine.deim.dfine_utils import distance2bbox_obb  # noqa: E402

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/fdr_sites")
OUT = ROOT / "summary_fdr_threshold.json"


def load():
    zs = [np.load(p, allow_pickle=True) for p in sorted(ROOT.glob("fdr_val_t03_shard*.npz"))]
    keys = ["short", "ie", "ip", "il", "gt_box", "ref_phys", "distance"]
    z = {k: np.concatenate([x[k] for x in zs], 0) for k in keys}
    print("rows", len(z["ie"]), "patches", len(zs))
    return z


def match_gt(ref, gt):
    t1 = (gt[:, 4] + np.pi / 2) % np.pi
    e0 = np.abs(((gt[:, 4] - ref[:, 4] + np.pi / 2) % np.pi) - np.pi / 2)
    e1 = np.abs(((t1 - ref[:, 4] + np.pi / 2) % np.pi) - np.pi / 2)
    sw = e1 < e0
    out = gt.copy()
    out[sw, 2] = gt[sw, 3]; out[sw, 3] = gt[sw, 2]; out[sw, 4] = t1[sw]
    return out


def oracle(ref, gt, S=4.0):
    wf = gt[:, 2] / ref[:, 2] - 1; hf = gt[:, 3] / ref[:, 3] - 1
    dx = gt[:, 0] - ref[:, 0]; dy = gt[:, 1] - ref[:, 1]
    d0 = S / 2 * (wf - 2 * dx / ref[:, 2]); d2 = S / 2 * (wf + 2 * dx / ref[:, 2])
    d1 = S / 2 * (hf - 2 * dy / ref[:, 3]); d3 = S / 2 * (hf + 2 * dy / ref[:, 3])
    dth = S * (((gt[:, 4] - ref[:, 4] + np.pi / 2) % np.pi) - np.pi / 2)
    return np.stack([d0, d1, d2, d3, dth], 1)


def main():
    z = load()
    ref = z["ref_phys"]; gt_raw = z["gt_box"]; gt = match_gt(ref, gt_raw)
    do = oracle(ref, gt)
    out = {}
    for t in (0.3, 0.5, 0.7):
        enc = z["ie"] >= t; pre = enc & (z["ip"] >= t); l0 = pre & (z["il"] >= t)
        lost = pre & ~l0
        out[str(t)] = {
            "C_enc": int(enc.sum()), "C_pre": int(pre.sum()), "C_l0": int(l0.sum()),
            "lost": int(lost.sum()), "lost_rate": float(lost.sum() / max(pre.sum(), 1)),
            "small_C_enc": int((enc & (z["short"] < 16)).sum()),
            "small_C_pre": int((pre & (z["short"] < 16)).sum()),
            "small_lost": int((lost & (z["short"] < 16)).sum()),
            "small_lost_rate": float((lost & (z["short"] < 16)).sum() /
                                     max((pre & (z["short"] < 16)).sum(), 1)),
            "oracle_full_cov": float((_cov(ref, do, gt_raw) >= 0.5)[enc].mean()),
        }
        print(t, out[str(t)])
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", OUT)


def _cov(ref, dist, gt):
    import cv2
    from engine.deim.obb_geometry import xywhr_to_xyxyxyxy
    b = distance2bbox_obb(torch.tensor(ref, dtype=torch.float32),
                          torch.tensor(dist, dtype=torch.float32), 4.0).numpy()
    def q(box):
        t = torch.tensor(box, dtype=torch.float32).clone(); t[:, :2] *= 1024; t[:, 2:4] *= 1024
        return xywhr_to_xyxyxyxy(t).numpy()
    qb = q(b); qg = q(gt)
    def iou(a, b):
        aa = abs(cv2.contourArea(a)); bb = abs(cv2.contourArea(b))
        if aa <= 0 or bb <= 0: return 0.0
        inter, _ = cv2.intersectConvexConvex(a, b)
        return max(float(inter), 0) / (aa + bb - max(float(inter), 0) + 1e-9)
    return np.array([iou(a, g) for a, g in zip(qb, qg)])


if __name__ == "__main__":
    main()
