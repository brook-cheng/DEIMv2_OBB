"""Diagnose probiou behaviour under normalized vs physical coordinates.

probiou's docstring requires pixel (unnormalized) xywhr, but the matcher and
yolo_probiou_loss are called with NORMALIZED boxes in this codebase.  This script
measures whether the eps clamp makes probiou saturate (constant ~1) in the
normalized regime, both with the matcher's eps=1e-8 and the loss's eps=1e-7.

Read-only diagnostic, no weights touched.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.deim.obb_ops import probiou, batch_probiou  # noqa: E402

OUT = REPO / "out/dota_study/q_supplement"
IMG = 1024.0


def main():
    rows = []
    for s in [8, 12, 16, 24, 32, 64, 128]:
        # 2:1 box, 2px offset on both sides
        gt_phys = torch.tensor([[500, 500, s, s / 2, 0.4]])
        pr_phys = torch.tensor([[500, 500, s + 2, s / 2 + 2, 0.4]])
        gt_norm = gt_phys / torch.tensor([IMG, IMG, IMG, IMG, 1.0])
        pr_norm = pr_phys / torch.tensor([IMG, IMG, IMG, IMG, 1.0])
        row = {"size_px": s}
        row["probiou_phys_eps1e-7"] = float(probiou(pr_phys, gt_phys)[0, 0])
        row["probiou_norm_eps1e-7"] = float(probiou(pr_norm, gt_norm)[0, 0])
        row["probiou_norm_eps1e-8"] = float(probiou(pr_norm, gt_norm, eps=1e-8)[0, 0])
        row["batch_probiou_norm_eps1e-8"] = float(batch_probiou(pr_norm, gt_norm, eps=1e-8)[0, 0])
        rows.append(row)
    out = {"note": ("normalized xywhr makes covariance ~1e-6; eps clamp may saturate "
                    "probiou near 1 and destroy size sensitivity"),
           "rows": rows}
    (OUT / "matcher_probiou_scale.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"{'size':>5s} {'phys@1e-7':>12s} {'norm@1e-7':>12s} {'norm@1e-8':>12s} {'batch@1e-8':>12s}")
    for r in rows:
        print(f"{r['size_px']:5d} {r['probiou_phys_eps1e-7']:12.6f} "
              f"{r['probiou_norm_eps1e-7']:12.6f} {r['probiou_norm_eps1e-8']:12.6f} "
              f"{r['batch_probiou_norm_eps1e-8']:12.6f}")


if __name__ == "__main__":
    main()
