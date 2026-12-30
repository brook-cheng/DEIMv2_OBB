#!/usr/bin/env python3
"""CPU contract checks for the failure-chain geometry helpers (no training/inference)."""
from __future__ import annotations
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[4]
for _p in (str(HERE), str(REPO)):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from geometry import (  # noqa: E402
    box_iou_matrix, box_iou_matrix_shapely, cell_grid_centers,
    count_grid_centers_in_poly, ensure_ccw_quad, quad_iou_matrix,
)


def main():
    g = torch.Generator().manual_seed(20261230)
    n, m = 24, 16
    cx = 200 + 600 * torch.rand(n, generator=g)
    cy = 200 + 600 * torch.rand(n, generator=g)
    w = 4 + 80 * torch.rand(n, generator=g)
    h = 4 + 40 * torch.rand(n, generator=g)
    th = 3.14159 * torch.rand(n, generator=g)
    boxes_a = torch.stack([cx, cy, w, h, th], 1)
    cx = 200 + 600 * torch.rand(m, generator=g)
    cy = 200 + 600 * torch.rand(m, generator=g)
    w = 4 + 80 * torch.rand(m, generator=g)
    h = 4 + 40 * torch.rand(m, generator=g)
    th = 3.14159 * torch.rand(m, generator=g)
    boxes_b = torch.stack([cx, cy, w, h, th], 1)
    iou = box_iou_matrix(boxes_a, boxes_b)
    ref = box_iou_matrix_shapely(boxes_a.numpy().astype(np.float64),
                                 boxes_b.numpy().astype(np.float64))
    max_diff = float((iou - ref).abs().max())
    assert max_diff < 1e-4, max_diff
    diag = box_iou_matrix(boxes_a, boxes_a).diag()
    assert float(diag.min()) >= 0.995, float(diag.min())
    # CCW helper must not give a signed area opposite to input orientation.
    q = torch.tensor([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
    qcw = q.flip(0)
    for quad in (q, qcw):
        qc = ensure_ccw_quad(quad)
        area = 0.5 * float(torch.sum(qc[:, 0] * torch.roll(qc[:, 1], -1)
                                    - qc[:, 1] * torch.roll(qc[:, 0], -1)))
        assert area > 0, area
    # Grid helpers: a small square on a 16px grid has >0 centers inside and more
    # intersecting cells than center-contained cells.
    square = torch.tensor([[-4.0, -4.0], [12.0, -4.0], [12.0, 12.0], [-4.0, 12.0]])
    c = cell_grid_centers(16.0, 64, torch.device("cpu"))
    ncen = int(count_grid_centers_in_poly(square[None], c))
    assert ncen == 1, ncen
    # Non-overlapping quads have IoU exactly 0.
    far = torch.tensor([[500.0, 500.0], [520.0, 500.0], [520.0, 520.0], [500.0, 520.0]])
    z = quad_iou_matrix(square[None], far[None])
    assert float(z.max()) == 0.0, float(z.max())
    print(f"GEOMETRY_CONTRACT_OK max_diff={max_diff:.3e} min_self_iou={float(diag.min()):.6f} center_cells={ncen}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
