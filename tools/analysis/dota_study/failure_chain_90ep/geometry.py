"""Geometry primitives for the failure-chain diagnostic.

Exact polygon IoU is computed on GPU by clipping one oriented rectangle against
the four half-planes of another (Sutherland-Hodgman).  This is independent of
the ProbIoU based official metric; tests cross-check it against shapely and the
engine's box conversion helpers.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np
import torch

PX = 1024.0
EPS = 1e-7


def corners_ccw(boxes_px: torch.Tensor) -> torch.Tensor:
    """(N,5) xywhr in pixel coords -> (N,4,2) corners in CCW order.

    Same construction as engine.deim.obb_geometry.xywhr_to_xyxyxyxy, which
    returns clockwise order; we reverse the vertex stack for clipping/area.
    """
    boxes_px = boxes_px.to(torch.float32)
    w, h, ang = boxes_px[:, 2], boxes_px[:, 3], boxes_px[:, 4]
    c, s = torch.cos(ang), torch.sin(ang)
    cx, cy = boxes_px[:, 0], boxes_px[:, 1]
    v1x, v1y = w * 0.5 * c, w * 0.5 * s
    v2x, v2y = -h * 0.5 * s, h * 0.5 * c
    p1 = torch.stack([cx + v1x + v2x, cy + v1y + v2y], dim=-1)
    p2 = torch.stack([cx + v1x - v2x, cy + v1y - v2y], dim=-1)
    p3 = torch.stack([cx - v1x - v2x, cy - v1y - v2y], dim=-1)
    p4 = torch.stack([cx - v1x + v2x, cy - v1y + v2y], dim=-1)
    return torch.stack([p4, p3, p2, p1], dim=-2)


def norm_to_px(boxes: torch.Tensor) -> torch.Tensor:
    """Normalized xywhr (theta already physical rad) -> pixel xywhr."""
    out = boxes.to(torch.float32).clone()
    out[..., :4] *= PX
    return out


def polygon_area(poly: torch.Tensor) -> torch.Tensor:
    x = poly[..., 0]
    y = poly[..., 1]
    return 0.5 * torch.abs(
        (x * torch.roll(y, 1, dims=-1)).sum(dim=-1)
        - (y * torch.roll(x, 1, dims=-1)).sum(dim=-1)
    )


def _clip_polygon_against_quad(poly: torch.Tensor, count: torch.Tensor,
                               quad: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized half-plane clipping of M polygons against M convex quads.

    poly: [M,CAP,2] initial polygon vertices (only first count are valid).
    count: [M] int64. quad: [M,4,2] CCW.
    Returns new poly [M,CAP,2] and count [M].
    """
    M, CAP, _ = poly.shape
    cur_poly = poly
    cur_count = count
    for k in range(4):
        e0 = quad[:, k, :]                       # [M,2]
        e1 = quad[:, (k + 1) % 4, :]
        ex = e1[:, 0] - e0[:, 0]
        ey = e1[:, 1] - e0[:, 1]

        def signed(p):
            return ex.unsqueeze(1) * (p[:, :, 1] - e0.unsqueeze(1)[:, :, 1]) \
                - ey.unsqueeze(1) * (p[:, :, 0] - e0.unsqueeze(1)[:, :, 0])

        f_all = signed(cur_poly)               # [M,CAP]
        inside_all = f_all >= -1e-6
        idx = torch.arange(CAP, device=poly.device).unsqueeze(0)
        valid = idx < cur_count.unsqueeze(1)   # [M,CAP]
        prev_idx = torch.where(torch.arange(CAP, device=poly.device).unsqueeze(0) == 0,
                               cur_count.unsqueeze(1) - 1,
                               torch.arange(CAP, device=poly.device).unsqueeze(0) - 1)
        prev_idx = prev_idx.clamp(0, CAP - 1)
        prev_poly = torch.gather(cur_poly, 1, prev_idx.unsqueeze(-1).expand(M, CAP, 2))
        prev_f = torch.gather(f_all, 1, prev_idx)
        prev_in = inside_all & valid
        # derived from prev via gather
        prev_in_g = torch.gather(prev_in.to(torch.int64), 1, prev_idx).bool() & valid
        cur_in = inside_all & valid
        crossing = valid & (prev_in_g != cur_in)
        fprev = prev_f
        fcur = f_all
        denom = fprev - fcur
        denom = torch.where(denom.abs() < 1e-12, denom.sign() * 1e-12 + 1e-12, denom)
        t = (fprev / denom).clamp(0.0, 1.0)
        inter = prev_poly + t.unsqueeze(-1) * (cur_poly - prev_poly)

        # events: [M,CAP*2,2] and validity [M,CAP*2]
        ev_len = CAP * 2
        ev_vals = torch.zeros(M, ev_len, 2, device=poly.device, dtype=torch.float32)
        ev_ok = torch.zeros(M, ev_len, dtype=torch.bool, device=poly.device)
        # even slots -> intersections, odd -> current vertex
        ev_vals[:, 0::2, :] = inter
        ev_ok[:, 0::2] = crossing
        ev_vals[:, 1::2, :] = cur_poly
        ev_ok[:, 1::2] = cur_in
        # drop duplicate intersection+cur event at the same location? harmless
        pos = torch.cumsum(ev_ok.to(torch.int64), dim=1) - 1
        total = ev_ok.to(torch.int64).sum(dim=1)
        new_poly = torch.zeros(M, CAP + 1, 2, device=poly.device, dtype=torch.float32)
        dst = torch.where(ev_ok, pos, torch.full_like(pos, CAP)).long().to(poly.device)
        ev_vals = ev_vals.to(poly.device)
        new_poly.scatter_(1, dst.unsqueeze(-1).expand(M, ev_len, 2), ev_vals)
        cur_poly = new_poly[:, :CAP, :]
        cur_count = torch.minimum(total, torch.full_like(total, CAP))
    return cur_poly, cur_count


def _area_from_padded(poly: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
    """Shoelace area for padded CCW polygon [M,CAP,2] with count [M]."""
    M, CAP, _ = poly.shape
    idx = torch.arange(CAP, device=poly.device).unsqueeze(0)
    valid = idx < count.unsqueeze(1)
    nxt = torch.where(idx < count.unsqueeze(1) - 1, idx + 1, torch.zeros_like(idx))
    pn = torch.gather(poly, 1, nxt.unsqueeze(-1).expand(M, CAP, 2))
    cross = poly[:, :, 0] * pn[:, :, 1] - poly[:, :, 1] * pn[:, :, 0]
    cross = torch.where(valid, cross, torch.zeros_like(cross))
    area = 0.5 * torch.abs(cross.sum(dim=1))
    area = torch.where(count >= 3, area, torch.zeros_like(area))
    return area


def _bbox_filter(a: torch.Tensor, b: torch.Tensor, quad_a: torch.Tensor,
                 quad_b: torch.Tensor) -> torch.Tensor:
    # broad phase: any overlap of axis-aligned bounding boxes
    ax0 = quad_a[..., 0].min(dim=-1).values
    ax1 = quad_a[..., 0].max(dim=-1).values
    ay0 = quad_a[..., 1].min(dim=-1).values
    ay1 = quad_a[..., 1].max(dim=-1).values
    bx0 = quad_b[..., 0].min(dim=-1).values
    bx1 = quad_b[..., 0].max(dim=-1).values
    by0 = quad_b[..., 1].min(dim=-1).values
    by1 = quad_b[..., 1].max(dim=-1).values
    return (ax1 >= bx0) & (bx1 >= ax0) & (ay1 >= by0) & (by1 >= ay0)


def box_iou_matrix(boxes_a_px: torch.Tensor, boxes_b_px: torch.Tensor) -> torch.Tensor:
    """Exact polygon IoU between N rects and M rects. Inputs in PIXELS.

    Returns [N,M] float32 on same device. Uses vectorized clipping; rows with
    no bbox overlap are zero, which avoids clipping most pairs.
    """
    if boxes_a_px.numel() == 0 or boxes_b_px.numel() == 0:
        return torch.zeros((boxes_a_px.shape[0], boxes_b_px.shape[0]),
                           device=boxes_a_px.device, dtype=torch.float32)
    dev = boxes_a_px.device
    quad_a = corners_ccw(boxes_a_px)            # [N,4,2]
    quad_b = corners_ccw(boxes_b_px)            # [M,4,2]
    area_a = polygon_area(quad_a)
    area_b = polygon_area(quad_b)
    N, M = quad_a.shape[0], quad_b.shape[0]
    # expand pairs
    ga = quad_a.unsqueeze(1).expand(N, M, 4, 2).reshape(N * M, 4, 2)
    gb = quad_b.unsqueeze(0).expand(N, M, 4, 2).reshape(N * M, 4, 2)
    aa = area_a.unsqueeze(1).expand(N, M).reshape(N * M)
    bb = area_b.unsqueeze(0).expand(N, M).reshape(N * M)
    ov = _bbox_filter(aa.new_zeros(N * M), bb, ga, gb)
    iou = torch.zeros(N * M, device=dev, dtype=torch.float32)
    if ov.any():
        idx = torch.nonzero(ov, as_tuple=False).squeeze(-1)
        ga_s = ga[idx]
        gb_s = gb[idx]
        aa_s = aa[idx]
        bb_s = bb[idx]
        CAP = 12
        poly = torch.zeros(idx.shape[0], CAP, 2, device=dev, dtype=torch.float32)
        poly[:, :4, :] = ga_s
        count = torch.full((idx.shape[0],), 4, device=dev, dtype=torch.int64)
        out_poly, out_cnt = _clip_polygon_against_quad(poly, count, gb_s)
        inter = _area_from_padded(out_poly, out_cnt).clamp_min(0.0)
        union = (aa_s + bb_s - inter).clamp_min(1e-9)
        iou_s = torch.where(out_cnt >= 3, (inter / union).clamp(0.0, 1.0),
                            torch.zeros_like(inter))
        iou[idx] = iou_s
    return iou.reshape(N, M)


def quad_iou_matrix(quad_a: torch.Tensor, quad_b: torch.Tensor) -> torch.Tensor:
    """Exact polygon IoU between convex quads [N,4,2] and [M,4,2] (pixels).

    Both inputs must be in counter-clockwise order (positive shoelace area in
    the x-right / y-up convention).  Returns [N,M] float32.
    """
    if quad_a.numel() == 0 or quad_b.numel() == 0:
        return torch.zeros(
            (quad_a.shape[0], quad_b.shape[0]),
            device=quad_a.device,
            dtype=torch.float32,
        )
    dev = quad_a.device
    quad_a = quad_a.to(torch.float32)
    quad_b = quad_b.to(torch.float32)
    area_a = polygon_area(quad_a)
    area_b = polygon_area(quad_b)
    N, M = quad_a.shape[0], quad_b.shape[0]
    ga = quad_a.unsqueeze(1).expand(N, M, 4, 2).reshape(N * M, 4, 2)
    gb = quad_b.unsqueeze(0).expand(N, M, 4, 2).reshape(N * M, 4, 2)
    aa = area_a.unsqueeze(1).expand(N, M).reshape(N * M)
    bb = area_b.unsqueeze(0).expand(N, M).reshape(N * M)
    ov = _bbox_filter(aa, bb, ga, gb)
    iou = torch.zeros(N * M, device=dev, dtype=torch.float32)
    if ov.any():
        idx = torch.nonzero(ov, as_tuple=False).squeeze(-1)
        ga_s = ga[idx]
        gb_s = gb[idx]
        aa_s = aa[idx]
        bb_s = bb[idx]
        CAP = 12
        poly = torch.zeros(idx.shape[0], CAP, 2, device=dev, dtype=torch.float32)
        poly[:, :4, :] = ga_s
        count = torch.full((idx.shape[0],), 4, device=dev, dtype=torch.int64)
        out_poly, out_cnt = _clip_polygon_against_quad(poly, count, gb_s)
        inter = _area_from_padded(out_poly, out_cnt).clamp_min(0.0)
        union = (aa_s + bb_s - inter).clamp_min(1e-9)
        iou_s = torch.where(
            out_cnt >= 3, (inter / union).clamp(0.0, 1.0), torch.zeros_like(inter)
        )
        iou[idx] = iou_s
    return iou.reshape(N, M)


def ensure_ccw_quad(quad: torch.Tensor) -> torch.Tensor:
    """Reverse CW quads so they are CCW in the x-right/y-up shoelace sense."""
    x = quad[..., 0]
    y = quad[..., 1]
    signed = (x * torch.roll(y, -1, dims=-1)).sum(dim=-1) - (
        y * torch.roll(x, -1, dims=-1)
    ).sum(dim=-1)
    rev = quad.flip(-2)
    return torch.where((signed < 0).unsqueeze(-1).unsqueeze(-1), rev, quad)


def point_in_polygon_mask(points: torch.Tensor, poly_ccw: torch.Tensor) -> torch.Tensor:
    """points [L,2], poly_ccw [4,2] -> bool [L] strict-ish inside test.

    Uses all cross>=0 for CCW polygon (boundary counts as inside by >= -eps).
    """
    out = torch.ones(points.shape[0], device=points.device, dtype=torch.bool)
    for k in range(4):
        p1 = poly_ccw[k]
        p2 = poly_ccw[(k + 1) % 4]
        cross = (p2[0] - p1[0]) * (points[:, 1] - p1[1]) \
            - (p2[1] - p1[1]) * (points[:, 0] - p1[0])
        out = out & (cross >= -1e-6)
    return out


def cell_grid_centers(level_px: float, n: int, device: torch.device) -> torch.Tensor:
    y = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) * level_px
    x = (torch.arange(n, device=device, dtype=torch.float32) + 0.5) * level_px
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1)  # [n*n,2]


def count_grid_centers_in_poly(gt_quad: torch.Tensor, centers: torch.Tensor) -> torch.Tensor:
    """gt_quad [G,4,2] px CCW; centers [L,2] -> int [G] counts inside."""
    G = gt_quad.shape[0]
    res = torch.zeros(G, device=gt_quad.device, dtype=torch.int64)
    for g in range(G):
        res[g] = point_in_polygon_mask(centers, gt_quad[g]).sum()
    return res


def count_grid_cells_intersect_poly(gt_quad: torch.Tensor, level_px: float,
                                    n: int) -> torch.Tensor:
    """Count axis-aligned grid cells (cell side level_px, n x n grid) whose
    cell rectangle intersects the GT polygon. Uses exact 2D SAT for convex
    polygons (square vs rotated rectangle)."""
    dev = gt_quad.device
    centers = cell_grid_centers(level_px, n, dev)      # [L,2]
    half = level_px * 0.5
    G = gt_quad.shape[0]
    out = torch.zeros(G, device=dev, dtype=torch.int64)
    # precompute from quad: center, edge vectors
    for g in range(G):
        q = gt_quad[g]
        c = q.mean(dim=0)
        e1 = q[1] - q[0]
        e2 = q[3] - q[0]
        # axis u along edge0, v along edge3 (perpendicular for rectangle)
        u = e1 / (e1.norm() + 1e-9)
        v = e2 / (e2.norm() + 1e-9)
        hu = e1.norm() * 0.5
        hv = e2.norm() * 0.5
        d = centers - c                                # [L,2]
        # projection onto u/v for cells: center distance -> dot with u/v
        du = d @ u
        dv = d @ v
        rcu = half * (u[0].abs() + u[1].abs())
        rcv = half * (v[0].abs() + v[1].abs())
        ok_u = du.abs() <= hu + rcu
        ok_v = dv.abs() <= hv + rcv
        # axes x/y
        rx = hu * u[0].abs() + hv * v[0].abs()
        ry = hu * u[1].abs() + hv * v[1].abs()
        ok_x = d[:, 0].abs() <= rx + half
        ok_y = d[:, 1].abs() <= ry + half
        ok = ok_u & ok_v & ok_x & ok_y
        out[g] = ok.sum()
    return out


def rot90_points(p: np.ndarray, W: int = 1024, H: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Compatibility helper: not used in primary chain."""
    q = p.copy()
    q[:, 0], q[:, 1] = p[:, 1], W - p[:, 0]
    return q, p


def box5_from_corners_norm(corners_px: np.ndarray) -> np.ndarray:
    """Engine-style corners (CW) -> normalized xywhr (theta physical)."""
    from engine.deim.obb_geometry import xyxyxyxy_to_xywhr
    t = torch.tensor(corners_px, dtype=torch.float32).reshape(-1, 4, 2)
    out = xyxyxyxy_to_xywhr(t).numpy().astype(np.float64)
    out[..., :4] /= PX
    return out


def box_iou_matrix_shapely(boxes_a_px: np.ndarray, boxes_b_px: np.ndarray) -> np.ndarray:
    """Reference implementation used only by tests."""
    from shapely.geometry import Polygon
    from engine.deim.obb_geometry import xywhr_to_xyxyxyxy
    qa = xywhr_to_xyxyxyxy(torch.tensor(boxes_a_px, dtype=torch.float32)).numpy()
    qb = xywhr_to_xyxyxyxy(torch.tensor(boxes_b_px, dtype=torch.float32)).numpy()
    out = np.zeros((len(qa), len(qb)), dtype=np.float64)
    for i in range(len(qa)):
        pa = Polygon(qa[i])
        for j in range(len(qb)):
            pb = Polygon(qb[j])
            inter = pa.intersection(pb).area
            union = pa.area + pb.area - inter
            out[i, j] = inter / union if union > 1e-9 else 0.0
    return out
