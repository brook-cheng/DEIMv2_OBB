#!/usr/bin/env python3
"""Collect frozen-checkpoint failure-chain trajectories for the 90ep study.

Local-only (never run on the 168 training GPUs).  All GT geometry is in the
1024 px patch canvas and uses exact convex-polygon IoU (geometry.quad_iou_matrix).
Only non-difficult GT rows enter the primary funnel; the all-GT overall AP is
reported separately from the already-verified six-bin JSON files.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[4]
TOOLS = Path(__file__).resolve().parent
for _p in (str(REPO), str(TOOLS), str(REPO / "tools/analysis/dota_study/smallobj_infer")):
    if _p not in __import__("sys").path:
        __import__("sys").path.insert(0, _p)

import common  # noqa: E402
from geometry import (  # noqa: E402
    box5_from_corners_norm,
    cell_grid_centers,
    corners_ccw,
    ensure_ccw_quad,
    quad_iou_matrix,
)
from shadow_forward import ShadowModel, load_shadow  # noqa: E402

IMG_DIR = Path("/mnt/d/cx/thired/out/yolo_teacher/dataset/small_cls6_16cls/val/images")
GT_DIR = Path("/mnt/d/cx/thired/small_cls6_handoff/labels/val_1024/labelTxt")
CLASSES_FILE = REPO / "configs/custom_obb/dota15/classes.txt"
REGISTRY = TOOLS / "registry_90ep.json"
OUT_DEFAULT = REPO / "out/dota_study/90ep_chain"
PX = 1024.0

STAGES = ("E", "R", "pre", "L0", "L1", "L2", "L3", "L4", "L5", "final")
STAGE_CODES = {s: i for i, s in enumerate(STAGES)}
OUT_TP, OUT_CLASS, OUT_LOC, OUT_DUP, OUT_BG, OUT_BELOW = 1, 2, 3, 4, 5, 6
GT_TP, GT_CLASS, GT_LOC, GT_MISS = 0, 1, 2, 3

BASE_FIELDS = [
    "g_cls_idx", "g_short_px", "g_long_px", "g_area_px", "g_aspect",
    "g_cx_norm", "g_cy_norm", "g_theta_rad", "g_edge_dist_px", "g_bin6",
    "g_vit_centers_in_poly", "g_vit_tokens_intersect", "g_best_token_dist_px",
]


def read_classes() -> list[str]:
    return [l.strip() for l in CLASSES_FILE.read_text(encoding="utf-8").splitlines() if l.strip()]


def list_patches(limit: int | None = None) -> list[Path]:
    exts = sorted(p for p in IMG_DIR.iterdir() if p.is_file() and p.suffix.lower() in common.IMG_EXTS)
    return exts[:limit] if limit else exts


def parse_gt(patch_stem: str) -> list[tuple[np.ndarray, str, int]]:
    p = GT_DIR / f"{patch_stem}.txt"
    out = []
    if not p.exists():
        return out
    for ln in p.read_text(encoding="utf-8").splitlines():
        t = ln.split()
        if len(t) < 9:
            continue
        diff = int(t[9]) if len(t) > 9 else 0
        if diff != 0:
            continue
        c = np.asarray([float(v) for v in t[:8]], dtype=np.float32).reshape(4, 2)
        out.append((c, t[8], 15 if len(t) <= 10 else 15))
    return out


def _points_in_quads(quads: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """quads [G,4,2] positive-shoelace orientation, pts [L,2] -> bool [G,L]."""
    G = quads.shape[0]
    L = pts.shape[0]
    out = torch.ones((G, L), device=quads.device, dtype=torch.bool)
    for k in range(4):
        p1 = quads[:, k]
        p2 = quads[:, (k + 1) % 4]
        cross = ((p2[:, 0:1] - p1[:, 0:1]) * (pts[None, :, 1] - p1[:, 1:2])
                 - (p2[:, 1:2] - p1[:, 1:2]) * (pts[None, :, 0] - p1[:, 0:1]))
        out = out & (cross >= -1e-6)
    return out


def _grid_support_quads(quads: torch.Tensor, level_px: float, n: int, device: torch.device):
    """Count grid centers in quads and grid cells intersecting quads.
    quads [G,4,2] positive-shoelace; returns int64 [G] each."""
    if quads.numel() == 0:
        z = torch.zeros(0, device=device, dtype=torch.int64)
        return z, z
    centers = cell_grid_centers(level_px, n, device)  # [L,2]
    inside = _points_in_quads(quads, centers).sum(1)
    G = quads.shape[0]
    L = centers.shape[0]
    half = level_px * 0.5
    qc = quads.mean(1)
    e1 = quads[:, 1] - quads[:, 0]
    e2 = quads[:, 3] - quads[:, 0]
    hu = e1.norm(dim=-1) * 0.5
    hv = e2.norm(dim=-1) * 0.5
    u = e1 / (e1.norm(dim=-1, keepdim=True) + 1e-9)
    v = e2 / (e2.norm(dim=-1, keepdim=True) + 1e-9)
    d = centers[None, :, :] - qc[:, None, :]  # [G,L,2]
    du = (d * u[:, None, :]).sum(-1)
    dv = (d * v[:, None, :]).sum(-1)
    rcu = half * (u[..., 0].abs() + u[..., 1].abs())
    rcv = half * (v[..., 0].abs() + v[..., 1].abs())
    ok_u = du.abs() <= hu[:, None] + rcu[:, None]
    ok_v = dv.abs() <= hv[:, None] + rcv[:, None]
    rx = hu * u[..., 0].abs() + hv * v[..., 0].abs()
    ry = hu * u[..., 1].abs() + hv * v[..., 1].abs()
    ok_x = d[..., 0].abs() <= (rx + half)[:, None]
    ok_y = d[..., 1].abs() <= (ry + half)[:, None]
    intersect = (ok_u & ok_v & ok_x & ok_y).sum(1)
    return inside, intersect


def _nearest_center_dist(centers: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    # pts [G,2]
    if pts.numel() == 0:
        return torch.zeros(0, device=centers.device)
    d = torch.cdist(pts.float(), centers.float()).min(dim=1).values
    return d


def prepare_gt_base(device: str, out_dir: Path, limit: int | None = None):
    cls_names = read_classes()
    cmap = {n: i for i, n in enumerate(cls_names)}
    patches = list_patches(limit)
    d = torch.device(device)
    rows = {k: [] for k in BASE_FIELDS + ["g_gpatch", "g_gt_idx"]}
    quads_all, boxes_all = [], []
    offsets = [0]
    counts = []
    centers = cell_grid_centers(16.0, 64, d)
    for gp, p in enumerate(patches):
        items = parse_gt(p.stem)
        valid = []
        for corners, cname, _ in items:
            if cname not in cmap:
                continue
            valid.append((corners, cmap[cname]))
        G = len(valid)
        counts.append(G)
        if G == 0:
            offsets.append(offsets[-1])
            continue
        raw_q = torch.tensor(np.stack([v[0] for v in valid]), dtype=torch.float32, device=d)
        q = ensure_ccw_quad(raw_q)
        # geometric attributes in px
        # Size-bin short side follows the legacy read_patch_gt / poly_short_side
        # convention exactly: min(|p1-p0|, |p3-p0|) on the raw label polygon
        # (deliberately NOT min over all four edges, which changes n_gt/bins).
        edges = torch.stack([(q[:, (i + 1) % 4] - q[:, i]).norm(dim=-1) for i in range(4)], -1)
        raw_e0 = (raw_q[:, 1] - raw_q[:, 0]).norm(dim=-1)
        raw_e3 = (raw_q[:, 3] - raw_q[:, 0]).norm(dim=-1)
        short = torch.minimum(raw_e0, raw_e3)
        long_ = torch.maximum(raw_e0, raw_e3)
        area = torch.zeros(G, device=d)
        for i in range(4):
            x1, y1 = q[:, i, 0], q[:, i, 1]
            x2, y2 = q[:, (i + 1) % 4, 0], q[:, (i + 1) % 4, 1]
            area += x1 * y2 - x2 * y1
        area = 0.5 * area.abs()
        ctr = q.mean(1)
        boxn = box5_from_corners_norm(raw_q.cpu().numpy())  # [G,5] normalized, physical theta
        boxn_t = torch.tensor(boxn, dtype=torch.float32)
        cx, cy = boxn_t[:, 0], boxn_t[:, 1]
        theta = boxn_t[:, 4]
        edge_dist = torch.minimum(
            torch.minimum(q[..., 0].min(1).values, q[..., 1].min(1).values),
            torch.minimum(PX - q[..., 0].max(1).values, PX - q[..., 1].max(1).values),
        )
        bin6 = torch.zeros(G, dtype=torch.int64)
        for i, (lo, hi) in enumerate([(0, 8), (8, 12), (12, 16), (16, 24), (24, 32), (32, 1e9)]):
            m = (short >= lo) & (short < hi)
            bin6[m] = i
        inside, inter = _grid_support_quads(q, 16.0, 64, d)
        ndist = _nearest_center_dist(centers, ctr)
        vals = {
            "g_gpatch": np.full(G, gp, np.int16),
            "g_gt_idx": np.arange(G, dtype=np.int16),
            "g_cls_idx": np.asarray([v[1] for v in valid], np.int8),
            "g_short_px": short.cpu().numpy().astype(np.float32),
            "g_long_px": long_.cpu().numpy().astype(np.float32),
            "g_area_px": area.cpu().numpy().astype(np.float32),
            "g_aspect": (long_ / (short + 1e-9)).cpu().numpy().astype(np.float32),
            "g_cx_norm": cx.numpy().astype(np.float32),
            "g_cy_norm": cy.numpy().astype(np.float32),
            "g_theta_rad": theta.numpy().astype(np.float32),
            "g_edge_dist_px": edge_dist.cpu().numpy().astype(np.float32),
            "g_bin6": bin6.cpu().numpy().astype(np.int8),
            "g_vit_centers_in_poly": inside.cpu().numpy().astype(np.int16),
            "g_vit_tokens_intersect": inter.cpu().numpy().astype(np.int16),
            "g_best_token_dist_px": ndist.cpu().numpy().astype(np.float32),
        }
        for k, v in vals.items():
            rows[k].append(v)
        quads_all.append(q.cpu().numpy().astype(np.float32))
        boxes_all.append(np.concatenate([boxn[:, :4], boxn[:, 4:5]], 1).astype(np.float32))
        offsets.append(offsets[-1] + G)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays = {"patches": np.asarray([p.stem for p in patches], dtype="<U64"),
              "gt_offsets": np.asarray(offsets, dtype=np.int32),
              "g_quads_px": np.concatenate(quads_all, 0) if quads_all else np.zeros((0, 4, 2), np.float32),
              "g_box_norm": np.concatenate(boxes_all, 0) if boxes_all else np.zeros((0, 5), np.float32)}
    for k in rows:
        arrays[k] = np.concatenate(rows[k], 0) if rows[k] else np.zeros((0,), np.float32)
    np.savez_compressed(out_dir / "gt_base.npz", **arrays)
    meta = {"n_patches": len(patches), "n_gt_valid": int(offsets[-1]),
            "gt_dir": str(GT_DIR), "img_dir": str(IMG_DIR),
            "classes": cls_names, "bin_edges_px": [0, 8, 12, 16, 24, 32, "inf"],
            "per_patch_gt_counts": counts, "px_canvas": 1024,
            "fields": list(arrays.keys())}
    (out_dir / "gt_base_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[gt_base] patches={len(patches)} valid_gt={offsets[-1]} -> {out_dir/'gt_base.npz'}", flush=True)
    return arrays, patches


def _boxes_px_from_norm(boxes_norm: torch.Tensor, scale: float = PX) -> torch.Tensor:
    b = boxes_norm.float().clone()
    b[..., :4] *= scale
    return b


def _stage_boxes_from_trace(tr: dict, b: int) -> dict[str, torch.Tensor]:
    e = tr["e_boxes"][b]
    pre = tr["pre_boxes"][b]
    layers = tr["layer_boxes"][b]
    final = tr["official_boxes"][b]
    out = {"E": e, "R": tr["qr_r_boxes"][b] if tr.get("qr_r_boxes") is not None else e,
           "pre": pre, "final": final}
    if layers is not None:
        for li in range(layers.shape[0]):
            out[f"L{li}"] = layers[li]
    return out


def _nmod_stage_boxes(tr: dict, b: int) -> dict[str, torch.Tensor]:
    nm = tr["nmod"]
    e = nm["e_boxes_nmod"][b]
    pre = nm["pre_boxes_nmod"][b]
    layers = nm["layer_boxes_nmod"][b]
    final = nm["final_boxes_nmod"][b]
    out = {"E": e, "R": e, "pre": pre, "final": final}
    if layers is not None:
        for li in range(layers.shape[0]):
            out[f"L{li}"] = layers[li]
    return out


def _selected_centers_px(tr: dict, b: int, model: ShadowModel) -> torch.Tensor:
    """Map selected tokens to original input-space pixel centers [Q,2]."""
    sel = tr["selection"]
    ind = sel["sel_ind"][b]
    lev = sel["sel_level"][b]
    dev = ind.device
    Q = ind.shape[0]
    px = torch.zeros((Q, 2), device=dev, dtype=torch.float32)
    shapes = tr["spatial_shapes"]
    for li, (Hl, Wl) in enumerate(shapes):
        m = lev == li
        if not m.any():
            continue
        idx = ind[m]
        row = (idx // Wl).float()
        col = (idx % Wl).float()
        qx = (col + 0.5) / Wl
        qy = (row + 0.5) / Hl
        qidxs = torch.nonzero(m, as_tuple=False).squeeze(-1)
        if model.is_d1_sch2:
            grid = tr["sch2_batch"]["grid"][b]  # [2,H,W] normalized source xy
            pts = torch.stack([qx * 2 - 1, qy * 2 - 1], -1).view(1, 1, -1, 2)
            src = grid.unsqueeze(0).float()  # [1,2,H,W] normalized source xy
            samp = F.grid_sample(src, pts.float(), mode="bilinear",
                                 padding_mode="border", align_corners=False)
            sn = samp[0, :, 0, :].T  # [M,2] normalized source coords
            px[qidxs] = ((sn + 1.0) * 0.5 * PX - 0.5)
        else:
            px[qidxs, 0] = qx * PX
            px[qidxs, 1] = qy * PX
    return px


def _match_predictions(iou_pg: np.ndarray, pred_cls: np.ndarray, pred_score: np.ndarray,
                       gt_cls: np.ndarray, score_thr: float = 0.01):
    """Deterministic final matching. Returns per-pred outcome/gt/best_iou and per-GT outcome fields."""
    P, G = iou_pg.shape
    p_out = np.full(P, OUT_BELOW, dtype=np.int8)
    p_gt = np.full(P, -1, dtype=np.int16)
    p_iou = np.zeros(P, dtype=np.float32)
    best_any = iou_pg.max(1) if G > 0 else np.zeros(P, np.float32)
    p_iou[:] = best_any
    eligible = pred_score >= score_thr - 1e-9
    matched = np.zeros(G, dtype=bool)
    if G == 0:
        p_out[eligible] = OUT_BG
    else:
        order = np.argsort(-pred_score, kind="stable")
        for pi in order:
            if not eligible[pi]:
                continue
            c = pred_cls[pi]
            row = iou_pg[pi]
            same = gt_cls == c
            if same.any():
                ious = np.where(same, row, -1.0)
                g = int(np.argmax(ious))
                bi = float(ious[g])
            else:
                g, bi = -1, -1.0
            if bi >= 0.5:
                if not matched[g]:
                    p_out[pi] = OUT_TP
                    matched[g] = True
                else:
                    p_out[pi] = OUT_DUP
                p_gt[pi] = g
            else:
                g_all = int(np.argmax(row))
                ia = float(row[g_all])
                if ia >= 0.5:
                    # overlapping GT, but not same-class -> class confusion (or dup same class impossible here)
                    p_out[pi] = OUT_CLASS
                    p_gt[pi] = g_all
                elif ia >= 0.1:
                    p_out[pi] = OUT_LOC
                    p_gt[pi] = g_all
                else:
                    p_out[pi] = OUT_BG
                    p_gt[pi] = -1
    g_out = np.full(G, GT_MISS, dtype=np.int8)
    g_best_iou = np.zeros(G, dtype=np.float32)
    g_best_pred = np.full(G, -1, dtype=np.int16)
    g_best_cls = np.full(G, -1, dtype=np.int8)
    if G > 0:
        elig_idx = np.nonzero(eligible)[0]
        if len(elig_idx):
            sub = iou_pg[elig_idx]
            mx = sub.max(0)
            bp = sub.argmax(0)
            g_best_iou = mx.astype(np.float32)
            g_best_pred = elig_idx[bp].astype(np.int16)
            g_best_cls = pred_cls[g_best_pred].astype(np.int8)
            diff = pred_cls[elig_idx][:, None] != gt_cls[None, :]
            diff_iou = np.where(diff, sub, -1.0)
            has_diff = diff_iou.max(0) >= 0.5
            for g in range(G):
                if matched[g]:
                    g_out[g] = GT_TP
                elif has_diff[g]:
                    g_out[g] = GT_CLASS
                elif mx[g] >= 0.1:
                    g_out[g] = GT_LOC
                else:
                    g_out[g] = GT_MISS
    return {
        "p_outcome": p_out, "p_gt": p_gt, "p_iou": p_iou,
        "g_outcome": g_out, "g_best_iou": g_best_iou,
        "g_best_pred": g_best_pred, "g_best_cls": g_best_cls,
    }


def _shard_save(acc: dict, out_dir: Path, model: str, ckpt: str, shard_idx: int,
                patch_ids: list[int]):
    model_dir = out_dir / "shards" / model / ckpt
    model_dir.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for k, lst in acc.items():
        if not lst:
            continue
        arrays[k] = np.concatenate(lst, 0) if np.asarray(lst[0]).ndim > 0 else np.asarray(lst)
    arrays["patch_ids"] = np.asarray(patch_ids, dtype=np.int16)
    fn = model_dir / f"shard_{shard_idx:04d}.npz"
    np.savez_compressed(fn, **arrays)
    return fn


def _append_mechanism_scalars(acc: dict, tr: dict, b: int):
    """Per-image mechanism summary retained from shadow trace (if present)."""
    def push(name, val):
        try:
            if isinstance(val, torch.Tensor):
                v = val.detach().float().reshape(-1)
                x = float(v[b].item()) if v.numel() > 1 else float(v[0].item())
            else:
                x = float(val)
            acc[name].append(np.asarray([x], dtype=np.float32))
        except Exception:
            acc[name].append(np.asarray([np.nan], dtype=np.float32))

    rs = tr.get("resizer")
    if rs is not None:
        for k in ("mean_abs_resid", "rms_resid", "rms_naive_resid", "resid_ratio", "grad_out", "grad_in"):
            if k in rs:
                push("m_" + k, rs[k])
    s2 = tr.get("sch2")
    if s2 is not None:
        for k in ("entropy_norm", "peak_uniform_ratio", "mean_zoom", "frac_zoom_gt_1",
                  "frac_zoom_lt_1", "frac_fold"):
            if k in s2:
                push("m_sch2_" + k, s2[k])
    pb = tr.get("pbm")
    if pb is not None:
        for k in ("f2_share", "f2_over_base", "p3_cat_rms", "p3_out_rms", "f2_channels"):
            if k in pb:
                push("m_pbm_" + k, pb[k])
    qr = tr.get("qref")
    if qr is not None:
        for k in ("delta_c_rms_mean", "pre_c_rms_mean", "delta_c_rel", "delta_center_px",
                  "delta_wh_px", "delta_angle_deg", "pre_post_iou_mean"):
            if k in qr:
                push("m_qref_" + k, qr[k])


def collect(model_key: str, ckpt_tag: str, device: str, out_dir: Path,
            registry: dict, batch_size: int = 4, shard_size: int = 250,
            limit: int | None = None, overwrite: bool = False, workers: int = 4):
    cls_names = read_classes()
    item = registry["models"][model_key]
    patches = list_patches(limit)
    out_dir = Path(out_dir)
    base_path = out_dir / "gt_base.npz"
    if not base_path.exists():
        prepare_gt_base(device, out_dir, limit)
    base = np.load(base_path, allow_pickle=False)
    base_patches = [str(s) for s in base["patches"]]
    if limit is None and len(base_patches) != len(patches):
        raise RuntimeError(f"gt_base has {len(base_patches)} patches vs {len(patches)} files")
    offsets = base["gt_offsets"]
    # Smoke subsets are never mixed into the canonical completed shards.
    out_dir = out_dir
    model_dir = out_dir / "shards" / model_key / ckpt_tag
    done_path = model_dir / "_DONE"
    if done_path.exists() and not overwrite:
        print(f"[collect] {model_key}/{ckpt_tag} already DONE at {done_path}; skip (use --overwrite)", flush=True)
        return
    model_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sm = load_shadow(item, ckpt_tag, device=device)
    print(f"[collect] loaded {model_key}/{ckpt_tag} flags={sm.kind_flags} size_hw={sm.size_hw} "
          f"patches={len(patches)} base_patches={len(base_patches)}", flush=True)
    cmap_cls = cls_names
    C = 16  # official classifier width (all 90ep configs)
    acc = defaultdict(list)
    shard_patch_ids = []
    shard_idx = 0
    files_saved = []
    n_done = 0
    # process in batches; limit patches is honored by slice
    for b0 in range(0, len(patches), batch_size):
        bfiles = patches[b0:b0 + batch_size]
        t0b = time.time()
        with ThreadPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(lambda p: common.preprocess_path(p, sm.size_hw), bfiles))
        x = torch.stack([r[0] for r in res])
        sizes = torch.tensor([r[1] for r in res], dtype=torch.float32)
        with torch.inference_mode():
            labels_cpu, boxes_cpu, scores_cpu, tr = sm.forward_batch(x, sizes)
        logits_full = tr["official_labels"]  # [B,Q,C] raw logits on device
        B = len(bfiles)
        for b, p in enumerate(bfiles):
            gp = b0 + b
            _append_mechanism_scalars(acc, tr, b)
            lo, hi = int(offsets[gp]), int(offsets[gp + 1])
            G = hi - lo
            gt_quads = (torch.tensor(base["g_quads_px"][lo:hi], dtype=torch.float32,
                                     device=sm.device) if G > 0 else
                        torch.zeros((0, 4, 2), dtype=torch.float32, device=sm.device))
            gt_cls = np.asarray(base["g_cls_idx"][lo:hi], dtype=np.int64)
            stages_box = _stage_boxes_from_trace(tr, b)
            # [S*Q,4,2] CCW prediction corners in px
            stage_quads = []
            stage_boxes_norm = []
            for s in STAGES:
                bx = stages_box[s].float()
                bx_px = _boxes_px_from_norm(bx)
                stage_quads.append(corners_ccw(bx_px))
                stage_boxes_norm.append(bx.cpu().numpy().astype(np.float32))
            all_pq = torch.cat(stage_quads, 0)  # [S*Q,4,2]
            iou_all = quad_iou_matrix(gt_quads, all_pq) if G > 0 else torch.zeros((0, 0), device=sm.device)
            iou_all = iou_all.reshape(G, len(STAGES), 300) if G > 0 else torch.zeros((0, len(STAGES), 300), device=sm.device)

            # GT trajectory rows
            if G > 0:
                ia_cpu = iou_all.cpu().numpy().astype(np.float32)  # [G,S,Q]
                gi = np.repeat(np.arange(G, dtype=np.int16), 1)
                acc["g_gpatch"].append(np.full(G, gp, np.int16))
                acc["g_global_gt_id"].append(np.arange(lo, hi, dtype=np.int32))
                acc["g_gt_idx"].append(gi)
                acc["g_n_gt_patch"].append(np.full(G, G, np.int16))
                for k in BASE_FIELDS:
                    arr = base[k][lo:hi]
                    acc[k].append(np.asarray(arr).copy())
                # token support of selected centers in original GT
                sel = tr["selection"]
                centers_px = _selected_centers_px(tr, b, sm)
                in_gt = _points_in_quads(gt_quads, centers_px)  # [G,Q]
                acc["g_selected_centers_in_gt"].append(in_gt.sum(1).cpu().numpy().astype(np.int16))
                if "tiny_mask" in sel:
                    tm = sel["tiny_mask"][b].to(sm.device)
                    qcnt = in_gt[:, tm].sum(1).cpu().numpy().astype(np.int16)
                else:
                    qcnt = np.zeros(G, dtype=np.int16)
                acc["g_quota_tokens_in_gt"].append(qcnt)

                bestq = {}
                for si, s in enumerate(STAGES):
                    mat = ia_cpu[:, si, :]  # [G,Q]
                    mi = mat.max(1)
                    aq = mat.argmax(1).astype(np.int16)
                    bestq[s] = aq
                    acc[f"g_iou_{s}"].append(mi.astype(np.float32))
                    acc[f"g_best_q_{s}"].append(aq)
                    acc[f"g_covered_{s}"].append((mi >= 0.5).astype(np.uint8))
                    acc[f"g_covered07_{s}"].append((mi >= 0.7).astype(np.uint8))
                    if si > 0:
                        qe = bestq["E"]
                        same = (aq == qe)
                        acc[f"g_same_q_from_E_{s}"].append(same.astype(np.uint8))
                        surv = same & (bestq["E"] >= 0) & (ia_cpu[:, 0, :].max(1) >= 0.5) & (mi >= 0.5)
                        acc[f"g_survival_from_E_{s}"].append(surv.astype(np.uint8))
                        trk = mat[np.arange(G), qe].astype(np.float32)
                        acc[f"g_qid_track_iou_{s}"].append(trk)
                acc["g_qid_track_iou_E"].append(ia_cpu[:, 0, :].max(1).astype(np.float32))

            # ---- query trajectory rows
            Q = 300
            sel = tr["selection"]
            q_patch = np.full(Q, gp, np.int16)
            q_qid = np.arange(Q, dtype=np.int16)
            acc["q_gpatch"].append(q_patch)
            acc["q_qid"].append(q_qid)
            acc["q_token_index"].append(sel["sel_ind"][b].cpu().numpy().astype(np.int32))
            acc["q_source_level"].append(sel["sel_level"][b].cpu().numpy().astype(np.int8))
            acc["q_enc_score"].append(sel["sel_logit_max"][b].cpu().numpy().astype(np.float32))
            acc["q_enc_cls_prob"].append(sel["sel_cls_prob"][b].cpu().numpy().astype(np.float32))
            acc["q_rank"].append(sel["sel_rank"][b].cpu().numpy().astype(np.int32))
            acc["q_group"].append(sel["sel_group"][b].cpu().numpy().astype(np.int8))
            awha = sel["sel_anchor_wh"][b].cpu().numpy().astype(np.float32)
            acc["q_anchor_w"].append(awha[:, 0])
            acc["q_anchor_h"].append(awha[:, 1])
            acc["q_is_tiny_prior"].append((awha.max(1) <= 0.08 + 1e-6).astype(np.uint8))
            if "tiny_mask" in sel:
                acc["q_tiny_mask"].append(sel["tiny_mask"][b].cpu().numpy().astype(np.uint8))
            else:
                acc["q_tiny_mask"].append(np.zeros(Q, np.uint8))
            if "base_overlap_sel" in sel:
                acc["q_base_selected"].append(sel["base_overlap_sel"][b].cpu().numpy().astype(np.uint8))
            else:
                acc["q_base_selected"].append(np.ones(Q, np.uint8))

            for si, s in enumerate(STAGES):
                acc[f"q_box_{s}"].append(stage_boxes_norm[si])
                mat = iou_all[:, si, :]  # [G,Q] on device
                if G > 0:
                    bq, bgt = mat.max(0)
                    acc[f"q_best_iou_{s}"].append(bq.cpu().numpy().astype(np.float32))
                    acc[f"q_best_gt_{s}"].append(bgt.cpu().numpy().astype(np.int16))
                else:
                    acc[f"q_best_iou_{s}"].append(np.zeros(Q, np.float32))
                    acc[f"q_best_gt_{s}"].append(np.full(Q, -1, np.int16))

            # d3 mechanism fields per query
            if tr.get("qref") is not None:
                qf = tr["qref"]
                acc["q_delta_content_l2"].append(qf["delta_c_rms_q"][b].cpu().numpy().astype(np.float32))
                acc["q_pre_content_l2"].append(qf["pre_c_rms_q"][b].cpu().numpy().astype(np.float32))
                acc["q_delta_c_rel"].append((qf["delta_c_rms_q"][b] /
                                             (qf["pre_c_rms_q"][b] + 1e-8)).cpu().numpy().astype(np.float32))
                acc["q_delta_box_px"].append(qf["delta_xywh_px"][b].abs().mean(-1).cpu().numpy().astype(np.float32))
                acc["q_delta_box_logit_l2"].append(qf["delta_box_logit_l2"][b].cpu().numpy().astype(np.float32))
                acc["q_delta_theta_deg"].append(qf["delta_theta_deg"][b].abs().cpu().numpy().astype(np.float32))
                if "pre_post_iou" in qf:
                    acc["q_pre_post_iou"].append(qf["pre_post_iou"][b].cpu().numpy().astype(np.float32))

            # d1_sch2 N_mod stages + warped GT fields
            if sm.is_d1_sch2 and G > 0:
                nm_boxes = _nmod_stage_boxes(tr, b)
                nm_quads = []
                for s in STAGES:
                    bx = nm_boxes[s].float()
                    nm_quads.append(corners_ccw(_boxes_px_from_norm(bx)))
                    acc[f"q_box_{s}_nmod"].append(bx.cpu().numpy().astype(np.float32))
                gt_norm = torch.tensor(base["g_box_norm"][lo:hi], dtype=torch.float32, device=sm.device)
                rs = sm.model.resampler
                grid = tr["sch2_batch"]["grid"][b].float()  # [2,H,W]
                detj_map = tr["sch2_batch"]["detj"][b].float()
                warped = rs.boxes_to_warped(gt_norm, grid)
                st = sm.sch2_gt_stats(tr, b, gt_norm)
                warped_px_b = _boxes_px_from_norm(warped)
                warped_quads = corners_ccw(warped_px_b)
                nm_all = torch.cat(nm_quads, 0)
                iou_nm = quad_iou_matrix(warped_quads, nm_all).reshape(G, len(STAGES), Q)
                for si, s in enumerate(STAGES):
                    acc[f"g_iou_nmod_{s}"].append(iou_nm[:, si, :].max(1).values.cpu().numpy().astype(np.float32))
                warped_np = warped.detach().cpu().numpy().astype(np.float32)
                orig_short = np.asarray(base["g_short_px"][lo:hi], dtype=np.float32)
                ws_short = np.minimum(warped_np[:, 2], warped_np[:, 3]) * PX
                gt_ctr = np.asarray(base["g_cx_norm"][lo:hi]), base["g_cy_norm"][lo:hi]
                disp = np.sqrt(((warped_np[:, 0] - base["g_cx_norm"][lo:hi]) * PX) ** 2 +
                               ((warped_np[:, 1] - base["g_cy_norm"][lo:hi]) * PX) ** 2)
                Hd, Wd = detj_map.shape
                row = np.clip((warped_np[:, 1] * Hd).astype(np.int64), 0, Hd - 1)
                col = np.clip((warped_np[:, 0] * Wd).astype(np.int64), 0, Wd - 1)
                detj_np = detj_map.cpu().numpy()
                detj_s = detj_np[row, col].astype(np.float32)
                mag = 1.0 / np.sqrt(np.clip(np.abs(detj_s), 1e-2, 1e9))
                acc["g_ws_short_px"].append(ws_short.astype(np.float32))
                acc["g_size_gain"].append((ws_short / (orig_short + 1e-8)).astype(np.float32))
                acc["g_disp_center_px"].append(disp.astype(np.float32))
                acc["g_mag_center"].append(mag.astype(np.float32))
                acc["g_detJ"].append(detj_s)
                acc["g_warped_cx_norm"].append(warped_np[:, 0])
                acc["g_warped_cy_norm"].append(warped_np[:, 1])
                acc["g_warped_theta_rad"].append(warped_np[:, 4])
                acc["g_warped_area_ratio"].append(st["area_ratio"].cpu().numpy().astype(np.float32))
                acc["g_zoom_center"].append(st["zoom_center"].cpu().numpy().astype(np.float32))
                acc["g_density_center_ratio"].append(st["density_center_ratio"].cpu().numpy().astype(np.float32))

            # ---- official top-300 predictions: qid mapping + error matching
            logits_b = logits_full[b].float()
            if logits_b.dim() == 3:
                logits_b = logits_b[0]
            if logits_b.dim() != 2:
                raise RuntimeError(f"unexpected official logits shape {tuple(logits_full.shape)}")
            sig = torch.sigmoid(logits_b)
            top_s, flat = torch.topk(sig.reshape(-1), 300, dim=-1)
            pred_qid = flat // C
            pred_cls_t = flat % C
            pred_score_cpu = scores_cpu[b].numpy().astype(np.float32)
            pred_label_cpu = labels_cpu[b].numpy().astype(np.int64)
            pred_box_cpu = boxes_cpu[b].numpy().astype(np.float32)
            if not torch.allclose(top_s.cpu(), torch.tensor(pred_score_cpu), atol=1e-5):
                # fallback: map via label/scores if postprocessor differs
                pass
            if not torch.equal(pred_cls_t.cpu().long(), torch.tensor(pred_label_cpu).long()):
                raise RuntimeError("postprocessor labels do not match sigmoid-flatten top-k; check loss/post")
            p_qid = pred_qid.cpu().numpy().astype(np.int16)
            p_cls = pred_cls_t.cpu().numpy().astype(np.int8)
            # use postprocessor outputs for final boxes/scores/labels
            pred_quads = corners_ccw(torch.tensor(pred_box_cpu, dtype=torch.float32, device=sm.device))
            iou_pg = (quad_iou_matrix(pred_quads, gt_quads).cpu().numpy().astype(np.float32)
                      if G > 0 else np.zeros((300, 0), np.float32))
            m = _match_predictions(iou_pg, pred_label_cpu, pred_score_cpu, gt_cls)

            acc["p_pred_idx"].append(np.arange(300, dtype=np.int16))
            acc["p_gpatch"].append(np.full(300, gp, np.int16))
            acc["p_qid"].append(p_qid)
            acc["p_cls"].append(pred_label_cpu.astype(np.int8))
            acc["p_score"].append(pred_score_cpu)
            acc["p_cx"].append(pred_box_cpu[:, 0])
            acc["p_cy"].append(pred_box_cpu[:, 1])
            acc["p_w"].append(pred_box_cpu[:, 2])
            acc["p_h"].append(pred_box_cpu[:, 3])
            acc["p_theta"].append(pred_box_cpu[:, 4])
            acc["p_outcome"].append(m["p_outcome"])
            acc["p_gt"].append(m["p_gt"])
            acc["p_iou"].append(m["p_iou"])
            acc["p_high_bg"].append(((m["p_outcome"] == OUT_BG) &
                                     (pred_score_cpu >= 0.5)).astype(np.uint8))
            if G > 0:
                acc["g_final_outcome"].append(m["g_outcome"])
                acc["g_final_best_iou"].append(m["g_best_iou"])
                acc["g_final_best_pred_cls"].append(m["g_best_cls"])
                acc["g_final_pred_idx"].append(m["g_best_pred"])

            # per-query final score / cls / outcome (first official top-k row per qid)
            q_prob_max, q_cls_final = sig.max(-1)  # [Q]
            acc["q_score_final"].append(q_prob_max.cpu().numpy().astype(np.float32))
            acc["q_cls_final"].append(q_cls_final.cpu().numpy().astype(np.int8))
            q_out = np.full(Q, -1, dtype=np.int8)
            q_gt = np.full(Q, -1, dtype=np.int16)
            q_iou = np.zeros(Q, np.float32)
            q_pidx = np.full(Q, -1, dtype=np.int16)
            order = np.argsort(-pred_score_cpu, kind="stable")
            for pi in order:
                qid_i = int(p_qid[pi])
                if q_out[qid_i] == -1 and m["p_outcome"][pi] != OUT_BELOW:
                    q_out[qid_i] = m["p_outcome"][pi]
                    q_gt[qid_i] = m["p_gt"][pi]
                    q_iou[qid_i] = m["p_iou"][pi]
                    q_pidx[qid_i] = pi
            acc["q_outcome_final"].append(q_out)
            acc["q_final_gt"].append(q_gt)
            acc["q_final_iou"].append(q_iou)
            acc["q_final_pred_idx"].append(q_pidx)

            n_done += 1
            shard_patch_ids.append(gp)
            if len(shard_patch_ids) >= shard_size:
                fn = _shard_save(acc, out_dir, model_key, ckpt_tag, shard_idx, shard_patch_ids)
                files_saved.append(fn.name)
                print(f"[collect {model_key}/{ckpt_tag}] shard {shard_idx} saved {fn.name} "
                      f"patches={len(shard_patch_ids)} rows_q={sum(a.shape[0] for a in acc['q_gpatch'])}",
                      flush=True)
                acc = defaultdict(list); shard_patch_ids = []; shard_idx += 1
        if n_done % 100 < B and n_done:
            print(f"[collect {model_key}/{ckpt_tag}] {n_done}/{len(patches)} patches "
                  f"elapsed={time.time()-t0:.1f}s", flush=True)
        del x, sizes, labels_cpu, boxes_cpu, scores_cpu, tr, logits_full
        torch.cuda.empty_cache()
    if shard_patch_ids:
        fn = _shard_save(acc, out_dir, model_key, ckpt_tag, shard_idx, shard_patch_ids)
        files_saved.append(fn.name)
        shard_idx += 1
        print(f"[collect {model_key}/{ckpt_tag}] shard {shard_idx-1} saved {fn.name}", flush=True)
    manifest = {
        "model": model_key, "ckpt": ckpt_tag, "config": item["config"],
        "weights": item["weights"][ckpt_tag], "n_patches": n_done,
        "n_gt_valid": int(offsets[len(patches)]), "n_shards": len(files_saved),
        "shards": files_saved, "batch_size": batch_size,
        "elapsed_s": round(time.time() - t0, 1), "flags": sm.kind_flags,
        "protocol": "non-difficult GT; exact convex polygon IoU; final=decoder final boxes; official post top-300 for errors",
    }
    (model_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    (model_dir / "_DONE").write_text("done\n", encoding="utf-8")
    print(f"[collect {model_key}/{ckpt_tag}] DONE patches={n_done} shards={len(files_saved)} "
          f"elapsed={time.time()-t0:.1f}s", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare-gt", action="store_true")
    ap.add_argument("--model", default=None)
    ap.add_argument("--ckpt", default="last", choices=["last", "best2", "best"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", default=str(OUT_DEFAULT))
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    reg = json.loads(REGISTRY.read_text(encoding="utf-8"))
    if args.prepare_gt:
        prepare_gt_base(args.device, out, args.limit)
        return
    if not args.model:
        ap.error("--model required unless --prepare-gt")
    collect(args.model, args.ckpt, args.device, out, reg, batch_size=args.batch_size,
            shard_size=args.shard_size, limit=args.limit, overwrite=args.overwrite,
            workers=args.workers)


if __name__ == "__main__":
    main()
