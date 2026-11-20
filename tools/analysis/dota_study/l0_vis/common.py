"""Shared utilities for the L0 output visualization diagnostics (plan v1.3).

All target/representation rules follow docs/engineering/20261119_1610_L0_output可视化诊断方案.md v1.3:
- diagnostic target: OBB-equivalent representation matched to pre (angle period pi);
- fgl target: raw dataset representation (training semantics), reported separately (C01);
- cluster bootstrap unit: original image id = patch name prefix P####.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

OUT_DIR = REPO / "out" / "dota_study" / "l0_vis"
COMP_DIR = REPO / "out" / "dota_study" / "fdr_components"
CFG_PATH = REPO / "tools" / "analysis" / "dota_study" / "l0_vis" / "frozen_config.json"

S = 4.0  # reg_scale
HW = (1024, 1024)  # (H, W)


def load_frozen_config() -> dict:
    return json.loads(CFG_PATH.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# NPZ loading
# ---------------------------------------------------------------------------

def load_split(split: str) -> dict:
    """Load fdr_comp_{split}_shard*.npz and concatenate shards."""
    files = sorted(COMP_DIR.glob(f"fdr_comp_{split}_shard*.npz"))
    if not files:
        raise FileNotFoundError(f"no shards for split {split} in {COMP_DIR}")
    zs = [np.load(p, allow_pickle=True) for p in files]
    out = {}
    for k in zs[0].files:
        out[k] = np.concatenate([z[k] for z in zs], 0)
    out["_files"] = [p.name for p in files]
    return out


def load_val_unified() -> dict:
    """Load the fresh unified val collection (core + attention internals).

    Single source of truth for V1-V5 val rows (plan v1.3).
    """
    p = OUT_DIR / "l0_vis_val_full.npz"
    if not p.exists():
        raise FileNotFoundError(f"unified val NPZ missing: {p} (run collect first)")
    z = np.load(p, allow_pickle=True)
    out = {k: z[k] for k in z.files}
    out["_files"] = [p.name]
    return out


def load_train() -> dict:
    """Train core tensors from the existing fdr_comp train collection (fitting set)."""
    return load_split("train")


def orig_ids(patch_arr) -> np.ndarray:
    """Original image id per row: first 5 chars of the patch stem (P####)."""
    return np.array([str(p)[:5] for p in patch_arr], dtype=object)


# ---------------------------------------------------------------------------
# Sets (plan 1.1): C_enc / pre-covered / lost / kept
# ---------------------------------------------------------------------------

def make_sets(z: dict) -> dict:
    ie, ip, il = z["ie"], z["ip"], z["il"]
    c_enc = ie >= 0.5
    pre = c_enc & (ip >= 0.5)
    lost = pre & (il < 0.5)
    kept = pre & (il >= 0.5)
    return {"c_enc": c_enc, "pre": pre, "lost": lost, "kept": kept}


# ---------------------------------------------------------------------------
# OBB representation matching and targets (plan 1.3 / 1.6)
# ---------------------------------------------------------------------------

def wrap_pi(a: np.ndarray) -> np.ndarray:
    """Wrap angle to [-pi/2, pi/2)."""
    return (a + np.pi / 2.0) % np.pi - np.pi / 2.0


def match_gt(ref: np.ndarray, gt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Diagnostic representation matching (plan 1.6.2).

    For each row pick the GT equivalent representation closest to the pre angle:
        rep0 = (w, h, θ);  rep1 = (h, w, θ + π/2)   (angle period π)
    Returns (matched_gt, swapped_mask).
    """
    t1 = (gt[:, 4] + np.pi / 2) % np.pi
    e0 = np.abs(wrap_pi(gt[:, 4] - ref[:, 4]))
    e1 = np.abs(wrap_pi(t1 - ref[:, 4]))
    sw = e1 < e0
    out = gt.copy()
    out[sw, 2] = gt[sw, 3]
    out[sw, 3] = gt[sw, 2]
    out[sw, 4] = t1[sw]
    return out, sw


def mode_targets(ref: np.ndarray, gt_matched: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Primary diagnostic mode target: S*(GT/pre - 1) per dimension (plan 1.3)."""
    mw = S * (gt_matched[:, 2] / ref[:, 2] - 1.0)
    mh = S * (gt_matched[:, 3] / ref[:, 3] - 1.0)
    return mw, mh


def fgl_mode_targets(ref: np.ndarray, gt_raw: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """fgl semantics: raw GT representation, no equivalence matching (C01)."""
    mw = S * (gt_raw[:, 2] / ref[:, 2] - 1.0)
    mh = S * (gt_raw[:, 3] / ref[:, 3] - 1.0)
    return mw, mh


def modes_from_4(d4: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(mode_w, mode_h) from decoded (d0, d1, d2, d3): d0+d2, d1+d3."""
    return d4[:, 0] + d4[:, 2], d4[:, 1] + d4[:, 3]


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def to_quads(box_phys: np.ndarray) -> np.ndarray:
    """[N,5] normalized (cx,cy,w,h,θ) -> [N,4,2] pixel-space quads."""
    from engine.deim.obb_geometry import xywhr_to_xyxyxyxy

    b = torch.tensor(box_phys, dtype=torch.float32)
    b = b * torch.tensor([HW[1], HW[0], HW[1], HW[0], 1.0])
    return xywhr_to_xyxyxyxy(b).numpy()


def iou_boxes_vs_quads(box_norm: np.ndarray, gt_corners_px: np.ndarray) -> np.ndarray:
    """IoU of normalized (cx,cy,w,h,theta) boxes against the ORIGINAL GT quads.

    Single geometry gate for all V5 coverage numbers (review 20261120_0929 I01):
    the GT geometry is the dataset quad (``gt_corners``, pixels), never a
    rectangle rebuilt from ``gt_box``.
    """
    q = to_quads(np.asarray(box_norm, dtype=np.float32))
    gt = np.asarray(gt_corners_px, dtype=np.float32).reshape(-1, 4, 2)
    out = np.empty(len(q), dtype=np.float64)
    for i in range(len(q)):
        out[i] = poly_iou(q[i], gt[i])
    return out


def poly_iou(a: np.ndarray, b: np.ndarray) -> float:
    aa = abs(cv2.contourArea(a))
    bb = abs(cv2.contourArea(b))
    if aa <= 0 or bb <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    return max(float(inter), 0.0) / (aa + bb - max(float(inter), 0.0) + 1e-9)


def point_in_quad(p: tuple[float, float], quad: np.ndarray) -> bool:
    return bool(points_in_quad(np.array([[p[0], p[1]]], dtype=np.float64), quad)[0])


def points_in_quad(pts: np.ndarray, quad: np.ndarray) -> np.ndarray:
    """pts [M,2] -> bool[M]: inside (or on) the convex quad, winding-agnostic.

    A point is inside a convex polygon iff it lies on the same side of every
    directed edge (consistent sign of the 2D cross products).
    """
    v = quad.reshape(4, 2).astype(np.float64)
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    edges = np.roll(v, -1, axis=0) - v                    # [4,2]
    rel = p[None, :, :] - v[:, None, :]                   # [4,M,2]
    cross = (edges[:, 0, None] * rel[..., 1]
             - edges[:, 1, None] * rel[..., 0])           # [4,M]
    tol = 1e-9
    return (np.all(cross >= -tol, axis=0) | np.all(cross <= tol, axis=0)).astype(bool)


def gt_geometry(gt_matched: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """short side (px) and aspect ratio from matched GT (normalized boxes)."""
    w = gt_matched[:, 2] * HW[1]
    h = gt_matched[:, 3] * HW[0]
    short = np.minimum(w, h)
    aspect = np.maximum(w, h) / np.maximum(np.minimum(w, h), 1e-9)
    return short, aspect


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------

def cluster_bootstrap_mean(delta: np.ndarray, groups, n_iter: int = 2000,
                           seed: int = 20261119, ci: float = 0.95):
    """Cluster bootstrap of mean(delta) resampling whole groups (original images).

    Returns (point, lo, hi, boot_samples).

    A09 correction (review 20261120_0929 I04): ``point`` is the ORIGINAL-sample
    mean(delta) — it must not depend on the bootstrap seed or on n_iter.  The CI
    is still given by the cluster bootstrap distribution.
    """
    delta = np.asarray(delta, dtype=np.float64)
    point = float(np.mean(delta))
    codes, inv, cnts = np.unique(np.asarray(groups, dtype=object),
                                 return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=delta)
    cnts = cnts.astype(np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(codes), size=(n_iter, len(codes)))
    boot = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.percentile(boot, [(1 - ci) / 2 * 100, (1 + ci) / 2 * 100])
    return point, float(lo), float(hi), boot


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    from scipy.stats import spearmanr
    m = np.isfinite(x) & np.isfinite(y)
    if m.sum() < 10:
        return float("nan")
    r, _ = spearmanr(x[m], y[m])
    return float(r)


def positive_mass_share(delta: np.ndarray, group_masks: dict, min_n: int = 20) -> dict:
    """Share of the positive delta mass contributed by each group.

    Review 20261120_0929 I07: step 4 must be evaluated on a documented group
    rule (size / aspect / class, groups with n < min_n skipped) and the largest
    single-group share must be reported, not just a class-only share.

    Returns {"groups": {gname: {label: {"n", "share"}}},
             "max_single_group_share": float | None,
             "max_single_group": "gname/label" | None,
             "positive_mass": float}
    """
    delta = np.asarray(delta, dtype=np.float64)
    pos = delta > 0
    total = float(delta[pos].sum())
    groups = {}
    best_share, best_key = None, None
    for gname, masks in group_masks.items():
        rows = {}
        for label, mask in masks.items():
            m = np.asarray(mask, dtype=bool)
            n = int(m.sum())
            if n < min_n:
                continue
            share = float(delta[m & pos].sum() / total) if total > 0 else 0.0
            rows[str(label)] = {"n": n, "share": share}
            if best_share is None or share > best_share:
                best_share, best_key = share, f"{gname}/{label}"
        groups[gname] = rows
    return {"groups": groups, "max_single_group_share": best_share,
            "max_single_group": best_key, "positive_mass": total}


def admission_decision(m_overall_pp: dict, m_kept_pp: dict, m_lost75_pp: dict,
                       step4_max_share, thresholds_pp: dict) -> dict:
    """Plan 6.5 four-step admission, ALL deltas/CI compared in percentage points.

    Review 20261120_0929 I03: the kept CI guard is a pp quantity
    (``kept_ci_lower_pp``); comparing it to a coverage-ratio-scale CI was a unit
    bug.  step4 uses the max single-group share from ``positive_mass_share``.
    """
    thr_gain = thresholds_pp["delta_gain_pp"]
    thr_keep = thresholds_pp["delta_keep_pp"]
    keep_ci = thresholds_pp["kept_ci_lower_pp"]
    thr_q = thresholds_pp["delta_quality_pp"]
    steps = {
        "step1_gain": bool(m_overall_pp["mean"] >= thr_gain and m_overall_pp["ci_lo"] > 0),
        "step2_keep": bool(m_kept_pp["mean"] >= -thr_keep and m_kept_pp["ci_lo"] > keep_ci),
        "step3_quality": bool(m_lost75_pp["mean"] >= thr_q and m_lost75_pp["ci_lo"] > 0),
        "step4_not_single_group": bool(step4_max_share is not None
                                       and step4_max_share < 0.60),
    }
    admitted = all(steps.values())
    if admitted:
        verdict = "training candidate"
    elif not steps["step3_quality"]:
        verdict = "not proven superior to fallback (step 3 failed)"
    else:
        verdict = "rejected (other steps failed)"
    return {"steps": steps, "admitted": admitted, "verdict": verdict}


# ---------------------------------------------------------------------------
# Model / head decoding (V3 / V5)
# ---------------------------------------------------------------------------

def weighting_function(reg_max: int, up: torch.Tensor, reg_scale: float) -> torch.Tensor:
    from engine.deim.dfine_utils import weighting_function as wf
    return wf(reg_max, up.cpu(), torch.tensor([float(reg_scale)]))


def load_model_heads(device: str = "cpu"):
    """Load checkpoint; return (dec_bbox_head[0] on device, project vector (same
    device), reg_scale)."""
    from engine.core import YAMLConfig

    cfg = YAMLConfig(str(REPO / "configs" / "custom_obb" / "dota15" / "sp_ft_rep3.yml"),
                     resume=None)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ck = torch.load(str(REPO / "outputs" / "dota15_sp_ft_rep3" / "best_stg2.pth"),
                    map_location="cpu")
    state = ck["ema"]["module"] if "ema" in ck else ck["model"]
    cfg.model.load_state_dict(state)
    model = cfg.model.eval()
    dtrans = model.decoder
    head0 = dtrans.dec_bbox_head[0].to(device)
    project = weighting_function(int(dtrans.reg_max), dtrans.up,
                                 float(dtrans.reg_scale)).to(device)
    return head0, project, float(dtrans.reg_scale)


def decode_modes(head0, h: torch.Tensor, project: torch.Tensor,
                 reg_scale: float, ref_phys: torch.Tensor,
                 angle_offset: torch.Tensor | None = None):
    """head0 -> logits -> softmax@project -> dist4; optional full box decode.

    h: [N, 256]; ref_phys: [N, 5] physical pre box; angle_offset: [N] deta_theta.
    Returns (dist4 [N,4], modes (mw, mh), boxes [N,5] or None).
    """
    logits = head0(h).reshape(-1, 4, 33)
    probs = torch.softmax(logits, dim=-1)
    dist4 = probs @ project  # [N,4]
    mw, mh = modes_from_4_np(dist4.numpy())
    boxes = None
    if ref_phys is not None:
        from engine.deim.dfine_utils import distance2bbox_obb
        if angle_offset is None:
            dist5 = torch.cat([dist4, torch.zeros_like(dist4[:, :1])], -1)
        else:
            dist5 = torch.cat([dist4, angle_offset.reshape(-1, 1).to(dist4.dtype)], -1)
        boxes = distance2bbox_obb(ref_phys, dist5, reg_scale)
    return dist4, (mw, mh), boxes


def modes_from_4_np(d4: np.ndarray):
    return d4[:, 0] + d4[:, 2], d4[:, 1] + d4[:, 3]


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def ensure_out() -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUT_DIR


def save_json(obj, name: str) -> Path:
    p = ensure_out() / name
    p.write_text(json.dumps(obj, ensure_ascii=False, indent=2, default=float),
                 encoding="utf-8")
    return p
