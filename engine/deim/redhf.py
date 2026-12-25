"""ReDHF (direction-2, scheme-R) core modules for DEIMv2-OBB.

This is a paper-driven reimplementation (the ReDHF authors do not provide
official code).  The three components are:

* CSDF: build a semantically enhanced 1/4 feature ``P_hi`` and inject its
  details into the shallow encoder feature ``P3`` using a single-scale
  deformable attention; the result is ``P3'``.
* EGSS: a training-only shallow auxiliary classification/localization head on
  ``P3'`` with size-filtered, rotated-ellipse label assignment.
* FSQI: decoder-side full-scale memory (implemented in ``DEIMTransformer``);
  this module supplies ``P_hi`` and returns query/memory feature lists.

Our concrete choices (confirmed for this project):
    * CSDF-B residual fusion (P3' = P3 + delta, delta's last conv zero-init);
      ``residual=False`` gives the paper's plain Eq.3 variant.
    * EGSS regresses the 4D normalized canonical box (cx,cy,w,h) with L1 and
      no angle / no centerness; paper weights lambda_cls=1.0, lambda_reg=0.10.
    * CSDF and FSQI use 8 sampling points for the highest-resolution feature
      (FSQI keeps 4 for the other three levels).
    * All new conv blocks follow the existing neck convention: BN + SiLU.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .dfine_decoder import MSDeformableAttention
from .hybrid_encoder import ConvNormLayer_fuse, RepNCSPELAN4
from .utils import deformable_attention_core_func_v2, get_activation

__all__ = [
    "CSDF",
    "EGSSHead",
    "ReDHF",
    "compute_egss_loss",
]


class CSDF(nn.Module):
    """Cross-Scale Deformable Fusion (paper Eq.1-3)."""

    def __init__(
        self,
        hidden_dim: int = 192,
        c1_channels: int = 64,
        num_heads: int = 8,
        num_points: int = 8,
        p1_expansion: float = 1.0,
        p1_depth_mult: float = 1.0,
        residual: bool = True,
        act: str = "silu",
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.c1_channels = c1_channels
        self.residual = bool(residual)
        self.act = act

        # Eq.1: P_hi = RepNCSPELAN4(Concat(Up(P3), phi(c1)))
        self.phi = ConvNormLayer_fuse(c1_channels, hidden_dim, 1, 1, act=act)
        c4 = round(p1_expansion * hidden_dim // 2)
        n = round(3 * p1_depth_mult)
        self.p1 = RepNCSPELAN4(
            c1=hidden_dim * 2,
            c2=hidden_dim,
            c3=hidden_dim * 2,
            c4=c4,
            n=n,
            act=act,
        )

        # Eq.2: single-scale deformable cross-attention, Q=P3, K/V=P_hi.
        self.attn = MSDeformableAttention(
            embed_dim=hidden_dim,
            num_heads=num_heads,
            num_levels=1,
            num_points=num_points,
            method="default",
            offset_scale=0.5,
        )

        # Eq.3 (or residual variant): Conv1x1 -> BN -> SiLU.
        self.fuse_conv = nn.Conv2d(hidden_dim * 2, hidden_dim, 1, bias=False)
        self.fuse_norm = nn.BatchNorm2d(hidden_dim)
        self.fuse_act = get_activation(act)
        if self.residual:
            # CSDF-B: delta=0 at initialization, so P3'=P3 exactly.
            nn.init.zeros_(self.fuse_conv.weight)

    def forward(self, c1: torch.Tensor, p3: torch.Tensor) -> Dict[str, torch.Tensor]:
        if c1.ndim != 4 or p3.ndim != 4:
            raise ValueError(
                f"CSDF expects 4D tensors, got c1={tuple(c1.shape)}, p3={tuple(p3.shape)}"
            )
        if c1.shape[1] != self.c1_channels:
            raise ValueError(
                f"c1 channels {c1.shape[1]} != c1_channels {self.c1_channels}"
            )
        if p3.shape[1] != self.hidden_dim:
            raise ValueError(
                f"p3 channels {p3.shape[1]} != hidden_dim {self.hidden_dim}"
            )

        # Align the shallow encoder feature to the 1/4 spatial resolution.
        p3_up = F.interpolate(
            p3, size=c1.shape[-2:], mode="bilinear", align_corners=False
        )
        p_hi = self.p1(torch.cat([p3_up, self.phi(c1)], dim=1))

        b, c, h, w = p3.shape
        q = p3.flatten(2).transpose(1, 2)  # [B, H3*W3, C]
        kv = p_hi.flatten(2).transpose(1, 2)  # [B, H_hi*W_hi, C]
        # MSDeformableAttention expects per-level value tensors shaped
        # [B, num_heads, head_dim, H_l*W_l] (the same layout returned by
        # TransformerDecoder.value_op).  Build the single P_hi level here.
        head_dim = c // self.attn.num_heads
        kv_value = kv.reshape(b, kv.shape[1], self.attn.num_heads, head_dim).permute(
            0, 2, 3, 1
        )

        # Normalized P3 grid centers as single-level reference points.
        ys = (torch.arange(h, device=p3.device, dtype=torch.float32) + 0.5) / float(h)
        xs = (torch.arange(w, device=p3.device, dtype=torch.float32) + 0.5) / float(w)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing="ij")
        ref = torch.stack([grid_x, grid_y], dim=-1).reshape(1, h * w, 2)
        ref = ref.to(device=p3.device, dtype=q.dtype).expand(b, -1, -1)

        # Single-scale deformable cross-attention.  We reuse the
        # MSDeformableAttention parameters/initialization, and run the
        # standard single-level sampling path explicitly (reference points
        # in [0,1], per-head offsets normalized by the P_hi spatial size).
        # The generic MSDeformableAttention.forward is OBB-focused and its
        # last-dim-2 branch is not usable for this decoder-style query.
        num_heads = self.attn.num_heads
        n_points = self.attn.num_points_list[0]
        offsets = self.attn.sampling_offsets(q).reshape(
            b, h * w, num_heads, n_points, 2
        )
        attn_weights = self.attn.attention_weights(q).reshape(
            b, h * w, num_heads, n_points
        )
        attn_weights = F.softmax(attn_weights, dim=-1)
        spatial_norm = q.new_tensor(
            [float(p_hi.shape[-1]), float(p_hi.shape[-2])]
        ).view(1, 1, 1, 1, 2)
        sampling_locations = ref[:, :, None, None, :] + offsets / spatial_norm
        p_hat_flat = deformable_attention_core_func_v2(
            [kv_value],
            [[p_hi.shape[-2], p_hi.shape[-1]]],
            sampling_locations,
            attn_weights,
            [n_points],
            method="default",
        )
        p_hat = p_hat_flat.transpose(1, 2).reshape(b, c, h, w)

        delta = self.fuse_act(
            self.fuse_norm(self.fuse_conv(torch.cat([p3, p_hat], dim=1)))
        )
        p3_prime = p3 + delta if self.residual else delta
        return {"p_hi": p_hi, "p_hat": p_hat, "p3_prime": p3_prime}


class EGSSHead(nn.Module):
    """Training-only shallow auxiliary head (paper Sec. 3.3).

    Input:  P3' ``[B, hidden_dim, H, W]`` (usually 1/8, 192ch).
    Output: class logits ``[B, num_classes, H, W]`` and 4D normalized box
            regression ``[B, 4, H, W]`` = ``(cx, cy, w, h)``.
    """

    def __init__(
        self,
        hidden_dim: int = 192,
        num_classes: int = 16,
        num_convs: int = 2,
        act: str = "silu",
        cls_prior_prob: float = 0.01,
    ):
        super().__init__()
        self.num_classes = num_classes
        cls_prior_prob = float(cls_prior_prob)
        if not 0.0 < cls_prior_prob < 1.0:
            raise ValueError(
                f"cls_prior_prob must be in (0,1), got {cls_prior_prob}"
            )
        self.cls_prior_prob = cls_prior_prob

        def _tower(out_channels: int) -> nn.Sequential:
            layers: List[nn.Module] = []
            for _ in range(num_convs):
                layers.extend(
                    [
                        nn.Conv2d(
                            hidden_dim, hidden_dim, 3, stride=1, padding=1, bias=False
                        ),
                        nn.BatchNorm2d(hidden_dim),
                        get_activation(act),
                    ]
                )
            layers.append(nn.Conv2d(hidden_dim, out_channels, 1))
            return nn.Sequential(*layers)

        self.cls_tower = _tower(num_classes)
        self.reg_tower = _tower(4)
        # RetinaNet-style classification bias prior.  The focal loss is
        # normalized by the very small number of positive P3' cells; with
        # bias=0 the initial p=0.5 makes the ~262k negative logits dominate
        # loss_egss (measured 873~2662 vs detection 131~176).  bias=-log((1-pi)/pi)
        # with pi=0.01 keeps the initial foreground probability ~1%, bringing
        # loss_egss back to O(1) without changing its formula or weight.
        bias_value = -math.log((1.0 - cls_prior_prob) / cls_prior_prob)
        nn.init.constant_(self.cls_tower[-1].bias, bias_value)

    def forward(self, p3_prime: torch.Tensor) -> Dict[str, torch.Tensor]:
        return {
            "cls_logits": self.cls_tower(p3_prime),
            "reg": self.reg_tower(p3_prime),
        }


def _img_hw(img_size) -> Tuple[float, float]:
    if isinstance(img_size, (tuple, list)):
        if len(img_size) != 2:
            raise ValueError(f"img_size tuple must have 2 elements, got {img_size!r}")
        return float(img_size[0]), float(img_size[1])
    s = float(img_size)
    return s, s


def _sigmoid_focal_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    alpha: float = 0.25,
    gamma: float = 2.0,
) -> torch.Tensor:
    ce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    p = torch.sigmoid(logits)
    p_t = p * target + (1.0 - p) * (1.0 - target)
    alpha_t = alpha * target + (1.0 - alpha) * (1.0 - target)
    return alpha_t * (1.0 - p_t).pow(gamma) * ce


@torch.no_grad()
def _egss_assign(
    boxes: torch.Tensor,
    labels: torch.Tensor,
    height: int,
    width: int,
    img_hw: Tuple[float, float],
    num_classes: int,
    stride: int,
    r_min: float,
    r_max: float,
    device: torch.device,
):
    """Rotated-ellipse + size-filtered positive assignment for one image.

    Returns per-cell tensors: positive mask, class id, 4D target box
    (normalized cx,cy,w,h), and the per-cell positive count stats.
    """
    n = height * width
    y = (torch.arange(height, dtype=torch.float32, device=device) + 0.5) / float(
        height
    )
    x = (torch.arange(width, dtype=torch.float32, device=device) + 0.5) / float(
        width
    )
    gy, gx = torch.meshgrid(y, x, indexing="ij")
    px = gx.reshape(-1)
    py = gy.reshape(-1)

    best_area = torch.full((n,), float("inf"), dtype=torch.float32, device=device)
    assigned_cls = torch.full((n,), -1, dtype=torch.long, device=device)
    assigned_reg = torch.zeros((n, 4), dtype=torch.float32, device=device)

    img_h, img_w = img_hw
    n_boxes = int(boxes.shape[0])
    for j in range(n_boxes):
        cx, cy, w, h, theta = boxes[j].to(device=device, dtype=torch.float32)
        if w <= 0 or h <= 0:
            continue
        cls_id = int(labels[j].item())
        if cls_id < 0 or cls_id >= num_classes:
            continue

        # Paper Eq.4 size filter, in input-pixel units and P3 stride.
        w_px = float(w.item()) * img_w
        h_px = float(h.item()) * img_h
        r = math.sqrt(max(w_px * h_px, 0.0)) / float(stride)
        if r < r_min or r > r_max:
            continue

        dx = px - cx
        dy = py - cy
        c = torch.cos(theta)
        s = torch.sin(theta)
        # Rotate into the GT box frame (u along w, v along h).
        u = c * dx + s * dy
        v = -s * dx + c * dy
        ellipse = (u / (w * 0.5)).square() + (v / (h * 0.5)).square()
        candidate = ellipse <= 1.0 + 1e-6

        area = w * h
        better = candidate & (area < best_area)
        if better.any():
            best_area = torch.where(better, area, best_area)
            assigned_cls[better] = cls_id
            assigned_reg[better] = torch.stack([cx, cy, w, h])

    positive = assigned_cls >= 0
    return positive, assigned_cls, assigned_reg


def compute_egss_loss(
    egss_cls: torch.Tensor,
    egss_reg: torch.Tensor,
    targets: List[Dict[str, torch.Tensor]],
    img_size=1024,
    num_classes: Optional[int] = None,
    stride: int = 8,
    r_min: float = 0.0,
    r_max: float = 8.0,
    cls_weight: float = 1.0,
    reg_weight: float = 0.10,
    cls_alpha: float = 0.25,
    cls_gamma: float = 2.0,
) -> Dict[str, torch.Tensor]:
    """Compute the EGSS auxiliary loss.

    ``egss_cls``: [B, num_classes, H, W] logits on P3' (stride 8 by default).
    ``egss_reg``: [B, 4, H, W] normalized ``(cx, cy, w, h)`` prediction.
    ``targets``: list of target dicts with normalized ``boxes`` (cx,cy,w,h,theta)
        where theta is physical radians in [0, pi), and ``labels``.
    Returns a dict including ``loss_egss`` and its two diagnostic components.
    """
    if egss_cls.ndim != 4 or egss_reg.ndim != 4:
        raise ValueError(
            "EGSS expects 4D cls/reg tensors, got "
            f"{tuple(egss_cls.shape)} and {tuple(egss_reg.shape)}"
        )
    b, c, h, w = egss_cls.shape
    if egss_reg.shape != (b, 4, h, w):
        raise ValueError(
            f"EGSS reg shape {tuple(egss_reg.shape)} != {(b, 4, h, w)}"
        )
    if num_classes is None:
        num_classes = c
    if c != num_classes:
        raise ValueError(f"EGSS cls channels {c} != num_classes {num_classes}")

    device = egss_reg.device
    cls_flat = egss_cls.float().reshape(b, c, h * w)
    reg_flat = egss_reg.float().reshape(b, 4, h * w)
    target_cls = torch.zeros((b, c, h * w), dtype=torch.float32, device=device)
    target_reg = torch.zeros((b, 4, h * w), dtype=torch.float32, device=device)
    positive_mask = torch.zeros((b, h * w), dtype=torch.bool, device=device)

    img_hw = _img_hw(img_size)
    for bi in range(b):
        if targets is None or bi >= len(targets) or targets[bi] is None:
            continue
        tb = targets[bi].get("boxes")
        if tb is None or tb.numel() == 0:
            continue
        tb = tb.to(device=device, dtype=torch.float32).reshape(-1, 5)
        labels = targets[bi].get("labels")
        if labels is None:
            labels = torch.zeros((tb.shape[0],), dtype=torch.long, device=device)
        else:
            labels = labels.to(device=device, dtype=torch.long).reshape(-1)

        positive, assigned_cls, assigned_reg = _egss_assign(
            tb,
            labels,
            h,
            w,
            img_hw,
            num_classes,
            stride,
            r_min,
            r_max,
            device,
        )
        if positive.any():
            idx = torch.nonzero(positive, as_tuple=False).reshape(-1)
            target_cls[bi, assigned_cls[positive], idx] = 1.0
            target_reg[bi, :, idx] = assigned_reg[positive].transpose(0, 1)
            positive_mask[bi] = positive

    normalizer = positive_mask.sum().to(dtype=torch.float32).clamp_min(1.0)
    focal = _sigmoid_focal_loss(
        cls_flat, target_cls, alpha=cls_alpha, gamma=cls_gamma
    )
    loss_cls = focal.sum() / normalizer
    if positive_mask.any():
        pred_pos = reg_flat.permute(0, 2, 1)[positive_mask]  # [Npos,4]
        tgt_pos = target_reg.permute(0, 2, 1)[positive_mask]
        loss_reg = F.l1_loss(pred_pos, tgt_pos, reduction="sum") / normalizer
    else:
        # Keep a differentiable zero so criterion/loss bookkeeping is uniform.
        loss_reg = reg_flat.sum() * 0.0
    loss = cls_weight * loss_cls + reg_weight * loss_reg
    return {
        "loss_egss": loss,
        "loss_egss_cls": loss_cls,
        "loss_egss_reg": loss_reg,
        "positive_mask": positive_mask,
    }


@register()
class ReDHF(nn.Module):
    """Container that wires CSDF + optional EGSSHead into DEIMv2-OBB.

    Forward inputs:
        c1: raw STA backbone feature at 1/4 (usually 64ch)
        feats: [P3, P4, P5] from the unchanged 3-level HybridEncoder

    Returns a dict:
        query_feats: [P3', P4, P5]  (3-level query selection path)
        mem_feats:   [P_hi, P3', P4, P5] (4-level decoder memory path)
        egss_cls/egss_reg: only present in training when EGSS is enabled
        p3_prime, p_hi: exposed for tests/debugging (not returned by DEIM)
    """

    __share__ = ["num_classes"]

    def __init__(
        self,
        hidden_dim: int = 192,
        c1_channels: int = 64,
        num_heads: int = 8,
        num_points: int = 8,
        p1_expansion: float = 1.0,
        p1_depth_mult: float = 1.0,
        residual: bool = True,
        act: str = "silu",
        egss_enabled: bool = True,
        fsqi_enabled: bool = True,
        egss_num_convs: int = 2,
        egss_cls_prior_prob: float = 0.01,
        num_classes: int = 16,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.egss_enabled = bool(egss_enabled)
        self.fsqi_enabled = bool(fsqi_enabled)
        self.csdf = CSDF(
            hidden_dim=hidden_dim,
            c1_channels=c1_channels,
            num_heads=num_heads,
            num_points=num_points,
            p1_expansion=p1_expansion,
            p1_depth_mult=p1_depth_mult,
            residual=residual,
            act=act,
        )
        self.egss: Optional[EGSSHead] = (
            EGSSHead(
                hidden_dim=hidden_dim,
                num_classes=num_classes,
                num_convs=egss_num_convs,
                act=act,
                cls_prior_prob=egss_cls_prior_prob,
            )
            if self.egss_enabled
            else None
        )

    def forward(self, c1: torch.Tensor, feats: List[torch.Tensor]):
        if len(feats) != 3:
            raise ValueError(
                f"ReDHF expects 3 encoder outputs [P3,P4,P5], got {len(feats)}"
            )
        p3, p4, p5 = feats
        csdf_out = self.csdf(c1, p3)
        p_hi = csdf_out["p_hi"]
        p3_prime = csdf_out["p3_prime"]
        result = {
            "p_hi": p_hi,
            "p3_prime": p3_prime,
            "query_feats": [p3_prime, p4, p5],
            "mem_feats": [p_hi, p3_prime, p4, p5] if self.fsqi_enabled else None,
        }
        if self.training and self.egss is not None:
            egss = self.egss(p3_prime)
            result["egss_cls"] = egss["cls_logits"]
            result["egss_reg"] = egss["reg"]
        return result
