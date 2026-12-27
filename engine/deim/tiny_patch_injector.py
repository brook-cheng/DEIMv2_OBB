"""TASI: Target-Aware Sparse Injection for DEIMv2-OBB.

Revive-DETR (BMVC 2026) retrieves local high-resolution patches from the
shallow P3 feature map for tiny queries and translates them into residuals
added only to those query embeddings; the translation head is zero-initialized
so the adapter starts as an exact identity.

Adaptation for the DEIM OBB decoder: sample a local ``patch_kernel x
patch_kernel`` grid around each query's initial reference box from encoder
level ``level`` (0 = P3; oriented by the physical angle for 5-D OBB boxes,
axis-aligned for 4-D HBB).  Only rows flagged ``tiny_mask`` are modified; no
reference-box/angle residual is predicted.  Geometry is computed under
``torch.no_grad`` from detached reference logits, while ``grid_sample`` stays
differentiable w.r.t. the feature map (callers may detach ``memory``).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .obb_angle_contract import shifted_norm_to_physical_rad

__all__ = ["TinyPatchInjector"]

_ACTIVATIONS = {"silu": nn.SiLU, "relu": nn.ReLU, "gelu": nn.GELU}


def _build_activation(act: str) -> nn.Module:
    """Return a non-in-place activation module for silu / relu / gelu."""
    key = act.lower() if isinstance(act, str) else None
    if key not in _ACTIVATIONS:
        raise ValueError(
            f"unsupported activation {act!r}; expected one of {sorted(_ACTIVATIONS)}"
        )
    return _ACTIVATIONS[key]()


@register()
class TinyPatchInjector(nn.Module):
    """Zero-initialized target-aware sparse patch injection (TASI).

    Args:
        hidden_dim: query/feature channel count C.
        num_levels: number of flattened memory levels (matches ``spatial_shapes``).
        level: shallow level to sample from; negative values index from the end.
        patch_kernel: side length of the local sampling grid (3 -> 3x3).
        act: hidden activation: ``silu``, ``relu`` or ``gelu``.
        min_half: lower bound for normalized half box sizes; None uses
            ``0.5 / max(H_level, W_level)`` so tiny boxes never collapse.
        zero_init: zero-initialize the final linear layer (weight and bias).
    """

    def __init__(self, hidden_dim: int = 192, num_levels: int = 3, level: int = 0,
                 patch_kernel: int = 3, act: str = "silu",
                 min_half: Optional[float] = None, zero_init: bool = True):
        super().__init__()
        hidden_dim, num_levels, level, patch_kernel = (
            int(hidden_dim), int(num_levels), int(level), int(patch_kernel)
        )
        if hidden_dim < 1 or num_levels < 1 or patch_kernel < 1:
            raise ValueError(
                "hidden_dim/num_levels/patch_kernel must be >= 1, got "
                f"{(hidden_dim, num_levels, patch_kernel)}"
            )
        if not -num_levels <= level < num_levels:
            raise ValueError(f"level {level} out of range for num_levels={num_levels}")
        if level < 0:
            level += num_levels
        if min_half is not None:
            min_half = float(min_half)
            if not math.isfinite(min_half) or min_half <= 0.0:
                raise ValueError(
                    f"min_half must be a positive finite number, got {min_half}"
                )

        self.hidden_dim, self.num_levels, self.level = hidden_dim, num_levels, level
        self.patch_kernel, self.act, self.min_half = patch_kernel, act, min_half
        # Translation head: shallow patch -> deep-query residual.
        self.fc1 = nn.Linear(hidden_dim, hidden_dim)
        self.act_fn = _build_activation(act)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        if zero_init:
            nn.init.zeros_(self.fc2.weight)
            nn.init.zeros_(self.fc2.bias)

    def _select_level(self, memory: torch.Tensor,
                      spatial_shapes: Sequence[Sequence[int]]
                      ) -> Tuple[torch.Tensor, int, int]:
        """Validate memory/shapes and reshape ``self.level`` to [B,C,H,W]."""
        if memory.ndim != 3:
            raise ValueError(f"memory must be [B,L,C], got {tuple(memory.shape)}")
        b, length, c = memory.shape
        if c != self.hidden_dim:
            raise ValueError(f"memory channels {c} != hidden_dim {self.hidden_dim}")
        if spatial_shapes is None or len(spatial_shapes) != self.num_levels:
            raise ValueError(
                f"expected {self.num_levels} spatial shapes, got {spatial_shapes}"
            )
        offset, target = 0, None
        for idx, shape in enumerate(spatial_shapes):
            if len(shape) != 2:
                raise ValueError(f"spatial_shapes[{idx}] must be (H, W), got {shape!r}")
            h, w = int(shape[0]), int(shape[1])
            if h <= 0 or w <= 0:
                raise ValueError(f"spatial_shapes[{idx}] must be positive, got {(h, w)}")
            if idx == self.level:
                target = (offset, h, w)
            offset += h * w
        if offset != length:
            raise ValueError(
                f"spatial_shapes cover {offset} tokens, memory has {length}"
            )
        if target is None:  # level was validated in __init__; defensive only
            raise ValueError(f"level {self.level} not available")
        start, h, w = target
        n = h * w
        fmap = memory[:, start : start + n, :].transpose(1, 2).reshape(b, c, h, w)
        return fmap, h, w

    def _sample_local_patch(self, ref_unact: torch.Tensor, fmap: torch.Tensor,
                            h_l: int, w_l: int) -> torch.Tensor:
        """Sample an oriented local k x k grid around each box -> [B,Q,C]."""
        b, q, _ = ref_unact.shape
        c, k = fmap.shape[1], self.patch_kernel
        k2 = k * k
        # float64 geometry for float64 boxes, float32 otherwise (stable for fp16).
        geom_dtype = torch.float64 if ref_unact.dtype == torch.float64 else torch.float32

        # Geometry is not differentiated through; sampling still flows into fmap.
        with torch.no_grad():
            ref = ref_unact.detach().to(device=fmap.device, dtype=geom_dtype)
            cx, cy, w, h = torch.sigmoid(ref[..., :4]).unbind(-1)
            if ref.shape[-1] >= 5:
                theta_phys = shifted_norm_to_physical_rad(torch.sigmoid(ref[..., 4]))
                cos_t, sin_t = torch.cos(theta_phys), torch.sin(theta_phys)
            else:
                cos_t, sin_t = torch.ones_like(cx), torch.zeros_like(cx)

            if self.min_half is not None:
                min_half = self.min_half
            else:
                min_half = 0.5 / float(max(h_l, w_l))
            rx = (w * 0.5).clamp_min(min_half)
            ry = (h * 0.5).clamp_min(min_half)

            offs = torch.arange(k, device=ref.device, dtype=geom_dtype) - 0.5 * (k - 1)
            offs_y, offs_x = torch.meshgrid(offs, offs, indexing="ij")
            ox = offs_x.reshape(1, 1, k2) * rx.unsqueeze(-1)
            oy = offs_y.reshape(1, 1, k2) * ry.unsqueeze(-1)
            # Rotate the local lattice into the reference-box frame (QRefiner's R).
            px = cx.unsqueeze(-1) + cos_t.unsqueeze(-1) * ox - sin_t.unsqueeze(-1) * oy
            py = cy.unsqueeze(-1) + sin_t.unsqueeze(-1) * ox + cos_t.unsqueeze(-1) * oy
            sample_xy = torch.stack([px, py], dim=-1).reshape(b, q * k2, 1, 2)
            grid = (sample_xy * 2.0 - 1.0).to(dtype=fmap.dtype)

        sampled = F.grid_sample(
            fmap, grid, mode="bilinear", padding_mode="border", align_corners=False
        )  # [B,C,Q*k2,1]
        sampled = sampled.squeeze(-1).reshape(b, c, q, k2).mean(dim=-1)  # [B,C,Q]
        return sampled.transpose(1, 2).contiguous()  # [B,Q,C]

    def forward(self, content: torch.Tensor, ref_unact: torch.Tensor,
                memory: torch.Tensor, spatial_shapes: Sequence[Sequence[int]],
                tiny_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Inject local shallow-feature residuals into selected query rows.

        Args:
            content: [B,Q,C] query embeddings.
            ref_unact: [B,Q,4] (HBB) or [B,Q,5] (OBB) unactivated reference
                box logits: first 4 sigmoid -> cx,cy,w,h; dim 4 is the
                shifted-normalized angle logit (QRefiner/decoder convention).
            memory: [B,L,C] flattened multi-level encoder memory.
            spatial_shapes: per-level (H,W); sum(H*W) must equal L.
            tiny_mask: optional bool [B,Q]; True rows get the residual and
                non-tiny rows are left unchanged. None applies to all rows.

        Returns:
            [B,Q,C] enhanced content (equals content exactly at zero init).
        """
        if not torch.is_tensor(content) or content.ndim != 3:
            raise ValueError(f"content must be [B,Q,C], got {getattr(content, 'shape', None)}")
        b, q, c = content.shape
        if c != self.hidden_dim:
            raise ValueError(f"content channels {c} != hidden_dim {self.hidden_dim}")
        if b < 1 or q < 1:
            raise ValueError(f"content must have B>=1 and Q>=1, got {(b, q)}")
        if not torch.is_tensor(ref_unact) or ref_unact.ndim != 3:
            raise ValueError(f"ref_unact must be [B,Q,4|5], got {getattr(ref_unact, 'shape', None)}")
        if ref_unact.shape[:2] != (b, q):
            raise ValueError(
                f"ref_unact batch/query mismatch: {tuple(ref_unact.shape[:2])} vs {(b, q)}"
            )
        if ref_unact.shape[-1] not in (4, 5):
            raise ValueError(f"ref_unact last dim must be 4 or 5, got {ref_unact.shape[-1]}")
        if not content.is_floating_point() or not ref_unact.is_floating_point():
            raise ValueError("content and ref_unact must be floating point tensors")

        fmap, h_l, w_l = self._select_level(memory, spatial_shapes)
        sampled = self._sample_local_patch(ref_unact, fmap, h_l, w_l)
        delta = self.fc2(self.act_fn(self.fc1(sampled)))
        if tiny_mask is None:
            return content + delta

        if not torch.is_tensor(tiny_mask):
            raise TypeError("tiny_mask must be a bool tensor [B,Q] or None")
        if tuple(tiny_mask.shape) != (b, q):
            raise ValueError(f"tiny_mask must be [B,Q]={(b, q)}, got {tuple(tiny_mask.shape)}")
        mask = tiny_mask.to(device=content.device, dtype=content.dtype)
        return content + delta * mask.unsqueeze(-1)
