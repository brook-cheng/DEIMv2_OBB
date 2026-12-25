"""Direction-3 query-context refiner for DEIMv2-OBB.

Diagnostics show that the first failure of the DEIMv2-OBB decoder is at the
encoder query-selection / initial reference-box stage (enc_bbox_head IoU<0.5
rate 34.3% overall, 77.5% for <8px objects).  Later decoder layers only refine
these initial queries.

This module is an optional, zero-initialized residual adapter that works
*after* top-k query selection and *before* the decoder layers:

1. For each selected query, sample a small oriented 3x3 local grid around its
   initial reference box from all query-level encoder maps (P3/P4/P5).
2. Project the multi-level local context and fuse it into the query content.
3. Predict a small residual on the initial reference box's (cx,cy,w,h)
   unactivated logits; the angle dimension is left unchanged.

The last projections are zero-initialized, so at initialization the refiner
is an exact identity: decoder inputs equal the baseline query content and
reference boxes.  Encoder query-selection gradients are intentionally
isolated by the caller (content/ref/memory are detached before this module).

The module does not add query slots, levels, decoder layers, or anchors.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .obb_angle_contract import shifted_norm_to_physical_rad
from .utils import get_activation

__all__ = ["QueryContextRefiner"]


@register()
class QueryContextRefiner(nn.Module):
    """Box-aware local-context and reference-box residual refiner."""

    def __init__(
        self,
        hidden_dim: int = 192,
        num_levels: int = 3,
        act: str = "silu",
    ):
        super().__init__()
        if num_levels < 1:
            raise ValueError("num_levels must be >= 1")
        self.hidden_dim = int(hidden_dim)
        self.num_levels = int(num_levels)
        self.act = act

        # Local multi-level context -> query channel space.
        self.ctx_proj = nn.Linear(self.hidden_dim * self.num_levels, self.hidden_dim)

        # Query content residual branch.
        self.q_input_norm = nn.LayerNorm(self.hidden_dim * 2)
        self.q_fc1 = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        self.q_act = get_activation(act)
        self.q_fc2 = nn.Linear(self.hidden_dim, self.hidden_dim)

        # Reference-box residual branch: only (cx,cy,w,h) logits; theta kept.
        self.box_fc1 = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.box_act = get_activation(act)
        self.box_fc2 = nn.Linear(self.hidden_dim, 4)

        # Zero-init final layers: initial refiner is exact identity.
        nn.init.zeros_(self.q_fc2.weight)
        nn.init.zeros_(self.q_fc2.bias)
        nn.init.zeros_(self.box_fc2.weight)
        nn.init.zeros_(self.box_fc2.bias)

    def _split_memory(
        self,
        memory: torch.Tensor,
        spatial_shapes: Sequence[Sequence[int]],
    ) -> List[torch.Tensor]:
        if len(spatial_shapes) != self.num_levels:
            raise ValueError(
                f"expected {self.num_levels} spatial shapes, got {len(spatial_shapes)}"
            )
        b, length, c = memory.shape
        if c != self.hidden_dim:
            raise ValueError(
                f"memory channels {c} != hidden_dim {self.hidden_dim}"
            )
        maps = []
        offset = 0
        for h, w in spatial_shapes:
            n = int(h) * int(w)
            if offset + n > length:
                raise ValueError("spatial_shapes exceed flattened memory length")
            maps.append(
                memory[:, offset : offset + n, :]
                .transpose(1, 2)
                .reshape(b, c, int(h), int(w))
            )
            offset += n
        if offset != length:
            raise ValueError(
                f"spatial_shapes cover {offset} tokens, memory has {length}"
            )
        return maps

    def _sample_context(
        self,
        ref_unact: torch.Tensor,
        maps: List[torch.Tensor],
        spatial_shapes: Sequence[Sequence[int]],
    ) -> torch.Tensor:
        """Sample oriented 3x3 grids around reference boxes from every level.

        ref_unact: [B,Q,D] unactivated reference boxes, D=4 (hbb) or 5 (obb);
        first four dims are cx,cy,w,h normalized logits; for obb dim4 is the
        shifted-normalized angle logit (the same convention as the decoder).
        Returns context [B,Q,num_levels*hidden_dim] (pre-projection).
        """
        if ref_unact.ndim != 3 or ref_unact.shape[-1] < 4:
            raise ValueError(
                f"ref_unact must be [B,Q,>=4], got {tuple(ref_unact.shape)}"
            )
        b, q, _ = ref_unact.shape
        c = self.hidden_dim

        # Geometry (and its residuals) are not differentiated through the
        # sampling lattice itself; the refiner learns via feature/MLP weights.
        with torch.no_grad():
            box = torch.sigmoid(ref_unact[..., :4].detach())
            cx, cy, w, h = box.unbind(-1)
            if ref_unact.shape[-1] >= 5:
                theta_norm = torch.sigmoid(ref_unact[..., 4:5].detach())
                theta_phys = shifted_norm_to_physical_rad(theta_norm.squeeze(-1))
                cos_t = torch.cos(theta_phys)
                sin_t = torch.sin(theta_phys)
            else:
                cos_t = torch.ones_like(cx)
                sin_t = torch.zeros_like(cx)

            # 3x3 local lattice oriented along the predicted box axes.
            h0, w0 = spatial_shapes[0]
            # half of one finest-level grid cell: P3 -> 0.5/128 = 0.00390625
            min_half = 0.5 / float(max(int(h0), int(w0)))
            rx = (w * 0.5).clamp_min(min_half)
            ry = (h * 0.5).clamp_min(min_half)
            offs_y, offs_x = torch.meshgrid(
                torch.tensor([-1.0, 0.0, 1.0], device=ref_unact.device),
                torch.tensor([-1.0, 0.0, 1.0], device=ref_unact.device),
                indexing="ij",
            )
            ox = offs_x.reshape(1, 1, 9) * rx.unsqueeze(-1)
            oy = offs_y.reshape(1, 1, 9) * ry.unsqueeze(-1)
            # Rotate local lattice into the reference box frame.
            px = cx.unsqueeze(-1) + cos_t.unsqueeze(-1) * ox - sin_t.unsqueeze(-1) * oy
            py = cy.unsqueeze(-1) + sin_t.unsqueeze(-1) * ox + cos_t.unsqueeze(-1) * oy
            sample_xy = torch.stack([px, py], dim=-1).reshape(b, q * 9, 1, 2)
            sample_grid = sample_xy * 2.0 - 1.0

        features = []
        for level, (h_l, w_l) in enumerate(spatial_shapes):
            fmap = maps[level]  # [B,C,H,W]
            sampled = F.grid_sample(
                fmap,
                sample_grid.to(dtype=fmap.dtype),
                mode="bilinear",
                padding_mode="border",
                align_corners=False,
            )  # [B,C,Q*9,1]
            sampled = sampled.squeeze(-1).reshape(b, c, q, 9).mean(dim=-1)
            features.append(sampled)
        return torch.cat(features, dim=1).transpose(1, 2)  # [B,Q,K*C]

    def forward(
        self,
        query_content: torch.Tensor,
        ref_unact: torch.Tensor,
        memory: torch.Tensor,
        spatial_shapes: Sequence[Sequence[int]],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Refine initial query content and reference-box logits.

        Args:
            query_content: [B,Q,C] baseline top-k query content (detached by caller).
            ref_unact: [B,Q,4 or 5] baseline initial reference-box logits.
            memory: [B,L,C] masked/projected encoder memory for query levels;
                usually 3-level P3/P4/P5. Passed detached by caller.
            spatial_shapes: per-level (H,W) of ``memory``.
        Returns:
            refined_query_content [B,Q,C], refined_ref_unact [B,Q,4 or 5].
        """
        if query_content.ndim != 3 or query_content.shape[-1] != self.hidden_dim:
            raise ValueError(
                f"query_content must be [B,Q,{self.hidden_dim}], got {tuple(query_content.shape)}"
            )
        if query_content.shape[:2] != ref_unact.shape[:2]:
            raise ValueError(
                f"query_content/ref_unact batch or query mismatch: "
                f"{tuple(query_content.shape[:2])} vs {tuple(ref_unact.shape[:2])}"
            )
        maps = self._split_memory(memory, spatial_shapes)
        ctx = self._sample_context(ref_unact, maps, spatial_shapes)  # [B,Q,K*C]
        ctx = self.ctx_proj(ctx)

        q_mlp_in = self.q_input_norm(torch.cat([query_content, ctx], dim=-1))
        q_hidden = self.q_act(self.q_fc1(q_mlp_in))
        delta_content = self.q_fc2(q_hidden)
        refined_content = query_content + delta_content

        box_hidden = self.box_act(self.box_fc1(refined_content))
        delta_box = self.box_fc2(box_hidden)  # [B,Q,4]
        refined_ref = ref_unact.clone()
        refined_ref[..., :4] = ref_unact[..., :4] + delta_box
        return refined_content, refined_ref
