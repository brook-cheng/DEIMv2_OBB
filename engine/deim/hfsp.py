"""HS-FPN-inspired High-Frequency & Spatial Perception multi-scale adapter.

Paper: "HS-FPN: High Frequency and Spatial Perception FPN for Tiny Object
Detection" (AAAI 2025, Shi et al., arXiv:2412.10116).  This module is a
plug-in *post-encoder* adapter, not a replacement FPN: it consumes and
returns the same list of per-level feature maps ``[P3, P4, P5]`` (each
``[B, hidden_dim, H, W]``) with identical shapes, order and dtype.

For each level the adapter adds three zero-initialized residual branches:

* HFP -- High-Frequency Perception (paper Sec. 3.1).  A parameter-free
  high-pass residual ``high = x - avgpool(x)`` (odd kernel, replicate
  padding) drives (i) a channel mask produced from GAP + GMP of ``|high|``
  through a shared 1x1 bottleneck (paper CP) and (ii) a spatial mask from a
  1x1 conv on ``|high|`` (paper SP).  As in the paper, the channel-path
  and spatial-path responses are summed to modulate the input; a
  depthwise 3x3 conv followed by a pointwise bottleneck then produces the
  residual feature.
* SDP -- Spatial Dependency Perception (paper Sec. 3.2, lightweight
  variant).  Instead of the paper's pixel-level cross attention between a
  level and its upsampled coarser neighbour, this is a per-level bottleneck
  spatial-context gate: a dilated depthwise 3x3 conv for local context plus
  directional strip pooling (row/column averages mixed by 1x3 / 3x1
  depthwise convs) for long-range dependencies.  The sigmoid gate modulates
  the reduced features.
* Top-down semantic fusion (optional, ``use_fusion``).  A small FPN-like
  chain runs from the deepest level to the shallowest: 1x1 lateral
  projection -> bilinear upsample (``align_corners=False``) to the target
  ``(H, W)`` -> depthwise 3x3 smoothing -> zero-init 1x1 projection into
  the target level.  The deepest level gets no fusion residual.  The chain
  is built and evaluated in a reduced-width space (``hidden_dim //
  reduction``).

Every branch ends in a plain ``Conv2d`` whose weight *and* bias are zeroed
when ``zero_init=True``, so the branch residual is exactly zero at
initialization and the adapter is the exact identity (values and shapes).
Gradients w.r.t. those final conv weights/biases are non-zero at init
(ordinary convs, not the branch input multiplied by a zero scalar); earlier
layers become trainable once the final projections move away from zero.
With ``zero_init=False`` all projections keep standard init and the output
is non-identity from the start.  The module uses a standard
``nn.Conv2d``-only parameter set: no BatchNorm, no custom kernels, no
external dependencies, and no change to any existing model by default.

Parameter budget (``hidden_dim=192, num_levels=3, reduction=4``):
HFP 3 x 39,457 + SDP 3 x 19,536 + fusion 38,304 = 215,283 (~0.215M).
``use_sdp=False`` removes 58,608 and ``use_fusion=False`` removes 38,304.
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .utils import get_activation

__all__ = [
    "HFSPAdapter",
    "HighFrequencyPerception",
    "SpatialDependencyPerception",
    "TopDownSemanticFusion",
]

_ALLOWED_ACTS = ("silu", "swish", "relu", "gelu", "leaky_relu", "hardsigmoid")


def _check_act(act: str) -> str:
    """Validate an activation name accepted by ``get_activation``."""
    if not isinstance(act, str) or act.lower() not in _ALLOWED_ACTS:
        raise ValueError(f"act must be one of {_ALLOWED_ACTS}, got {act!r}")
    return act.lower()


def _check_odd_kernel(kernel_size: int) -> int:
    """Validate that the high-pass box filter is odd and at least 3x3."""
    if (
        isinstance(kernel_size, bool)
        or not isinstance(kernel_size, int)
        or kernel_size < 3
        or kernel_size % 2 == 0
    ):
        raise ValueError(
            f"kernel_size must be an odd integer >= 3, got {kernel_size!r}"
        )
    return kernel_size


def _check_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return value


def _avg_lowpass(x: torch.Tensor, kernel_size: int) -> torch.Tensor:
    """Parameter-free odd-window box low-pass with replicate padding.

    Replicate padding keeps the boundary unbiased (a constant feature gives a
    constant low-pass response, hence zero high-frequency residual) and works
    for any spatial size, including H or W equal to 1.
    """
    pad = kernel_size // 2
    if pad == 0:
        return x
    padded = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    return F.avg_pool2d(padded, kernel_size=kernel_size, stride=1)


class HighFrequencyPerception(nn.Module):
    """Per-level HFP branch (paper Sec. 3.1) returning a residual.

    ``forward(x)`` returns the residual ``delta`` of shape ``[B, C, H, W]``;
    the caller adds it to ``x``.  With the default zero-initialized
    ``out_proj`` the residual is exactly zero.
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        reduction: int = 4,
        act: str = "silu",
    ):
        super().__init__()
        self.channels = _check_positive_int(channels, "channels")
        self.kernel_size = _check_odd_kernel(kernel_size)
        _check_positive_int(reduction, "reduction")
        act = _check_act(act)
        mid = max(self.channels // reduction, 1)

        # Channel path (CP): shared 1x1 bottleneck MLP on GAP / GMP descriptors
        # of the high-frequency response magnitude.
        self.channel_fc1 = nn.Conv2d(self.channels, mid, kernel_size=1, bias=True)
        self.channel_fc2 = nn.Conv2d(mid, self.channels, kernel_size=1, bias=True)
        # Spatial path (SP): 1x1 conv over channels of |high| -> spatial mask.
        self.spatial_conv = nn.Conv2d(self.channels, 1, kernel_size=1, bias=True)
        # Residual feature transform: depthwise 3x3 aggregation + pointwise bottleneck.
        self.dwconv = nn.Conv2d(
            self.channels,
            self.channels,
            kernel_size=3,
            padding=1,
            groups=self.channels,
            bias=True,
        )
        self.pwconv = nn.Conv2d(self.channels, mid, kernel_size=1, bias=True)
        self.act = get_activation(act)
        # Final residual projection (zero-init at adapter level => identity at init).
        self.out_proj = nn.Conv2d(mid, self.channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        high = (x - _avg_lowpass(x, self.kernel_size)).abs()  # [B, C, H, W]

        # Channel mask: shared MLP on GAP + GMP of the high-frequency response.
        gap = high.mean(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]
        gmp = high.amax(dim=(2, 3), keepdim=True)  # [B, C, 1, 1]
        channel_logits = self.channel_fc2(self.act(self.channel_fc1(gap))) + (
            self.channel_fc2(self.act(self.channel_fc1(gmp)))
        )
        channel_mask = torch.sigmoid(channel_logits)

        # Spatial mask: aggregate channel-wise high-frequency energy.
        spatial_mask = torch.sigmoid(self.spatial_conv(high))  # [B, 1, H, W]

        # Paper HFP adds the responses of the channel and spatial paths.
        enriched = x * (channel_mask + spatial_mask)

        y = self.dwconv(enriched)
        y = self.act(self.pwconv(y))
        return self.out_proj(y)


class SpatialDependencyPerception(nn.Module):
    """Per-level lightweight spatial-context branch (SDP-inspired), residual.

    ``forward(x)`` returns the residual ``delta`` of shape ``[B, C, H, W]``;
    the caller adds it to ``x``.  With the default zero-initialized
    ``out_proj`` the residual is exactly zero.
    """

    def __init__(
        self,
        channels: int,
        reduction: int = 4,
        act: str = "silu",
    ):
        super().__init__()
        self.channels = _check_positive_int(channels, "channels")
        _check_positive_int(reduction, "reduction")
        act = _check_act(act)
        mid = max(self.channels // reduction, 1)

        self.reduce = nn.Conv2d(self.channels, mid, kernel_size=1, bias=True)
        self.act = get_activation(act)
        # Dilated depthwise conv: local context with a 5x5 effective footprint.
        self.dwconv = nn.Conv2d(
            mid,
            mid,
            kernel_size=3,
            padding=2,
            dilation=2,
            groups=mid,
            bias=True,
        )
        # Directional strip pooling: row vector mixed along W, column vector along H.
        self.strip_w = nn.Conv2d(
            mid, mid, kernel_size=(1, 3), padding=(0, 1), groups=mid, bias=True
        )
        self.strip_h = nn.Conv2d(
            mid, mid, kernel_size=(3, 1), padding=(1, 0), groups=mid, bias=True
        )
        # Final residual projection (zero-init at adapter level => identity at init).
        self.out_proj = nn.Conv2d(mid, self.channels, kernel_size=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.act(self.reduce(x))  # [B, mid, H, W]

        local = self.dwconv(z)  # [B, mid, H, W]
        pooled_w = z.mean(dim=2, keepdim=True)  # [B, mid, 1, W]
        pooled_h = z.mean(dim=3, keepdim=True)  # [B, mid, H, 1]
        context = self.strip_w(pooled_w) + self.strip_h(pooled_h)  # [B, mid, H, W]

        gate = torch.sigmoid(local + context)
        return self.out_proj(z * gate)


class TopDownSemanticFusion(nn.Module):
    """FPN-style top-down semantic complement P5->P4->P3 (residual deltas).

    The top-down chain runs in a reduced-width space.  ``forward(feats)``
    returns a list with one residual delta per level; the deepest level's
    entry is ``None`` because no deeper semantics exist for it.  With the
    default zero-initialized ``out_projs`` all deltas are exactly zero.
    """

    def __init__(
        self,
        hidden_dim: int = 192,
        num_levels: int = 3,
        reduction: int = 4,
        act: str = "silu",
    ):
        super().__init__()
        self.hidden_dim = _check_positive_int(hidden_dim, "hidden_dim")
        self.num_levels = _check_positive_int(num_levels, "num_levels")
        if self.num_levels < 2:
            raise ValueError("TopDownSemanticFusion requires num_levels >= 2")
        _check_positive_int(reduction, "reduction")
        act = _check_act(act)
        mid = max(self.hidden_dim // reduction, 1)

        # 1x1 lateral projection of each source level above the shallowest:
        # index i holds the projection of level i + 1 (levels 1 .. K-1).
        self.lateral = nn.ModuleList(
            [
                nn.Conv2d(self.hidden_dim, mid, kernel_size=1, bias=True)
                for _ in range(self.num_levels - 1)
            ]
        )
        # Depthwise 3x3 smoothing of each upsampled top-down message.
        self.smooth = nn.ModuleList(
            [
                nn.Conv2d(mid, mid, kernel_size=3, padding=1, groups=mid, bias=True)
                for _ in range(self.num_levels - 1)
            ]
        )
        self.act = get_activation(act)
        # Fusion output projections: index i -> target level i (0 .. K-2).
        self.out_projs = nn.ModuleList(
            [
                nn.Conv2d(mid, self.hidden_dim, kernel_size=1, bias=True)
                for _ in range(self.num_levels - 1)
            ]
        )

    def forward(self, feats: List[torch.Tensor]) -> List[Optional[torch.Tensor]]:
        if len(feats) != self.num_levels:
            raise ValueError(
                f"TopDownSemanticFusion expects {self.num_levels} feature maps, "
                f"got {len(feats)}"
            )
        deltas: List[Optional[torch.Tensor]] = [None] * self.num_levels
        # Deepest-level semantics in the reduced width of the top-down chain.
        top = self.lateral[-1](feats[-1])
        for i in range(self.num_levels - 2, -1, -1):
            target_hw = feats[i].shape[-2:]
            if top.shape[-2:] == target_hw:
                msg = top
            else:
                msg = F.interpolate(
                    top, size=target_hw, mode="bilinear", align_corners=False
                )
            deltas[i] = self.out_projs[i](self.act(self.smooth[i](msg)))
            if i > 0:
                top = self.lateral[i - 1](feats[i]) + msg
        return deltas


@register()
class HFSPAdapter(nn.Module):
    """HS-FPN-inspired, training-optional, identity-at-init multi-scale adapter.

    Args:
        hidden_dim: channel width of every input/output feature map (and of
            the internal per-level branches).  ``feats[i].shape[1]`` must
            equal this value.
        num_levels: number of feature maps; ``len(feats)`` must match.
        kernel_size: odd box-filter size (>= 3) of the HFP high-pass low-pass.
        reduction: bottleneck reduction ratio for HFP, SDP and fusion; the
            reduced width is ``max(hidden_dim // reduction, 1)``.
        act: activation name: ``silu``, ``relu`` or ``gelu`` (plus the repo
            helper's ``swish``/``leaky_relu``/``hardsigmoid`` aliases).
        zero_init: zero the weight and bias of every final residual
            projection, making the adapter an exact identity at init.
        use_fusion: enable the top-down semantic complement (P5->P4->P3).
            Requires at least two levels to have any effect.
        use_sdp: enable the per-level lightweight spatial-dependency branch.

    Forward:
        ``feats``: list/tuple of ``num_levels`` tensors ``[B, C, H, W]`` with
        ``C == hidden_dim``; H and W may be arbitrary positive sizes and may
        be non-square or odd, and may differ across levels.
        Returns a new list of tensors with identical shapes/dtype/device.
    """

    def __init__(
        self,
        hidden_dim: int = 192,
        num_levels: int = 3,
        kernel_size: int = 5,
        reduction: int = 4,
        act: str = "silu",
        zero_init: bool = True,
        use_fusion: bool = True,
        use_sdp: bool = True,
    ):
        super().__init__()
        self.hidden_dim = _check_positive_int(hidden_dim, "hidden_dim")
        self.num_levels = _check_positive_int(num_levels, "num_levels")
        self.kernel_size = _check_odd_kernel(kernel_size)
        self.reduction = _check_positive_int(reduction, "reduction")
        self.act = _check_act(act)
        self.zero_init = bool(zero_init)
        self.use_fusion = bool(use_fusion)
        self.use_sdp = bool(use_sdp)

        self.hfp_blocks = nn.ModuleList(
            [
                HighFrequencyPerception(
                    self.hidden_dim,
                    kernel_size=self.kernel_size,
                    reduction=self.reduction,
                    act=self.act,
                )
                for _ in range(self.num_levels)
            ]
        )
        self.sdp_blocks = (
            nn.ModuleList(
                [
                    SpatialDependencyPerception(
                        self.hidden_dim,
                        reduction=self.reduction,
                        act=self.act,
                    )
                    for _ in range(self.num_levels)
                ]
            )
            if self.use_sdp
            else None
        )
        self.fusion = (
            TopDownSemanticFusion(
                self.hidden_dim,
                num_levels=self.num_levels,
                reduction=self.reduction,
                act=self.act,
            )
            if (self.use_fusion and self.num_levels > 1)
            else None
        )

        if self.zero_init:
            for proj in self.residual_projections():
                nn.init.zeros_(proj.weight)
                if proj.bias is not None:
                    nn.init.zeros_(proj.bias)

    def residual_projections(self) -> List[nn.Conv2d]:
        """Final residual projections (zero weight+bias when ``zero_init``)."""
        projections = [block.out_proj for block in self.hfp_blocks]
        if self.sdp_blocks is not None:
            projections.extend(block.out_proj for block in self.sdp_blocks)
        if self.fusion is not None:
            projections.extend(self.fusion.out_projs)
        return projections

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        if isinstance(feats, torch.Tensor) or not isinstance(feats, (list, tuple)):
            raise TypeError(
                "feats must be a list/tuple of 4D [B, hidden_dim, H, W] tensors"
            )
        if len(feats) != self.num_levels:
            raise ValueError(
                f"HFSPAdapter expects {self.num_levels} feature maps, got {len(feats)}"
            )
        for level, feat in enumerate(feats):
            if not isinstance(feat, torch.Tensor) or feat.ndim != 4:
                raise ValueError(
                    f"feats[{level}] must be a 4D tensor [B, C, H, W], got "
                    f"{tuple(feat.shape) if isinstance(feat, torch.Tensor) else type(feat).__name__}"
                )
            if feat.shape[1] != self.hidden_dim:
                raise ValueError(
                    f"feats[{level}] has {feat.shape[1]} channels; "
                    f"HFSPAdapter(hidden_dim={self.hidden_dim}) expects {self.hidden_dim}"
                )
            if feat.shape[2] < 1 or feat.shape[3] < 1:
                raise ValueError(
                    f"feats[{level}] must have a positive spatial size, got {tuple(feat.shape)}"
                )

        # 1) High-frequency perception, independently per level (residual).
        hidden = [x + block(x) for x, block in zip(feats, self.hfp_blocks)]

        # 2) Spatial dependency perception, independently per level (residual).
        if self.sdp_blocks is not None:
            hidden = [h + block(h) for h, block in zip(hidden, self.sdp_blocks)]

        # 3) Top-down semantic complement from deeper levels (residual).
        if self.fusion is not None:
            deltas = self.fusion(hidden)
            outputs = [
                h if delta is None else h + delta for h, delta in zip(hidden, deltas)
            ]
        else:
            outputs = hidden
        return outputs
