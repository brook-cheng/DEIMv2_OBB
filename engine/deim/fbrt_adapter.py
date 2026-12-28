"""Lightweight FBRT-YOLO-inspired multi-scale adapter for DEIM feature lists.

Reference: Xiao et al., "FBRT-YOLO: Faster and Better for Real-Time Aerial
Image Detection" (AAAI 2025, arXiv:2504.20670).  This is *not* a YOLO
reconstruction: the paper's FCM and MKP blocks are re-cast as a plug-in
residual adapter over an existing detection transformer's pyramid features
(``[P3, P4, P5]``), leaving the backbone, encoder and decoder untouched.

Per level ``i`` the adapter computes two parallel residual refinements:

* **FCM (Feature Complementary Mapping)** -- two complementary cues are built
  from the level feature ``x_i``: a semantic/channel cue (depthwise 3x3 local
  transform + channel-mixing bottleneck, the "rich channel information" of
  FCM's orientation transformation) and a positional/spatial cue (depthwise
  1x1 transform that preserves raw shallow spatial detail).  Following FCM's
  complementary mapping (Eq. 3-6), channel interaction weights from the
  semantic cue modulate the positional cue, and spatial interaction weights
  from the positional cue modulate the semantic cue::

      fused = sem * sigmoid(sp_conv([avg(pos), max(pos)]))
            + pos * sigmoid(channel_mlp(avg_pool(sem)))

  No BatchNorm is used, so batch size 1 and 1x1 / odd feature maps work.
* **MKP (Multi-Kernel Perception)** -- parallel depthwise convolutions with
  the kernels in ``kernel_sizes`` (1/3/5 by default) perceive multi-scale
  context; their responses are concatenated, fused by a 1x1 bottleneck,
  multiplied by a learned sigmoid gate and projected by a 1x1 value conv.

The per-level output is ``x + fcm_residual + mkp_residual``.  Each residual
ends in a zero-initialized depthwise 1x1 residual projection (weight *and*
bias zero; channel mixing already happens in the branch bottlenecks).  With
``zero_init=True`` every residual is exactly zero at initialization, so the
adapter is an exact identity on values, shapes, order, dtype and device.
When ``use_complement=True`` deeper levels additionally send
zero-initialized 1x1-projected, nearest-upsampled semantic cues to their
shallower neighbours (top-down, using the already refined deeper outputs);
this is also an exact zero residual at initialization.

Gradient behaviour: because the final projections are ordinary convolutions
initialized to zero (not a zero scalar gate), their weights and biases receive
non-zero gradients on the very first backward while inputs keep the identity
path gradient.  Layers strictly upstream of the zero projections receive zero
gradients on that first step; once the projections become non-zero (or with
``zero_init=False``) every parameter is connected and receives finite,
non-zero gradients.

Parameter budget at the default configuration (``hidden_dim=192``,
``num_levels=3``, ``kernel_sizes=(1, 3, 5)``, ``reduction=4``, fusion and
complement enabled): 356,841 parameters (~0.357M < 0.4M).
"""

from __future__ import annotations

from typing import List, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from ..core import register

__all__ = ["FBRTAdapter"]

_ACTIVATION_FACTORIES = {
    "silu": nn.SiLU,
    "swish": nn.SiLU,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
}


def _activation_name(act: str) -> str:
    """Validate an activation name and return its normalized spelling."""
    if not isinstance(act, str) or act.lower() not in _ACTIVATION_FACTORIES:
        raise ValueError(
            f"act must be one of {sorted(_ACTIVATION_FACTORIES)}, got {act!r}"
        )
    return act.lower()


def _make_activation(act: str) -> nn.Module:
    return _ACTIVATION_FACTORIES[_activation_name(act)]()


def _bottleneck_width(channels: int, reduction: int) -> int:
    return max(1, channels // reduction)


class _FCMBlock(nn.Module):
    """Feature Complementary Mapping for one pyramid level (residual delta).

    ``forward(x)`` returns ``delta`` of shape ``[B, C, H, W]``; the adapter
    adds it to ``x``.  The final depthwise 1x1 projection ``out`` is
    zero-initialized by ``FBRTAdapter`` so ``delta`` is exactly zero at init.
    """

    def __init__(self, channels: int, reduction: int, act: str) -> None:
        super().__init__()
        mid = _bottleneck_width(channels, reduction)

        # Semantic / channel cue: local 3x3 depthwise transform (FCM's
        # spatial-context transform adapted to a lightweight depthwise op)
        # followed by a pointwise bottleneck for channel mixing.
        self.sem_dw = nn.Conv2d(
            channels, channels, 3, padding=1, groups=channels, bias=True
        )
        self.sem_fc1 = nn.Conv2d(channels, mid, 1, bias=True)
        self.sem_fc2 = nn.Conv2d(mid, channels, 1, bias=True)

        # Positional / spatial cue: per-channel 1x1 transform preserves the
        # shallow spatial-location information (pointwise branch of FCM).
        self.pos = nn.Conv2d(channels, channels, 1, groups=channels, bias=True)

        # Channel interaction omega_1 (computed from the semantic cue) and
        # spatial interaction omega_2 (computed from the positional cue).
        self.ch_fc1 = nn.Conv2d(channels, mid, 1, bias=True)
        self.ch_fc2 = nn.Conv2d(mid, channels, 1, bias=True)
        self.sp_conv = nn.Conv2d(2, 1, 3, padding=1, bias=True)

        self.act = _make_activation(act)

        # Final residual projection; zero-initialized by FBRTAdapter.
        self.out = nn.Conv2d(channels, channels, 1, groups=channels, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        sem = self.sem_dw(x)
        sem = self.sem_fc2(self.act(self.sem_fc1(sem)))

        pos = self.pos(x)

        # omega_1: adaptive average pooling -> bottleneck MLP -> sigmoid.
        pooled = F.adaptive_avg_pool2d(sem, output_size=1)
        w_ch = torch.sigmoid(self.ch_fc2(self.act(self.ch_fc1(pooled))))

        # omega_2: channel avg/max descriptor -> 3x3 conv -> sigmoid.
        avg = pos.mean(dim=1, keepdim=True)
        mx = pos.amax(dim=1, keepdim=True)
        w_sp = torch.sigmoid(self.sp_conv(torch.cat((avg, mx), dim=1)))

        # FCM Eq. 6: each cue is modulated by the other cue's interaction map.
        fused = sem * w_sp + pos * w_ch
        return self.out(fused)


class _MKPBlock(nn.Module):
    """Multi-Kernel Perception for one pyramid level (residual delta).

    ``forward(x)`` returns ``delta`` of shape ``[B, C, H, W]``; the adapter
    adds it to ``x``.  The final depthwise 1x1 projection ``out`` is
    zero-initialized by ``FBRTAdapter`` so ``delta`` is exactly zero at init.
    """

    def __init__(
        self,
        channels: int,
        kernel_sizes: Sequence[int],
        reduction: int,
        act: str,
    ) -> None:
        super().__init__()
        mid = _bottleneck_width(channels, reduction)

        # Parallel depthwise multi-kernel branches (1x1 / 3x3 / 5x5, ...).
        self.branches = nn.ModuleList(
            [
                nn.Conv2d(
                    channels,
                    channels,
                    kernel_size=k,
                    padding=k // 2,
                    groups=channels,
                    bias=True,
                )
                for k in kernel_sizes
            ]
        )

        # Fuse concatenated multi-kernel responses with a 1x1 bottleneck...
        self.fuse_down = nn.Conv2d(channels * len(kernel_sizes), mid, 1, bias=True)
        self.act = _make_activation(act)
        # ... and gate the 1x1 value projection with a 1x1 sigmoid gate.
        self.gate_up = nn.Conv2d(mid, channels, 1, bias=True)
        self.value_up = nn.Conv2d(mid, channels, 1, bias=True)

        # Final residual projection; zero-initialized by FBRTAdapter.
        self.out = nn.Conv2d(channels, channels, 1, groups=channels, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        responses = [branch(x) for branch in self.branches]
        h = self.fuse_down(torch.cat(responses, dim=1))
        h = self.act(h)
        gate = torch.sigmoid(self.gate_up(h))
        value = self.value_up(h)
        return self.out(value * gate)


@register()
class FBRTAdapter(nn.Module):
    """FBRT-YOLO-inspired lightweight residual adapter for ``[P3, P4, P5]``.

    Args:
        hidden_dim: Channel width of every input/output feature level.  All
            levels share the same width (the DEIM neck hidden dimension).
        num_levels: Number of feature levels expected by :meth:`forward`
            (3 for ``[P3, P4, P5]``).  Any positive integer is accepted; a
            wrong input count raises ``ValueError``.
        kernel_sizes: Odd kernel sizes of the parallel MKP depthwise
            convolutions (default ``(1, 3, 5)``).
        reduction: Bottleneck reduction ratio used by FCM and MKP.
        act: Activation name: ``"silu"``, ``"relu"`` or ``"gelu"``
            (``"swish"`` is accepted as an alias of ``"silu"``).
        zero_init: If True (default), zero-initialize the weight and bias of
            every final residual projection so the adapter is an exact
            identity at initialization.  If False, the projections keep
            standard initialization and the output is non-identity from the
            start.
        use_complement: If True (default) and ``num_levels > 1``, add the
            zero-initialized top-down cross-level complementary fusion
            (deeper refined features -> 1x1 projection -> nearest upsample ->
            shallower level).
        use_fusion: If True (default), enable the per-level FCM + MKP
            residual refinement.  If False, those branches are not built and
            each level is passed through unchanged (apart from the optional
            cross-level complement).  With both ``use_fusion=False`` and
            ``use_complement=False`` the adapter has no parameters and is a
            pure identity pass-through.
    """

    def __init__(
        self,
        hidden_dim: int = 192,
        num_levels: int = 3,
        kernel_sizes: Sequence[int] = (1, 3, 5),
        reduction: int = 4,
        act: str = "silu",
        zero_init: bool = True,
        use_complement: bool = True,
        use_fusion: bool = True,
    ) -> None:
        super().__init__()
        if (
            isinstance(hidden_dim, bool)
            or not isinstance(hidden_dim, int)
            or hidden_dim < 1
        ):
            raise ValueError(
                f"hidden_dim must be a positive integer, got {hidden_dim!r}"
            )
        if (
            isinstance(num_levels, bool)
            or not isinstance(num_levels, int)
            or num_levels < 1
        ):
            raise ValueError(
                f"num_levels must be a positive integer, got {num_levels!r}"
            )
        if (
            isinstance(reduction, bool)
            or not isinstance(reduction, int)
            or reduction < 1
        ):
            raise ValueError(f"reduction must be a positive integer, got {reduction!r}")

        if isinstance(kernel_sizes, bool):
            raise ValueError(
                f"kernel_sizes must be a sequence of positive odd ints, got {kernel_sizes!r}"
            )
        if isinstance(kernel_sizes, int):
            kernel_sizes = (kernel_sizes,)
        if isinstance(kernel_sizes, (str, bytes)) or not isinstance(
            kernel_sizes, Sequence
        ):
            raise ValueError(
                f"kernel_sizes must be a sequence of positive odd ints, got {kernel_sizes!r}"
            )
        ks = tuple(int(k) for k in kernel_sizes)
        if len(ks) == 0:
            raise ValueError("kernel_sizes must contain at least one kernel size")
        if any(k < 1 or k % 2 == 0 for k in ks):
            raise ValueError(f"kernel_sizes must be positive odd integers, got {ks}")

        act_name = _activation_name(act)

        self.hidden_dim = int(hidden_dim)
        self.num_levels = int(num_levels)
        self.kernel_sizes = ks
        self.reduction = int(reduction)
        self.act_name = act_name
        self.zero_init = bool(zero_init)
        self.use_complement = bool(use_complement)
        self.use_fusion = bool(use_fusion)

        # Per-level FCM + MKP residual branches.
        self.fcm_blocks = nn.ModuleList()
        self.mkp_blocks = nn.ModuleList()
        if self.use_fusion:
            for _ in range(self.num_levels):
                self.fcm_blocks.append(
                    _FCMBlock(self.hidden_dim, self.reduction, self.act_name)
                )
                self.mkp_blocks.append(
                    _MKPBlock(
                        self.hidden_dim,
                        self.kernel_sizes,
                        self.reduction,
                        self.act_name,
                    )
                )

        # Top-down complementary projections: complement_projs[i] maps the
        # refined deeper level (i + 1) towards shallower level i.
        self.complement_projs = nn.ModuleList()
        if self.use_complement and self.num_levels > 1:
            for _ in range(self.num_levels - 1):
                self.complement_projs.append(
                    nn.Conv2d(self.hidden_dim, self.hidden_dim, 1, bias=True)
                )

        if self.zero_init:
            self.zero_init_projections()

    def residual_projections(self) -> List[nn.Conv2d]:
        """Return every final residual projection (the zero-init layers)."""
        projections = [blk.out for blk in self.fcm_blocks]
        projections += [blk.out for blk in self.mkp_blocks]
        projections += list(self.complement_projs)
        return projections

    def zero_init_projections(self) -> None:
        """Zero weight and bias of every final residual projection.

        After this call the adapter is an exact identity again (for any
        ``zero_init`` setting the instance was built with).
        """
        with torch.no_grad():
            for conv in self.residual_projections():
                conv.weight.zero_()
                if conv.bias is not None:
                    conv.bias.zero_()

    def forward(self, feats: List[Tensor]) -> List[Tensor]:
        if not isinstance(feats, (list, tuple)):
            raise TypeError(
                "FBRTAdapter expects a list or tuple of 4-D feature tensors, "
                f"got {type(feats).__name__}"
            )
        if len(feats) != self.num_levels:
            raise ValueError(
                f"FBRTAdapter expects {self.num_levels} feature levels, "
                f"got {len(feats)}"
            )
        for level, feat in enumerate(feats):
            if not isinstance(feat, Tensor):
                raise TypeError(
                    f"feature level {level} must be a torch.Tensor, "
                    f"got {type(feat).__name__}"
                )
            if feat.ndim != 4:
                raise ValueError(
                    f"feature level {level} must be 4-D [B, C, H, W], "
                    f"got shape {tuple(feat.shape)}"
                )
            if feat.shape[1] != self.hidden_dim:
                raise ValueError(
                    f"feature level {level} has {feat.shape[1]} channels, "
                    f"expected hidden_dim={self.hidden_dim}"
                )
            if feat.shape[2] < 1 or feat.shape[3] < 1:
                raise ValueError(
                    f"feature level {level} must have positive spatial size, "
                    f"got {tuple(feat.shape[-2:])}"
                )

        if self.use_fusion:
            outputs: List[Tensor] = []
            for feat, fcm_block, mkp_block in zip(
                feats, self.fcm_blocks, self.mkp_blocks
            ):
                fcm_residual = fcm_block(feat)
                mkp_residual = mkp_block(feat)
                outputs.append(feat + fcm_residual + mkp_residual)
        else:
            outputs = list(feats)

        # Top-down complementary fusion, deepest -> shallowest.  Each cue is
        # a zero-init 1x1 projection of the (possibly already refined) deeper
        # level, nearest-upsampled to the shallower level's spatial size.
        if len(self.complement_projs) > 0:
            for level in range(self.num_levels - 2, -1, -1):
                cue = self.complement_projs[level](outputs[level + 1])
                target_hw = outputs[level].shape[-2:]
                if cue.shape[-2:] != target_hw:
                    cue = F.interpolate(cue, size=target_hw, mode="nearest")
                outputs[level] = outputs[level] + cue

        return outputs
