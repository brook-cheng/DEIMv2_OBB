"""TinyFormer-style Parallel Bi-fusion Module (PBM) encoder.

Adapted from ``TinyFormer/engine/deim/hybrid_encoder.py::HybridEncoder_4Scale``
and ``RepNCSPMSP5``.  Four input scales F2-F5 are fused with two three-way
(top-down / current / bottom-up) bi-fusion blocks; the encoder still returns
three detection levels P3/P4/P5 (TinyFormer official behavior).

For our model:
    F2: backbone STA c1 (1/4, raw conv_inplane channels, normally 64)
    F3/F4/F5: backbone c2/c3/c4 (1/8, 1/16, 1/32, hidden_dim channels)
The first input projection (1x1 Conv + BN) maps F2 to hidden_dim; the other
projections are Identity when in_channels == hidden_dim.
"""

from __future__ import annotations

import copy
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .hybrid_encoder import (
    ConvNormLayer_fuse,
    CSPLayer2,
    TransformerEncoder,
    TransformerEncoderLayer,
    VGGBlock,
)

__all__ = ["RepNCSPMSP5", "PBMHybridEncoder"]


class RepNCSPMSP5(nn.Module):
    """Fusion block P used by TinyFormer PBM (CSP partial transform).

    This is the TinyFormer ``RepNCSPMSP5``, not ``RepNCSPELAN5``:
        cv1(1x1) -> split (y0, y1)
        cv2: CSPLayer2(y0) -> out_cv2
        cv3: CSPLayer2(out_cv2) -> out_cv3
        cv4: 1x1(cat(out_cv2, out_cv3, y1))
    """

    def __init__(self, c1, c2, c3, c4, n=3, bias=False, act="silu"):
        super().__init__()
        self.c = c3 // 2
        self.cv1 = ConvNormLayer_fuse(c1, c3, 1, 1, bias=bias, act=act)
        self.cv2 = nn.Sequential(
            CSPLayer2(
                self.c, c4, n, 1, bias=bias, act=act, bottletype=VGGBlock
            )
        )
        self.cv3 = nn.Sequential(
            CSPLayer2(c4, c4, n, 1, bias=bias, act=act, bottletype=VGGBlock)
        )
        self.cv4 = ConvNormLayer_fuse(self.c + 2 * c4, c2, 1, 1, bias=bias, act=act)

    def forward(self, x):
        y = list(self.cv1(x).split((self.c, self.c), 1))  # (y_short/identity, y_chain)
        out_cv2 = self.cv2(y[0])
        out_cv3 = self.cv3(out_cv2)
        fused = torch.cat([out_cv2, out_cv3, y[1]], dim=1)
        return self.cv4(fused)


@register()
class PBMHybridEncoder(nn.Module):
    """TinyFormer PBM hybrid encoder: 4 input scales -> 3 output scales."""

    __share__ = ["eval_spatial_size"]

    def __init__(
        self,
        in_channels=[256, 512, 1024, 2048],
        feat_strides=[4, 8, 16, 32],
        hidden_dim=256,
        nhead=8,
        dim_feedforward=1024,
        dropout=0.0,
        enc_act="gelu",
        use_encoder_idx=[3],
        num_encoder_layers=1,
        pe_temperature=10000,
        expansion=1.0,
        depth_mult=1.0,
        act="silu",
        eval_spatial_size=None,
        fuse_op="sum",
        out_indices=[1, 2, 3],
    ):
        super().__init__()
        if len(in_channels) != 4:
            raise ValueError(
                f"PBMHybridEncoder expects 4 input scales, got {len(in_channels)}"
            )
        if len(feat_strides) != len(in_channels):
            raise ValueError("feat_strides length must match in_channels")
        if (
            not out_indices
            or any(i < 1 or i >= len(in_channels) for i in out_indices)
        ):
            raise ValueError(f"invalid out_indices={out_indices}")
        if fuse_op not in ("sum", "cat"):
            raise ValueError(f"unsupported fuse_op={fuse_op!r}")

        self.in_channels = list(in_channels)
        self.feat_strides = list(feat_strides)
        self.hidden_dim = hidden_dim
        self.nhead = nhead
        self.dim_feedforward = dim_feedforward
        self.dropout = dropout
        self.enc_act = enc_act
        self.use_encoder_idx = list(use_encoder_idx)
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.expansion = expansion
        self.depth_mult = depth_mult
        self.act = act
        self.eval_spatial_size = eval_spatial_size
        self.fuse_op = fuse_op
        self.out_indices = list(out_indices)

        self.out_channels = [hidden_dim for _ in range(len(out_indices))]
        self.out_strides = [feat_strides[i] for i in out_indices]

        # Channel projection: F2 raw c1 (64ch) -> hidden_dim via 1x1+BN;
        # F3/F4/F5 are already hidden_dim (Identity).
        self.input_proj = nn.ModuleList()
        for in_channel in self.in_channels:
            if in_channel != hidden_dim:
                proj = nn.Sequential(
                    OrderedDict(
                        [
                            (
                                "conv",
                                nn.Conv2d(
                                    in_channel, hidden_dim, kernel_size=1, bias=False
                                ),
                            ),
                            ("norm", nn.BatchNorm2d(hidden_dim)),
                        ]
                    )
                )
            else:
                proj = nn.Identity()
            self.input_proj.append(proj)

        # P5 transformer encoder (use_encoder_idx=[3] by default).
        encoder_layer = TransformerEncoderLayer(
            hidden_dim,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=enc_act,
        )
        self.encoder = nn.ModuleList(
            [
                TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers)
                for _ in self.use_encoder_idx
            ]
        )

        num_blocks = int(3 * depth_mult)

        # TinyFormer lateral/downsample use BN (not SyncBN); ConvNormLayer_fuse
        # provides the same layout and supports convert_to_deploy.
        Lateral_Conv = ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1, act=act)
        Downsample_Conv = ConvNormLayer_fuse(
            hidden_dim, hidden_dim, 3, 2, act=None
        )

        c4_fpn = round(expansion * hidden_dim // 2)
        FPN_Block = RepNCSPMSP5(
            c1=hidden_dim * 2,
            c2=hidden_dim,
            c3=hidden_dim * 2,
            c4=c4_fpn,
            n=num_blocks,
            act=act,
        )
        c1_pan = hidden_dim if fuse_op == "sum" else hidden_dim * 2
        PAN_Block = RepNCSPMSP5(
            c1=c1_pan,
            c2=hidden_dim,
            c3=hidden_dim * 2,
            c4=c4_fpn,
            n=num_blocks,
            act=act,
        )

        # Two parallel bi-fusion blocks in FPN (F4 and F3), plus PAN blocks.
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        self.fpn_downsample_convs = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        self.pan_downsample_convs = nn.ModuleList()
        for _ in range(len(self.in_channels) - 2):
            self.lateral_convs.append(copy.deepcopy(Lateral_Conv))
            self.fpn_blocks.append(copy.deepcopy(FPN_Block))
            self.fpn_downsample_convs.append(copy.deepcopy(Downsample_Conv))
        for _ in range(len(self.in_channels) - 2):
            self.pan_blocks.append(copy.deepcopy(PAN_Block))
            self.pan_downsample_convs.append(copy.deepcopy(Downsample_Conv))

        self._reset_parameters()

    def _reset_parameters(self):
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride,
                    self.eval_spatial_size[0] // stride,
                    self.hidden_dim,
                    self.pe_temperature,
                )
                setattr(self, f"pos_embed{idx}", pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.0):
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing="ij")
        assert embed_dim % 4 == 0, "Embed dimension must be divisible by 4"
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1.0 / (temperature**omega)
        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]
        return torch.concat(
            [out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1
        )[None, :, :]

    def forward(self, feats):
        assert len(feats) == len(self.in_channels), (
            f"PBMHybridEncoder expects {len(self.in_channels)} input scales, "
            f"got {len(feats)}"
        )
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # Optional transformer encoder on selected (deepest) level(s).
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                if self.training or self.eval_spatial_size is None:
                    pos_embed = self.build_2d_sincos_position_embedding(
                        w, h, self.hidden_dim, self.pe_temperature
                    ).to(src_flatten.device)
                else:
                    pos_embed = getattr(self, f"pos_embed{enc_ind}").to(
                        src_flatten.device
                    )
                memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = (
                    memory.permute(0, 2, 1)
                    .reshape(-1, self.hidden_dim, h, w)
                    .contiguous()
                )

        # ---------------- FPN: two parallel bi-fusion blocks ----------------
        # F4: F4 + Up(Lateral(F5)) fused with Down(F3)
        # F3: F3 + Up(Lateral(F4')) fused with Down(F2)
        inner_outs = [None] * len(self.in_channels)
        inner_outs[-1] = proj_feats[-1]
        current_high_feat = proj_feats[-1]

        loop_end_idx = 1
        for idx in range(len(self.in_channels) - 2, loop_end_idx - 1, -1):
            feat_current = proj_feats[idx]
            feat_low = proj_feats[idx - 1]
            block_idx = (len(self.in_channels) - 2) - idx

            # Lateral 1x1 + upsample x2 (Eq.1)
            feat_high_lateral = self.lateral_convs[block_idx](current_high_feat)
            feat_high_up = F.interpolate(
                feat_high_lateral, scale_factor=2.0, mode="nearest"
            )
            # Shallow high-resolution shortcut (downsample 3x3 s2)
            feat_low_down = self.fpn_downsample_convs[block_idx](feat_low)

            base_feat = feat_high_up + feat_current
            fused_feat = torch.cat([base_feat, feat_low_down], dim=1)
            processed_feat = self.fpn_blocks[block_idx](fused_feat)
            inner_outs[idx] = processed_feat
            current_high_feat = processed_feat

        inner_outs[0] = proj_feats[0]  # F2 is an input only, not an output level

        # ---------------- PAN: down-top fused blocks ----------------
        outs = [inner_outs[1]]  # P3
        for idx in range(len(self.in_channels) - 2):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 2]
            downsample_feat = self.pan_downsample_convs[idx](feat_low)
            if self.fuse_op == "sum":
                fused_feat = downsample_feat + feat_height
            else:
                fused_feat = torch.cat([downsample_feat, feat_height], dim=1)
            out = self.pan_blocks[idx](fused_feat)
            outs.append(out)

        # out_indices=[1,2,3] -> P3/P4/P5 (three levels)
        return [outs[i - 1] for i in self.out_indices]
