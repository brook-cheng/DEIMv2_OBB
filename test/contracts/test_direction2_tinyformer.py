"""Acceptance tests for direction-2T (TinyFormer PBM, route A).

Run in the project test environment:
    pytest test/contracts/test_direction2_tinyformer.py -v

Route A: backbone exposes F2 raw c1 (1/4) + F3/F4/F5; PBM consumes four
scales and returns three detection levels P3/P4/P5.  DEIMTransformer stays
3-level and is not modified by this test file.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from engine.backbone.dinov3_adapter_atten_res import (
    C3K2Module,
    DINOv3STAsResAtten,
    SpatialPriorModulev2,
)
from engine.deim.deim import DEIM
from engine.deim.pbm_hybrid_encoder import PBMHybridEncoder, RepNCSPMSP5

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_spatial_prior_returns_optional_c1():
    torch.manual_seed(0)
    mod = SpatialPriorModulev2(inplanes=16).eval()
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        c2, c3, c4 = mod(x)
        c1, c2b, c3b, c4b = mod(x, return_c1=True)
    assert c1.shape == (2, 16, 16, 16)  # stride 4
    assert c2.shape == (2, 32, 8, 8)    # stride 8
    assert c3.shape == (2, 64, 4, 4)    # stride 16
    assert c4.shape == (2, 64, 2, 2)    # stride 32
    assert torch.allclose(c2, c2b) and torch.allclose(c3, c3b) and torch.allclose(c4, c4b)


def test_c3k2_returns_optional_c1():
    torch.manual_seed(1)
    mod = C3K2Module(inplanes=16).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out3 = mod(x)
        out4 = mod(x, return_c1=True)
    assert len(out3) == 3 and len(out4) == 4
    assert out4[1].shape == out3[0].shape
    assert out4[2].shape == out3[1].shape
    assert out4[3].shape == out3[2].shape


def test_backbone_4scale_matches_3scale_f3_f4_f5():
    torch.manual_seed(2)
    bb = DINOv3STAsResAtten(
        name="vit_tiny",
        weights_path=None,
        interaction_indexes=[3, 7, 11],
        finetune=True,
        embed_dim=192,
        num_heads=3,
        adapter_type="sta",
        conv_inplane=64,
        hidden_dim=192,
        return_4scale=False,
    ).eval()
    x = torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        out3 = bb(x)
        bb.return_4scale = True
        out4 = bb(x)
        bb.return_4scale = False
        out3_again = bb(x)
    assert len(out3) == 3 and len(out4) == 4
    assert len(out3_again) == 3
    assert all(torch.allclose(a, b) for a, b in zip(out3, out3_again))
    # F2 is raw c1: 1/4, conv_inplane=64 channels.
    assert out4[0].shape == (1, 64, 16, 16)
    assert all(torch.allclose(a, b) for a, b in zip(out3, out4[1:]))


def test_repncspmsp5_forward_backward():
    torch.manual_seed(3)
    block = RepNCSPMSP5(c1=384, c2=192, c3=384, c4=32, n=2, act="silu").train()
    x = torch.randn(2, 384, 8, 8, requires_grad=True)
    y = block(x)
    assert y.shape == (2, 192, 8, 8)
    assert torch.isfinite(y).all()
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    # partial transform has a y1 identity branch: cv1 -> split -> cv2/cv3 -> cv4
    assert hasattr(block, "cv2") and hasattr(block, "cv3") and hasattr(block, "cv4")


def _small_pbm():
    return PBMHybridEncoder(
        in_channels=[64, 192, 192, 192],
        feat_strides=[4, 8, 16, 32],
        out_indices=[1, 2, 3],
        hidden_dim=192,
        dim_feedforward=512,
        nhead=8,
        num_encoder_layers=1,
        use_encoder_idx=[3],
        depth_mult=0.67,
        expansion=0.34,
        fuse_op="sum",
        eval_spatial_size=[64, 64],
    )


def _small_feats(batch=1, requires_grad=False):
    return [
        torch.randn(batch, 64, 16, 16, requires_grad=requires_grad),   # F2
        torch.randn(batch, 192, 8, 8, requires_grad=requires_grad),    # F3
        torch.randn(batch, 192, 4, 4, requires_grad=requires_grad),    # F4
        torch.randn(batch, 192, 2, 2, requires_grad=requires_grad),    # F5
    ]


def test_pbm_4scale_in_3scale_out_and_blocks():
    torch.manual_seed(4)
    enc = _small_pbm().eval()
    assert enc.out_strides == [8, 16, 32]
    assert enc.out_channels == [192, 192, 192]
    assert len(enc.fpn_blocks) == 2
    assert all(isinstance(b, RepNCSPMSP5) for b in enc.fpn_blocks)
    assert all(isinstance(b, RepNCSPMSP5) for b in enc.pan_blocks)
    # FPN receives concatenated 2*hidden, PAN receives hidden (sum mode).
    assert enc.fpn_blocks[0].cv1.ch_in == 384
    assert enc.pan_blocks[0].cv1.ch_in == 192
    # P5 pos_embed from eval_spatial_size [64,64] / stride 32 -> 2x2.
    assert enc.pos_embed3.shape == (1, 4, 192)

    feats = _small_feats(batch=2)
    with torch.no_grad():
        outs = enc(feats)
    assert len(outs) == 3
    assert [tuple(o.shape) for o in outs] == [
        (2, 192, 8, 8),
        (2, 192, 4, 4),
        (2, 192, 2, 2),
    ]


def test_pbm_1024_shape_contract():
    torch.manual_seed(5)
    enc = PBMHybridEncoder(
        in_channels=[64, 192, 192, 192],
        feat_strides=[4, 8, 16, 32],
        out_indices=[1, 2, 3],
        hidden_dim=192,
        dim_feedforward=512,
        nhead=8,
        num_encoder_layers=1,
        use_encoder_idx=[3],
        depth_mult=0.67,
        expansion=0.34,
        fuse_op="sum",
        eval_spatial_size=[1024, 1024],
    ).eval()
    feats = [
        torch.randn(1, 64, 256, 256),
        torch.randn(1, 192, 128, 128),
        torch.randn(1, 192, 64, 64),
        torch.randn(1, 192, 32, 32),
    ]
    with torch.no_grad():
        outs = enc(feats)
    assert [tuple(o.shape) for o in outs] == [
        (1, 192, 128, 128),
        (1, 192, 64, 64),
        (1, 192, 32, 32),
    ]


def test_pbm_backward_and_bi_fusion_dependence():
    torch.manual_seed(6)
    enc = _small_pbm().train()
    feats = _small_feats(batch=1, requires_grad=True)
    outs = enc(feats)
    assert all(torch.isfinite(o).all() for o in outs)
    sum(o.square().mean() for o in outs).backward()
    assert all(f.grad is not None and torch.isfinite(f.grad).all() for f in feats)

    enc.eval()
    base = [f.detach().clone() for f in _small_feats(batch=1)]
    f2_changed = [f.clone() for f in base]
    f2_changed[0] = f2_changed[0] + 1.0
    f5_changed = [f.clone() for f in base]
    f5_changed[3] = f5_changed[3] + 1.0
    with torch.no_grad():
        out0 = enc(base)
        out_f2 = enc(f2_changed)
        out_f5 = enc(f5_changed)
    assert not torch.allclose(out0[0], out_f2[0], atol=1e-6)
    assert not torch.allclose(out0[0], out_f5[0], atol=1e-6)


def test_deim_with_pbm_returns_three_features_to_decoder():
    class DummyBackbone4(nn.Module):
        def forward(self, x):
            b = x.shape[0]
            return [
                torch.randn(b, 64, 16, 16),
                torch.randn(b, 192, 8, 8),
                torch.randn(b, 192, 4, 4),
                torch.randn(b, 192, 2, 2),
            ]

    class DummyDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = None

        def forward(self, feats, targets=None):
            self.seen = feats
            b = feats[0].shape[0]
            return {
                "pred_logits": torch.zeros(b, 1, 2),
                "pred_boxes": torch.zeros(b, 1, 5),
            }

    dec = DummyDecoder()
    enc = _small_pbm().eval()
    model = DEIM(backbone=DummyBackbone4(), encoder=enc, decoder=dec).eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 64, 64))
    assert len(dec.seen) == 3
    assert [tuple(f.shape) for f in dec.seen] == [
        (1, 192, 8, 8),
        (1, 192, 4, 4),
        (1, 192, 2, 2),
    ]
    assert out["pred_boxes"].shape == (1, 1, 5)


def test_d2_tinyformer_config_and_encoder_create():
    from engine import core as _core  # noqa: F401

    try:
        from engine.core import YAMLConfig, create
    except ImportError:
        return
    cfg = YAMLConfig(str(REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_tinyformer.yml"))
    g = cfg.global_cfg
    assert g["DEIM"]["encoder"] == "PBMHybridEncoder"
    assert g["DINOv3STAsResAtten"]["return_4scale"] is True
    assert list(g["PBMHybridEncoder"]["in_channels"]) == [64, 192, 192, 192]
    assert list(g["PBMHybridEncoder"]["out_indices"]) == [1, 2, 3]
    assert list(g["DEIMTransformer"]["feat_channels"]) == [192, 192, 192]
    enc = create("PBMHybridEncoder", g)
    assert enc.out_strides == [8, 16, 32]
    assert len(enc.fpn_blocks) == 2
