"""Acceptance tests for direction-2R (ReDHF: CSDF + EGSS + FSQI).

Run in the project test environment:
    pytest test/contracts/test_direction2_redhf.py -v

Implemented route / agreed design:
* CSDF-B residual fusion: P3' = P3 + delta, delta's last Conv1x1 zero-init
  so P3' == P3 at initialization; residual=False gives paper Eq.3 variant.
* P_hi = RepNCSPELAN4(Concat(Up(P3), phi(c1))); P_hat by single-scale
  deformable cross-attention (8 points).
* EGSS: training-only 4D normalized (cx,cy,w,h) coarse regression (L1, no
  angle, no centerness), rotated-ellipse + size-filtered assignment.
* FSQI: query selection remains 3-level [P3',P4,P5]; decoder memory is
  4-level [P_hi,P3',P4,P5] with num_points=[8,4,4,4]; both content and
  angle_rep=3 stacks are configured for 4 levels.
* All new conv blocks use BN + SiLU; r_min/r_max are configurable (8/16).
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import torch.nn as nn

from engine.deim.deim import DEIM
from engine.deim.deim_criterion import DEIMCriterion
from engine.deim.deim_decoder import DEIMTransformer
from engine.deim.redhf import CSDF, EGSSHead, ReDHF, compute_egss_loss

REPO_ROOT = Path(__file__).resolve().parents[2]


def _small_redhf(**kwargs):
    defaults = dict(
        hidden_dim=32,
        c1_channels=8,
        num_heads=4,
        num_points=2,
        p1_expansion=1.0,
        p1_depth_mult=1.0,
        residual=True,
        act="silu",
        egss_enabled=True,
        egss_num_convs=2,
        num_classes=4,
    )
    defaults.update(kwargs)
    return ReDHF(**defaults)


def _small_feats(batch=1, requires_grad=False):
    return [
        torch.randn(batch, 8, 32, 32, requires_grad=requires_grad),   # c1 raw 1/4
        torch.randn(batch, 32, 16, 16, requires_grad=requires_grad),  # P3
        torch.randn(batch, 32, 8, 8, requires_grad=requires_grad),    # P4
        torch.randn(batch, 32, 4, 4, requires_grad=requires_grad),    # P5
    ]


def test_csdf_p_hi_p_hat_p3prime_shapes_and_residual_init():
    torch.manual_seed(0)
    csdf = CSDF(
        hidden_dim=32,
        c1_channels=8,
        num_heads=4,
        num_points=2,
        p1_expansion=1.0,
        p1_depth_mult=1.0,
        residual=True,
        act="silu",
    )
    from engine.deim.hybrid_encoder import RepNCSPELAN4

    assert isinstance(csdf.p1, RepNCSPELAN4)
    # Confirmed config: expansion=1.0, depth_mult=1.0 -> n=3, c4=16.
    assert len(csdf.p1.cv2[0].bottlenecks) == 3
    assert csdf.p1.cv4.conv.in_channels == 64 + 2 * 16  # c3 + 2*c4

    c1 = torch.randn(2, 8, 32, 32)
    p3 = torch.randn(2, 32, 16, 16)
    out = csdf(c1, p3)
    assert out["p_hi"].shape == (2, 32, 32, 32)
    assert out["p_hat"].shape == (2, 32, 16, 16)
    assert out["p3_prime"].shape == (2, 32, 16, 16)
    # CSDF-B: zero-init delta -> P3'==P3 at init.
    assert torch.allclose(out["p3_prime"], p3, atol=1e-7)


def test_csdf_non_residual_mode_and_backward():
    torch.manual_seed(1)
    csdf = CSDF(hidden_dim=32, c1_channels=8, num_heads=4, num_points=2, residual=False)
    c1 = torch.randn(1, 8, 32, 32, requires_grad=True)
    p3 = torch.randn(1, 32, 16, 16, requires_grad=True)
    out = csdf(c1, p3)
    assert out["p_hi"].shape == (1, 32, 32, 32)
    assert out["p3_prime"].shape == (1, 32, 16, 16)
    # Eq.3 variant is not initialized to P3 identity.
    assert not torch.allclose(out["p3_prime"], p3, atol=1e-5)
    (out["p3_prime"].square().mean() + out["p_hi"].square().mean()).backward()
    assert c1.grad is not None and torch.isfinite(c1.grad).all()
    assert p3.grad is not None and torch.isfinite(p3.grad).all()


def test_egss_head_shapes_and_loss_backward():
    torch.manual_seed(2)
    head = EGSSHead(hidden_dim=32, num_classes=4, num_convs=2, act="silu")
    expected_bias = -math.log((1.0 - 0.01) / 0.01)
    actual_bias = head.cls_tower[-1].bias.detach()
    assert torch.allclose(actual_bias, torch.full_like(actual_bias, expected_bias), atol=1e-5)
    p3p = torch.randn(2, 32, 16, 16, requires_grad=True)
    out = head(p3p)
    assert out["cls_logits"].shape == (2, 4, 16, 16)
    assert out["reg"].shape == (2, 4, 16, 16)
    # Two towers, each 2x(3x3)+1x1 = 3 convs.
    convs_cls = [m for m in head.cls_tower if isinstance(m, nn.Conv2d)]
    convs_reg = [m for m in head.reg_tower if isinstance(m, nn.Conv2d)]
    assert len(convs_cls) == 3 and len(convs_reg) == 3
    targets = [
        {"boxes": torch.tensor([[0.5, 0.5, 0.25, 0.25, 0.0]]), "labels": torch.tensor([1])},
        {"boxes": torch.zeros((0, 5)), "labels": torch.zeros((0,), dtype=torch.long)},
    ]
    res = compute_egss_loss(
        out["cls_logits"],
        out["reg"],
        targets,
        img_size=64,
        num_classes=4,
        stride=8,
        r_min=0.0,
        r_max=8.0,
        cls_weight=1.0,
        reg_weight=0.10,
    )
    assert torch.isfinite(res["loss_egss"])
    assert res["positive_mask"].any()
    res["loss_egss"].backward()
    assert p3p.grad is not None and torch.isfinite(p3p.grad).all()


def test_egss_initial_classification_loss_is_calibrated():
    # Regression guard for the bias=0 focal-loss explosion: on a realistic
    # 128x128 P3' grid with only a few positive cells, the prior π=0.01 keeps
    # initial loss_egss_cls O(1) instead of hundreds/thousands.
    head = EGSSHead(hidden_dim=8, num_classes=4, num_convs=0, act="silu")
    # num_convs=0: tower is just the final 1x1 Conv, whose bias has prior π=0.01.
    p3p = torch.zeros(1, 8, 128, 128)
    out = head(p3p)
    # 64px x 64px at 1024 input -> r = sqrt(64*64)/8 = 8, included at r_max=8.
    boxes = torch.tensor([[0.5, 0.5, 0.0625, 0.0625, 0.0]])
    targets = [{"boxes": boxes, "labels": torch.tensor([1])}]
    res = compute_egss_loss(
        out["cls_logits"],
        out["reg"],
        targets,
        img_size=1024,
        num_classes=4,
        stride=8,
        r_min=0.0,
        r_max=8.0,
        cls_weight=1.0,
        reg_weight=0.10,
    )
    # With the old bias=0 initialization this was hundreds/thousands.
    assert res["positive_mask"].any()
    assert torch.isfinite(res["loss_egss_cls"])
    assert res["loss_egss_cls"].item() < 10.0


def test_egss_rotated_ellipse_and_r_max_8_vs_16():
    # 32x32 grid; target center is a grid centre (16.5/32 = 0.515625).
    # Target w=0.25 (256px), h=0.0625 (64px), theta=pi/4:
    #   r = sqrt(256*64)/8 = 16 -> included at r_max=16, excluded at r_max=8.
    # Point (18.5/32, 18.5/32) differs (+0.0625,+0.0625):
    #   rotated ellipse: u=0.0884, v=0 -> (u/0.125)^2 = 0.5 <= 1 (inside)
    #   axis-aligned ellipse (theta=0): 0.25 + 4.0 > 1 (outside)
    torch.manual_seed(3)
    cls = torch.zeros(1, 4, 32, 32)
    reg = torch.zeros(1, 4, 32, 32)
    box_rot = torch.tensor([[0.515625, 0.515625, 0.25, 0.0625, math.pi / 4]])
    box_axis = torch.tensor([[0.515625, 0.515625, 0.25, 0.0625, 0.0]])
    t_rot = [{"boxes": box_rot, "labels": torch.tensor([1])}]
    t_axis = [{"boxes": box_axis, "labels": torch.tensor([1])}]

    r16 = compute_egss_loss(
        cls, reg, t_rot, img_size=1024, num_classes=4, stride=8,
        r_min=0.0, r_max=16.0, reg_weight=0.10,
    )
    r8 = compute_egss_loss(
        cls, reg, t_rot, img_size=1024, num_classes=4, stride=8,
        r_min=0.0, r_max=8.0, reg_weight=0.10,
    )
    r_axis = compute_egss_loss(
        cls, reg, t_axis, img_size=1024, num_classes=4, stride=8,
        r_min=0.0, r_max=16.0, reg_weight=0.10,
    )
    mask_rot = r16["positive_mask"][0].reshape(32, 32)
    mask_axis = r_axis["positive_mask"][0].reshape(32, 32)
    assert bool(mask_rot[18, 18])
    assert not bool(mask_axis[18, 18])
    assert r16["loss_egss_reg"] > 0.0
    assert r8["loss_egss_reg"].item() == 0.0
    assert r16["loss_egss_reg"] > r8["loss_egss_reg"]
    # Only the reshaped grid cells with assigned positives get one-hot cls.
    assert torch.isfinite(r16["loss_egss"]) and torch.isfinite(r8["loss_egss"])


def test_redhf_container_train_eval_contract_and_backward():
    torch.manual_seed(4)
    redhf = _small_redhf().train()
    all_feats = _small_feats(batch=2, requires_grad=True)
    c1, feats3 = all_feats[0], all_feats[1:]
    out = redhf(c1, feats3)
    assert out["p_hi"].shape == (2, 32, 32, 32)
    assert out["p3_prime"].shape == (2, 32, 16, 16)
    assert [tuple(x.shape) for x in out["query_feats"]] == [
        (2, 32, 16, 16), (2, 32, 8, 8), (2, 32, 4, 4)
    ]
    assert [tuple(x.shape) for x in out["mem_feats"]] == [
        (2, 32, 32, 32), (2, 32, 16, 16), (2, 32, 8, 8), (2, 32, 4, 4)
    ]
    assert out["egss_cls"].shape == (2, 4, 16, 16)
    assert out["egss_reg"].shape == (2, 4, 16, 16)
    loss = (
        out["p3_prime"].square().mean()
        + out["p_hi"].square().mean()
        + sum(x.square().mean() for x in out["query_feats"])
        + sum(x.square().mean() for x in out["mem_feats"])
    )
    loss.backward()
    assert all(f.grad is not None and torch.isfinite(f.grad).all() for f in all_feats)

    redhf.eval()
    with torch.no_grad():
        ev = redhf(c1.detach(), [f.detach() for f in feats3])
    assert "egss_cls" not in ev and "egss_reg" not in ev
    assert len(ev["query_feats"]) == 3 and len(ev["mem_feats"]) == 4
    assert torch.allclose(ev["query_feats"][0], ev["mem_feats"][1])

    # Ablation switches: EGSS off and FSQI off leave CSDF-only query features.
    off = _small_redhf(egss_enabled=False, fsqi_enabled=False).train()
    off_out = off(c1.detach(), [f.detach() for f in feats3])
    assert "egss_cls" not in off_out and "egss_reg" not in off_out
    assert off_out["mem_feats"] is None
    assert [tuple(x.shape) for x in off_out["query_feats"]] == [
        (2, 32, 16, 16), (2, 32, 8, 8), (2, 32, 4, 4)
    ]


def _make_small_transformer(mem=False, aux_loss=False):
    kwargs = dict(
        num_classes=2,
        hidden_dim=32,
        num_queries=4,
        feat_channels=[32, 32, 32],
        feat_strides=[8, 16, 32],
        num_levels=3,
        num_points=2,
        nhead=4,
        num_layers=1,
        dim_feedforward=64,
        dropout=0.0,
        num_denoising=0,
        reg_max=4,
        reg_scale=4.0,
        layer_scale=1,
        eval_spatial_size=[64, 64],
        aux_loss=aux_loss,
        box_mode="obb",
        angle_rep=3,
        use_gateway=False,
    )
    if mem:
        kwargs.update(mem_num_levels=4, mem_num_points=[2, 1, 1, 1])
    return DEIMTransformer(**kwargs)


def test_deim_transformer_mem_levels_and_forward():
    torch.manual_seed(5)
    base = _make_small_transformer(mem=False).eval()
    # Backward-compatible defaults: query/memory both 3-level.
    assert base.mem_num_levels == 3
    assert base.mem_num_points == [2, 2, 2]
    assert base.decoder.layers[0].cross_attn.num_levels == 3
    q = [torch.randn(1, 32, 8, 8), torch.randn(1, 32, 4, 4), torch.randn(1, 32, 2, 2)]
    with torch.no_grad():
        out_base = base(q)
    assert out_base["pred_logits"].shape == (1, 4, 2)
    assert out_base["pred_boxes"].shape == (1, 4, 5)

    fsqi = _make_small_transformer(mem=True, aux_loss=True).eval()
    assert fsqi.mem_num_levels == 4
    assert fsqi.num_levels == 3
    assert fsqi.mem_num_points == [2, 1, 1, 1]
    for layer in fsqi.decoder.layers:
        assert layer.cross_attn.num_levels == 4
        assert layer.cross_attn.num_points_list == [2, 1, 1, 1]
    assert len(fsqi.decoder.decouple_angle_layers) == 1
    for layer in fsqi.decoder.decouple_angle_layers:
        assert layer.cross_attn.num_levels == 4
        assert layer.cross_attn.num_points_list == [2, 1, 1, 1]
    mem = [torch.randn(1, 32, 16, 16)] + q
    with torch.no_grad():
        out_fsqi = fsqi(q, mem_feats=mem)
    assert out_fsqi["pred_logits"].shape == (1, 4, 2)
    assert out_fsqi["pred_boxes"].shape == (1, 4, 5)
    assert torch.isfinite(out_fsqi["pred_logits"]).all()

    # Training path with FSQI: gradients reach both query and memory levels.
    fsqi.train()
    q_tr = [x.clone().requires_grad_(True) for x in q]
    mem_tr = [x.clone().requires_grad_(True) for x in mem]
    out = fsqi(q_tr, mem_feats=mem_tr)
    assert "pred_logits" in out and "pred_boxes" in out
    assert "enc_aux_outputs" in out
    loss = out["pred_logits"].square().mean() + out["pred_boxes"].square().mean()
    # The decoder isolates query top-k content via detach; query features get
    # gradients through the encoder auxiliary output, while all four memory
    # levels get gradients through decoder cross-attention values.
    for aux in out["enc_aux_outputs"]:
        loss = loss + aux["pred_logits"].square().mean() + aux["pred_boxes"].square().mean()
    loss.backward()
    assert any(x.grad is not None and torch.isfinite(x.grad).all() for x in q_tr)
    assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in mem_tr)


def test_deim_redhf_optional_injection_and_outputs():
    class DummyBackbone4(nn.Module):
        def forward(self, x):
            b = x.shape[0]
            return (
                torch.randn(b, 8, 32, 32),
                torch.randn(b, 32, 16, 16),
                torch.randn(b, 32, 8, 8),
                torch.randn(b, 32, 4, 4),
            )

    class DummyEncoder(nn.Module):
        def forward(self, feats):
            return list(feats)

    class DummyDecoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.calls = []

        def forward(self, feats, targets=None, mem_feats=None):
            self.calls.append(
                (len(feats), [tuple(f.shape) for f in feats],
                 None if mem_feats is None else [tuple(f.shape) for f in mem_feats])
            )
            b = feats[0].shape[0]
            return {
                "pred_logits": torch.zeros(b, 1, 4),
                "pred_boxes": torch.zeros(b, 1, 5),
            }

    redhf = _small_redhf().train()
    dec = DummyDecoder()
    deim = DEIM(
        backbone=DummyBackbone4(),
        encoder=DummyEncoder(),
        decoder=dec,
        redhf=redhf,
    ).train()
    out = deim(torch.randn(1, 3, 32, 32))
    assert "egss_cls" in out and "egss_reg" in out
    assert out["egss_cls"].shape == (1, 4, 16, 16)
    assert out["egss_reg"].shape == (1, 4, 16, 16)
    dr = dec.calls[-1]
    assert dr[0] == 3 and len(dr[2]) == 4

    deim.eval()
    with torch.no_grad():
        out_eval = deim(torch.randn(1, 3, 32, 32))
    assert "egss_cls" not in out_eval and "egss_reg" not in out_eval
    assert dec.calls[-1][0] == 3 and len(dec.calls[-1][2]) == 4


def test_deim_criterion_adds_weighted_loss_egss_only_when_outputs_present():
    class _Matcher:
        def __call__(self, outputs, targets, epoch=0):
            return {
                "indices": [
                    (torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long))
                    for _ in targets
                ]
            }

    torch.manual_seed(6)
    crit = DEIMCriterion(
        matcher=_Matcher(),
        weight_dict={"loss_egss": 2.0},
        losses=[],
        num_classes=4,
        box_mode="obb",
        img_size=1024,
        egss_stride=8,
        egss_r_min=0.0,
        egss_r_max=16.0,
    )
    # Positive assignment requires a fine grid for a 80px target; use 32x32.
    cls = torch.randn(1, 4, 32, 32, requires_grad=True)
    reg = torch.randn(1, 4, 32, 32, requires_grad=True)
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.25, 0.0625, 0.0]]),
            "labels": torch.tensor([2]),
        }
    ]
    base_outputs = {
        "pred_logits": torch.zeros(1, 4, 4),
        "pred_boxes": torch.zeros(1, 4, 5),
        "aux_outputs": [],
        "enc_aux_outputs": [],
        "enc_meta": {"class_agnostic": False},
    }
    losses = crit(base_outputs, targets)
    assert losses == {}

    outputs = dict(base_outputs, egss_cls=cls, egss_reg=reg)
    losses = crit(outputs, targets)
    assert set(losses.keys()) == {"loss_egss"}
    expected = compute_egss_loss(
        cls, reg, targets, img_size=1024, num_classes=4, stride=8,
        r_min=0.0, r_max=16.0, cls_weight=1.0, reg_weight=0.10,
    )["loss_egss"] * 2.0
    assert torch.allclose(losses["loss_egss"], expected)
    losses["loss_egss"].backward()
    assert cls.grad is not None and torch.isfinite(cls.grad).all()
    assert reg.grad is not None and torch.isfinite(reg.grad).all()


def test_redhf_config_and_components_injection():
    from engine.core import YAMLConfig, create

    cfg = YAMLConfig(
        str(REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_redhf.yml")
    )
    g = cfg.global_cfg
    assert g["DEIM"]["redhf"] == "ReDHF"
    assert g["DINOv3STAsResAtten"]["return_4scale"] is True
    assert g["ReDHF"]["residual"] is True
    assert g["ReDHF"]["p1_expansion"] == 1.0 and g["ReDHF"]["p1_depth_mult"] == 1.0
    assert g["ReDHF"]["act"] == "silu"
    assert g["ReDHF"]["fsqi_enabled"] is True
    assert g["DEIMTransformer"]["mem_num_levels"] == 4
    assert list(g["DEIMTransformer"]["mem_num_points"]) == [8, 4, 4, 4]
    assert g["DEIMCriterion"]["weight_dict"]["loss_egss"] == 1.0
    assert g["DEIMCriterion"]["egss_r_max"] == 8.0
    # Both 8 and 16 remain selectable in the criterion schema.
    assert g["DEIMCriterion"]["egss_r_min"] == 0.0
    redhf = create("ReDHF", g)
    assert isinstance(redhf, ReDHF)
    assert isinstance(redhf.csdf.p1, torch.nn.Module)
    assert redhf.csdf.residual is True
    assert redhf.egss is not None
