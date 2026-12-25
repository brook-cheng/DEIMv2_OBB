"""Acceptance tests for direction-3 query-context refiner (QRefiner).

Direction 3 targets the initial decoder query/reference quality evidenced by
the enc query-selection diagnostics.  The optional QueryContextRefiner:
* samples an oriented 3x3 local context around each top-k initial reference
  box from all query levels (P3/P4/P5 in baseline);
* injects it into query content and predicts a residual on cx,cy,w,h logits;
* is zero-initialized so it is an exact identity at initialization;
* does not change backbone/encoder/decoder layers, query count, anchors, or
  P3/P4/P5 feature paths.
"""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from engine.deim.deim_decoder import DEIMTransformer
from engine.deim.query_refiner import QueryContextRefiner

REPO_ROOT = Path(__file__).resolve().parents[2]


def _small_refiner(hidden=8, num_levels=3):
    return QueryContextRefiner(
        hidden_dim=hidden, num_levels=num_levels, act="silu"
    )


def test_query_context_refiner_identity_init_and_shapes():
    torch.manual_seed(0)
    refiner = _small_refiner(hidden=8, num_levels=3)
    q = torch.randn(2, 5, 8)
    ref_5d = torch.randn(2, 5, 5)
    # [4,4] + [2,2] + [1,1] = 21 tokens
    memory = torch.randn(2, 21, 8)
    shapes = [[4, 4], [2, 2], [1, 1]]
    q_out, ref_out = refiner(q, ref_5d, memory, shapes)
    assert q_out.shape == q.shape
    assert ref_out.shape == ref_5d.shape
    assert torch.allclose(q_out, q)
    assert torch.allclose(ref_out, ref_5d)

    # HBB-style 4-D boxes also keep angle-less geometry / shape.
    ref_4d = torch.randn(2, 5, 4)
    q_out4, ref_out4 = refiner(q, ref_4d, memory, shapes)
    assert q_out4.shape == q.shape and ref_out4.shape == ref_4d.shape
    assert torch.allclose(q_out4, q)
    assert torch.allclose(ref_out4, ref_4d)


def test_query_context_refiner_nonzero_residual_and_backward():
    torch.manual_seed(1)
    refiner = _small_refiner(hidden=8, num_levels=3)
    q = torch.randn(1, 4, 8, requires_grad=True)
    ref = torch.randn(1, 4, 5, requires_grad=True)
    memory = torch.randn(1, 21, 8, requires_grad=True)
    shapes = [[4, 4], [2, 2], [1, 1]]
    # Non-zero final layers make the residual adapter observable.
    with torch.no_grad():
        refiner.q_fc2.weight.normal_(0.0, 0.2)
        refiner.q_fc2.bias.normal_(0.0, 0.1)
        refiner.box_fc2.weight.normal_(0.0, 0.2)
        refiner.box_fc2.bias.normal_(0.0, 0.1)
    q_out, ref_out = refiner(q, ref, memory, shapes)
    assert torch.isfinite(q_out).all() and torch.isfinite(ref_out).all()
    assert not torch.allclose(q_out, q, atol=1e-6)
    assert not torch.allclose(ref_out, ref, atol=1e-6)
    # Angle (fifth dim) is untouched by the box residual.
    assert torch.allclose(ref_out[..., 4], ref[..., 4])
    (q_out.square().mean() + ref_out.square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in refiner.parameters() if p.requires_grad)
    assert memory.grad is not None and torch.isfinite(memory.grad).all()


def _make_small_transformer(query_refiner=False, aux_loss=False, num_denoising=0):
    return DEIMTransformer(
        num_classes=4,
        hidden_dim=32,
        num_queries=4,
        feat_channels=[32, 32, 32],
        feat_strides=[8, 16, 32],
        num_levels=3,
        num_points=2,
        nhead=4,
        num_layers=2,
        dim_feedforward=64,
        dropout=0.0,
        num_denoising=num_denoising,
        reg_max=4,
        reg_scale=4.0,
        layer_scale=1,
        eval_spatial_size=[64, 64],
        aux_loss=aux_loss,
        box_mode="obb",
        angle_rep=3,
        use_gateway=False,
        query_refiner=query_refiner,
    )


def test_transformer_query_refiner_exact_identity_at_init():
    torch.manual_seed(2)
    base = _make_small_transformer(query_refiner=False).eval()
    qr = _make_small_transformer(query_refiner=True).eval()
    assert base.query_refiner is None
    assert qr.query_refiner is not None
    assert base.query_refiner_enabled is False and qr.query_refiner_enabled is True
    # Load all baseline weights; only the new zero-init adapter is absent.
    missing, unexpected = qr.load_state_dict(base.state_dict(), strict=False)
    assert unexpected == []
    assert missing and all(k.startswith("query_refiner.") for k in missing)

    feats = [torch.randn(1, 32, 8, 8), torch.randn(1, 32, 4, 4), torch.randn(1, 32, 2, 2)]
    with torch.no_grad():
        out_base = base(feats)
        out_qr = qr(feats)
    assert out_base["pred_logits"].shape == out_qr["pred_logits"].shape == (1, 4, 4)
    assert out_base["pred_boxes"].shape == out_qr["pred_boxes"].shape == (1, 4, 5)
    assert torch.allclose(out_base["pred_logits"], out_qr["pred_logits"], atol=1e-6)
    assert torch.allclose(out_base["pred_boxes"], out_qr["pred_boxes"], atol=1e-6)


def test_transformer_query_refiner_trains_and_preserves_interface():
    torch.manual_seed(3)
    qr = _make_small_transformer(query_refiner=True, aux_loss=False, num_denoising=0).train()
    feats = [torch.randn(1, 32, 8, 8), torch.randn(1, 32, 4, 4), torch.randn(1, 32, 2, 2)]
    out = qr(feats)
    assert set(["pred_logits", "pred_boxes"]).issubset(out.keys())
    assert qr.num_levels == 3
    assert qr.query_refiner.num_levels == 3
    loss = out["pred_logits"].square().mean() + out["pred_boxes"].square().mean()
    loss.backward()
    # Last zero-init layers receive gradients from the main decoder loss;
    # earlier layers are wired and become trainable after the first update.
    grad_params = [
        n for n, p in qr.query_refiner.named_parameters()
        if p.grad is not None and torch.isfinite(p.grad).all()
    ]
    assert any(n.endswith("q_fc2.weight") for n in grad_params)
    assert any(n.endswith("box_fc2.weight") for n in grad_params)


def test_qrefiner_config_and_no_side_effects_on_baseline():
    from engine.core import YAMLConfig

    baseline = YAMLConfig(
        str(REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml")
    ).global_cfg
    assert baseline["DEIMTransformer"].get("query_refiner") in (None, False)
    cfg = YAMLConfig(
        str(REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d3_qrefiner.yml")
    )
    g = cfg.global_cfg
    assert g["DEIMTransformer"]["query_refiner"] is True
    assert g["DEIMTransformer"]["query_refiner_act"] == "silu"
    assert g["DEIMTransformer"]["box_mode"] == "obb"
    assert g["DEIMTransformer"]["angle_rep"] == 3
    assert str(g["output_dir"]).endswith("dota15_cls6_s_fz_d3_qrefiner")
    # Direction-3 config must not enable direction-1/2 modules.
    assert g["DEIM"].get("redhf") in (None, "")
    assert g["DEIM"]["encoder"] == "HybridEncoder"
    assert g["DEIM"]["resampler"] in (None, "")
