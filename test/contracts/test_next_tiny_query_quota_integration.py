"""Integration contract tests for scheme D5: DPGS-inspired tiny query quota."""

from __future__ import annotations

from pathlib import Path

import torch

from engine.core import YAMLConfig
from engine.deim.deim_decoder import DEIMTransformer
import engine.deim.deim_decoder as decoder_mod

REPO_ROOT = Path(__file__).resolve().parents[2]


def _make_transformer(**kwargs):
    torch.manual_seed(1234)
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
        num_denoising=0,
        reg_max=4,
        reg_scale=4.0,
        layer_scale=1,
        eval_spatial_size=[64, 64],
        aux_loss=False,
        box_mode="obb",
        angle_rep=3,
        use_gateway=False,
        **kwargs,
    ).eval()


def _feats(seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(1, 32, h, w, generator=g) for h, w in ((8, 8), (4, 4), (2, 2))]


def test_d5_default_path_unchanged_and_quota_path_runs():
    torch.manual_seed(7)
    default = _make_transformer()
    omitted = _make_transformer(tiny_query_quota=False)
    assert default.tiny_query_quota_enabled is False
    assert omitted.tiny_query_quota_enabled is False
    with torch.no_grad():
        o0 = default(_feats(0))
        o1 = omitted(_feats(0))
    assert torch.allclose(o0["pred_logits"], o1["pred_logits"])
    assert torch.allclose(o0["pred_boxes"], o1["pred_boxes"])
    assert o0["pred_boxes"].shape == (1, 4, 5)

    torch.manual_seed(7)
    quota = _make_transformer(
        tiny_query_quota=True,
        tiny_query_ratio=0.25,
        tiny_query_size_threshold=0.08,
    ).eval()
    assert quota.tiny_query_quota_enabled is True
    assert quota.tiny_query_ratio == 0.25
    assert quota.tiny_query_size_threshold == 0.08
    called = {}
    orig = decoder_mod.allocate_tiny_quota_indices

    def wrapped(enc_scores, anchors, topk, **kw):
        out = orig(enc_scores, anchors, topk, **kw)
        called["args"] = (tuple(enc_scores.shape), tuple(anchors.shape), topk, dict(kw))
        return out

    decoder_mod.allocate_tiny_quota_indices = wrapped
    try:
        with torch.no_grad():
            oq = quota(_feats(0))
    finally:
        decoder_mod.allocate_tiny_quota_indices = orig
    assert called.get("args") is not None
    _, _, topk, kw = called["args"]
    assert topk == 4
    assert kw == {"tiny_ratio": 0.25, "size_threshold": 0.08}
    assert oq["pred_logits"].shape == (1, 4, 4)
    assert oq["pred_boxes"].shape == (1, 4, 5)
    assert torch.isfinite(oq["pred_logits"]).all() and torch.isfinite(oq["pred_boxes"]).all()


def test_d5_invalid_options_raise():
    for kwargs in (
        dict(tiny_query_quota=True, tiny_query_ratio=-0.1),
        dict(tiny_query_quota=True, tiny_query_size_threshold=0.0),
        dict(tiny_query_quota=True, query_select_method="agnostic"),
    ):
        try:
            _make_transformer(**kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")
    # A ratio of 0 is valid and behaves as no reserved quota.
    m = _make_transformer(tiny_query_quota=True, tiny_query_ratio=0.0)
    with torch.no_grad():
        o = m(_feats(0))
    assert o["pred_boxes"].shape == (1, 4, 5)


def test_d5_config_enables_quota_and_baseline_text_unchanged():
    cfg = YAMLConfig(
        str(REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d5_dpgs.yml")
    ).global_cfg
    dt = cfg["DEIMTransformer"]
    assert dt["tiny_query_quota"] is True
    assert float(dt["tiny_query_ratio"]) == 0.25
    assert float(dt["tiny_query_size_threshold"]) == 0.08
    assert cfg["output_dir"].endswith("dota15_cls6_s_fz_d5_dpgs")
    base_text = (
        REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml"
    ).read_text(encoding="utf-8")
    assert "tiny_query_quota" not in base_text
    assert "tiny_query_ratio" not in base_text
