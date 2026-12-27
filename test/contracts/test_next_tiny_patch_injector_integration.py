"""Integration contract tests for scheme D6: TASI shallow patch injection."""

from __future__ import annotations

from pathlib import Path

import torch

from engine.core import YAMLConfig
from engine.deim.deim_decoder import DEIMTransformer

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


def test_d6_zero_init_identity_and_nonzero_residual():
    torch.manual_seed(7)
    base = _make_transformer()
    tasi = _make_transformer(
        tiny_patch_inject=True,
        tiny_patch_level=0,
        tiny_patch_kernel=3,
        tiny_patch_act="silu",
    )
    missing = tasi.load_state_dict(base.state_dict(), strict=False)
    assert all(k.startswith("tiny_patch_injector.") for k in missing.missing_keys)
    assert not missing.unexpected_keys
    assert tasi.tiny_patch_inject_enabled is True
    assert tasi.tiny_patch_injector is not None
    with torch.no_grad():
        o_base = base(_feats(0))
        o_tasi = tasi(_feats(0))
    assert torch.allclose(o_base["pred_logits"], o_tasi["pred_logits"], atol=1e-5)
    assert torch.allclose(o_base["pred_boxes"], o_tasi["pred_boxes"], atol=1e-5)

    with torch.no_grad():
        tasi.tiny_patch_injector.fc2.weight.normal_(0.0, 0.2)
        tasi.tiny_patch_injector.fc2.bias.normal_(0.0, 0.05)
        o_changed = tasi(_feats(0))
    assert torch.isfinite(o_changed["pred_logits"]).all()
    assert torch.isfinite(o_changed["pred_boxes"]).all()
    assert not torch.allclose(o_base["pred_logits"], o_changed["pred_logits"], atol=1e-6) or (
        not torch.allclose(o_base["pred_boxes"], o_changed["pred_boxes"], atol=1e-6)
    )


def test_d6_uses_quota_mask_when_combined_with_d5():
    torch.manual_seed(7)
    m = _make_transformer(
        tiny_patch_inject=True,
        tiny_patch_level=0,
        tiny_patch_kernel=3,
        tiny_patch_act="silu",
        tiny_query_quota=True,
        tiny_query_ratio=0.25,
        tiny_query_size_threshold=0.08,
    ).eval()
    seen = {}
    inj = m.tiny_patch_injector
    orig_forward = inj.forward

    def wrapped(content, ref_unact, memory, spatial_shapes, tiny_mask=None):
        seen["mask"] = tiny_mask
        return orig_forward(content, ref_unact, memory, spatial_shapes, tiny_mask)

    inj.forward = wrapped
    try:
        with torch.no_grad():
            out = m(_feats(0))
    finally:
        inj.forward = orig_forward
    assert "mask" in seen and seen["mask"] is not None
    assert seen["mask"].shape == (1, 4)
    assert seen["mask"].dtype == torch.bool
    assert int(seen["mask"].sum()) == 1  # round(4 * 0.25)
    assert out["pred_boxes"].shape == (1, 4, 5)
    assert torch.isfinite(out["pred_boxes"]).all()


def test_d6_invalid_options_and_config():
    for kw in (
        dict(tiny_patch_inject=True, tiny_patch_level=9),
        dict(tiny_patch_inject=True, tiny_patch_kernel=0),
        dict(tiny_patch_inject=True, tiny_patch_act="bad"),
        dict(tiny_patch_inject=True, tiny_patch_min_half=0.0),
    ):
        try:
            _make_transformer(**kw)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kw}")
    cfg = YAMLConfig(
        str(REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d6_tasi.yml")
    ).global_cfg
    dt = cfg["DEIMTransformer"]
    assert dt["tiny_patch_inject"] is True
    assert dt["tiny_patch_level"] == 0
    assert dt["tiny_patch_kernel"] == 3
    assert dt["tiny_patch_act"] == "silu"
    assert cfg["output_dir"].endswith("dota15_cls6_s_fz_d6_tasi")
    base_text = (
        REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml"
    ).read_text(encoding="utf-8")
    assert "tiny_patch_inject" not in base_text
