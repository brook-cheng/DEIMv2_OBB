"""Integration contract tests for scheme D8: FBRTAdapter post-encoder wiring."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from engine.core import YAMLConfig, create
from engine.deim.deim import DEIM
from engine.deim.fbrt_adapter import FBRTAdapter
from engine.deim.hfsp import HFSPAdapter

REPO_ROOT = Path(__file__).resolve().parents[2]


class _IdentityBackbone(nn.Module):
    def forward(self, x):
        return x


class _IdentityEncoder(nn.Module):
    def forward(self, feats):
        return list(feats)


class _RecordingDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.last_feats = None

    def forward(self, feats, targets=None, mem_feats=None):
        self.last_feats = [f.detach().clone() for f in feats]
        v = feats[0].mean(dim=(1, 2, 3))
        return {"pred_logits": v.view(-1, 1), "pred_boxes": v.view(-1, 1)}


def _feats(seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(2, 8, h, w, generator=g) for h, w in ((8, 8), (4, 4), (2, 2))]


def test_d8_deim_fbrt_optional_identity_and_applied_after_encoder():
    torch.manual_seed(0)
    x = _feats(0)
    dec0 = _RecordingDecoder()
    base = DEIM(
        backbone=_IdentityBackbone(), encoder=_IdentityEncoder(), decoder=dec0
    )
    assert base.fbrt is None
    out0 = base(x)
    assert torch.allclose(out0["pred_logits"], x[0].mean(dim=(1, 2, 3)).view(-1, 1))

    dec1 = _RecordingDecoder()
    adapter = FBRTAdapter(
        hidden_dim=8,
        num_levels=3,
        kernel_sizes=(1, 3, 5),
        reduction=2,
        act="silu",
    )
    model = DEIM(
        backbone=_IdentityBackbone(),
        encoder=_IdentityEncoder(),
        decoder=dec1,
        fbrt=adapter,
    )
    assert model.fbrt is adapter
    out1 = model(x)
    assert len(dec1.last_feats) == 3
    for a, b in zip(dec0.last_feats, dec1.last_feats):
        assert a.shape == b.shape and torch.allclose(a, b)
    assert torch.allclose(out0["pred_logits"], out1["pred_logits"])

    with torch.no_grad():
        for proj in adapter.residual_projections():
            proj.weight.zero_()
            proj.bias.fill_(0.05)
    out2 = model(x)
    changed = any(
        not torch.allclose(a, b) for a, b in zip(dec0.last_feats, dec1.last_feats)
    )
    assert changed
    diff = dec1.last_feats[0] - dec0.last_feats[0]
    assert float(diff.min()) > 0.049 and torch.isfinite(diff).all()
    assert torch.isfinite(out2["pred_logits"]).all()


def test_d8_hfsp_and_fbrt_are_mutually_exclusive_adapters():
    torch.manual_seed(0)
    hfsp = HFSPAdapter(hidden_dim=8, num_levels=3, kernel_size=3)
    fbrt = FBRTAdapter(hidden_dim=8, num_levels=3, kernel_sizes=(1, 3))
    try:
        DEIM(
            backbone=_IdentityBackbone(),
            encoder=_IdentityEncoder(),
            decoder=_RecordingDecoder(),
            hfsp=hfsp,
            fbrt=fbrt,
        )
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when both hfsp and fbrt are set")


def test_d8_config_builds_fbrt_adapter_and_keeps_baseline_unchanged():
    cfg = YAMLConfig(
        str(REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d8_fbrt.yml")
    ).global_cfg
    assert cfg["DEIM"]["fbrt"] == "FBRTAdapter"
    for key in ("backbone", "encoder", "decoder"):
        assert key in cfg["DEIM"], f"DEIM missing inherited key {key}"
    fcfg = cfg["FBRTAdapter"]
    assert fcfg["hidden_dim"] == 192 and fcfg["num_levels"] == 3
    assert list(fcfg["kernel_sizes"]) == [1, 3, 5]
    assert fcfg["zero_init"] is True
    adapter = create("FBRTAdapter", cfg)
    assert isinstance(adapter, FBRTAdapter)
    nparams = sum(p.numel() for p in adapter.parameters())
    assert nparams == 356_841, nparams
    assert cfg["output_dir"].endswith("dota15_cls6_s_fz_d8_fbrt")
    base_text = (
        REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml"
    ).read_text(encoding="utf-8")
    assert "FBRTAdapter" not in base_text
    assert "fbrt" not in base_text
