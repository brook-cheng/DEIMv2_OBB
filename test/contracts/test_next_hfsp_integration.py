"""Integration contract tests for scheme D7: HFSPAdapter post-encoder wiring."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from engine.core import YAMLConfig, create
from engine.deim.deim import DEIM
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


def test_d7_deim_hfsp_optional_identity_and_applied_after_encoder():
    torch.manual_seed(0)
    x = _feats(0)
    dec0 = _RecordingDecoder()
    base = DEIM(
        backbone=_IdentityBackbone(), encoder=_IdentityEncoder(), decoder=dec0
    )
    assert base.hfsp is None
    out0 = base(x)
    assert torch.allclose(out0["pred_logits"], x[0].mean(dim=(1, 2, 3)).view(-1, 1))

    dec1 = _RecordingDecoder()
    adapter = HFSPAdapter(
        hidden_dim=8, num_levels=3, kernel_size=3, reduction=2, act="silu"
    )
    model = DEIM(
        backbone=_IdentityBackbone(),
        encoder=_IdentityEncoder(),
        decoder=dec1,
        hfsp=adapter,
    )
    assert model.hfsp is adapter
    out1 = model(x)
    assert len(dec1.last_feats) == 3
    for a, b in zip(dec0.last_feats, dec1.last_feats):
        assert a.shape == b.shape and torch.allclose(a, b)
    assert torch.allclose(out0["pred_logits"], out1["pred_logits"])

    # Activate residual projections: decoder must receive the adapted features.
    with torch.no_grad():
        for proj in adapter.residual_projections():
            proj.weight.zero_()
            proj.bias.fill_(0.05)
    out2 = model(x)
    changed = any(
        not torch.allclose(a, b) for a, b in zip(dec0.last_feats, dec1.last_feats)
    )
    assert changed
    # HFP + SDP (+ optional top-down fusion) each add their zero-init bias
    # offset after perturbation, so P3 changes by a positive multiple of 0.05.
    diff = dec1.last_feats[0] - dec0.last_feats[0]
    assert float(diff.min()) > 0.049 and torch.isfinite(diff).all()
    assert torch.isfinite(out2["pred_logits"]).all()


def test_d7_config_builds_hfsp_adapter_and_keeps_baseline_unchanged():
    cfg = YAMLConfig(
        str(REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d7_hfsp.yml")
    ).global_cfg
    assert cfg["DEIM"]["hfsp"] == "HFSPAdapter"
    for key in ("backbone", "encoder", "decoder"):
        assert key in cfg["DEIM"], f"DEIM missing inherited key {key}"
    hcfg = cfg["HFSPAdapter"]
    assert hcfg["hidden_dim"] == 192 and hcfg["num_levels"] == 3
    assert hcfg["kernel_size"] == 5 and hcfg["use_sdp"] is True
    adapter = create("HFSPAdapter", cfg)
    assert isinstance(adapter, HFSPAdapter)
    assert sum(p.numel() for p in adapter.parameters()) < 300_000
    assert cfg["output_dir"].endswith("dota15_cls6_s_fz_d7_hfsp")
    base_text = (
        REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml"
    ).read_text(encoding="utf-8")
    assert "HFSPAdapter" not in base_text
    assert "hfsp" not in base_text
