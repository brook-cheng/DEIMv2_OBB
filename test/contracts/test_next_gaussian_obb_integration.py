"""Integration contract tests for scheme D4: Gaussian-OBB matching/loss.

Run through the project test runner (stubs only unrelated third-party modules):
the module-level Gaussian tests live in ``test_next_gaussian_obb.py``.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch

from engine.core import YAMLConfig
from engine.deim.deim_criterion import DEIMCriterion
from engine.deim.matcher import HungarianMatcher

REPO_ROOT = Path(__file__).resolve().parents[2]


def _boxes(seed=0, n=6, tiny=True):
    g = torch.Generator().manual_seed(seed)
    wh = 0.005 + 0.02 * torch.rand(n, 2, generator=g) if tiny else (
        0.05 + 0.2 * torch.rand(n, 2, generator=g)
    )
    cx = 0.15 + 0.7 * torch.rand(n, generator=g)
    cy = 0.15 + 0.7 * torch.rand(n, generator=g)
    th = (torch.rand(n, generator=g) - 0.5) * math.pi
    return torch.stack([cx, cy, wh[:, 0], wh[:, 1], th], dim=-1)


def _targets(seed=0, n=6):
    g = torch.Generator().manual_seed(seed + 11)
    b = _boxes(seed, n)
    b[:, 1] = 0.15 + 0.7 * torch.rand(n, generator=g)
    return [{"labels": torch.zeros(n, dtype=torch.long), "boxes": b}]


def _matcher(**kwargs):
    wd = {"cost_class": 2, "cost_bbox": 5, "cost_probiou": 5, "cost_angle": 3}
    return HungarianMatcher(
        weight_dict=wd,
        use_focal_loss=True,
        box_mode="obb",
        img_size=1024,
        iou_order_alpha=4.0,
        **kwargs,
    )


def test_d4_matcher_disabled_is_default_and_enabled_is_valid():
    torch.manual_seed(0)
    outputs = {
        "pred_logits": torch.randn(1, 6, 4),
        "pred_boxes": _boxes(1, 6).unsqueeze(0),
    }
    targets = _targets(1, 6)
    default = _matcher()
    off = _matcher(cost_gaussian=0.0)
    on = _matcher(cost_gaussian=2.0, gaussian_size_norm=0.03)
    assert default.cost_gaussian == 0.0 and off.cost_gaussian == 0.0
    assert on.cost_gaussian == 2.0 and on.gaussian_size_norm == 0.03
    i0 = default(outputs, targets)["indices"]
    i1 = off(outputs, targets)["indices"]
    i2 = on(outputs, targets)["indices"]
    for a, b in zip(i0, i1):
        assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    (r, c) = i2[0]
    assert r.numel() == c.numel() == 6
    assert r.unique().numel() == r.numel() and c.unique().numel() == c.numel()


def test_d4_criterion_gaussian_loss_is_finite_and_optional():
    torch.manual_seed(0)
    pred = _boxes(2, 4).clone().requires_grad_(True)
    tgt = pred.detach().clone()
    targets = [{"labels": torch.zeros(4, dtype=torch.long), "boxes": tgt}]
    outputs = {"pred_boxes": pred.unsqueeze(0)}
    indices = [(torch.arange(4), torch.arange(4))]
    matcher = _matcher()
    common = dict(
        matcher=matcher,
        weight_dict={
            "loss_bbox": 1.0,
            "loss_probiou": 1.0,
            "loss_angle": 1.0,
            "loss_gaussian": 2.0,
        },
        losses=["boxes"],
        box_mode="obb",
        use_yolo_probiou=True,
        use_yolo_angle=True,
        keep_kld=False,
        obbox_rep_dim=5,
        img_size=1024,
    )
    base = DEIMCriterion(**common)
    assert base.use_gaussian_loss is False
    out0 = base.get_loss("boxes", outputs, targets, indices, 4.0)
    assert "loss_gaussian" not in out0

    crit = DEIMCriterion(
        **common,
        use_gaussian_loss=True,
        gaussian_size_norm=0.03,
    )
    out = crit.get_loss("boxes", outputs, targets, indices, 4.0)
    assert "loss_gaussian" in out
    assert out["loss_gaussian"].shape == ()
    assert torch.isfinite(out["loss_gaussian"])
    assert abs(float(out["loss_gaussian"].detach())) < 1e-5  # GT matched predictions
    out["loss_gaussian"].backward()
    assert pred.grad is not None and torch.isfinite(pred.grad).all()

    # Shifted predictions must increase the loss; gradients remain finite.
    pred2 = (pred.detach().clone() + torch.tensor([0.01, 0.0, 0.0, 0.0, 0.0]))
    pred2.requires_grad_(True)
    out2 = crit.get_loss("boxes", {"pred_boxes": pred2.unsqueeze(0)}, targets, indices, 4.0)
    assert torch.isfinite(out2["loss_gaussian"])
    assert float(out2["loss_gaussian"].detach()) > float(out["loss_gaussian"].detach())
    out2["loss_gaussian"].backward()
    assert pred2.grad is not None and torch.isfinite(pred2.grad).all()


def test_d4_config_enables_gaussian_without_touching_baseline():
    cfg = YAMLConfig(
        str(REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d4_gauss.yml")
    ).global_cfg
    crit = cfg["DEIMCriterion"]
    assert crit["use_gaussian_loss"] is True
    assert float(crit["gaussian_size_norm"]) == 0.03
    assert float(crit["weight_dict"]["loss_gaussian"]) == 2.0
    assert float(crit["matcher"]["cost_gaussian"]) == 2.0
    assert float(crit["matcher"]["gaussian_size_norm"]) == 0.03
    assert cfg["output_dir"].endswith("dota15_cls6_s_fz_d4_gauss")
    base_text = (
        REPO_ROOT / "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml"
    ).read_text(encoding="utf-8")
    assert "use_gaussian_loss" not in base_text
    assert "cost_gaussian" not in base_text
