"""Contract/acceptance tests for direction-1 scheme-2 (LtD-OBB deformer).

Run in the training/test environment:
    pytest test/contracts/test_direction1_input_deformer.py -v
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from engine.deim.deim import DEIM
from engine.deim.deim_criterion import DEIMCriterion
from engine.deim.obb_ops import probiou
from engine.deim.resampler_net import DensityNet, ResamplerNet


def _identity_grid(h, w):
    ys = 2.0 * (torch.arange(h, dtype=torch.float32) + 0.5) / h - 1.0
    xs = 2.0 * (torch.arange(w, dtype=torch.float32) + 0.5) / w - 1.0
    return torch.stack(
        (xs.view(1, w).expand(h, w), ys.view(h, 1).expand(h, w)), dim=-1
    )


def _make_small_net(**kwargs):
    defaults = dict(
        out_size=32,
        density_size=16,
        filters=8,
        sigma_k=2.0,
        prior="gaussian",
        prior_beta=0.5,
        prior_raster_size=32,
        boundary_blur_sigma=1.0,
        box_iters=10,
    )
    defaults.update(kwargs)
    return ResamplerNet(**defaults)


def test_density_net_zero_init_uniform_and_gradients():
    torch.manual_seed(0)
    net = DensityNet(density_size=(16, 16), filters=8)
    net.train()
    x = torch.randn(2, 3, 32, 32)
    d = net(x)
    assert d.shape == (2, 1, 16, 16)
    assert torch.isfinite(d).all()
    assert torch.allclose(d.flatten(1).sum(1), torch.ones(2), atol=1e-5)
    # zero-initialized last 1x1 -> exactly uniform softmax
    assert torch.allclose(d, torch.full_like(d, 1.0 / (16 * 16)), atol=1e-6)

    loss = (d * torch.randn_like(d)).sum()
    loss.backward()
    assert net.out_conv.weight.grad is not None
    assert torch.isfinite(net.out_conv.weight.grad).all()
    assert net.stem[0].weight.grad is not None
    assert torch.isfinite(net.stem[0].weight.grad).all()


def test_uniform_density_builds_identity_grid_and_sampled_image():
    torch.manual_seed(1)
    net = _make_small_net(out_size=32, density_size=32, sigma_k=2.0)
    net.eval()
    d = torch.full((2, 1, 32, 32), 1.0 / (32 * 32))
    grid = net.build_sampling_grid(d, output_size=(32, 32))
    assert grid.shape == (2, 2, 32, 32)
    expected = _identity_grid(32, 32)
    assert torch.allclose(grid[:, 0], expected[..., 0].unsqueeze(0), atol=1e-4)
    assert torch.allclose(grid[:, 1], expected[..., 1].unsqueeze(0), atol=1e-4)

    # zero-init DensityNet also gives near-identity sampling of the image.
    x = torch.randn(2, 3, 32, 32)
    with torch.no_grad():
        out = net(x)
    assert torch.allclose(out["x"], x, atol=1e-4)


def test_box_geometry_identity_and_random_grid_roundtrip():
    torch.manual_seed(2)
    net = _make_small_net(out_size=32, density_size=32, sigma_k=2.0)
    net.eval()
    boxes = torch.tensor(
        [[0.5, 0.5, 0.25, 0.10, 0.30], [0.25, 0.3, 0.12, 0.05, 0.0]],
        dtype=torch.float32,
    )
    ident = net.build_sampling_grid(
        torch.full((1, 1, 32, 32), 1.0 / (32 * 32)), output_size=(32, 32)
    )[0]
    wb = net.boxes_to_warped(boxes, ident)
    back = net.boxes_to_input(wb, ident)
    assert torch.allclose(wb, boxes, atol=1e-4)
    assert torch.allclose(back, boxes, atol=1e-4)

    # non-trivial smooth density -> non-identity grid; roundtrip IoU stays high
    logits = torch.randn(1, 1, 32, 32) * 0.4
    d = F.softmax(logits.flatten(1), dim=1).reshape(1, 1, 32, 32)
    grid = net.build_sampling_grid(d, output_size=(32, 32))[0]
    wb2 = net.boxes_to_warped(boxes, grid)
    back2 = net.boxes_to_input(wb2, grid)
    assert torch.isfinite(wb2).all() and torch.isfinite(back2).all()
    iou = probiou(back2, boxes).min().item()
    assert iou > 0.99, f"roundtrip IoU too low: {iou}"

    empty = torch.zeros((0, 5))
    assert net.boxes_to_warped(empty, grid).shape == (0, 5)
    assert net.boxes_to_input(empty, grid).shape == (0, 5)


def test_box_priors_gaussian_boundary_mixed_and_empty():
    net = _make_small_net(
        out_size=32,
        density_size=32,
        prior_raster_size=64,
        boundary_blur_sigma=1.0,
    )
    boxes = torch.tensor(
        [[0.75, 0.25, 0.20, 0.10, 0.35], [0.25, 0.70, 0.12, 0.08, 0.0]],
        dtype=torch.float32,
    )
    for mode in ("gaussian", "center", "boundary", "mixed"):
        dt = net.density_target_from_boxes(boxes, mode)
        assert dt.shape == (1, 32, 32), (mode, dt.shape)
        assert torch.isfinite(dt).all(), mode
        assert (dt >= 0).all(), mode
        assert abs(dt.sum().item() - 1.0) < 1e-5, (mode, dt.sum().item())

    single = torch.tensor([[0.75, 0.25, 0.20, 0.10, 0.0]])
    dt = net.density_target_from_boxes(single, "gaussian")[0]
    idx = int(dt.argmax().item())
    row, col = idx // 32, idx % 32
    assert abs((col + 0.5) / 32.0 - 0.75) < 0.08
    assert abs((row + 0.5) / 32.0 - 0.25) < 0.08

    empty = torch.zeros((0, 5))
    for mode in ("gaussian", "boundary", "mixed"):
        z = net.density_target_from_boxes(empty, mode)
        assert z.shape == (1, 32, 32) and z.abs().sum().item() == 0.0

    # tiny box has no rasterized pixels -> boundary falls back to center Gaussian
    tiny = torch.tensor([[0.5, 0.5, 1e-4, 1e-3, 0.3]])
    tb = net.density_target_from_boxes(tiny, "boundary")
    assert tb.shape == (1, 32, 32) and torch.isfinite(tb).all()
    assert abs(tb.sum().item() - 1.0) < 1e-5

    c = net.density_target_from_boxes(boxes, "gaussian")
    b = net.density_target_from_boxes(boxes, "boundary")
    m = net.density_target_from_boxes(boxes, "mixed")
    beta = net.prior_beta
    expected = (1 - beta) * c + beta * b
    expected = expected / expected.sum().clamp_min(1e-12)
    assert torch.allclose(m, expected, atol=1e-5)


def test_resampler_forward_training_eval_and_backprop():
    torch.manual_seed(3)
    net = _make_small_net(out_size=32, density_size=16, sigma_k=2.0)
    net.train()
    x = torch.randn(2, 3, 32, 32, requires_grad=True)
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.3]]),
            "labels": torch.tensor([0]),
            "orig_size": torch.tensor([64, 64]),
        },
        {
            "boxes": torch.zeros((0, 5)),
            "labels": torch.zeros((0,), dtype=torch.long),
            "orig_size": torch.tensor([64, 64]),
        },
    ]
    orig_boxes = targets[0]["boxes"].clone()
    out = net(x, targets)
    assert set(out.keys()) >= {
        "x",
        "grid",
        "density",
        "targets",
        "density_target",
        "density_valid",
    }
    assert out["x"].shape == (2, 3, 32, 32)
    assert out["grid"].shape == (2, 2, 32, 32)
    assert out["density"].shape == (2, 1, 16, 16)
    assert out["density_target"].shape == (2, 1, 16, 16)
    assert out["density_valid"].tolist() == [1.0, 0.0]
    assert torch.allclose(out["density_target"][1], torch.zeros_like(out["density_target"][1]))
    assert abs(out["density_target"][0].sum().item() - 1.0) < 1e-5
    assert out["targets"][0]["boxes"].shape == (1, 5)
    assert torch.allclose(targets[0]["boxes"], orig_boxes)  # inputs not mutated
    assert out["targets"][1]["boxes"].shape == (0, 5)

    # image sampling path must backprop through grid -> density net.
    loss = out["x"].square().mean() + (
        out["density"] * torch.randn_like(out["density"])
    ).sum()
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    assert net.density_net.out_conv.weight.grad is not None
    assert torch.isfinite(net.density_net.out_conv.weight.grad).all()
    assert net.density_net.stem[0].weight.grad is not None
    assert torch.isfinite(net.density_net.stem[0].weight.grad).all()

    net.eval()
    with torch.no_grad():
        out_eval = net(x.detach(), targets)
    assert set(out_eval.keys()) == {"x", "grid", "density"}
    assert out_eval["x"].shape == (2, 3, 32, 32)


class _Identity(nn.Module):
    def forward(self, x):
        return x


class _DummyDecoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer(
            "boxes",
            torch.tensor(
                [[[0.5, 0.5, 0.2, 0.1, 0.3], [0.25, 0.3, 0.08, 0.04, 0.0]]]
            ),
        )
        self.seen_targets = None

    def forward(self, x, targets=None):
        b = x.shape[0]
        out = {
            "pred_logits": torch.zeros(b, 2, 2),
            "pred_boxes": self.boxes.expand(b, -1, -1).clone(),
        }
        if targets is not None:
            self.seen_targets = targets
            out["aux_outputs"] = []
        return out


def test_deim_wiring_training_eval_mapping_and_criterion():
    torch.manual_seed(4)
    rnet = _make_small_net(out_size=32, density_size=16, sigma_k=2.0)
    # make grid non-identity so the eval mapping is actually exercised
    with torch.no_grad():
        rnet.density_net.out_conv.weight.normal_(0.0, 0.2)
        rnet.density_net.out_conv.bias.zero_()
    dec = _DummyDecoder()
    deim = DEIM(backbone=_Identity(), encoder=_Identity(), decoder=dec, resampler=rnet)
    deim.train()
    x = torch.randn(2, 3, 32, 32)
    targets = [
        {
            "boxes": torch.tensor([[0.5, 0.5, 0.2, 0.1, 0.3]]),
            "labels": torch.tensor([0]),
        },
        {"boxes": torch.zeros((0, 5)), "labels": torch.zeros((0,), dtype=torch.long)},
    ]
    out = deim(x, targets)
    assert "_loss_targets" in out
    assert dec.seen_targets is out["_loss_targets"]
    assert out["_loss_targets"][0]["boxes"].shape == (1, 5)
    assert out["_loss_targets"][1]["boxes"].shape == (0, 5)
    assert out["density_pred"].shape == (2, 1, 16, 16)
    assert out["density_target"].shape == (2, 1, 16, 16)
    assert out["density_valid"].tolist() == [1.0, 0.0]

    deim.eval()
    with torch.no_grad():
        df = rnet(x)
        raw = dec.boxes.expand(2, -1, -1)
        expected = torch.stack(
            [rnet.boxes_to_input(raw[i], df["grid"][i]) for i in range(2)], dim=0
        )
        eval_out = deim(x)
    assert set(eval_out.keys()) == {"pred_logits", "pred_boxes"}
    assert torch.allclose(eval_out["pred_boxes"], expected, atol=1e-5)

    # criterion step: min-max normalized per-sample MSE, excluding invalid samples
    pred = torch.rand(2, 1, 16, 16)
    target = torch.rand(2, 1, 16, 16)
    target[1].zero_()
    valid = torch.tensor([1.0, 0.0])
    outputs = {
        "density_pred": pred,
        "density_target": target,
        "density_valid": valid,
    }
    ld = DEIMCriterion.loss_density(object(), outputs)
    p = pred.reshape(2, -1)
    t = target.reshape(2, -1)
    p = (p - p.amin(1, keepdim=True)) / (p.amax(1, keepdim=True) - p.amin(1, keepdim=True)).clamp_min(1e-8)
    t = (t - t.amin(1, keepdim=True)) / (t.amax(1, keepdim=True) - t.amin(1, keepdim=True)).clamp_min(1e-8)
    exp = ((p[0] - t[0]) ** 2).mean()
    assert torch.allclose(ld, exp, atol=1e-6)
    # all-invalid sample returns exact zero
    outputs["density_valid"] = torch.zeros(2)
    assert DEIMCriterion.loss_density(object(), outputs).item() == 0.0

    # zero-init/uniform prediction must not explode the normalized-MSE gradient
    pred_u = torch.full_like(pred, 1.0 / (16 * 16), requires_grad=True)
    outputs_u = {
        "density_pred": pred_u,
        "density_target": target,
        "density_valid": valid,
    }
    ld_u = DEIMCriterion.loss_density(object(), outputs_u)
    assert torch.isfinite(ld_u)
    ld_u.backward()
    assert pred_u.grad is not None and torch.isfinite(pred_u.grad).all()
    assert pred_u.grad.abs().max().item() < 10.0

    # criterion.forward adds loss_density * weight[density] once
    class _Matcher:
        def __call__(self, outputs, targets, epoch=0):
            return {"indices": [(torch.zeros(0, dtype=torch.long), torch.zeros(0, dtype=torch.long)) for _ in targets]}

    crit = DEIMCriterion(
        matcher=_Matcher(),
        weight_dict={"loss_density": 2.0},
        losses=[],
        box_mode="obb",
        img_size=32,
    )
    crit_out = {
        "pred_logits": torch.zeros(2, 2, 1),
        "pred_boxes": torch.full((2, 2, 5), 0.5),
        "aux_outputs": [],
        "enc_aux_outputs": [],
        "enc_meta": {"class_agnostic": False},
        "density_pred": pred,
        "density_target": target,
        "density_valid": valid,
    }
    loss_dict = crit(crit_out, targets)
    assert set(loss_dict.keys()) == {"loss_density"}
    assert torch.allclose(loss_dict["loss_density"], ld * 2.0, atol=1e-6)
