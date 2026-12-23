"""Acceptance tests for direction-1 scheme 1 (learnable input resizer).

Run in the training environment (deimv2):
    pytest test/contracts/test_direction1_input_resampler.py -v

The model implementation is ``engine/deim/resizer_net.py::ResizerNet`` wired
through ``DEIM.resampler``. Small spatial sizes are used on purpose so the
tests run quickly on CPU; the real config uses out_size=1024.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from engine.deim.deim import DEIM
from engine.deim.resizer_net import ResizerNet


class _RecordBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.last_shape = None

    def forward(self, x):
        self.last_shape = tuple(x.shape)
        return x


class _IdentityEncoder(nn.Module):
    def forward(self, x):
        return x


class _IdentityDecoder(nn.Module):
    def forward(self, x, targets=None):
        return x


def test_resizer_shape_channels_and_input_independence():
    torch.manual_seed(0)
    net = ResizerNet(out_size=64, filters=16, num_repvgg_blocks=1)
    net.eval()
    assert net.filters == 16
    assert len(net.repvgg_blocks) == 1
    for in_hw in ((48, 48), (72, 40)):
        x = torch.randn(2, 3, *in_hw)
        with torch.no_grad():
            y = net(x)
        assert y.shape == (2, 3, 64, 64)
        assert torch.isfinite(y).all()


def test_resizer_repvgg_block_uses_silu_and_syncbn():
    net = ResizerNet(out_size=64, filters=16, num_repvgg_blocks=1)
    block_modules = list(net.repvgg_blocks.modules())
    assert any(isinstance(m, nn.SiLU) for m in block_modules), (
        "RepVGG block must apply SiLU after branch sum"
    )
    assert any(isinstance(m, nn.SyncBatchNorm) for m in block_modules), (
        "RepVGG branches must use SyncBatchNorm"
    )
    assert not any(isinstance(m, (nn.ReLU, nn.LeakyReLU)) for m in block_modules), (
        "RepVGG block must use SiLU, not ReLU/LeakyReLU"
    )


def test_resizer_backward_has_finite_gradients():
    torch.manual_seed(0)
    net = ResizerNet(out_size=32, filters=16, num_repvgg_blocks=1)
    net.train()
    x = torch.randn(2, 3, 24, 24, requires_grad=True)
    y = net(x)
    loss = y.square().mean()
    assert torch.isfinite(loss)
    loss.backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    for name in ("conv1", "conv2", "conv3", "conv4"):
        weight = getattr(net, name).weight
        assert weight.grad is not None, f"{name}.weight has no gradient"
        assert torch.isfinite(weight.grad).all()


def test_deim_wiring_and_baseline_without_resampler():
    bb = _RecordBackbone()
    deim = DEIM(
        backbone=bb,
        encoder=_IdentityEncoder(),
        decoder=_IdentityDecoder(),
        resampler=ResizerNet(out_size=32, filters=16, num_repvgg_blocks=1),
    )
    deim.eval()
    x = torch.randn(1, 3, 24, 24)
    with torch.no_grad():
        out = deim(x)
    assert bb.last_shape == (1, 3, 32, 32)
    assert out.shape == (1, 3, 32, 32)

    # resampler=None must leave the baseline path untouched.
    bb2 = _RecordBackbone()
    base = DEIM(backbone=bb2, encoder=_IdentityEncoder(), decoder=_IdentityDecoder())
    base.eval()
    x2 = torch.randn(1, 3, 24, 24)
    with torch.no_grad():
        out2 = base(x2)
    assert bb2.last_shape == (1, 3, 24, 24)
    assert torch.allclose(out2, x2)


def test_deim_deploy_fuses_repvgg_and_preserves_output():
    torch.manual_seed(0)
    bb = _RecordBackbone()
    deim = DEIM(
        backbone=bb,
        encoder=_IdentityEncoder(),
        decoder=_IdentityDecoder(),
        resampler=ResizerNet(out_size=32, filters=16, num_repvgg_blocks=2),
    )
    deim.eval()
    x = torch.randn(1, 3, 24, 24)
    with torch.no_grad():
        before = deim(x)
    deim.deploy()
    with torch.no_grad():
        after = deim(x)
    assert before.shape == after.shape == (1, 3, 32, 32)
    max_err = (before - after).abs().max().item()
    assert max_err < 1e-5, f"deploy fusion max abs diff={max_err}"
    # Deployed RepVGG block should run a single reparameterized 3x3 conv
    # instead of the training branches (no remaining BN).
    block = deim.resampler.repvgg_blocks[0]
    convs = [m for m in block.modules() if isinstance(m, nn.Conv2d)]
    assert len(convs) == 1 and tuple(convs[0].kernel_size) == (3, 3)
    assert not any(
        isinstance(m, (nn.BatchNorm2d, nn.SyncBatchNorm)) for m in block.modules()
    )


def test_resizer_config_target_is_1024_square():
    torch.manual_seed(0)
    net = ResizerNet(out_size=1024, filters=16, num_repvgg_blocks=1)
    assert net.out_size == (1024, 1024)
    assert net.filters == 16
    assert len(net.repvgg_blocks) == 1
    assert isinstance(net.conv4, nn.Conv2d)
    assert net.conv4.out_channels == 3
    assert isinstance(net.sync_bn1, nn.SyncBatchNorm)
    assert isinstance(net.sync_bn2, nn.SyncBatchNorm)
