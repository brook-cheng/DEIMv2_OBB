"""Contract tests for TASI tiny-patch injection (TinyPatchInjector).

TinyPatchInjector adapts Revive-DETR's Target-Aware Sparse Injection to the
DEIMv2-OBB decoder:
* samples a local ``patch_kernel x patch_kernel`` grid around each query's
  initial reference box from the shallow encoder level (P3 by default);
* translates the patch into a residual added only to ``tiny_mask`` rows;
* predicts no reference box / angle residual;
* is an exact identity at initialization (zero-initialized final linear).
"""

from __future__ import annotations

import math

import pytest
import torch

from engine.core import GLOBAL_CONFIG
from engine.deim.tiny_patch_injector import TinyPatchInjector

SHAPES = [[4, 4], [2, 2], [1, 1]]  # 16 + 4 + 1 = 21 tokens
TOTAL_TOKENS = 21
HIDDEN = 8


def _injector(hidden=HIDDEN, **kwargs):
    return TinyPatchInjector(hidden_dim=hidden, num_levels=3, **kwargs)


def _activate_residual(module, seed=0, scale=0.2):
    """Make the zero-init final layer non-zero so the residual is observable."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        module.fc2.weight.normal_(0.0, scale, generator=gen)
        module.fc2.bias.normal_(0.0, 0.1, generator=gen)


def _angle_logit(theta_rad: torch.Tensor) -> torch.Tensor:
    theta_norm = torch.remainder(theta_rad / torch.pi + 0.25, 1.0)
    return torch.logit(theta_norm)


def test_registered_zero_init_identity_5d_4d_and_mask():
    assert "TinyPatchInjector" in GLOBAL_CONFIG
    torch.manual_seed(0)
    injector = _injector()
    assert injector.level == 0 and injector.patch_kernel == 3
    assert torch.count_nonzero(injector.fc2.weight) == 0
    assert torch.count_nonzero(injector.fc2.bias) == 0

    content = torch.randn(2, 5, HIDDEN)
    memory = torch.randn(2, TOTAL_TOKENS, HIDDEN)
    tiny_mask = torch.tensor(
        [[True, False, True, False, True], [False, False, True, True, False]],
        dtype=torch.bool,
    )
    for ref in (torch.randn(2, 5, 5), torch.randn(2, 5, 4)):
        for mask in (tiny_mask, None):
            out = injector(content, ref, memory, SHAPES, mask)
            assert isinstance(out, torch.Tensor)
            assert out.shape == content.shape
            assert torch.isfinite(out).all()
            assert torch.equal(out, content)
        out = injector(content, ref, memory, SHAPES, tiny_mask)
        assert torch.equal(out[~tiny_mask], content[~tiny_mask])


def test_shape_handling_b1_q1_and_multibatch():
    torch.manual_seed(1)
    injector = _injector()
    _activate_residual(injector, seed=11)
    for b, q in ((1, 1), (2, 1), (1, 5), (3, 4)):
        content = torch.randn(b, q, HIDDEN)
        memory = torch.randn(b, TOTAL_TOKENS, HIDDEN)
        mask = torch.zeros(b, q, dtype=torch.bool)
        mask.view(-1)[0] = True
        for dims in (4, 5):
            ref = torch.randn(b, q, dims)
            out = injector(content, ref, memory, SHAPES, mask)
            assert out.shape == (b, q, HIDDEN)
            assert torch.isfinite(out).all()
            assert torch.equal(out[~mask], content[~mask])
            assert not torch.allclose(out[mask], content[mask], atol=1e-6)


def test_nonzero_residual_only_tiny_rows_and_gradients():
    torch.manual_seed(2)
    injector = _injector()
    _activate_residual(injector, seed=12)
    tiny_mask = torch.tensor(
        [[True, False, True, False, False], [False, True, False, False, False]],
        dtype=torch.bool,
    )
    content = torch.randn(2, 5, HIDDEN, requires_grad=True)
    memory = torch.randn(2, TOTAL_TOKENS, HIDDEN, requires_grad=True)
    ref5 = torch.randn(2, 5, 5, requires_grad=True)
    ref4 = torch.randn(2, 5, 4, requires_grad=True)

    out5 = injector(content, ref5, memory, SHAPES, tiny_mask)
    assert out5.shape == content.shape and torch.isfinite(out5).all()
    assert torch.equal(out5[~tiny_mask], content[~tiny_mask])
    assert not torch.allclose(out5[tiny_mask], content[tiny_mask], atol=1e-6)

    # 4-D HBB boxes keep the same output shape and semantics.
    out4 = injector(content, ref4, memory, SHAPES, tiny_mask)
    assert out4.shape == out5.shape and torch.isfinite(out4).all()
    assert torch.equal(out4[~tiny_mask], content[~tiny_mask])
    assert not torch.allclose(out4[tiny_mask], content[tiny_mask], atol=1e-6)

    # tiny_mask=None applies the residual to every query row.
    out_all = injector(content, ref5, memory, SHAPES, None)
    assert out_all.shape == content.shape and torch.isfinite(out_all).all()
    assert not torch.allclose(out_all, content, atol=1e-6)

    loss = out5.square().mean() + out4.square().mean() + out_all.square().mean()
    loss.backward()
    assert content.grad is not None and torch.isfinite(content.grad).all()
    assert memory.grad is not None and torch.isfinite(memory.grad).all()
    assert memory.grad.abs().sum() > 0
    assert ref5.grad is None and ref4.grad is None  # geometry is detached
    for name, param in injector.named_parameters():
        assert param.grad is not None, name
        assert torch.isfinite(param.grad).all(), name
    assert injector.fc1.weight.grad.abs().sum() > 0
    assert injector.fc2.weight.grad.abs().sum() > 0

    # All-False mask: residual is multiplied by 0 -> exact identity, yet the
    # graph through the residual head is preserved (zero gradients).
    injector.zero_grad(set_to_none=True)
    out_false = injector(
        content.detach(),
        ref5.detach(),
        memory.detach(),
        SHAPES,
        torch.zeros(2, 5, dtype=torch.bool),
    )
    assert torch.equal(out_false, content.detach())
    out_false.sum().backward()
    assert injector.fc2.weight.grad is not None
    assert injector.fc2.weight.grad.abs().sum() == 0


def test_rotation_uses_obb_angle_and_hbb_matches_zero_angle():
    torch.manual_seed(3)
    injector = _injector(patch_kernel=3).eval()
    # Linear residual head reading only sampled channel 0 so any change in the
    # sampled context is directly visible in the output.
    with torch.no_grad():
        injector.fc1.weight.zero_()
        injector.fc1.bias.zero_()
        injector.fc1.weight[0, 0] = 1.0
        injector.fc2.weight.zero_()
        injector.fc2.bias.zero_()
        injector.fc2.weight[0, 0] = 1.0

    # P3 (4x4) channel 0 stores x^2 in normalized coordinates.  With a
    # non-square box (rx != ry) rotating the grid by 90 degrees swaps the
    # sampled x offsets for y offsets and changes the mean of x^2.
    xs = (torch.arange(4).repeat(4).float() + 0.5) / 4.0
    p3 = torch.zeros(1, 16, HIDDEN)
    p3[0, :, 0] = xs.square()
    memory = torch.cat(
        [p3, torch.zeros(1, TOTAL_TOKENS - 16, HIDDEN)], dim=1
    )

    content = torch.zeros(1, 1, HIDDEN)
    base = torch.zeros(1, 1, 5)
    base[..., 0] = torch.logit(torch.tensor(0.40))
    base[..., 1] = torch.logit(torch.tensor(0.60))
    base[..., 2] = torch.logit(torch.tensor(0.50))
    base[..., 3] = torch.logit(torch.tensor(0.25))
    ref_zero = base.clone()
    ref_zero[..., 4] = _angle_logit(torch.tensor(0.0))
    ref_quarter = base.clone()
    ref_quarter[..., 4] = _angle_logit(torch.tensor(math.pi / 2))

    out_zero = injector(content, ref_zero, memory, SHAPES)
    out_quarter = injector(content, ref_quarter, memory, SHAPES)
    assert torch.isfinite(out_zero).all() and torch.isfinite(out_quarter).all()
    # Same box, rotated local grid -> different sampled context -> new output.
    assert not torch.allclose(out_zero, out_quarter, atol=1e-6)
    # HBB (4-D) has no rotation; it matches the OBB path at theta=0.
    out_hbb = injector(content, base[..., :4], memory, SHAPES)
    assert torch.isfinite(out_hbb).all()
    assert torch.allclose(out_hbb, out_zero, atol=1e-6)


@pytest.mark.parametrize("patch_kernel", [1, 3])
def test_tiny_boxes_rotation_and_extreme_logits_are_finite(patch_kernel):
    torch.manual_seed(4)
    injector = _injector(patch_kernel=patch_kernel)
    _activate_residual(injector, seed=14)
    content = torch.randn(2, 3, HIDDEN)
    memory = torch.randn(2, TOTAL_TOKENS, HIDDEN)
    mask = torch.tensor([[True, False, True], [False, True, True]], dtype=torch.bool)

    ref = torch.randn(2, 3, 5)
    ref[..., 2] = -40.0  # degenerate-tiny width
    ref[..., 3] = -40.0  # degenerate-tiny height
    ref[..., 4] = torch.tensor([-30.0, 0.0, 30.0])  # rotation logits
    ref[0, 0, 0] = -30.0  # center pushed outside [0,1]
    ref[1, 2, 1] = 30.0
    for dims in (4, 5):
        out = injector(content, ref[..., :dims], memory, SHAPES, mask)
        assert out.shape == content.shape
        assert torch.isfinite(out).all()
        assert torch.equal(out[~mask], content[~mask])

    # Huge positive w/h logits (boxes saturate to the full image) stay finite.
    ref_big = torch.full((2, 3, 5), 40.0)
    out_big = injector(content, ref_big, memory, SHAPES, mask)
    assert torch.isfinite(out_big).all()
    assert torch.equal(out_big[~mask], content[~mask])


def test_patch_kernel_1_vs_3_changes_receptive_field():
    torch.manual_seed(5)
    k1 = _injector(patch_kernel=1)
    k3 = _injector(patch_kernel=3)
    _activate_residual(k1, seed=15)
    k3.load_state_dict(k1.state_dict())
    memory = torch.randn(1, TOTAL_TOKENS, HIDDEN)
    content = torch.randn(1, 2, HIDDEN)
    ref = torch.randn(1, 2, 5)
    out1 = k1(content, ref, memory, SHAPES, None)
    out3 = k3(content, ref, memory, SHAPES, None)
    assert out1.shape == out3.shape == content.shape
    assert torch.isfinite(out1).all() and torch.isfinite(out3).all()
    assert not torch.allclose(out1, out3, atol=1e-6)


def test_level_selection_and_negative_index():
    torch.manual_seed(6)

    def build(level):
        inj = _injector(level=level)
        with torch.no_grad():
            # Identity fc1 + zero biases: a zero feature level maps to a
            # zero residual, a non-zero level maps to a non-zero residual.
            inj.fc1.weight.copy_(torch.eye(HIDDEN))
            inj.fc1.bias.zero_()
            inj.fc2.bias.zero_()
            inj.fc2.weight.normal_(0.0, 0.2)
        return inj

    p3 = torch.ones(1, 16, HIDDEN)  # level 0: constant -> non-zero sample
    p4 = torch.zeros(1, 4, HIDDEN)  # level 1: zeros -> zero delta
    p5 = torch.randn(1, 1, HIDDEN)  # level 2: non-zero
    memory = torch.cat([p3, p4, p5], dim=1)
    content = torch.randn(1, 2, HIDDEN)
    ref = torch.randn(1, 2, 5)

    inj0, inj1, inj2 = build(0), build(1), build(2)
    inj_neg = build(-1)
    inj_neg.load_state_dict(inj2.state_dict())
    assert inj_neg.level == 2

    out0 = inj0(content, ref, memory, SHAPES)
    out1 = inj1(content, ref, memory, SHAPES)
    out2 = inj2(content, ref, memory, SHAPES)
    out_neg = inj_neg(content, ref, memory, SHAPES)
    assert torch.equal(out1, content)  # zero feature level -> no injection
    assert not torch.allclose(out0, content, atol=1e-6)
    assert not torch.allclose(out2, content, atol=1e-6)
    assert torch.allclose(out_neg, out2, atol=1e-7)

    with pytest.raises(ValueError):
        _injector(level=3)
    with pytest.raises(ValueError):
        _injector(level=-4)


@pytest.mark.parametrize("length", [20, 22])
def test_wrong_memory_length_raises(length):
    injector = _injector()
    content = torch.randn(2, 3, HIDDEN)
    ref = torch.randn(2, 3, 5)
    memory = torch.randn(2, length, HIDDEN)
    with pytest.raises((ValueError, AssertionError)):
        injector(content, ref, memory, SHAPES)


def test_input_validation():
    injector = _injector()
    content = torch.randn(2, 3, HIDDEN)
    ref = torch.randn(2, 3, 5)
    memory = torch.randn(2, TOTAL_TOKENS, HIDDEN)

    # spatial_shapes must list every configured level.
    with pytest.raises((ValueError, AssertionError)):
        injector(content, ref, memory, [[4, 4], [2, 2]])
    # Channel mismatches.
    with pytest.raises(ValueError):
        injector(content, ref, torch.randn(2, TOTAL_TOKENS, HIDDEN + 1), SHAPES)
    with pytest.raises(ValueError):
        injector(torch.randn(2, 3, HIDDEN + 1), ref, memory, SHAPES)
    # Reference logits must have 4 or 5 dims and match B/Q.
    with pytest.raises(ValueError):
        injector(content, torch.randn(2, 3, 3), memory, SHAPES)
    with pytest.raises(ValueError):
        injector(content, torch.randn(2, 4, 5), memory, SHAPES)
    # Mask shape must be [B,Q].
    with pytest.raises(ValueError):
        injector(content, ref, memory, SHAPES, torch.ones(2, 4, dtype=torch.bool))


def test_min_half_activations_and_constructor_validation():
    torch.manual_seed(7)
    for act in ("silu", "relu", "gelu"):
        injector = TinyPatchInjector(
            hidden_dim=HIDDEN,
            num_levels=3,
            patch_kernel=3,
            act=act,
            min_half=0.05,
        )
        _activate_residual(injector, seed=17)
        out = injector(
            torch.randn(1, 2, HIDDEN),
            torch.randn(1, 2, 5),
            torch.randn(1, TOTAL_TOKENS, HIDDEN),
            SHAPES,
        )
        assert out.shape == (1, 2, HIDDEN) and torch.isfinite(out).all()

    with pytest.raises(ValueError):
        TinyPatchInjector(hidden_dim=HIDDEN, act="tanh")
    with pytest.raises(ValueError):
        TinyPatchInjector(hidden_dim=HIDDEN, patch_kernel=0)
    with pytest.raises(ValueError):
        TinyPatchInjector(hidden_dim=HIDDEN, min_half=0.0)
    with pytest.raises(ValueError):
        TinyPatchInjector(hidden_dim=HIDDEN, num_levels=0)


def test_zero_init_false_and_float64_inputs():
    torch.manual_seed(8)
    injector = TinyPatchInjector(hidden_dim=HIDDEN, zero_init=False)
    content = torch.randn(2, 5, HIDDEN)
    out = injector(
        content, torch.randn(2, 5, 5), torch.randn(2, TOTAL_TOKENS, HIDDEN), SHAPES
    )
    assert not torch.allclose(out, content, atol=1e-6)

    torch.manual_seed(9)
    injector64 = _injector().double()
    _activate_residual(injector64, seed=19)
    c64 = torch.randn(1, 2, HIDDEN, dtype=torch.float64)
    r64 = torch.randn(1, 2, 5, dtype=torch.float64)
    m64 = torch.randn(1, TOTAL_TOKENS, HIDDEN, dtype=torch.float64)
    out64 = injector64(c64, r64, m64, SHAPES)
    assert out64.dtype == torch.float64
    assert torch.isfinite(out64).all()
    assert not torch.allclose(out64, c64, atol=1e-8)
