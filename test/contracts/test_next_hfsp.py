"""Contract tests for the HS-FPN-inspired HFSPAdapter (post-encoder adapter).

Target module: ``engine/deim/hfsp.py`` (new file; registered as
``HFSPAdapter``).  The adapter is a training-optional, default-off plug-in
that receives the encoder features ``[P3, P4, P5]`` and returns a list of
tensors with identical shapes.

Covered contracts:
* identity at initialization (exact for values within fp tolerance) for
  3 levels with different batch sizes, non-square / odd / tiny spatial sizes;
* outputs are a new list of tensors with unchanged length, shapes, dtype
  and device; no NaN/Inf;
* the zero-initialized final projections receive non-zero weight/bias
  gradients on the very first backward, and all inputs receive finite
  gradients through the identity path;
* after perturbing the final projections, every level's output changes and
  every input and every trainable parameter receives a finite, non-zero
  gradient;
* ``zero_init=False`` gives non-identity outputs and is trainable from init;
* ``use_fusion=False`` removes cross-level flow; changing P5 reaches P4/P3
  only when fusion is enabled;
* invalid feature counts / channels / shapes and invalid constructor
  arguments raise ValueError;
* activation (silu/relu/gelu) and kernel-size variants stay finite and
  differentiable; default config stays below the ~0.3M parameter budget.

Run in the project test environment::

    pytest test/contracts/test_next_hfsp.py -v

(or call each ``test_*`` function from an ad-hoc runner when pytest is not
available in the environment).
"""

from __future__ import annotations

import sys

import torch
import torch.nn as nn

from engine.core import GLOBAL_CONFIG
from engine.deim.hfsp import HFSPAdapter

# Design constants pinned by these contract tests.
# hidden_dim=192, num_levels=3, reduction=4:
#   HFP: 3 x 39,457 = 118,371
#   SDP: 3 x 19,536 =  58,608
#   top-down fusion:       38,304
#   total:                215,283  (~0.215M)
DEFAULT_PARAM_COUNT = 215_283
PARAM_BUDGET = 300_000


def _make_adapter(hidden_dim=8, num_levels=3, **kwargs):
    return HFSPAdapter(hidden_dim=hidden_dim, num_levels=num_levels, **kwargs)


def _make_feats(shapes, hidden_dim=8, batch=2, requires_grad=False):
    return [
        torch.randn(batch, hidden_dim, h, w, requires_grad=requires_grad)
        for h, w in shapes
    ]


def _assert_identity_init(adapter, feats, atol=1e-7):
    """Adapter output must be a new list of tensors equal to the inputs."""
    outs = adapter(feats)
    assert type(outs) is list
    assert len(outs) == len(feats)
    for f, o in zip(feats, outs):
        assert isinstance(o, torch.Tensor)
        assert o.shape == f.shape
        assert o.dtype == f.dtype and o.device == f.device
        assert torch.isfinite(o).all()
        assert torch.allclose(o, f, atol=atol, rtol=0), float((o - f).abs().max())
    return outs


def _assert_raises_value_error(fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except ValueError:
        return
    raise AssertionError(
        f"expected ValueError from {fn!r} args={args!r} kwargs={kwargs!r}"
    )


def _perturb_projections(adapter, seed=0, scale=0.05):
    """Make the zero-init final projections non-zero (observable residual)."""
    torch.manual_seed(seed)
    with torch.no_grad():
        for proj in adapter.residual_projections():
            proj.weight.normal_(0.0, scale)
            if proj.bias is not None:
                proj.bias.normal_(0.0, scale)


def test_hfsp_adapter_is_registered():
    # @register() stores a schema entry (see engine/core/workspace.py).
    assert "HFSPAdapter" in GLOBAL_CONFIG
    schema = GLOBAL_CONFIG["HFSPAdapter"]
    assert schema["_name"] == "HFSPAdapter"
    assert schema["_pymodule"] is sys.modules[HFSPAdapter.__module__]
    assert schema["_kwargs"]["hidden_dim"] == 192
    assert schema["_kwargs"]["num_levels"] == 3
    assert schema["_kwargs"]["zero_init"] is True
    assert schema["_kwargs"]["use_fusion"] is True
    assert issubclass(HFSPAdapter, nn.Module)


def test_hfsp_identity_init_varying_shapes():
    torch.manual_seed(0)
    adapter = _make_adapter(hidden_dim=8, num_levels=3)
    assert adapter.fusion is not None
    assert adapter.sdp_blocks is not None
    assert len(adapter.residual_projections()) == 3 + 3 + 2

    # Every zero-init residual gate is exactly zero at init.
    for proj in adapter.residual_projections():
        assert torch.count_nonzero(proj.weight) == 0
        if proj.bias is not None:
            assert torch.count_nonzero(proj.bias) == 0

    # B=2, C=8, P3/P4/P5 = 16x16 / 8x8 / 4x4.
    feats = _make_feats([(16, 16), (8, 8), (4, 4)], hidden_dim=8, batch=2)
    adapter.eval()
    _assert_identity_init(adapter, feats)
    adapter.train()
    _assert_identity_init(adapter, feats)


def test_hfsp_identity_init_batch1_nonsquare_odd_and_tiny():
    cases = [
        (1, [(16, 16), (8, 8), (4, 4)]),
        (2, [(9, 13), (5, 7), (3, 3)]),
        (1, [(7, 5), (4, 3), (1, 1)]),
        (3, [(1, 1), (1, 1), (1, 1)]),
        (2, [(11, 6), (6, 3), (2, 1)]),
    ]
    for idx, (batch, shapes) in enumerate(cases):
        torch.manual_seed(10 + idx)
        adapter = _make_adapter(hidden_dim=8, num_levels=len(shapes))
        feats = _make_feats(shapes, hidden_dim=8, batch=batch)
        _assert_identity_init(adapter, feats)

    # A single level is valid: no fusion is built, HFP/SDP still identity.
    torch.manual_seed(19)
    single = _make_adapter(hidden_dim=8, num_levels=1)
    assert single.fusion is None
    feat = _make_feats([(6, 5)], hidden_dim=8, batch=1)
    _assert_identity_init(single, feat)


def test_hfsp_zero_init_projections_receive_grads_at_init():
    torch.manual_seed(20)
    adapter = _make_adapter(hidden_dim=8, num_levels=3)
    adapter.train()
    feats = _make_feats(
        [(10, 12), (5, 6), (3, 2)], hidden_dim=8, batch=2, requires_grad=True
    )
    outs = adapter(feats)
    for f, o in zip(feats, outs):
        assert torch.allclose(o, f, atol=1e-7, rtol=0)

    loss = sum(o.square().mean() for o in outs)
    loss.backward()

    # Inputs get finite, non-zero gradients from the identity path.
    for f in feats:
        assert f.grad is not None
        assert torch.isfinite(f.grad).all()
        assert f.grad.abs().sum() > 0

    # The zero-init final convs are ordinary conv layers: their weight grad is
    # (upstream * branch input) and their bias grad is upstream, both non-zero
    # already at initialization.
    projections = adapter.residual_projections()
    assert len(projections) == 8  # 3 HFP + 3 SDP + 2 fusion
    for proj in projections:
        assert proj.weight.grad is not None
        assert torch.isfinite(proj.weight.grad).all()
        assert proj.weight.grad.abs().sum() > 0
        assert proj.bias is not None and proj.bias.grad is not None
        assert torch.isfinite(proj.bias.grad).all()
        assert proj.bias.grad.abs().sum() > 0

    # Pre-final layers are gated by a zero-weight final projection, so on the
    # first backward they receive no (or exactly zero) gradient; every grad
    # that exists must be finite.
    gate_params = {id(proj.weight) for proj in projections} | {
        id(proj.bias) for proj in projections
    }
    for name, p in adapter.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), name
        if id(p) not in gate_params:
            assert p.grad is None or torch.count_nonzero(p.grad) == 0, name


def test_hfsp_perturbed_projections_change_outputs_and_receive_grads():
    torch.manual_seed(21)
    adapter = _make_adapter(hidden_dim=8, num_levels=3)
    shapes = [(12, 10), (6, 5), (3, 4)]
    feats = _make_feats(shapes, hidden_dim=8, batch=2)
    before = adapter(feats)

    _perturb_projections(adapter, seed=3, scale=0.05)
    feats = [f.detach().clone().requires_grad_(True) for f in feats]
    outs = adapter(feats)
    for b, o in zip(before, outs):
        assert torch.isfinite(o).all()
        assert not torch.allclose(o, b, atol=1e-6, rtol=0)

    loss = sum(o.square().mean() for o in outs)
    loss.backward()
    for f in feats:
        assert f.grad is not None
        assert torch.isfinite(f.grad).all()
        assert f.grad.abs().sum() > 0
    for name, p in adapter.named_parameters():
        assert p.requires_grad, name
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_hfsp_zero_init_false_is_nonidentity_and_trainable():
    torch.manual_seed(30)
    adapter = _make_adapter(hidden_dim=8, num_levels=3, zero_init=False)
    feats = _make_feats(
        [(8, 8), (4, 4), (2, 2)], hidden_dim=8, batch=2, requires_grad=True
    )
    outs = adapter(feats)
    for f, o in zip(feats, outs):
        assert o.shape == f.shape
        assert torch.isfinite(o).all()
        assert not torch.allclose(o, f, atol=1e-6, rtol=0)

    loss = sum(o.square().mean() for o in outs)
    loss.backward()
    for f in feats:
        assert f.grad is not None
        assert torch.isfinite(f.grad).all()
        assert f.grad.abs().sum() > 0
    # Random (non-zero) final projections connect every layer from init.
    for name, p in adapter.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_hfsp_use_fusion_false_disables_cross_level_flow():
    torch.manual_seed(40)
    adapter = _make_adapter(hidden_dim=8, num_levels=3)
    assert adapter.fusion is not None
    _perturb_projections(adapter, seed=4, scale=0.05)

    feats = _make_feats([(12, 10), (6, 5), (3, 4)], hidden_dim=8, batch=2)
    out_a = adapter(feats)
    feats_deep = [f.clone() for f in feats]
    feats_deep[2] = torch.randn_like(feats_deep[2])
    out_b = adapter(feats_deep)

    # Fusion on: changed P5 semantics reach both P4 and P3 residuals.
    assert not torch.allclose(out_a[1], out_b[1], atol=1e-6, rtol=0)
    assert not torch.allclose(out_a[0], out_b[0], atol=1e-6, rtol=0)
    assert not torch.allclose(out_a[2], out_b[2], atol=1e-6, rtol=0)
    # There is no bottom-up path: changing only P3/P4 leaves P5's output exact.
    feats_shallow = [torch.randn_like(feats[0]), torch.randn_like(feats[1]), feats[2]]
    out_shallow = adapter(feats_shallow)
    assert torch.allclose(out_a[2], out_shallow[2], atol=1e-7, rtol=0)

    adapter_nf = _make_adapter(hidden_dim=8, num_levels=3, use_fusion=False)
    assert adapter_nf.fusion is None
    assert not any(k.startswith("fusion.") for k in adapter_nf.state_dict())
    assert len(adapter_nf.residual_projections()) == 3 + 3

    # Non-fusion weights transfer exactly; only fusion keys are absent.
    base_state = {
        k: v for k, v in adapter.state_dict().items() if not k.startswith("fusion.")
    }
    result = adapter_nf.load_state_dict(base_state, strict=True)
    assert result.missing_keys == [] and result.unexpected_keys == []

    nf_a = adapter_nf(feats)
    nf_b = adapter_nf(feats_deep)
    # Without fusion, P3/P4 outputs do not depend on the deeper P5 features.
    assert torch.allclose(nf_a[0], nf_b[0], atol=1e-7, rtol=0)
    assert torch.allclose(nf_a[1], nf_b[1], atol=1e-7, rtol=0)
    # ... while P5's own residual still depends on P5 and stays identical to
    # the fusion-on P5 output (the deepest level never gets a fusion delta).
    assert not torch.allclose(nf_a[2], nf_b[2], atol=1e-6, rtol=0)
    assert torch.allclose(nf_a[2], out_a[2], atol=1e-7, rtol=0)


def test_hfsp_use_sdp_false_removes_sdp_branch_and_trains():
    torch.manual_seed(45)
    adapter = _make_adapter(hidden_dim=8, num_levels=3, use_sdp=False)
    assert adapter.sdp_blocks is None
    assert not any(k.startswith("sdp_blocks.") for k in adapter.state_dict())
    assert len(adapter.residual_projections()) == 3 + 2  # HFP + fusion only

    feats = _make_feats([(9, 7), (5, 4), (3, 2)], hidden_dim=8, batch=2)
    _assert_identity_init(adapter, feats)

    _perturb_projections(adapter, seed=5, scale=0.05)
    feats_g = [f.clone().requires_grad_(True) for f in feats]
    outs = adapter(feats_g)
    for f, o in zip(feats, outs):
        assert torch.isfinite(o).all()
        assert not torch.allclose(o, f, atol=1e-6, rtol=0)
    loss = sum(o.square().mean() for o in outs)
    loss.backward()
    for f in feats_g:
        assert f.grad is not None and torch.isfinite(f.grad).all()
    for name, p in adapter.named_parameters():
        assert p.grad is not None, name
        assert torch.isfinite(p.grad).all(), name
        assert p.grad.abs().sum() > 0, name


def test_hfsp_default_parameter_budget_and_identity():
    torch.manual_seed(70)
    adapter = HFSPAdapter()  # hidden_dim=192, num_levels=3, kernel 5, reduction 4
    n_params = sum(p.numel() for p in adapter.parameters())
    assert n_params == DEFAULT_PARAM_COUNT, n_params
    assert n_params < PARAM_BUDGET
    assert all(
        isinstance(m, nn.Conv2d)
        for m in adapter.modules()
        if any(True for _ in m.parameters(recurse=False))
    )

    # Default width, small spatial sizes: identity and observable residuals.
    feats = _make_feats([(8, 6), (4, 3), (2, 2)], hidden_dim=192, batch=1)
    _assert_identity_init(adapter, feats)
    _perturb_projections(adapter, seed=7, scale=0.02)
    outs = adapter(feats)
    for f, o in zip(feats, outs):
        assert o.shape == f.shape and torch.isfinite(o).all()
        assert not torch.allclose(o, f, atol=1e-6, rtol=0)

    # Optional branches reduce the budget further.
    n_no_sdp = sum(p.numel() for p in HFSPAdapter(use_sdp=False).parameters())
    n_no_fusion = sum(p.numel() for p in HFSPAdapter(use_fusion=False).parameters())
    n_bare = sum(
        p.numel() for p in HFSPAdapter(use_sdp=False, use_fusion=False).parameters()
    )
    assert n_no_sdp == n_params - 58_608
    assert n_no_fusion == n_params - 38_304
    assert n_bare < n_no_sdp < n_params < PARAM_BUDGET


def test_hfsp_activation_and_kernel_variants_stay_finite_and_differentiable():
    for act, kernel in (("silu", 3), ("relu", 5), ("gelu", 5), ("gelu", 3)):
        torch.manual_seed(90)
        adapter = _make_adapter(hidden_dim=8, kernel_size=kernel, act=act)
        feats = _make_feats([(7, 9), (4, 5), (2, 3)], hidden_dim=8, batch=2)
        _assert_identity_init(adapter, feats)

        _perturb_projections(adapter, seed=9, scale=0.05)
        feats_g = [f.clone().requires_grad_(True) for f in feats]
        outs = adapter(feats_g)
        assert all(torch.isfinite(o).all() for o in outs)
        loss = sum(o.square().mean() for o in outs)
        loss.backward()
        for f in feats_g:
            assert f.grad is not None and torch.isfinite(f.grad).all()
        for name, p in adapter.named_parameters():
            assert p.grad is not None, (act, kernel, name)
            assert torch.isfinite(p.grad).all(), (act, kernel, name)


def test_hfsp_small_spatial_sizes_backward_is_finite():
    for idx, shapes in enumerate(
        [
            [(5, 7), (3, 4), (1, 1)],
            [(1, 1), (1, 1), (1, 1)],
            [(2, 1), (1, 3), (1, 1)],
        ]
    ):
        torch.manual_seed(50 + idx)
        adapter = _make_adapter(hidden_dim=8, num_levels=len(shapes))
        _perturb_projections(adapter, seed=5 + idx, scale=0.05)
        feats = _make_feats(shapes, hidden_dim=8, batch=1, requires_grad=True)
        outs = adapter(feats)
        assert len(outs) == len(feats)
        for f, o in zip(feats, outs):
            assert o.shape == f.shape and torch.isfinite(o).all()
        loss = sum(o.square().mean() for o in outs)
        loss.backward()
        for f in feats:
            assert f.grad is not None and torch.isfinite(f.grad).all()
        for name, p in adapter.named_parameters():
            assert p.grad is not None, name
            assert torch.isfinite(p.grad).all(), name


def test_hfsp_constant_and_zero_inputs_stay_finite():
    shapes = [(5, 7), (3, 4), (1, 1)]
    for fill in (0.0, 3.0):
        torch.manual_seed(60)
        adapter = _make_adapter(hidden_dim=8, num_levels=3)
        feats = [torch.full((1, 8, h, w), fill) for h, w in shapes]
        _assert_identity_init(adapter, feats)

        _perturb_projections(adapter, seed=6, scale=0.05)
        outs = adapter(feats)
        for f, o in zip(feats, outs):
            assert o.shape == f.shape and torch.isfinite(o).all()

        # High-pass response is zero on constant features; masks/gates reduce
        # to constants and the residual must remain finite and differentiable.
        feats_g = [f.clone().requires_grad_(True) for f in feats]
        loss = sum(o.square().mean() for o in adapter(feats_g))
        loss.backward()
        for f in feats_g:
            assert f.grad is not None and torch.isfinite(f.grad).all()
        for name, p in adapter.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), name


def test_hfsp_invalid_inputs_and_constructor_arguments():
    torch.manual_seed(80)
    adapter = _make_adapter(hidden_dim=8, num_levels=3)
    feats = _make_feats([(8, 8), (4, 4), (2, 2)], hidden_dim=8, batch=1)

    # Wrong number of feature maps (too few / too many / empty).
    _assert_raises_value_error(adapter, feats[:2])
    _assert_raises_value_error(adapter, feats + [feats[-1]])
    _assert_raises_value_error(adapter, [])
    # Adapter configured for 2 levels given 3 maps.
    _assert_raises_value_error(_make_adapter(hidden_dim=8, num_levels=2), feats)

    # Channel width must equal hidden_dim.
    bad_channel = _make_feats([(8, 8), (4, 4), (2, 2)], hidden_dim=7, batch=1)
    _assert_raises_value_error(adapter, bad_channel)
    # Feature maps must be 4D tensors with positive spatial size.
    _assert_raises_value_error(adapter, [torch.randn(8, 8, 8), feats[1], feats[2]])
    _assert_raises_value_error(adapter, [torch.randn(1, 8, 0, 8), feats[1], feats[2]])
    # A single Tensor is not a feature list (TypeError, not silently accepted).
    try:
        adapter(feats[0])
    except TypeError:
        pass
    else:
        raise AssertionError("expected TypeError for a single Tensor input")

    # Constructor validation.
    _assert_raises_value_error(HFSPAdapter, hidden_dim=0)
    _assert_raises_value_error(HFSPAdapter, num_levels=0)
    _assert_raises_value_error(HFSPAdapter, reduction=0)
    _assert_raises_value_error(HFSPAdapter, kernel_size=4)  # even
    _assert_raises_value_error(HFSPAdapter, kernel_size=1)  # not a low-pass
    _assert_raises_value_error(HFSPAdapter, act="tanh")
