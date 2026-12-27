"""Contract tests for the FBRT-YOLO-inspired FBRTAdapter (post-encoder).

Target module: ``engine/deim/fbrt_adapter.py`` (new file, registered as
``FBRTAdapter``).  The adapter consumes and returns the encoder feature list
``[P3, P4, P5]`` with the same list length, shapes, dtype and device.

Run in the torch test environment::

    pytest test/contracts/test_next_fbrt_adapter.py -v

or with a torch-only Python (the engine package is loaded through lightweight
namespace packages when training-only dependencies are absent)::

    python test/contracts/test_next_fbrt_adapter.py

Covered contracts:
* exact identity at initialization (``zero_init=True``) for non-square, odd,
  tiny and 1x1 spatial sizes, batch 1/2/3, silu/relu/gelu, several reduction
  ratios, and with both optional switches on/off;
* default configuration parameter count (356,841 < 0.4M) and registration in
  ``engine.core.GLOBAL_CONFIG`` / construction via ``engine.core.create``;
* zero-initialized final projections receive finite, non-zero weight *and*
  bias gradients on the first backward while inputs keep the identity-path
  gradient (zero scalar gates are not used);
* after perturbing the final projections, or with ``zero_init=False``, every
  level's output changes and stays finite, and every input plus every
  parameter receives finite non-zero gradients (smooth activations);
* ``use_complement=False`` removes cross-level flow (P5 changes cannot reach
  P3/P4); ``use_fusion=False`` removes the per-level FCM/MKP branches; both
  off yields a parameter-free identity;
* invalid feature counts / channels / ranks / spatial sizes and invalid
  constructor arguments raise ``ValueError`` (bare tensors raise ``TypeError``);
* kernel-size / reduction / num_levels variants and silu/relu/gelu stay finite
  and differentiable on non-square, odd and 1x1 feature maps.
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn as nn

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_engine_symbols():
    """Import the real engine.core registry and FBRTAdapter.

    In a full training environment the normal package import is used.  If
    ``engine/__init__.py`` fails only because training-only dependencies are
    missing (e.g. ``faster_coco_eval`` in a torch-only CPU env), the real
    ``engine.core`` registry and ``engine.deim.fbrt_adapter`` are loaded behind
    lightweight namespace packages so registration is still exercised.
    """
    try:
        from engine.core import GLOBAL_CONFIG, create
        from engine.deim.fbrt_adapter import FBRTAdapter

        return GLOBAL_CONFIG, create, FBRTAdapter
    except ModuleNotFoundError:
        import importlib
        import types

        for name, rel in (("engine", "engine"), ("engine.deim", "engine/deim")):
            pkg = types.ModuleType(name)
            pkg.__path__ = [str(REPO_ROOT / rel)]
            sys.modules[name] = pkg
        core = importlib.import_module("engine.core")
        module = importlib.import_module("engine.deim.fbrt_adapter")
        return core.GLOBAL_CONFIG, core.create, module.FBRTAdapter


GLOBAL_CONFIG, create, FBRTAdapter = _load_engine_symbols()

# Parameter breakdown pinned by these contract tests at the default config:
# hidden_dim=192, num_levels=3, kernel_sizes=(1, 3, 5), reduction=4.
FCM_PARAM_COUNT = 120_153  # 3 x 40,051
MKP_PARAM_COUNT = 162_576  # 3 x 54,192
COMPLEMENT_PARAM_COUNT = 74_112  # 2 x 37,056
DEFAULT_PARAM_COUNT = 356_841  # ~0.357M
PARAM_BUDGET = 400_000
DEFAULT_SHAPES = [(5, 7), (3, 5), (2, 3)]  # non-square, odd, small


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_adapter(hidden_dim=8, num_levels=3, **kwargs):
    return FBRTAdapter(hidden_dim=hidden_dim, num_levels=num_levels, **kwargs)


def _make_feats(shapes, hidden_dim=8, batch=2, requires_grad=False, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [
        torch.randn(batch, hidden_dim, h, w, generator=gen, requires_grad=requires_grad)
        for h, w in shapes
    ]


def _assert_identity(adapter, feats, atol=1e-7):
    """Output must be a new list of tensors equal to the inputs (exact)."""
    outs = adapter(feats)
    assert type(outs) is list
    assert len(outs) == len(feats)
    for f, o in zip(feats, outs):
        assert isinstance(o, torch.Tensor)
        assert o.shape == f.shape
        assert o.dtype == f.dtype and o.device == f.device
        assert torch.isfinite(o).all()
        assert torch.equal(o, f), f"max |o - f| = {float((o - f).abs().max())}"
        assert torch.allclose(o, f, atol=atol, rtol=0)
    return outs


def _assert_raises(exc_type, fn, *args, **kwargs):
    try:
        fn(*args, **kwargs)
    except exc_type:
        return
    except Exception as exc:  # pragma: no cover - diagnostic path
        raise AssertionError(
            f"expected {exc_type.__name__} from {fn!r}, got "
            f"{type(exc).__name__}: {exc}"
        ) from exc
    raise AssertionError(
        f"expected {exc_type.__name__} from {fn!r} args={args!r} kwargs={kwargs!r}"
    )


def _perturb_projections(adapter, seed=0, scale=0.05):
    """Make the zero-initialized final projections non-zero."""
    gen = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for proj in adapter.residual_projections():
            proj.weight.normal_(0.0, scale, generator=gen)
            if proj.bias is not None:
                proj.bias.normal_(0.0, scale, generator=gen)


def _random_cotangents(outs, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [torch.randn(o.shape, generator=gen) for o in outs]


def _assert_all_param_grads(adapter, allow_zero=False):
    for name, param in adapter.named_parameters():
        assert param.requires_grad, name
        assert param.grad is not None, f"{name} received no gradient"
        assert torch.isfinite(
            param.grad
        ).all(), f"{name} received a non-finite gradient"
        if not allow_zero:
            assert (
                float(param.grad.abs().sum()) > 0
            ), f"{name} received an all-zero gradient"


def _assert_input_grads(feats, allow_zero=False):
    for idx, feat in enumerate(feats):
        assert feat.grad is not None, f"input {idx} received no gradient"
        assert torch.isfinite(
            feat.grad
        ).all(), f"input {idx} received a non-finite gradient"
        if not allow_zero:
            assert (
                float(feat.grad.abs().sum()) > 0
            ), f"input {idx} received an all-zero gradient"


# ---------------------------------------------------------------------------
# Registration, default configuration and parameter budget
# ---------------------------------------------------------------------------


def test_registered_default_config_and_parameter_budget():
    assert "FBRTAdapter" in GLOBAL_CONFIG
    schema = GLOBAL_CONFIG["FBRTAdapter"]
    assert schema["_name"] == "FBRTAdapter"
    assert schema["_pymodule"] is sys.modules[FBRTAdapter.__module__]
    assert schema["_kwargs"]["hidden_dim"] == 192
    assert schema["_kwargs"]["num_levels"] == 3
    assert tuple(schema["_kwargs"]["kernel_sizes"]) == (1, 3, 5)
    assert schema["_kwargs"]["reduction"] == 4
    assert schema["_kwargs"]["act"] == "silu"
    assert schema["_kwargs"]["zero_init"] is True
    assert schema["_kwargs"]["use_complement"] is True
    assert schema["_kwargs"]["use_fusion"] is True
    assert issubclass(FBRTAdapter, nn.Module)

    torch.manual_seed(100)
    adapter = FBRTAdapter()  # all defaults
    assert adapter.hidden_dim == 192 and adapter.num_levels == 3
    assert adapter.kernel_sizes == (1, 3, 5) and adapter.reduction == 4
    assert adapter.act_name == "silu"
    assert adapter.zero_init is True and adapter.use_complement is True
    fcm_params = sum(p.numel() for p in adapter.fcm_blocks.parameters())
    mkp_params = sum(p.numel() for p in adapter.mkp_blocks.parameters())
    comp_params = sum(p.numel() for p in adapter.complement_projs.parameters())
    total = sum(p.numel() for p in adapter.parameters())
    assert fcm_params == FCM_PARAM_COUNT, fcm_params
    assert mkp_params == MKP_PARAM_COUNT, mkp_params
    assert comp_params == COMPLEMENT_PARAM_COUNT, comp_params
    assert total == fcm_params + mkp_params + comp_params == DEFAULT_PARAM_COUNT
    assert total < PARAM_BUDGET

    # Constructible through the engine registry as well.
    made = create("FBRTAdapter", hidden_dim=16, num_levels=2, use_complement=False)
    assert isinstance(made, FBRTAdapter)
    assert made.hidden_dim == 16 and made.num_levels == 2
    assert len(made.fcm_blocks) == 2 and len(made.mkp_blocks) == 2
    assert len(made.complement_projs) == 0
    feats = _make_feats([(5, 3), (2, 2)], hidden_dim=16, batch=1, seed=101)
    _assert_identity(made, feats)


# ---------------------------------------------------------------------------
# Identity at initialization
# ---------------------------------------------------------------------------


def test_zero_init_identity_shapes_batches_and_acts():
    cases = [
        (2, [(5, 7), (3, 5), (2, 3)]),
        (1, [(5, 7), (3, 5), (2, 3)]),
        (1, [(1, 1), (1, 3), (2, 1)]),
        (3, [(1, 1), (1, 1), (1, 1)]),
        (2, [(6, 11), (3, 4), (1, 2)]),
    ]
    for idx, (batch, shapes) in enumerate(cases):
        torch.manual_seed(10 + idx)
        adapter = _make_adapter(hidden_dim=8, num_levels=3).eval()
        # 3 FCM residual projections + 3 MKP residual projections + 2 complement.
        projections = adapter.residual_projections()
        assert len(projections) == 8
        for proj in projections:
            assert torch.count_nonzero(proj.weight) == 0
            assert proj.bias is not None and torch.count_nonzero(proj.bias) == 0

        feats = _make_feats(shapes, hidden_dim=8, batch=batch, seed=20 + idx)
        snapshots = [f.clone() for f in feats]
        outs = _assert_identity(adapter, feats)
        for f, o, snap in zip(feats, outs, snapshots):
            assert o is not f  # new tensors from the residual adds
            assert torch.equal(f, snap)  # inputs are not mutated
        # Tuple inputs are accepted and still return a list.
        outs_tuple = adapter(tuple(feats))
        assert type(outs_tuple) is list and len(outs_tuple) == 3
        assert all(torch.equal(o, f) for o, f in zip(outs_tuple, feats))
        # Identity also holds in train mode.
        adapter.train()
        _assert_identity(adapter, feats)

    # Activations × reduction ratios (C=8 -> bottleneck widths 4 / 2 / 1).
    for act in ("silu", "relu", "gelu"):
        for reduction in (2, 4, 8):
            torch.manual_seed(30)
            adapter = _make_adapter(
                hidden_dim=8, num_levels=3, reduction=reduction, act=act
            )
            feats = _make_feats(DEFAULT_SHAPES, hidden_dim=8, batch=2, seed=31)
            _assert_identity(adapter, feats)

    # Default 192-channel configuration on tiny feature maps.
    torch.manual_seed(32)
    default = FBRTAdapter()
    feats_default = _make_feats(
        [(3, 5), (2, 3), (1, 1)], hidden_dim=192, batch=1, seed=33
    )
    _assert_identity(default, feats_default)


# ---------------------------------------------------------------------------
# Gradients at initialization, with zero_init=False and after perturbation
# ---------------------------------------------------------------------------


def test_zero_init_first_backward_projection_grads_and_identity_input_grads():
    torch.manual_seed(40)
    adapter = _make_adapter(hidden_dim=8, num_levels=3, act="silu").train()
    projections = adapter.residual_projections()
    assert len(projections) == 8
    for proj in projections:
        assert torch.count_nonzero(proj.weight) == 0
        assert proj.bias is not None and torch.count_nonzero(proj.bias) == 0

    feats = _make_feats(
        DEFAULT_SHAPES, hidden_dim=8, batch=2, requires_grad=True, seed=41
    )
    outs = adapter(feats)
    cots = _random_cotangents(outs, seed=42)
    sum((o * c).sum() for o, c in zip(outs, cots)).backward()

    # At init the adapter is the identity: input gradients equal cotangents.
    for f, c in zip(feats, cots):
        assert f.grad is not None and torch.isfinite(f.grad).all()
        assert torch.allclose(f.grad, c, atol=1e-6, rtol=1e-5)
        assert float(f.grad.abs().sum()) > 0

    # Zero-init final projections are ordinary convs (not zero scalar gates):
    # weight and bias gradients are non-zero on the very first backward.
    for idx, proj in enumerate(projections):
        assert proj.weight.grad is not None
        assert torch.isfinite(proj.weight.grad).all()
        assert (
            float(proj.weight.grad.abs().sum()) > 0
        ), f"projection {idx} weight grad == 0"
        assert proj.bias is not None and proj.bias.grad is not None
        assert torch.isfinite(proj.bias.grad).all()
        assert float(proj.bias.grad.abs().sum()) > 0, f"projection {idx} bias grad == 0"

    # Every parameter has a grad tensor (finite).  Layers strictly upstream of
    # the zero projections have zero grad on this first step only.
    projection_param_ids = {id(p) for proj in projections for p in proj.parameters()}
    for name, param in adapter.named_parameters():
        assert param.grad is not None, f"{name} has no gradient tensor at init"
        assert torch.isfinite(
            param.grad
        ).all(), f"{name} has a non-finite gradient at init"
        if id(param) not in projection_param_ids:
            assert (
                torch.count_nonzero(param.grad) == 0
            ), f"{name} unexpectedly has non-zero upstream grad at init"


def test_zero_init_false_outputs_change_and_every_parameter_trains():
    for act in ("silu", "gelu", "relu"):
        torch.manual_seed(50)
        adapter = _make_adapter(
            hidden_dim=8, num_levels=3, act=act, zero_init=False
        ).eval()
        assert any(
            torch.count_nonzero(p.weight) > 0 for p in adapter.residual_projections()
        )
        feats = _make_feats(DEFAULT_SHAPES, hidden_dim=8, batch=2, seed=51)
        with torch.no_grad():
            outs = adapter(feats)
        assert type(outs) is list and len(outs) == 3
        for f, o in zip(feats, outs):
            assert o.shape == f.shape and torch.isfinite(o).all()
            assert not torch.allclose(
                o, f, atol=1e-6, rtol=0
            ), f"output unchanged for zero_init=False act={act}"

    # Smooth activations: every input and parameter gets non-zero grad.
    for act in ("silu", "gelu"):
        torch.manual_seed(52)
        adapter = _make_adapter(
            hidden_dim=8, num_levels=3, act=act, zero_init=False
        ).train()
        feats = _make_feats(
            DEFAULT_SHAPES, hidden_dim=8, batch=2, requires_grad=True, seed=53
        )
        outs = adapter(feats)
        assert all(torch.isfinite(o).all() for o in outs)
        cots = _random_cotangents(outs, seed=54)
        sum((o * c).sum() for o, c in zip(outs, cots)).backward()
        _assert_input_grads(feats)
        _assert_all_param_grads(adapter)

    # ReLU can leave a narrow channel-attention bottleneck inactive (exact zero
    # grad); gradients must still exist and be finite for every parameter.
    torch.manual_seed(55)
    relu_adapter = _make_adapter(
        hidden_dim=8, num_levels=3, act="relu", zero_init=False
    ).train()
    relu_feats = _make_feats(
        DEFAULT_SHAPES, hidden_dim=8, batch=2, requires_grad=True, seed=56
    )
    relu_outs = relu_adapter(relu_feats)
    assert all(torch.isfinite(o).all() for o in relu_outs)
    sum(o.square().mean() for o in relu_outs).backward()
    _assert_input_grads(relu_feats)
    _assert_all_param_grads(relu_adapter, allow_zero=True)


def test_perturbed_zero_init_projections_activate_every_path():
    for act in ("silu", "gelu"):
        torch.manual_seed(60)
        adapter = _make_adapter(
            hidden_dim=8, num_levels=3, act=act, zero_init=True
        ).eval()
        feats = _make_feats(DEFAULT_SHAPES, hidden_dim=8, batch=2, seed=61)
        _assert_identity(adapter, feats)

        _perturb_projections(adapter, seed=62, scale=0.05)
        with torch.no_grad():
            outs = adapter(feats)
        assert len(outs) == 3
        for f, o in zip(feats, outs):
            assert o.shape == f.shape and torch.isfinite(o).all()
            assert not torch.allclose(
                o, f, atol=1e-6, rtol=0
            ), "residual stayed zero after perturbing the final projections"

        adapter.train()
        feats_g = [f.clone().requires_grad_(True) for f in feats]
        outs_g = adapter(feats_g)
        cots = _random_cotangents(outs_g, seed=63)
        sum((o * c).sum() for o, c in zip(outs_g, cots)).backward()
        _assert_input_grads(feats_g)
        _assert_all_param_grads(adapter)

    # Re-zeroing all projections restores the exact identity.
    adapter.zero_init_projections()
    for proj in adapter.residual_projections():
        assert torch.count_nonzero(proj.weight) == 0
        assert torch.count_nonzero(proj.bias) == 0
    with torch.no_grad():
        _assert_identity(adapter, feats)


# ---------------------------------------------------------------------------
# Optional paths: use_complement / use_fusion
# ---------------------------------------------------------------------------


def test_use_complement_false_disables_cross_level_flow():
    torch.manual_seed(70)
    feats = _make_feats(DEFAULT_SHAPES, hidden_dim=8, batch=2, seed=71)

    no_comp = _make_adapter(
        hidden_dim=8, num_levels=3, use_complement=False, zero_init=True
    ).eval()
    assert len(no_comp.complement_projs) == 0
    assert len(no_comp.residual_projections()) == 6
    assert not any(k.startswith("complement_projs.") for k in no_comp.state_dict())
    _assert_identity(no_comp, feats)
    total_with = sum(
        p.numel() for p in FBRTAdapter(hidden_dim=8, num_levels=3).parameters()
    )
    total_without = sum(p.numel() for p in no_comp.parameters())
    assert total_with - total_without == 2 * (8 * 8 + 8)  # two 1x1 projections

    torch.manual_seed(72)
    no_comp_nz = _make_adapter(
        hidden_dim=8, num_levels=3, use_complement=False, zero_init=False
    ).eval()
    with torch.no_grad():
        out_a = no_comp_nz(feats)
    assert all(
        o.shape == f.shape and torch.isfinite(o).all() for f, o in zip(feats, out_a)
    )
    assert all(
        not torch.allclose(o, f, atol=1e-6, rtol=0) for f, o in zip(feats, out_a)
    )
    # No top-down flow: changing only P5 leaves P3/P4 outputs bit-identical.
    feats_deep = [f.clone() for f in feats]
    feats_deep[2] = torch.randn_like(feats_deep[2])
    with torch.no_grad():
        out_b = no_comp_nz(feats_deep)
    assert torch.equal(out_a[0], out_b[0])
    assert torch.equal(out_a[1], out_b[1])
    assert not torch.allclose(out_a[2], out_b[2], atol=1e-6, rtol=0)

    # Gradients through the complement-off path (FCM + MKP only).
    torch.manual_seed(73)
    no_comp_train = _make_adapter(
        hidden_dim=8, num_levels=3, use_complement=False, zero_init=False
    ).train()
    feats_g = _make_feats(
        DEFAULT_SHAPES, hidden_dim=8, batch=2, requires_grad=True, seed=74
    )
    outs = no_comp_train(feats_g)
    sum(o.square().mean() for o in outs).backward()
    _assert_input_grads(feats_g)
    _assert_all_param_grads(no_comp_train)

    # With complement enabled and perturbed projections, a P5 change reaches
    # P4 and then P3 (odd/non-square sizes survive the nearest upsample).
    torch.manual_seed(75)
    with_comp = _make_adapter(
        hidden_dim=8, num_levels=3, use_complement=True, zero_init=True
    ).eval()
    _perturb_projections(with_comp, seed=76, scale=0.05)
    with torch.no_grad():
        out_c = with_comp(feats)
        out_d = with_comp(feats_deep)
    assert all(
        o.shape == f.shape and torch.isfinite(o).all() for f, o in zip(feats, out_c)
    )
    assert not torch.allclose(
        out_c[1], out_d[1], atol=1e-7, rtol=0
    ), "P5 change did not reach P4"
    assert not torch.allclose(
        out_c[0], out_d[0], atol=1e-7, rtol=0
    ), "P5 change did not reach P3"
    # No bottom-up flow: changing only P3 leaves P4/P5 untouched.
    feats_shallow = [torch.randn_like(feats[0]), feats[1], feats[2]]
    with torch.no_grad():
        out_e = with_comp(feats_shallow)
    assert torch.equal(out_c[2], out_e[2])
    assert torch.equal(out_c[1], out_e[1])


def test_use_fusion_false_paths_and_bare_identity():
    torch.manual_seed(80)
    feats = _make_feats(DEFAULT_SHAPES, hidden_dim=8, batch=2, seed=81)

    # use_fusion=False, use_complement=True: complement-only adapter.
    comp_only = _make_adapter(
        hidden_dim=8,
        num_levels=3,
        use_fusion=False,
        use_complement=True,
        zero_init=True,
    ).eval()
    assert len(comp_only.fcm_blocks) == 0 and len(comp_only.mkp_blocks) == 0
    assert len(comp_only.complement_projs) == 2
    assert len(comp_only.residual_projections()) == 2
    assert not any(
        k.startswith(("fcm_blocks.", "mkp_blocks.")) for k in comp_only.state_dict()
    )
    _assert_identity(comp_only, feats)

    _perturb_projections(comp_only, seed=82, scale=0.05)
    with torch.no_grad():
        outs = comp_only(feats)
    assert torch.equal(outs[2], feats[2])  # deepest level has no incoming cue
    assert not torch.allclose(outs[1], feats[1], atol=1e-6, rtol=0)
    assert not torch.allclose(outs[0], feats[0], atol=1e-6, rtol=0)
    for f, o in zip(feats, outs):
        assert o.shape == f.shape and torch.isfinite(o).all()

    comp_only.train()
    feats_g = [f.clone().requires_grad_(True) for f in feats]
    outs_g = comp_only(feats_g)
    cots = _random_cotangents(outs_g, seed=83)
    sum((o * c).sum() for o, c in zip(outs_g, cots)).backward()
    _assert_input_grads(feats_g)
    _assert_all_param_grads(comp_only)

    # zero_init=False complement-only path (P5 still untouched, P3/P4 change).
    torch.manual_seed(84)
    comp_only_nz = _make_adapter(
        hidden_dim=8, num_levels=3, use_fusion=False, zero_init=False
    ).eval()
    with torch.no_grad():
        outs_nz = comp_only_nz(feats)
    assert torch.equal(outs_nz[2], feats[2])
    assert all(
        o.shape == f.shape and torch.isfinite(o).all() for o, f in zip(outs_nz, feats)
    )
    assert not torch.allclose(outs_nz[1], feats[1], atol=1e-6, rtol=0)
    assert not torch.allclose(outs_nz[0], feats[0], atol=1e-6, rtol=0)

    # Both disabled: parameter-free exact identity even with zero_init=False,
    # and the backward Jacobian on the inputs is the identity.
    bare = _make_adapter(
        hidden_dim=8,
        num_levels=3,
        use_fusion=False,
        use_complement=False,
        zero_init=False,
    ).eval()
    assert sum(p.numel() for p in bare.parameters()) == 0
    assert len(bare.state_dict()) == 0
    outs_bare = bare(feats)
    assert type(outs_bare) is list and len(outs_bare) == 3
    for f, o in zip(feats, outs_bare):
        assert o.shape == f.shape and torch.equal(o, f)
    feats_bare = [f.clone().requires_grad_(True) for f in feats]
    outs_bare_g = bare(feats_bare)
    sum(o.sum() for o in outs_bare_g).backward()
    for f in feats_bare:
        assert f.grad is not None and torch.allclose(f.grad, torch.ones_like(f))

    # Remaining on/off combinations: init identity when zero_init=True, and
    # finite outputs in every combination when zero_init=False.
    for use_fusion in (True, False):
        for use_complement in (True, False):
            for zero_init in (True, False):
                adapter = _make_adapter(
                    hidden_dim=8,
                    num_levels=3,
                    use_fusion=use_fusion,
                    use_complement=use_complement,
                    zero_init=zero_init,
                )
                if zero_init:
                    _assert_identity(adapter, feats)
                else:
                    outs = adapter(feats)
                    assert all(
                        o.shape == f.shape and torch.isfinite(o).all()
                        for f, o in zip(feats, outs)
                    )


# ---------------------------------------------------------------------------
# Configurable kernels / reduction / levels and validation
# ---------------------------------------------------------------------------


def test_configurable_kernels_reduction_levels_and_odd_shapes():
    torch.manual_seed(90)
    shapes = [(5, 3), (3, 4), (2, 2), (1, 1)]
    feats = _make_feats(shapes, hidden_dim=16, batch=1, seed=91)
    adapter = _make_adapter(
        hidden_dim=16,
        num_levels=4,
        kernel_sizes=(3, 7),
        reduction=2,
        act="gelu",
        zero_init=True,
    ).eval()
    assert len(adapter.fcm_blocks) == 4 and len(adapter.mkp_blocks) == 4
    assert len(adapter.complement_projs) == 3
    branches = adapter.mkp_blocks[0].branches
    assert len(branches) == 2
    assert tuple(branches[0].kernel_size) == (3, 3)
    assert tuple(branches[1].kernel_size) == (7, 7)
    _assert_identity(adapter, feats)

    _perturb_projections(adapter, seed=92, scale=0.05)
    feats_g = [f.clone().requires_grad_(True) for f in feats]
    outs = adapter(feats_g)
    assert len(outs) == 4
    for f, o in zip(feats_g, outs):
        assert o.shape == f.shape and torch.isfinite(o).all()
        assert not torch.allclose(o, f, atol=1e-6, rtol=0)
    sum(o.square().mean() for o in outs).backward()
    _assert_input_grads(feats_g)
    _assert_all_param_grads(adapter)

    # Integer kernel_sizes shorthand and a single level (no complement).
    single = _make_adapter(
        hidden_dim=16, num_levels=1, kernel_sizes=3, act="relu"
    ).eval()
    assert single.kernel_sizes == (3,) and len(single.complement_projs) == 0
    x1 = [torch.randn(2, 16, 1, 3)]
    _assert_identity(single, x1)
    _assert_raises(ValueError, single, [])
    _assert_raises(ValueError, single, [x1[0], x1[0]])

    # Odd/tiny spatial sizes × activations × kernel sets.
    for act in ("silu", "relu", "gelu"):
        for k_sizes in ((1,), (1, 3, 5), (1, 3, 5, 7)):
            torch.manual_seed(93)
            adapter = _make_adapter(
                hidden_dim=8,
                num_levels=3,
                kernel_sizes=k_sizes,
                act=act,
                zero_init=True,
            ).eval()
            tiny_feats = _make_feats(
                [(5, 7), (3, 3), (1, 1)], hidden_dim=8, batch=2, seed=94
            )
            _assert_identity(adapter, tiny_feats)
            _perturb_projections(adapter, seed=95, scale=0.05)
            tiny_g = [f.clone().requires_grad_(True) for f in tiny_feats]
            outs = adapter(tiny_g)
            assert all(
                o.shape == f.shape and torch.isfinite(o).all()
                for f, o in zip(tiny_g, outs)
            )
            sum(o.square().mean() for o in outs).backward()
            _assert_input_grads(tiny_g)
            # ReLU may legitimately zero a narrow bottleneck's gradients.
            _assert_all_param_grads(adapter, allow_zero=True)


def test_invalid_inputs_and_constructor_arguments_raise():
    torch.manual_seed(110)
    adapter = _make_adapter(hidden_dim=8, num_levels=3).eval()
    feats = _make_feats(DEFAULT_SHAPES, hidden_dim=8, batch=2, seed=111)

    # Wrong number of feature maps.
    _assert_raises(ValueError, adapter, feats[:2])
    _assert_raises(ValueError, adapter, feats + [feats[-1]])
    _assert_raises(ValueError, adapter, [])
    _assert_raises(ValueError, _make_adapter(hidden_dim=8, num_levels=2), feats)

    # Wrong channels / rank / spatial size.
    _assert_raises(ValueError, adapter, [feats[0], feats[1], torch.randn(2, 7, 2, 3)])
    _assert_raises(ValueError, adapter, [feats[0], feats[1], torch.randn(2, 8, 2)])
    _assert_raises(
        ValueError, adapter, [feats[0], feats[1], torch.randn(2, 8, 2, 3, 1)]
    )
    _assert_raises(ValueError, adapter, [feats[0], feats[1], torch.randn(2, 8, 0, 3)])
    _assert_raises(ValueError, adapter, [feats[0], feats[1], torch.randn(2, 8, 3, 0)])

    # Not a feature list / not tensors.
    _assert_raises(TypeError, adapter, feats[0])
    _assert_raises(TypeError, adapter, [feats[0], feats[1], "not a tensor"])
    _assert_raises(TypeError, adapter, {"p3": feats[0], "p4": feats[1], "p5": feats[2]})

    # Constructor validation.
    bad_kwargs_list = [
        dict(hidden_dim=0),
        dict(hidden_dim=-8),
        dict(hidden_dim=True),
        dict(num_levels=0),
        dict(num_levels=-1),
        dict(num_levels=True),
        dict(reduction=0),
        dict(reduction=-4),
        dict(kernel_sizes=()),
        dict(kernel_sizes=(1, 2, 5)),
        dict(kernel_sizes=(0, 3)),
        dict(kernel_sizes=(-1, 3)),
        dict(kernel_sizes=True),
        dict(kernel_sizes="135"),
        dict(act="mish"),
        dict(act=""),
        dict(act=None),
    ]
    for bad_kwargs in bad_kwargs_list:
        _assert_raises(ValueError, FBRTAdapter, **bad_kwargs)


if __name__ == "__main__":
    _tests = [
        (name, obj)
        for name, obj in list(globals().items())
        if name.startswith("test_") and callable(obj)
    ]
    for _name, _fn in _tests:
        _fn()
        print(f"PASS {_name}")
    print(f"ALL {len(_tests)} TESTS PASSED")
