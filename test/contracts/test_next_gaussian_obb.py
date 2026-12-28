"""Contract tests for the self-contained rotated-Gaussian OBB module.

Runs with pytest, or directly with a torch-only Python:
    python test/contracts/test_next_gaussian_obb.py
The engine package is loaded by file path, so no heavy engine imports occur.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import torch
from torch.testing import assert_close

_MODULE_PATH = Path(__file__).resolve().parents[2] / "engine" / "deim" / "obb_gaussian.py"
_SPEC = importlib.util.spec_from_file_location("_contract_obb_gaussian", _MODULE_PATH)
_MOD = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MOD)

obb_to_gaussian = _MOD.obb_to_gaussian
gaussian_wasserstein_distance = _MOD.gaussian_wasserstein_distance
gaussian_nwd_matrix = _MOD.gaussian_nwd_matrix
gaussian_obb_loss = _MOD.gaussian_obb_loss


def _sample_boxes(n, dtype, seed):
    gen = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=gen, dtype=dtype)
    wh = torch.rand(n, 2, generator=gen, dtype=dtype) * 0.08 + 0.02
    theta = (torch.rand(n, generator=gen, dtype=dtype) - 0.5) * math.pi
    return torch.cat((xy, wh, theta[:, None]), dim=-1)


def test_obb_to_gaussian_convention_clamping_and_dtype():
    boxes = torch.tensor(
        [
            [0.50, 0.50, 0.20, 0.10, 0.00],
            [0.50, 0.50, 0.20, 0.10, math.pi / 2],
            [0.25, 0.75, 0.08, 0.04, 0.37],
            [0.60, 0.30, 0.05, 0.12, -0.61],
        ],
        dtype=torch.float64,
    )
    for dtype in (torch.float32, torch.float64):
        b = boxes.to(dtype)
        mean, cov = obb_to_gaussian(b)
        assert mean.shape == b.shape[:-1] + (2,)
        assert cov.shape == b.shape[:-1] + (2, 2)
        assert mean.dtype == cov.dtype == dtype
        assert mean.device == cov.device == b.device
        assert_close(mean.double(), b[..., :2].double(), atol=0, rtol=0)
        # Independent R diag((w/2)^2, (h/2)^2) R^T in float64.
        w = b[:, 2].double().clamp_min(1e-6)
        h = b[:, 3].double().clamp_min(1e-6)
        c, s = torch.cos(b[:, 4].double()), torch.sin(b[:, 4].double())
        rot = torch.stack(
            (torch.stack((c, -s), -1), torch.stack((s, c), -1)), dim=-2
        )
        expected = rot @ torch.diag_embed(torch.stack((w.square() / 4, h.square() / 4), -1)) @ rot.transpose(-1, -2)
        tol = 1e-5 if dtype == torch.float32 else 1e-12
        assert_close(cov.double(), expected, atol=tol, rtol=tol)
        assert_close(cov[0].double(), torch.diag(torch.tensor([0.01, 0.0025], dtype=torch.float64)), atol=tol, rtol=tol)
        assert_close(cov[1].double(), torch.diag(torch.tensor([0.0025, 0.01], dtype=torch.float64)), atol=tol, rtol=tol)

    # Degenerate/negative widths are clamped to eps.
    clamped = torch.tensor([[0.4, 0.6, 0.0, -1.0, 0.0], [0.5, 0.5, 1e-9, 1e-9, 0.0]], dtype=torch.float64)
    _, cov = obb_to_gaussian(clamped, eps=0.002)
    expected = torch.full((2, 2), (0.002 / 2) ** 2, dtype=torch.float64)
    assert_close(cov[:, 0, 0], expected[:, 0], atol=1e-15, rtol=0)
    assert_close(cov[:, 1, 1], expected[:, 1], atol=1e-15, rtol=0)
    assert_close(cov[:, 0, 1], torch.zeros(2, dtype=torch.float64), atol=0, rtol=0)


def test_wasserstein_axis_aligned_analytic_and_rotated_reference():
    pred = torch.tensor([[0.40, 0.52, 0.08, 0.04, 0.0]], dtype=torch.float64)
    tgt = torch.tensor([[0.43, 0.49, 0.06, 0.05, 0.0]], dtype=torch.float64)
    expected_sq = 0.03**2 + (-0.03) ** 2 + ((0.08 - 0.06) / 2) ** 2 + ((0.04 - 0.05) / 2) ** 2
    for dtype in (torch.float32, torch.float64):
        gp = obb_to_gaussian(pred.to(dtype))
        gt = obb_to_gaussian(tgt.to(dtype))
        d = gaussian_wasserstein_distance(gp, gt)
        tol = 1e-5 if dtype == torch.float32 else 1e-10
        assert_close(d.square().double().reshape(()), torch.tensor(expected_sq, dtype=torch.float64), atol=tol, rtol=tol)
        assert_close(d, gaussian_wasserstein_distance(gt, gp), atol=tol, rtol=tol)
        assert (d >= 0).all()

    # General rotated case against the textbook formula (float64).
    a = _sample_boxes(5, torch.float64, 11)
    b = _sample_boxes(5, torch.float64, 12)
    mean_a, cov_a = obb_to_gaussian(a)
    mean_b, cov_b = obb_to_gaussian(b)
    d = gaussian_wasserstein_distance((mean_a, cov_a), (mean_b, cov_b))
    dmu2 = (mean_a - mean_b).square().sum(-1)
    tr_a = cov_a.diagonal(dim1=-2, dim2=-1).sum(-1)
    tr_b = cov_b.diagonal(dim1=-2, dim2=-1).sum(-1)
    det_a = torch.linalg.det(cov_a)
    det_b = torch.linalg.det(cov_b)
    tr_ab = (cov_a @ cov_b).diagonal(dim1=-2, dim2=-1).sum(-1)
    inner = (tr_ab + 2 * torch.sqrt((det_a * det_b).clamp_min(0))).clamp_min(0)
    ref = torch.sqrt((dmu2 + tr_a + tr_b - 2 * torch.sqrt(inner)).clamp_min(0))
    assert_close(d, ref, atol=1e-10, rtol=1e-10)
    assert_close(d, gaussian_wasserstein_distance((mean_b, cov_b), (mean_a, cov_a)), atol=1e-10, rtol=1e-10)


def test_wasserstein_broadcast_rotation_periodicity_and_tiny_boxes():
    a = _sample_boxes(4, torch.float64, 21).unsqueeze(1)  # (4, 1, 5)
    b = _sample_boxes(3, torch.float64, 22).unsqueeze(0)  # (1, 3, 5)
    ga, gb = obb_to_gaussian(a), obb_to_gaussian(b)
    d = gaussian_wasserstein_distance(ga, gb)
    assert d.shape == (4, 3)
    assert torch.isfinite(d).all() and (d >= 0).all()
    for i in range(4):
        for j in range(3):
            single = gaussian_wasserstein_distance(obb_to_gaussian(a[i, 0]), obb_to_gaussian(b[0, j]))
            assert_close(d[i, j], single, atol=1e-12, rtol=1e-12)

    boxes = _sample_boxes(6, torch.float64, 23)
    mean, cov = obb_to_gaussian(boxes)
    assert_close(cov, cov.transpose(-1, -2), atol=0, rtol=0)
    assert (torch.linalg.det(cov) > 0).all()
    assert (torch.linalg.eigvalsh(cov) > 0).all()
    _, cov_pi = obb_to_gaussian(torch.cat((boxes[:, :4], boxes[:, 4:] + math.pi), -1))
    assert_close(cov, cov_pi, atol=1e-12, rtol=1e-12)
    assert_close(gaussian_wasserstein_distance((mean, cov), (mean, cov_pi)), torch.zeros(6, dtype=torch.float64), atol=1e-10, rtol=0)

    # Rotating both boxes (centers and orientation) leaves W2 invariant.
    other = _sample_boxes(6, torch.float64, 24)
    delta = 0.37
    c, s = math.cos(delta), math.sin(delta)
    def rotate(x):
        out = x.clone()
        out[:, 0] = c * x[:, 0] - s * x[:, 1]
        out[:, 1] = s * x[:, 0] + c * x[:, 1]
        out[:, 4] = x[:, 4] + delta
        return out
    d0 = gaussian_wasserstein_distance(obb_to_gaussian(boxes), obb_to_gaussian(other))
    d1 = gaussian_wasserstein_distance(obb_to_gaussian(rotate(boxes)), obb_to_gaussian(rotate(other)))
    assert_close(d0, d1, atol=1e-11, rtol=1e-11)

    # Tiny boxes: 1e-3 and 1e-4 extents stay finite and strictly SPD.
    for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
        tiny = torch.tensor(
            [[0.40, 0.50, 1e-3, 1e-3, 0.2], [0.70, 0.30, 1e-4, 1e-4, -0.6]],
            dtype=dtype,
        )
        gm, gc = obb_to_gaussian(tiny)
        assert torch.isfinite(gm).all() and torch.isfinite(gc).all()
        assert (torch.linalg.det(gc.double()) > 0).all()
        assert_close(gc, gc.transpose(-1, -2), atol=0, rtol=0)
        self_d = gaussian_wasserstein_distance((gm, gc), (gm, gc))
        assert_close(self_d, torch.zeros(2, dtype=dtype), atol=tol, rtol=0)
        shifted = tiny.clone()
        shifted[:, 0] += 1e-4
        shifted[:, 4] += 0.5
        moved = gaussian_wasserstein_distance((gm, gc), obb_to_gaussian(shifted, eps=1e-6))
        assert torch.isfinite(moved).all() and (moved > 0).all()
    for dtype in (torch.float32, torch.float64):
        tiny = torch.tensor([[0.4, 0.5, 1e-4, 1e-4, 0.3], [0.6, 0.2, 1e-3, 1e-3, 1.1]], dtype=dtype)
        gm, gc = obb_to_gaussian(tiny)
        d = gaussian_wasserstein_distance((gm[:1], gc[:1]), (gm[1:], gc[1:]))
        assert torch.isfinite(d).all() and (d >= 0).all()


def test_wasserstein_gradients_identity_and_finite_difference():
    for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-7)):
        pred = _sample_boxes(5, dtype, 31).requires_grad_(True)
        tgt = _sample_boxes(5, dtype, 32)
        d = gaussian_wasserstein_distance(obb_to_gaussian(pred), obb_to_gaussian(tgt))
        assert torch.isfinite(d).all() and (d > 0).all()
        d.sum().backward()
        assert pred.grad is not None and torch.isfinite(pred.grad).all()
        assert pred.grad.abs().sum() > 0

        # Identical boxes: zero distance and finite (zero) gradients.
        same = _sample_boxes(4, dtype, 33)
        pred_id = same.clone().requires_grad_(True)
        d_id = gaussian_wasserstein_distance(obb_to_gaussian(pred_id), obb_to_gaussian(same))
        assert_close(d_id, torch.zeros(4, dtype=dtype), atol=tol, rtol=0)
        d_id.sum().backward()
        assert pred_id.grad is not None and torch.isfinite(pred_id.grad).all()
        assert pred_id.grad.abs().max() <= 1e-6

    # Central-difference check of the full rotated OBB path (float64).
    pred = torch.tensor([[0.45, 0.55, 0.09, 0.045, 0.31]], dtype=torch.float64, requires_grad=True)
    tgt = torch.tensor([[0.48, 0.52, 0.07, 0.055, -0.22]], dtype=torch.float64)
    loss = gaussian_obb_loss(pred, tgt, size_norm=0.05, reduction="sum")
    (grad,) = torch.autograd.grad(loss, pred)
    numeric = torch.zeros_like(pred)
    step = 1e-6
    with torch.no_grad():
        for i in range(5):
            plus, minus = pred.detach().clone(), pred.detach().clone()
            plus[0, i] += step
            minus[0, i] -= step
            numeric[0, i] = (
                gaussian_obb_loss(plus, tgt, size_norm=0.05, reduction="sum")
                - gaussian_obb_loss(minus, tgt, size_norm=0.05, reduction="sum")
            ) / (2 * step)
    assert torch.isfinite(grad).all()
    assert_close(grad, numeric, atol=1e-8, rtol=1e-5)


def test_gaussian_nwd_matrix_shape_range_diagonal_and_empty():
    for dtype, tol in ((torch.float32, 1e-6), (torch.float64, 1e-12)):
        pred = _sample_boxes(4, dtype, 41)
        tgt = _sample_boxes(3, dtype, 42)
        sim = gaussian_nwd_matrix(pred, tgt, size_norm=0.05)
        assert sim.shape == (4, 3) and sim.dtype == dtype
        assert torch.isfinite(sim).all()
        assert (sim > 0).all() and (sim <= 1).all()
        w2 = gaussian_wasserstein_distance(
            (obb_to_gaussian(pred)[0][:, None], obb_to_gaussian(pred)[1][:, None]),
            (obb_to_gaussian(tgt)[0][None], obb_to_gaussian(tgt)[1][None]),
        )
        assert_close(sim, torch.exp(-w2 / 0.05), atol=tol, rtol=tol)
        assert (gaussian_nwd_matrix(pred, tgt, size_norm=0.02) <= gaussian_nwd_matrix(pred, tgt, size_norm=0.2) + tol).all()

        same = _sample_boxes(5, dtype, 43)
        sim_self = gaussian_nwd_matrix(same, same.clone())
        assert_close(sim_self.diagonal(), torch.ones(5, dtype=dtype), atol=tol, rtol=tol)
        assert (sim_self <= 1).all() and torch.isfinite(sim_self).all()
        assert (sim_self.diagonal(dim1=-2, dim2=-1) >= 1 - tol).all()

        for n, m in ((0, 0), (0, 3), (4, 0)):
            p_empty = torch.empty(n, 5, dtype=dtype)
            t_empty = torch.empty(m, 5, dtype=dtype)
            empty_sim = gaussian_nwd_matrix(p_empty, t_empty)
            assert empty_sim.shape == (n, m) and empty_sim.numel() == 0
            assert empty_sim.dtype == dtype and torch.isfinite(empty_sim).all()

    # size_norm below eps is floored, never divides by zero.
    pred = _sample_boxes(2, torch.float64, 44)
    tgt = _sample_boxes(2, torch.float64, 45)
    floored = gaussian_nwd_matrix(pred, tgt, size_norm=0.0, eps=1e-3)
    assert torch.isfinite(floored).all() and (floored >= 0).all() and (floored <= 1).all()
    assert_close(gaussian_nwd_matrix(pred[:1], pred[:1], size_norm=-1.0), torch.ones(1, 1, dtype=torch.float64), atol=1e-12, rtol=0)


def test_gaussian_obb_loss_reductions_identity_nonzero_backward_and_empty():
    for dtype, tol in ((torch.float32, 1e-5), (torch.float64, 1e-12)):
        pred = _sample_boxes(2, dtype, 51).reshape(2, 1, 5).repeat(1, 3, 1).reshape(6, 5)
        tgt = _sample_boxes(2, dtype, 52).reshape(2, 1, 5).repeat(1, 3, 1).reshape(6, 5)
        none = gaussian_obb_loss(pred, tgt, size_norm=0.05, reduction="none")
        assert none.shape == pred.shape[:-1] and none.dtype == dtype
        w2 = gaussian_wasserstein_distance(obb_to_gaussian(pred), obb_to_gaussian(tgt))
        assert_close(none, 1 - torch.exp(-w2 / 0.05), atol=tol, rtol=tol)
        s = gaussian_obb_loss(pred, tgt, size_norm=0.05, reduction="sum")
        m = gaussian_obb_loss(pred, tgt, size_norm=0.05, reduction="mean")
        assert s.shape == () and m.shape == ()
        assert_close(s, none.sum(), atol=tol, rtol=tol)
        assert_close(m, none.mean(), atol=tol, rtol=tol)
        assert torch.isfinite(none).all() and (none >= 0).all() and (none <= 1).all()

        same = _sample_boxes(4, dtype, 53).reshape(2, 2, 5)
        ident = gaussian_obb_loss(same, same.clone(), reduction="none")
        assert ident.shape == (2, 2)
        assert_close(ident, torch.zeros(2, 2, dtype=dtype), atol=tol, rtol=0)

    base = torch.tensor([[0.5, 0.5, 0.10, 0.04, 0.0], [0.4, 0.6, 0.08, 0.05, 0.3]], dtype=torch.float64)
    shifted = base.clone()
    shifted[:, 0] += 0.01
    rotated = base.clone()
    rotated[:, 4] += 0.3
    assert (gaussian_obb_loss(shifted, base) > 0).all()
    assert (gaussian_obb_loss(rotated, base) > 0).all()
    # theta + pi is the same OBB orientation.
    assert_close(gaussian_obb_loss(torch.cat((base[:, :4], base[:, 4:] + math.pi), -1), base), torch.zeros(2, dtype=torch.float64), atol=1e-8, rtol=0)

    # Backward is finite for every reduction and at the identity point.
    pred = _sample_boxes(5, torch.float64, 54).requires_grad_(True)
    tgt = _sample_boxes(5, torch.float64, 55)
    for reduction in ("none", "sum", "mean"):
        pred.grad = None
        loss = gaussian_obb_loss(pred, tgt, reduction=reduction)
        loss.sum().backward()
        assert pred.grad is not None and torch.isfinite(pred.grad).all()
        assert pred.grad.abs().sum() > 0
    same = _sample_boxes(5, torch.float64, 56)
    pred_id = same.clone().requires_grad_(True)
    gaussian_obb_loss(pred_id, same, reduction="mean").backward()
    assert pred_id.grad is not None and torch.isfinite(pred_id.grad).all()
    assert pred_id.grad.abs().max() <= 1e-8

    for shape in ((0, 5), (2, 0, 5)):
        empty = torch.empty(shape, dtype=torch.float32)
        none = gaussian_obb_loss(empty, torch.empty_like(empty), reduction="none")
        assert none.shape == shape[:-1] and none.numel() == 0
        for reduction in ("sum", "mean"):
            reduced = gaussian_obb_loss(empty, torch.empty_like(empty), reduction=reduction)
            assert reduced.shape == () and torch.isfinite(reduced).all()
            assert reduced.item() == 0.0
    empty = torch.empty(0, 5, dtype=torch.float32, requires_grad=True)
    gaussian_obb_loss(empty, torch.empty_like(empty), reduction="mean").backward()
    assert empty.grad is not None and empty.grad.shape == (0, 5)

    pred = _sample_boxes(2, torch.float32, 57)
    tgt = _sample_boxes(2, torch.float32, 58)
    try:
        gaussian_obb_loss(pred, tgt, reduction="avg")
    except ValueError:
        pass
    else:
        raise AssertionError("invalid reduction should raise ValueError")


if __name__ == "__main__":
    import traceback

    tests = [(name, fn) for name, fn in sorted(globals().items()) if name.startswith("test_") and callable(fn)]
    failed = []
    for name, fn in tests:
        try:
            fn()
            print(f"PASS {name}")
        except Exception:
            failed.append(name)
            traceback.print_exc()
    if failed:
        raise SystemExit(f"{len(failed)} failed: {', '.join(failed)}")
    print(f"All {len(tests)} contract tests passed.")
