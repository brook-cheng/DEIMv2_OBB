"""Tiny-object-aware rotated-Gaussian geometry for OBB matching and losses.

Boxes are ``(cx, cy, w, h, theta)`` in normalized coordinates, matching
``engine.deim.obb_geometry``; ``theta`` is physical radians under the standard
rotation ``R = [[cos, -sin], [sin, cos]]``.  A box maps to a 2-D Gaussian with
mean ``(cx, cy)`` and covariance ``R diag((w/2)^2, (h/2)^2) R^T``; widths are
clamped from below by ``eps`` and covariances are pi-periodic in ``theta``.
This follows the rotated-Gaussian view of tiny-object assignment used by
RFLA/NWD/DotD.

W2 is the Gaussian Wasserstein-2 distance (not squared), computed from a
closed-form 2x2 SPD Bures expression without eigendecomposition.  ``size_norm``
is a dataset-scale object extent in normalized box units (for example the mean
small-object size): larger values flatten the NWD similarity and loss, while
smaller values make both more sensitive to center and shape errors.
"""

from __future__ import annotations

from typing import Tuple

import torch
from torch import Tensor

__all__ = [
    "obb_to_gaussian", "gaussian_wasserstein_distance", "nwd_from_w2",
    "gaussian_nwd_matrix", "gaussian_obb_loss",
]

Gaussian = Tuple[Tensor, Tensor]


def _check_eps(eps: float) -> float:
    eps = float(eps)
    if not eps > 0.0:
        raise ValueError(f"eps must be positive, got {eps}")
    return eps


def _validate_boxes(boxes: Tensor, name: str = "boxes") -> None:
    if not torch.is_tensor(boxes):
        raise TypeError(f"{name} must be a torch.Tensor")
    if boxes.ndim < 1 or boxes.shape[-1] != 5 or not boxes.is_floating_point():
        raise ValueError(f"{name} must be a floating (..., 5) tensor, got {tuple(boxes.shape)}")


def _unpack_gaussian(g: Gaussian, name: str) -> Gaussian:
    if not isinstance(g, (tuple, list)) or len(g) != 2:
        raise TypeError(f"{name} must be a (mean, covariance) tuple")
    mean, cov = g
    if not (torch.is_tensor(mean) and torch.is_tensor(cov)):
        raise TypeError(f"{name} mean and covariance must be torch.Tensor")
    if mean.ndim < 1 or mean.shape[-1] != 2 or cov.ndim < 2 or cov.shape[-2:] != (2, 2):
        raise ValueError(f"{name} needs mean (..., 2) and covariance (..., 2, 2)")
    if mean.shape[:-1] != cov.shape[:-2] or mean.dtype != cov.dtype or mean.device != cov.device:
        raise ValueError(f"{name} mean/covariance must share leading dims, dtype and device")
    if not mean.is_floating_point():
        raise TypeError(f"{name} must be floating point, got {mean.dtype}")
    return mean, cov


def _safe_sqrt(x: Tensor, eps: float) -> Tensor:
    """Nonnegative sqrt with finite gradient at zero (its value stays zero)."""
    info = torch.finfo(x.dtype)
    delta = max(eps * eps, (float(info.tiny) * float(info.eps)) ** 0.5)
    return (torch.sqrt(x.clamp_min(0.0) + delta * delta) - delta).clamp_min(0.0)


def obb_to_gaussian(boxes: Tensor, eps: float = 1e-6) -> Gaussian:
    """Convert normalized OBBs ``(..., 5)`` to Gaussian ``(mean, cov)``.

    Returns ``mean (..., 2)`` and covariance ``(..., 2, 2)`` equal to
    ``R diag((w/2)^2, (h/2)^2) R^T`` with ``w, h`` clamped to at least ``eps``.
    Dtype, device, and empty leading dimensions are preserved.
    """
    _validate_boxes(boxes)
    eps = _check_eps(eps)
    _, _, w, h, theta = boxes.unbind(dim=-1)
    w, h = w.clamp_min(eps), h.clamp_min(eps)
    cos_t, sin_t = torch.cos(theta), torch.sin(theta)
    var_w, var_h = (w * 0.5).square(), (h * 0.5).square()
    cov_xx = var_w * cos_t.square() + var_h * sin_t.square()
    cov_xy = (var_w - var_h) * cos_t * sin_t
    cov_yy = var_w * sin_t.square() + var_h * cos_t.square()
    mean = boxes[..., :2].clone()
    cov = torch.stack((cov_xx, cov_xy, cov_xy, cov_yy), dim=-1).reshape(boxes.shape[:-1] + (2, 2))
    return mean, cov


def gaussian_wasserstein_distance(a: Gaussian, b: Gaussian, eps: float = 1e-6) -> Tensor:
    """2-D Gaussian Wasserstein-2 distance (square root, not squared).

    For broadcastable ``a=(mu_a, A)`` and ``b=(mu_b, B)`` this is
    ``sqrt(||mu_a-mu_b||^2 + tr(A) + tr(B) - 2 sqrt(tr(AB) + 2 sqrt(det(A)det(B))))``.
    The 2x2 Bures term uses the closed-form symmetric expression below (no
    eigendecomposition).  ``eps`` stabilizes the square root at zero, so
    identical boxes give zero with finite gradients.
    """
    eps = _check_eps(eps)
    mean_a, cov_a = _unpack_gaussian(a, "a")
    mean_b, cov_b = _unpack_gaussian(b, "b")
    a00 = cov_a[..., 0, 0]
    a01 = 0.5 * (cov_a[..., 0, 1] + cov_a[..., 1, 0])
    a11 = cov_a[..., 1, 1]
    b00 = cov_b[..., 0, 0]
    b01 = 0.5 * (cov_b[..., 0, 1] + cov_b[..., 1, 0])
    b11 = cov_b[..., 1, 1]
    tr_a, tr_b = a00 + a11, b00 + b11
    det_a = (a00 * a11 - a01.square()).clamp_min(0.0)
    det_b = (b00 * b11 - b01.square()).clamp_min(0.0)
    sqrt_det_ab = torch.sqrt((det_a * det_b).clamp_min(0.0))
    tr_ab = a00 * b00 + 2.0 * a01 * b01 + a11 * b11
    bures = (tr_ab + 2.0 * sqrt_det_ab).clamp_min(0.0)
    # Closed-form Bures gap: tr(A)tr(B) - tr(AB) - 2sqrt(detA detB), rationalized.
    h = a00 * b11 + a11 * b00 - 2.0 * a01 * b01
    numerator = ((a00 * b11 - a11 * b00).square()
                 + 4.0 * (a00 * b01 - a01 * b00) * (a11 * b01 - a01 * b11)).clamp_min(0.0)
    info = torch.finfo(cov_a.dtype)
    floor = float(info.tiny) * float(info.eps)
    gap = numerator / (h + 2.0 * sqrt_det_ab).clamp_min(floor)
    cov_term = ((tr_a - tr_b).square() + 4.0 * gap) / (
        tr_a + tr_b + 2.0 * torch.sqrt(bures)
    ).clamp_min(floor)
    delta_mu_sq = (mean_a - mean_b).square().sum(dim=-1)
    return _safe_sqrt(delta_mu_sq + cov_term.clamp_min(0.0), eps)


def nwd_from_w2(w2: Tensor, size_norm: float = 0.05, eps: float = 1e-6) -> Tensor:
    """Map nonnegative W2 distances to NWD similarities ``exp(-W2/size_norm)``."""
    return torch.exp(-w2 / max(float(size_norm), _check_eps(eps)))


def gaussian_nwd_matrix(
    pred_boxes: Tensor, target_boxes: Tensor, size_norm: float = 0.05, eps: float = 1e-6
) -> Tensor:
    """Pairwise NWD similarity ``[N, M]`` for boxes ``[N, 5]`` and ``[M, 5]``.

    Entry ``(i, j)`` is ``exp(-W2 / max(size_norm, eps))`` in ``(0, 1]`` (up to
    floating-point underflow for extreme distances).  Empty inputs are safe.
    """
    _validate_boxes(pred_boxes, "pred_boxes")
    _validate_boxes(target_boxes, "target_boxes")
    if pred_boxes.ndim != 2 or target_boxes.ndim != 2:
        raise ValueError("pred_boxes and target_boxes must be [N, 5] and [M, 5]")
    eps = _check_eps(eps)
    pred_mean, pred_cov = obb_to_gaussian(pred_boxes, eps=eps)
    tgt_mean, tgt_cov = obb_to_gaussian(target_boxes, eps=eps)
    w2 = gaussian_wasserstein_distance(
        (pred_mean[:, None, :], pred_cov[:, None, :, :]),
        (tgt_mean[None, :, :], tgt_cov[None, :, :, :]),
        eps=eps,
    )
    return nwd_from_w2(w2, size_norm=size_norm, eps=eps)


def gaussian_obb_loss(
    pred_boxes: Tensor, target_boxes: Tensor, size_norm: float = 0.05,
    reduction: str = "none", eps: float = 1e-6,
) -> Tensor:
    """Paired Gaussian OBB loss ``1 - exp(-W2 / max(size_norm, eps))``.

    Inputs have identical shapes ``(..., 5)``.  ``reduction`` is ``'none'``
    (one loss per pair), ``'mean'``, or ``'sum'``; empty inputs reduce to zero.
    """
    if reduction not in ("none", "mean", "sum"):
        raise ValueError(f"reduction must be 'none', 'mean', or 'sum', got {reduction!r}")
    _validate_boxes(pred_boxes, "pred_boxes")
    _validate_boxes(target_boxes, "target_boxes")
    if pred_boxes.shape != target_boxes.shape:
        raise ValueError(f"box shapes must match, got {tuple(pred_boxes.shape)} and {tuple(target_boxes.shape)}")
    eps = _check_eps(eps)
    pred_mean, pred_cov = obb_to_gaussian(pred_boxes, eps=eps)
    tgt_mean, tgt_cov = obb_to_gaussian(target_boxes, eps=eps)
    w2 = gaussian_wasserstein_distance((pred_mean, pred_cov), (tgt_mean, tgt_cov), eps=eps)
    loss = 1.0 - nwd_from_w2(w2, size_norm=size_norm, eps=eps)
    if reduction == "none":
        return loss
    if reduction == "sum":
        return loss.sum()
    return loss.sum() / max(loss.numel(), 1)
