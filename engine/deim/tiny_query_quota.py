"""Tiny-object query-quota selection (Revive-DETR DPGS-inspired) for DEIM.

Background
----------
Revive-DETR (BMVC 2026), Sec. 3.1 "Decoupled Prior Gated Sampling (DPGS)",
allocates a total query budget ``K`` asymmetrically: ``K_m = round(0.9 * K)``
queries are kept from the native semantic score, and the remaining
``K_c = K - K_m`` form a dedicated auxiliary stream that may only select
locations *not* already chosen by the native stream (masked Top-K).  The
paper's auxiliary stream uses a learned "shadow" Gaussian-prior branch and a
Laplacian curvature response.

Adaptation for DEIM's fixed-query setting
-----------------------------------------
This module keeps the total query count fixed (``topk``; 300 in the real
config) and introduces **no learned parameters**:

* ``tiny_ratio`` of the budget (``round(topk * tiny_ratio)`` slots at most) is
  reserved for tokens whose anchor prior is tiny, i.e. anchor-valid tokens
  whose physical width/height ``sigmoid(anchors[..., 2:4])`` is at most
  ``size_threshold``.  DEIM's ``_generate_anchors`` uses priors
  0.05 / 0.1 / 0.2 on levels 0 / 1 / 2, so the default
  ``size_threshold=0.08`` selects only the shallowest, highest-resolution
  anchor level.  The threshold is configurable in anchor-prior probability
  units and is compared as ``max(w, h) <= size_threshold + eps``.
* Reserved slots (``n_tiny``) are filled first, by token score among valid
  tiny-prior tokens only.  The token score is ``amax`` over the class logits,
  exactly the baseline ``_select_topk`` default (``"default"``).
* The remaining ``topk - n_tiny`` slots are filled by the same score among
  all valid tokens that were not already selected.  This mirrors DPGS's
  masked routing: tokens already consumed by the reserved quota are removed
  from the global pool.  Note that tiny-prior tokens which are not picked by
  the reserved quota may still be picked by this global remainder; they are
  then *not* marked in ``tiny_mask``.
* If fewer than ``topk`` anchor-valid tokens exist, all valid tokens are
  taken first and the remaining slots are deterministically filled from the
  anchor-invalid tokens, ranked by the same score order (fallback; no
  duplicates, no error).  ``topk > L`` raises ``ValueError``.

Compared with DPGS, the dedicated quota is selected *first* and the global
stream is filled around it, rather than selecting the semantic stream first
and masking it out of the auxiliary stream.  Both are disjoint unions of
total size ``K``; reserving first guarantees the tiny quota is fully used
whenever enough tiny-prior tokens exist.

Determinism / tie-breaking
--------------------------
All ranking uses one stable descending sort over the ``L`` tokens.  The sort
input is laid out in ascending token index, so equal scores are broken by the
smaller token index first.  The same order drives the tiny pool, the global
remainder and the fallback pool.  ``+/-inf`` scores rank normally; NaN token
scores are treated as ``-inf``.  Anchor validity is decided only by
``torch.isfinite(anchors).all(-1)`` (any non-finite entry makes the token
invalid, including the fifth OBB angle channel); score values never change
validity.  Selection runs under ``torch.no_grad`` and returns integer/bool
tensors only.

Output layout
-------------
``indices[b]`` = [reserved tiny slots (``n_tiny``), remaining valid slots,
fallback slots (only when valid tokens < topk)].  Within each block tokens
are in descending score order.  ``tiny_mask[b]`` is ``True`` exactly for the
first ``n_tiny`` slots, so ``tiny_mask.sum(-1) == n_tiny``.  ``n_tiny`` is
``min(round(topk * tiny_ratio), topk, number of valid tiny-prior tokens)``;
a non-positive ``tiny_ratio`` disables the quota and a ratio >= 1 saturates
at ``topk``.  ``round`` is Python's built-in (round-half-to-even).

``eps`` is a small absolute tolerance added to ``size_threshold`` in
probability space, guarding the boundary against sigmoid/logit round-off.

Registration
------------
``TinyQueryQuotaSelector`` is an ``nn.Module`` facade with no parameters or
buffers, registered as ``TinyQueryQuotaSelector`` in ``engine.core``'s global
registry so it can be referenced from configs once this module is imported
(e.g. from the decoder module).  The primary API is the pure function
:func:`allocate_tiny_quota_indices`.
"""

from __future__ import annotations

import math
import operator
from typing import Optional, Tuple

import torch
import torch.nn as nn

from ..core import register

__all__ = ["TinyQueryQuotaSelector", "allocate_tiny_quota_indices"]


def _as_topk(topk: int) -> int:
    """Return ``topk`` as a plain int, rejecting floats and booleans."""
    if isinstance(topk, bool):
        raise TypeError("topk must be an integer, got bool")
    try:
        return operator.index(topk)
    except TypeError as exc:
        raise TypeError(
            f"topk must be an integer, got {type(topk).__name__}"
        ) from exc


def _as_finite_float(name: str, value: float) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"{name} must be a real number, got {value!r}") from exc
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def allocate_tiny_quota_indices(
    enc_scores: torch.Tensor,
    anchors_logits: torch.Tensor,
    topk: int,
    tiny_ratio: float = 0.25,
    size_threshold: float = 0.08,
    eps: float = 1e-6,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Select per-image query indices with a reserved tiny-anchor-prior quota.

    Args:
        enc_scores: Classification logits of shape ``[B, L, C]`` (``C >= 1``).
            A token's score is ``enc_scores.amax(dim=-1)``, i.e. the maximum
            class logit, the same default score used by DEIM's
            ``_select_topk``.
        anchors_logits: Logit-space anchors in the layout returned by DEIM's
            ``_generate_anchors``: ``[B, L, D]``, ``[1, L, D]`` (broadcast
            over the batch) or ``[L, D]`` (interpreted as ``[1, L, D]``).
            ``D >= 4`` is required; channels ``0:2`` are centre logits,
            channels ``2:4`` are width/height logits (an optional fifth
            channel, e.g. the OBB angle, is ignored for the size test but is
            still part of the finiteness check).  An entry that is not finite
            (baseline uses ``+inf``) marks the whole token invalid.
        topk: Total number of queries to return per image.  Must satisfy
            ``0 <= topk <= L``; ``topk > L`` raises ``ValueError``.
        tiny_ratio: Fraction of ``topk`` reserved for valid tiny-prior tokens.
            Defaults to ``0.25``.  Values ``<= 0`` disable the quota; values
            ``>= 1`` saturate at ``topk``.
        size_threshold: Maximum physical anchor ``max(w, h)`` (after sigmoid)
            for a token to count as tiny-prior.  Defaults to ``0.08``, which
            selects DEIM's level-0 priors (``0.05``) but not level-1
            (``0.1``) or level-2 (``0.2``).
        eps: Absolute tolerance added to ``size_threshold`` in probability
            space.  Defaults to ``1e-6``.

    Returns:
        Tuple ``(indices, tiny_mask)`` where

        * ``indices`` is a ``torch.long`` tensor of shape ``[B, topk]`` on
          ``enc_scores.device`` with no duplicate indices per row.  Reserved
          tiny slots come first, followed by the remaining valid slots, then
          fallback slots if valid tokens ran out.
        * ``tiny_mask`` is a ``torch.bool`` tensor of shape ``[B, topk]``;
          ``True`` marks exactly the reserved tiny-quota slots and is aligned
          with ``indices``.  ``tiny_mask.sum(-1)`` equals ``n_tiny``.

    Raises:
        TypeError: If ``topk`` is not an integer or numeric arguments are not
            real numbers.
        ValueError: If tensor ranks/shapes are incompatible, ``topk`` is
            negative or exceeds ``L``, or ``tiny_ratio``/``size_threshold``/
            ``eps`` is non-finite.
    """
    topk = _as_topk(topk)
    tiny_ratio = _as_finite_float("tiny_ratio", tiny_ratio)
    size_threshold = _as_finite_float("size_threshold", size_threshold)
    eps = _as_finite_float("eps", eps)

    if not isinstance(enc_scores, torch.Tensor):
        raise TypeError(
            f"enc_scores must be a torch.Tensor, got {type(enc_scores).__name__}"
        )
    if not isinstance(anchors_logits, torch.Tensor):
        raise TypeError(
            "anchors_logits must be a torch.Tensor, "
            f"got {type(anchors_logits).__name__}"
        )
    if enc_scores.dim() != 3:
        raise ValueError(
            "enc_scores must have shape [B, L, C], "
            f"got {tuple(enc_scores.shape)}"
        )
    if anchors_logits.dim() not in (2, 3):
        raise ValueError(
            "anchors_logits must have shape [B, L, D], [1, L, D] or [L, D], "
            f"got {tuple(anchors_logits.shape)}"
        )
    if not enc_scores.is_floating_point():
        raise ValueError(
            f"enc_scores must be a floating point tensor, got {enc_scores.dtype}"
        )
    if not anchors_logits.is_floating_point():
        raise ValueError(
            "anchors_logits must be a floating point tensor, "
            f"got {anchors_logits.dtype}"
        )

    batch_size, num_tokens, num_classes = enc_scores.shape
    if num_classes < 1:
        raise ValueError("enc_scores must have at least one class channel")

    anchors = anchors_logits
    if anchors.dim() == 2:
        anchors = anchors.unsqueeze(0)
    if anchors.shape[-1] < 4:
        raise ValueError(
            "anchors_logits must have at least 4 channels (cx, cy, w, h), "
            f"got {anchors.shape[-1]}"
        )
    if anchors.shape[-2] != num_tokens:
        raise ValueError(
            f"anchors_logits has {anchors.shape[-2]} tokens but enc_scores "
            f"has {num_tokens}"
        )
    if anchors.shape[0] not in (1, batch_size):
        raise ValueError(
            "anchors_logits batch dimension must be 1 or match enc_scores: "
            f"got anchors batch {anchors.shape[0]} and enc_scores batch "
            f"{batch_size}"
        )
    if anchors.device != enc_scores.device:
        raise ValueError(
            "anchors_logits and enc_scores must be on the same device: got "
            f"{anchors.device} and {enc_scores.device}"
        )

    if topk < 0:
        raise ValueError(f"topk must be non-negative, got {topk}")
    if topk > num_tokens:
        raise ValueError(
            f"topk ({topk}) cannot exceed the number of tokens L ({num_tokens})"
        )

    device = enc_scores.device
    if topk == 0:
        return (
            torch.empty((batch_size, 0), dtype=torch.long, device=device),
            torch.empty((batch_size, 0), dtype=torch.bool, device=device),
        )

    with torch.no_grad():
        # Keep extra precision for float64 inputs; lift low-precision inputs
        # to float32 before sorting / thresholding.
        rank_dtype = (
            torch.float32
            if enc_scores.dtype in (torch.float16, torch.bfloat16)
            else enc_scores.dtype
        )
        scores = enc_scores.to(rank_dtype).amax(dim=-1)
        # +inf / -inf rank normally; NaN must not poison top-k ordering.
        scores = torch.nan_to_num(
            scores,
            nan=float("-inf"),
            posinf=float("inf"),
            neginf=float("-inf"),
        )

        anchor_dtype = (
            torch.float32
            if anchors.dtype in (torch.float16, torch.bfloat16)
            else anchors.dtype
        )
        anchors = anchors.to(anchor_dtype)
        if anchors.shape[0] == 1 and batch_size != 1:
            anchors = anchors.expand(batch_size, -1, -1)

        valid = torch.isfinite(anchors).all(dim=-1)  # [B, L]
        anchor_wh = torch.sigmoid(anchors[..., 2:4])  # [B, L, 2]
        max_wh = anchor_wh.amax(dim=-1)  # [B, L]
        tiny_valid = valid & (max_wh <= size_threshold + eps)

        # Reserved tiny quota: round-half-to-even via Python's round().
        if tiny_ratio <= 0.0:
            quota = 0
        elif tiny_ratio >= 1.0:
            quota = topk
        else:
            quota = min(int(round(topk * tiny_ratio)), topk)
        if quota <= 0:
            n_tiny = torch.zeros(
                batch_size, dtype=torch.long, device=device
            )
        else:
            n_tiny = torch.clamp(tiny_valid.sum(dim=-1), max=quota)

        # Single deterministic ranking: score descending, then smaller token
        # index first because the input is in ascending-index order and the
        # sort is stable.
        order = torch.argsort(scores, dim=-1, descending=True, stable=True)
        valid_ordered = valid.gather(1, order)
        tiny_ordered = tiny_valid.gather(1, order)

        # 1) Reserved tiny-prior slots: top n_tiny among valid tiny tokens.
        tiny_rank = tiny_ordered.to(torch.long).cumsum(dim=1)
        tiny_selected = tiny_ordered & (tiny_rank <= n_tiny.unsqueeze(1))

        # 2) Global remainder: top (topk - n_tiny) valid tokens not already
        #    taken by the reserved quota.
        remainder_pool = valid_ordered & ~tiny_selected
        remainder_rank = remainder_pool.to(torch.long).cumsum(dim=1)
        remainder_need = (topk - n_tiny).unsqueeze(1)
        remainder_selected = remainder_pool & (remainder_rank <= remainder_need)

        # 3) Fallback: only reached when anchor-valid tokens < topk.  Fills
        #    from every remaining token (anchor-invalid included), in the same
        #    deterministic score order, until topk slots exist.
        valid_selected = tiny_selected | remainder_selected
        fallback_need = (
            (topk - valid_selected.sum(dim=1)).clamp(min=0).unsqueeze(1)
        )
        fallback_pool = ~valid_selected
        fallback_rank = fallback_pool.to(torch.long).cumsum(dim=1)
        fallback_selected = fallback_pool & (fallback_rank <= fallback_need)

        # Layout selected positions as [tiny slots | remainder slots |
        # fallback slots] while keeping descending-score order inside each
        # block.  Key ranges are disjoint per block and the key is unique
        # within a row, so valid remainder slots always precede fallback
        # (anchor-invalid) slots.
        positions = torch.arange(num_tokens, dtype=torch.long, device=device)
        positions = positions.unsqueeze(0).expand(batch_size, num_tokens)
        key = torch.where(
            tiny_selected,
            positions,
            torch.where(
                remainder_selected,
                positions + num_tokens,
                torch.where(
                    fallback_selected,
                    positions + 2 * num_tokens,
                    positions + 3 * num_tokens,
                ),
            ),
        )
        ordered_positions = torch.argsort(key, dim=-1, stable=True)[:, :topk]
        indices = order.gather(1, ordered_positions)
        tiny_mask = tiny_selected.gather(1, ordered_positions)

    return indices, tiny_mask


@register()
class TinyQueryQuotaSelector(nn.Module):
    """Parameter-free ``nn.Module`` facade for :func:`allocate_tiny_quota_indices`.

    It holds no parameters or buffers (``state_dict()`` is empty); it only
    stores configuration so a decoder can own the policy as a submodule and
    call ``selector(enc_scores, anchors_logits)`` or
    ``selector.select(enc_scores, anchors_logits)``.  If ``topk`` is omitted
    at construction it must be passed to every call.

    Args:
        topk: Optional fixed total query count.  ``None`` (default) defers it
            to each call; when set, call-level ``topk`` overrides it.
        tiny_ratio: Reserved fraction of ``topk`` for tiny-prior tokens.
        size_threshold: Physical anchor-prior size threshold (probability).
        eps: Absolute tolerance for the threshold comparison.
    """

    def __init__(
        self,
        topk: Optional[int] = None,
        tiny_ratio: float = 0.25,
        size_threshold: float = 0.08,
        eps: float = 1e-6,
    ):
        super().__init__()
        if topk is None:
            self.topk = None
        else:
            topk_int = _as_topk(topk)
            if topk_int < 0:
                raise ValueError(f"topk must be non-negative, got {topk_int}")
            self.topk = topk_int
        self.tiny_ratio = _as_finite_float("tiny_ratio", tiny_ratio)
        self.size_threshold = _as_finite_float("size_threshold", size_threshold)
        self.eps = _as_finite_float("eps", eps)

    def select(
        self,
        enc_scores: torch.Tensor,
        anchors_logits: torch.Tensor,
        topk: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Delegate to :func:`allocate_tiny_quota_indices` with stored config.

        Args:
            enc_scores: ``[B, L, C]`` classification logits.
            anchors_logits: ``[B, L, D]``, ``[1, L, D]`` or ``[L, D]`` logit
                anchors as returned by DEIM's ``_generate_anchors``.
            topk: Optional override of the configured query count; uses
                ``self.topk`` when ``None``.

        Returns:
            ``(indices, tiny_mask)`` as in :func:`allocate_tiny_quota_indices`.
        """
        resolved_topk = self.topk if topk is None else _as_topk(topk)
        if resolved_topk is None:
            raise ValueError(
                "topk is required: pass topk to select()/forward() or set it "
                "in the TinyQueryQuotaSelector constructor"
            )
        return allocate_tiny_quota_indices(
            enc_scores,
            anchors_logits,
            resolved_topk,
            tiny_ratio=self.tiny_ratio,
            size_threshold=self.size_threshold,
            eps=self.eps,
        )

    def forward(
        self,
        enc_scores: torch.Tensor,
        anchors_logits: torch.Tensor,
        topk: Optional[int] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.select(enc_scores, anchors_logits, topk=topk)
