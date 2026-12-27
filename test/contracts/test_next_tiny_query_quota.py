"""Contract tests for the DPGS-inspired fixed-budget tiny query quota.

Run with:
    pytest test/contracts/test_next_tiny_query_quota.py -v

The module under test only needs CPU torch; these tests never require CUDA.
They pin down the public contract of

* ``allocate_tiny_quota_indices(enc_scores, anchors_logits, topk,
  tiny_ratio=0.25, size_threshold=0.08, eps=1e-6) -> (indices, tiny_mask)``
* ``TinyQueryQuotaSelector`` (parameter-free nn.Module facade, registered).

Design recap: total query count stays fixed at ``topk``; a reserved quota of
``min(round(topk * tiny_ratio), topk, #valid tiny-prior tokens)`` slots is
filled first by max-class-logit score among anchor-valid tokens whose anchor
physical ``max(w, h) <= size_threshold``; the remaining slots are filled by
the same score among all remaining valid tokens; only if fewer than ``topk``
anchor-valid tokens exist is the budget padded from anchor-invalid tokens.
``tiny_mask`` marks only the reserved cluster of slots.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from engine.deim.tiny_query_quota import (
    TinyQueryQuotaSelector,
    allocate_tiny_quota_indices,
)


# ---------------------------------------------------------------------------
# Test helpers
# ---------------------------------------------------------------------------


def _make_anchors(
    n_tiny: int,
    n_deep: int,
    dim: int = 5,
    shallow_wh: float = 0.05,
    deep_wh=(0.1, 0.2),
) -> torch.Tensor:
    """Build ``[L, dim]`` logit anchors.

    The first ``n_tiny`` rows have anchor prior ``shallow_wh`` (0.05 = DEIM
    level 0), the rest cycle through ``deep_wh`` (0.1 / 0.2 = levels 1 / 2).
    Centre logits are 0.0 (sigmoid 0.5); an optional 5th OBB angle logit is
    finite (0.2) and must not affect the size test.
    """
    rows = []

    def add(wh: float) -> None:
        wh_logit = math.log(wh / (1.0 - wh))
        row = [0.0, 0.0, wh_logit, wh_logit]
        if dim > 4:
            row.extend([0.2] * (dim - 4))
        rows.append(row[:dim])

    for _ in range(n_tiny):
        add(shallow_wh)
    for i in range(n_deep):
        add(deep_wh[i % len(deep_wh)])
    return torch.tensor(rows, dtype=torch.float32)


def _valid(anchors: torch.Tensor) -> torch.Tensor:
    """Reference validity mask: every anchor channel finite -> [B, L]."""
    if anchors.dim() == 2:
        anchors = anchors.unsqueeze(0)
    return torch.isfinite(anchors.float()).all(dim=-1)


def _tiny_valid(
    anchors: torch.Tensor,
    size_threshold: float = 0.08,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Reference tiny-prior mask (valid & max(sigmoid(wh)) <= thr + eps)."""
    if anchors.dim() == 2:
        anchors = anchors.unsqueeze(0)
    wh = torch.sigmoid(anchors.float()[..., 2:4]).amax(dim=-1)
    return _valid(anchors) & (wh <= size_threshold + eps)


def _expected_selection(
    scores: torch.Tensor,
    anchors: torch.Tensor,
    topk: int,
    tiny_ratio: float = 0.25,
    size_threshold: float = 0.08,
    eps: float = 1e-6,
):
    """Scalar reference implementation of the documented selection order.

    Ranking = token score descending, then smaller token index first.  Output
    layout = [reserved tiny slots | remaining valid slots | fallback slots].
    """
    if anchors.dim() == 2:
        anchors = anchors.unsqueeze(0)
    batch_size, num_tokens = scores.shape[0], scores.shape[1]
    if anchors.shape[0] == 1:
        anchors = anchors.expand(batch_size, -1, -1)
    valid = _valid(anchors)
    tiny_valid = _tiny_valid(anchors, size_threshold=size_threshold, eps=eps)

    rows_indices, rows_mask = [], []
    for b in range(batch_size):
        raw_scores = scores[b].float().amax(dim=-1).tolist()
        # Same sanitisation as the implementation: NaN ranks as -inf.
        score_row = [
            -math.inf if math.isnan(v) else v for v in raw_scores
        ]
        order = sorted(
            range(num_tokens), key=lambda i: (-score_row[i], i)
        )
        valid_row = valid[b].tolist()
        tiny_row = tiny_valid[b].tolist()

        quota = 0
        if tiny_ratio > 0:
            quota = min(int(round(topk * tiny_ratio)), topk)
        tiny_order = [i for i in order if tiny_row[i]]
        n_tiny = min(quota, topk, len(tiny_order))
        tiny_sel = tiny_order[:n_tiny]

        chosen = set(tiny_sel)
        remainder = [
            i for i in order if valid_row[i] and i not in chosen
        ][: topk - n_tiny]
        chosen.update(remainder)
        fallback = [
            i for i in order if i not in chosen
        ][: topk - n_tiny - len(remainder)]

        rows_indices.append(tiny_sel + remainder + fallback)
        rows_mask.append([True] * n_tiny + [False] * (topk - n_tiny))
    return (
        torch.tensor(rows_indices, dtype=torch.long),
        torch.tensor(rows_mask, dtype=torch.bool),
    )


def _assert_value_error(fn) -> None:
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("expected ValueError")


def _assert_type_error(fn) -> None:
    try:
        fn()
    except TypeError:
        return
    raise AssertionError("expected TypeError")


def _deim_anchors(
    spatial_shapes,
    grid_size: float = 0.05,
    eps: float = 1e-2,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Mirror DEIM's ``_generate_anchors`` (logit-space anchors, +inf invalid)."""
    anchors = []
    for lvl, (h, w) in enumerate(spatial_shapes):
        grid_y, grid_x = torch.meshgrid(
            torch.arange(h), torch.arange(w), indexing="ij"
        )
        grid_xy = torch.stack([grid_x, grid_y], dim=-1)
        grid_xy = (grid_xy.unsqueeze(0) + 0.5) / torch.tensor(
            [w, h], dtype=dtype
        )
        wh = torch.ones_like(grid_xy) * grid_size * (2.0**lvl)
        anchors.append(
            torch.cat([grid_xy, wh], dim=-1).reshape(-1, h * w, 4)
        )
    anchors = torch.cat(anchors, dim=1)
    valid_mask = ((anchors > eps) & (anchors < 1 - eps)).all(-1, keepdim=True)
    anchors = torch.log(anchors / (1 - anchors))
    anchors = torch.where(valid_mask, anchors, torch.inf)
    return anchors.squeeze(0)  # [L, 4], a single shared batch of anchors


# ---------------------------------------------------------------------------
# Core selection contract
# ---------------------------------------------------------------------------


def test_basic_quota_shapes_masks_and_ranking():
    torch.manual_seed(0)
    B, L, C, topk = 2, 30, 5, 8
    anchors = _make_anchors(12, 18, dim=5)  # 12 shallow (0.05) + 18 deeper
    scores = torch.randn(B, L, C)
    # Row 0: make all tiny-prior tokens dominate, so tiny tokens are picked
    # both by the reserved quota and by the global remainder.  This checks
    # that tiny_mask marks ONLY the reserved slots, not every tiny token.
    scores[0, :12, :] += 10.0

    idx, mask = allocate_tiny_quota_indices(
        scores, anchors, topk, tiny_ratio=0.25, size_threshold=0.08
    )
    exp_idx, exp_mask = _expected_selection(scores, anchors, topk)

    assert idx.dtype == torch.long and idx.device == scores.device
    assert mask.dtype == torch.bool and mask.device == scores.device
    assert idx.shape == (B, topk) and mask.shape == (B, topk)
    assert torch.equal(idx, exp_idx)
    assert torch.equal(mask, exp_mask)
    assert mask.sum(-1).tolist() == [2, 2]
    assert mask[:, :2].all() and not mask[:, 2:].any()

    valid = _valid(anchors).expand(B, -1)
    tiny_valid = _tiny_valid(anchors).expand(B, -1)
    token_scores = scores.amax(dim=-1)

    for b in range(B):
        row = idx[b]
        assert torch.unique(row).numel() == topk
        assert valid[b][row].all()  # 30 valid tokens >= topk: no invalid pick
        # Reserved slots are valid tiny-prior tokens and are the top-scoring
        # tiny-prior tokens (ties broken by index).
        reserved = row[mask[b]]
        assert torch.equal(reserved, row[:2])
        assert tiny_valid[b][reserved].all()
        tiny_order = sorted(
            torch.nonzero(tiny_valid[b], as_tuple=False).flatten().tolist(),
            key=lambda i: (-float(token_scores[b, i]), i),
        )
        assert reserved.tolist() == tiny_order[:2]
        unselected_tiny = tiny_valid[b].clone()
        unselected_tiny[reserved] = False
        if unselected_tiny.any():
            assert float(token_scores[b][reserved].min()) >= float(
                token_scores[b][unselected_tiny].max()
            ) - 1e-6
        # Remainder slots are the top-scoring unselected valid tokens; the
        # unselected pool includes leftover tiny-prior tokens.
        remainder = row[2:]
        rest_valid = valid[b].clone()
        rest_valid[row] = False
        if rest_valid.any():
            assert float(token_scores[b][remainder].min()) >= float(
                token_scores[b][rest_valid].max()
            ) - 1e-6

    # Row 0: six tiny-prior tokens were taken by the GLOBAL remainder, and
    # their tiny_mask entries must remain False.
    remainder_tiny_row0 = tiny_valid[0][idx[0, 2:]]
    assert int(remainder_tiny_row0.sum()) == 6
    assert not mask[0, 2:].any()

    # Anchors batch broadcast: [1, L, D] and 2D [L, D] must match [B, L, D].
    idx_1, mask_1 = allocate_tiny_quota_indices(
        scores, anchors.unsqueeze(0).expand(B, -1, -1), topk
    )
    idx_2d, mask_2d = allocate_tiny_quota_indices(scores, anchors, topk)
    assert torch.equal(idx_1, idx) and torch.equal(mask_1, mask)
    assert torch.equal(idx_2d, idx) and torch.equal(mask_2d, mask)

    # B=1 works with [1, L, D] anchors and returns [1, topk].
    idx_b1, mask_b1 = allocate_tiny_quota_indices(
        scores[:1], anchors.unsqueeze(0), topk
    )
    assert idx_b1.shape == (1, topk) and mask_b1.shape == (1, topk)
    assert mask_b1.sum().item() == 2
    assert torch.equal(idx_b1[0], exp_idx[0])
    assert torch.equal(mask_b1[0], exp_mask[0])


def test_per_sample_anchor_priors_and_low_score_reserved_slot():
    torch.manual_seed(1)
    B, L, topk = 3, 30, 8
    base = _make_anchors(12, 18, dim=5)
    anchors = base.unsqueeze(0).repeat(B, 1, 1)
    # Row 0: 12 tiny-prior tokens (0..11).
    # Row 1: only tokens 0, 1 stay tiny; 2..11 become deep (wh 0.1).
    anchors[1, 2:12, 2:4] = base[12, 2:4]
    # Row 2: only token 0 stays tiny.
    anchors[2, 1:12, 2:4] = base[12, 2:4]
    scores = torch.randn(B, L, 4)
    # Row 2's only tiny token gets a terrible score; the reserved quota must
    # still spend its one tiny slot on it.
    scores[2, 0, :] = -50.0

    idx, mask = allocate_tiny_quota_indices(
        scores, anchors, topk, tiny_ratio=0.25
    )
    exp_idx, exp_mask = _expected_selection(scores, anchors, topk)
    assert torch.equal(idx, exp_idx) and torch.equal(mask, exp_mask)
    assert mask.sum(-1).tolist() == [2, 2, 1]
    assert mask[0, :2].all() and not mask[0, 2:].any()
    assert mask[1, :2].all() and not mask[1, 2:].any()
    assert mask[2, 0].item() is True and not mask[2, 1:].any()
    assert idx[2, 0].item() == 0
    tiny_valid = _tiny_valid(anchors)
    for b in range(B):
        assert torch.unique(idx[b]).numel() == topk
        reserved = idx[b][mask[b]]
        assert tiny_valid[b][reserved].all()
        # No cross-batch leakage: reserved tiny tokens belong to row b's mask.
        assert int(mask[b].sum()) == int(tiny_valid[b].sum().clamp(max=2))


def test_zero_ratio_and_no_tiny_prior_match_global_topk():
    torch.manual_seed(2)
    B, L, topk = 2, 30, 8
    scores = torch.randn(B, L, 4)
    anchors = _make_anchors(12, 18, dim=5).unsqueeze(0).expand(B, -1, -1)
    valid = _valid(anchors)

    idx_ratio0, mask_ratio0 = allocate_tiny_quota_indices(
        scores, anchors, topk, tiny_ratio=0.0
    )
    idx_negative, mask_negative = allocate_tiny_quota_indices(
        scores, anchors, topk, tiny_ratio=-0.75
    )
    # Threshold 0.04 is below the 0.05 shallow prior -> zero tiny-prior tokens.
    idx_no_tiny, mask_no_tiny = allocate_tiny_quota_indices(
        scores, anchors, topk, tiny_ratio=0.25, size_threshold=0.04
    )
    assert int(_tiny_valid(anchors, size_threshold=0.04).sum()) == 0

    baseline = torch.topk(scores.amax(dim=-1), topk, dim=-1).indices
    for idx, mask in (
        (idx_ratio0, mask_ratio0),
        (idx_negative, mask_negative),
        (idx_no_tiny, mask_no_tiny),
    ):
        assert idx.shape == (B, topk) and mask.shape == (B, topk)
        assert not mask.any()
        for b in range(B):
            assert torch.unique(idx[b]).numel() == topk
            assert valid[b][idx[b]].all()
            assert set(idx[b].tolist()) == set(baseline[b].tolist())
            selected = scores[b].amax(dim=-1)[idx[b]]
            rest = valid[b].clone()
            rest[idx[b]] = False
            if rest.any():
                assert float(selected.min()) >= float(
                    scores[b].amax(dim=-1)[rest].max()
                ) - 1e-6

    exp_idx, exp_mask = _expected_selection(scores, anchors, topk, tiny_ratio=0.0)
    assert torch.equal(idx_ratio0, exp_idx) and torch.equal(mask_ratio0, exp_mask)
    assert torch.equal(idx_ratio0, idx_negative)
    assert torch.equal(mask_ratio0, mask_negative)
    assert torch.equal(idx_ratio0, idx_no_tiny)
    assert torch.equal(mask_ratio0, mask_no_tiny)


def test_quota_saturation_rounding_and_threshold_configurability():
    torch.manual_seed(3)
    B, L = 1, 30
    scores = torch.randn(B, L, 3)
    anchors = _make_anchors(12, 18, dim=4)  # 0..11 tiny (0.05), deep 0.1/0.2

    # tiny_ratio=1.0 and values above 1 saturate at topk when enough tiny
    # tokens exist: all 8 slots reserved and all picks are shallow tokens.
    idx_one, mask_one = allocate_tiny_quota_indices(
        scores, anchors, 8, tiny_ratio=1.0
    )
    exp_one = _expected_selection(scores, anchors, 8, tiny_ratio=1.0)
    assert torch.equal(idx_one, exp_one[0]) and torch.equal(mask_one, exp_one[1])
    assert mask_one.all() and mask_one.sum().item() == 8
    assert idx_one.shape == (1, 8)
    assert idx_one[0].max().item() < 12
    assert torch.unique(idx_one[0]).numel() == 8

    idx_over, mask_over = allocate_tiny_quota_indices(
        scores, anchors, 8, tiny_ratio=7.5
    )
    assert torch.equal(idx_over, idx_one) and torch.equal(mask_over, mask_one)

    # Tiny pool smaller than the quota: n_tiny = pool size, the remainder is
    # filled globally from the other valid tokens, mask stays n_tiny wide.
    anchors_few = anchors.clone()
    anchors_few[3:12, 2:4] = anchors[12, 2:4]  # only tokens 0, 1, 2 stay tiny
    assert int(_tiny_valid(anchors_few).sum()) == 3
    idx_few, mask_few = allocate_tiny_quota_indices(
        scores, anchors_few, 8, tiny_ratio=1.0
    )
    assert mask_few.sum().item() == 3
    assert mask_few[0, :3].all() and not mask_few[0, 3:].any()
    assert set(idx_few[0, :3].tolist()) == {0, 1, 2}
    assert torch.unique(idx_few[0]).numel() == 8
    exp_few = _expected_selection(scores, anchors_few, 8, tiny_ratio=1.0)
    assert torch.equal(idx_few, exp_few[0]) and torch.equal(mask_few, exp_few[1])

    # Quota uses Python's round() (round-half-to-even), as documented.
    _, mask_r10 = allocate_tiny_quota_indices(scores, anchors, 10, tiny_ratio=0.25)
    assert mask_r10.sum().item() == 2  # round(2.5) == 2
    _, mask_r6 = allocate_tiny_quota_indices(scores, anchors, 6, tiny_ratio=0.25)
    assert mask_r6.sum().item() == 2  # round(1.5) == 2
    # A positive ratio whose rounded quota is zero behaves like ratio 0.
    _, mask_round_zero = allocate_tiny_quota_indices(
        scores, anchors, 2, tiny_ratio=0.1
    )
    assert not mask_round_zero.any()  # round(0.2) == 0

    # size_threshold is configurable: raising it to 0.1 includes the 0.1
    # deep priors (tokens 12, 14, ..., 28 -> 9 more) but not the 0.2 priors.
    assert int(_tiny_valid(anchors, size_threshold=0.1).sum()) == 21
    idx_01, mask_01 = allocate_tiny_quota_indices(
        scores, anchors, 8, tiny_ratio=0.25, size_threshold=0.1
    )
    exp_01 = _expected_selection(
        scores, anchors, 8, tiny_ratio=0.25, size_threshold=0.1
    )
    assert torch.equal(idx_01, exp_01[0]) and torch.equal(mask_01, exp_01[1])
    assert mask_01.sum().item() == 2
    assert _tiny_valid(anchors, size_threshold=0.1)[0][idx_01[0][mask_01[0]]].all()


# ---------------------------------------------------------------------------
# Invalid anchors and fallback
# ---------------------------------------------------------------------------


def test_invalid_anchors_are_excluded_even_with_huge_scores():
    torch.manual_seed(4)
    B, L, topk = 2, 14, 6
    # 0..4 tiny-prior candidates, 5..13 deep.
    anchors = _make_anchors(5, 9, dim=5)
    anchors[[2, 5, 6, 10]] = float("inf")  # whole row invalid (+inf)
    anchors[0, 4] = float("inf")  # only angle channel non-finite -> invalid
    anchors[3, 0] = float("-inf")  # only centre channel non-finite -> invalid
    anchors[7, 3] = float("nan")  # deep row with a NaN channel -> invalid

    # Valid: tiny {1, 4}, deep {8, 9, 11, 12, 13} = 7 valid >= topk.
    valid = _valid(anchors)[0]
    tiny_valid = _tiny_valid(anchors)[0]
    assert valid.nonzero().flatten().tolist() == [1, 4, 8, 9, 11, 12, 13]
    assert tiny_valid.nonzero().flatten().tolist() == [1, 4]

    scores = torch.randn(B, L, 4)
    invalid_indices = (~valid).nonzero().flatten().tolist()
    scores[:, invalid_indices, :] = 1000.0  # invalid tokens must never win

    idx, mask = allocate_tiny_quota_indices(
        scores, anchors, topk, tiny_ratio=0.25
    )
    exp_idx, exp_mask = _expected_selection(scores, anchors, topk)
    assert torch.equal(idx, exp_idx) and torch.equal(mask, exp_mask)
    assert mask.sum(-1).tolist() == [2, 2]  # quota (round(1.5)==2), pool=2
    assert mask[:, :2].all() and not mask[:, 2:].any()
    for b in range(B):
        assert torch.unique(idx[b]).numel() == topk
        assert valid[idx[b]].all()  # no invalid anchor may be selected
        assert not set(invalid_indices) & set(idx[b].tolist())
        assert set(idx[b, :2].tolist()) == {1, 4}
        assert tiny_valid[idx[b][mask[b]]].all()
        # All four non-tiny slots are the highest-scoring valid deep tokens.
        assert set(idx[b, 2:].tolist()) <= {8, 9, 11, 12, 13}


def test_fallback_only_after_all_valid_tokens_is_deterministic():
    torch.manual_seed(5)
    B, L, topk = 2, 12, 8
    anchors = _make_anchors(4, 8, dim=4)  # 0..3 tiny, 4..11 deep
    invalid_indices = [1, 6, 7, 8, 9, 10, 11]
    anchors[invalid_indices] = float("inf")
    # Valid = {0, 2, 3, 4, 5}: 3 tiny-prior + 2 deep = 5 < topk = 8.
    valid = _valid(anchors)[0]
    assert valid.nonzero().flatten().tolist() == [0, 2, 3, 4, 5]

    scores = torch.randn(B, L, 3)
    # Anchor-invalid tokens get extreme scores: even so, every valid token
    # must be taken first.  NaN score is ranked as -inf in the fallback pool.
    scores[:, 9, :] = 200.0
    scores[:, 6, :] = 100.0
    scores[:, 1, :] = 50.0
    scores[:, 11, :] = 30.0
    scores[:, 7, :] = -100.0
    scores[:, 8, :] = -100.0
    scores[:, 10, :] = float("nan")

    idx, mask = allocate_tiny_quota_indices(scores, anchors, topk, tiny_ratio=0.25)
    exp_idx, exp_mask = _expected_selection(scores, anchors, topk)
    assert torch.equal(idx, exp_idx) and torch.equal(mask, exp_mask)
    assert idx.shape == (B, topk) and mask.shape == (B, topk)
    # Valid pool has 3 tiny tokens, quota = round(2.0) = 2 -> n_tiny = 2.
    assert mask.sum(-1).tolist() == [2, 2]
    assert mask[:, :2].all() and not mask[:, 2:].any()
    tiny_valid = _tiny_valid(anchors)[0]

    for b in range(B):
        assert torch.unique(idx[b]).numel() == topk
        # First all five valid tokens (all of them!), then three fallback
        # tokens, in score order: 9 (200), 6 (100), 1 (50).
        assert set(idx[b, :5].tolist()) == {0, 2, 3, 4, 5}
        assert valid[idx[b, :5]].all()
        assert not valid[idx[b, 5:]].any()
        assert idx[b, 5:].tolist() == [9, 6, 1]
        # Reserved slots are top-2 tiny-prior valid tokens {0,2,3}.
        assert set(idx[b, :2].tolist()) <= {0, 2, 3}
        assert tiny_valid[idx[b, :2]].all()
        # The third tiny valid token is picked globally right after the
        # reserved pair or within the remainder; all valid slots are higher
        # priority than every invalid slot.

    # Repeated calls are deterministic.
    idx2, mask2 = allocate_tiny_quota_indices(scores, anchors, topk, tiny_ratio=0.25)
    assert torch.equal(idx, idx2) and torch.equal(mask, mask2)

    # topk == L with invalid tokens: all tokens returned once; valid first.
    idx_all, mask_all = allocate_tiny_quota_indices(
        scores[:1], anchors, L, tiny_ratio=0.25
    )
    assert sorted(idx_all[0].tolist()) == list(range(L))
    assert sorted(idx_all[0, :5].tolist()) == [0, 2, 3, 4, 5]
    assert valid[idx_all[0, :5]].all() and not valid[idx_all[0, 5:]].any()
    # topk == L == 12: quota = round(12 * 0.25) = 3 == tiny pool size.
    assert mask_all.sum().item() == 3
    assert mask_all[0, :3].all() and not mask_all[0, 3:].any()


# ---------------------------------------------------------------------------
# HBB / OBB anchors, ties, realistic DEIM memory
# ---------------------------------------------------------------------------


def test_hbb_and_obb_anchors_differ_only_by_angle_channel_validity():
    torch.manual_seed(6)
    B, L, topk = 2, 30, 8
    scores = torch.randn(B, L, 6)
    base4 = _make_anchors(12, 18, dim=4).unsqueeze(0).expand(B, -1, -1).contiguous()
    idx4, mask4 = allocate_tiny_quota_indices(scores, base4, topk, tiny_ratio=0.25)
    assert idx4.shape == (B, topk) and mask4.sum(-1).tolist() == [2, 2]

    angle = torch.linspace(-1.0, 1.0, L).unsqueeze(0).expand(B, -1).unsqueeze(-1)
    base5 = torch.cat([base4, angle], dim=-1)
    idx5, mask5 = allocate_tiny_quota_indices(scores, base5, topk, tiny_ratio=0.25)
    assert torch.equal(idx5, idx4) and torch.equal(mask5, mask4)

    # A non-finite 5th (angle) channel invalidates an OBB token even though
    # its first four anchor channels look tiny-valid.
    bad5 = base5.clone()
    bad5[:, 0, 4] = float("inf")
    bad5[:, 13, 4] = float("-inf")
    tiny_before = _tiny_valid(base5)
    tiny_after = _tiny_valid(bad5)
    assert tiny_before[:, 0].all() and not tiny_after[:, 0].any()
    assert not tiny_after[:, 13].any()
    scores_bad = scores.clone()
    scores_bad[:, [0, 13], :] = 500.0
    idx_bad, mask_bad = allocate_tiny_quota_indices(
        scores_bad, bad5, topk, tiny_ratio=0.25
    )
    exp_bad = _expected_selection(scores_bad, bad5, topk, tiny_ratio=0.25)
    assert torch.equal(idx_bad, exp_bad[0]) and torch.equal(mask_bad, exp_bad[1])
    for b in range(B):
        assert 0 not in idx_bad[b].tolist() and 13 not in idx_bad[b].tolist()
        assert torch.unique(idx_bad[b]).numel() == topk
        assert mask_bad[b].sum().item() == 2


def test_score_ties_are_deterministic_with_smaller_index_first():
    L, topk = 30, 8
    anchors = _make_anchors(12, 18, dim=5).unsqueeze(0)

    # Every score is tied: reserved picks tokens 0, 1 (index order); the
    # global remainder then picks tokens 2..7 by index order.
    scores_flat = torch.zeros(2, L, 3)
    idx, mask = allocate_tiny_quota_indices(scores_flat, anchors, topk, tiny_ratio=0.25)
    assert idx.tolist() == [list(range(topk)), list(range(topk))]
    assert mask[0].tolist() == [True] * 2 + [False] * 6
    assert torch.equal(idx[0], idx[1])

    # Ties at the tiny-quota boundary: tokens 10 and 11 have strictly higher
    # scores than the other tiny tokens, so they win the 2 reserved slots;
    # the tied remaining tokens are then taken in ascending index order.
    scores_bump = torch.zeros(1, L, 2)
    scores_bump[0, 10, :] = 5.0
    scores_bump[0, 11, :] = 4.5
    idx_bump, mask_bump = allocate_tiny_quota_indices(
        scores_bump, anchors, topk, tiny_ratio=0.25
    )
    assert idx_bump[0].tolist() == [10, 11, 0, 1, 2, 3, 4, 5]
    assert mask_bump[0].tolist() == [True, True] + [False] * 6
    assert torch.unique(idx_bump[0]).numel() == topk

    # Ties are stable across repeated calls.
    for _ in range(3):
        idx_again, mask_again = allocate_tiny_quota_indices(
            scores_bump, anchors, topk, tiny_ratio=0.25
        )
        assert torch.equal(idx_again, idx_bump) and torch.equal(mask_again, mask_bump)

    # All-tied input with more ties than quota in a batch and ties with NaN
    # scores: NaN ranks after finite scores, ties by index, no crash.
    scores_nan = torch.zeros(1, L, 2)
    scores_nan[0, 0:10, :] = float("nan")
    idx_nan, mask_nan = allocate_tiny_quota_indices(
        scores_nan, anchors, topk, tiny_ratio=0.25
    )
    assert torch.unique(idx_nan[0]).numel() == topk
    assert mask_nan.sum().item() == 2
    # Finite tiny tokens 10, 11 outrank NaN tiny tokens 0..9 for the quota.
    assert idx_nan[0, :2].tolist() == [10, 11]
    exp_nan, exp_mask_nan = _expected_selection(
        scores_nan, anchors, topk, tiny_ratio=0.25
    )
    assert torch.equal(idx_nan, exp_nan) and torch.equal(mask_nan, exp_mask_nan)


def test_realistic_deim_multilevel_anchors_with_300_query_budget():
    torch.manual_seed(7)
    spatial_shapes = [(16, 16), (8, 8), (4, 4)]
    num_tiny_tokens = 256  # level 0: 16*16 at prior 0.05
    L = 256 + 64 + 16
    B, C, topk = 2, 12, 300

    base = _deim_anchors(spatial_shapes, grid_size=0.05, eps=1e-2)
    assert base.shape == (L, 4)
    assert torch.isfinite(base).all()  # all grid anchors are valid for eps=1e-2
    valid = torch.isfinite(base).all(-1)
    max_wh = torch.sigmoid(base[:, 2:4]).amax(-1)
    # Default threshold 0.08 selects exactly the shallow level-0 anchors
    # (priors 0.05); level-1 (0.1) and level-2 (0.2) stay outside.
    tiny_valid = valid & (max_wh <= 0.08 + 1e-6)
    assert tiny_valid.sum().item() == num_tiny_tokens
    assert tiny_valid[:num_tiny_tokens].all()
    assert not tiny_valid[num_tiny_tokens:].any()

    # OBB (D=5) anchor tensor with batch 1, broadcast across the batch.
    anchors_obb = torch.cat(
        [base, torch.full((L, 1), 0.25)], dim=-1
    ).unsqueeze(0)  # [1, L, 5]
    scores = torch.randn(B, L, C)

    idx, mask = allocate_tiny_quota_indices(
        scores, anchors_obb, topk, tiny_ratio=0.25, size_threshold=0.08
    )
    assert idx.shape == (B, 300) and mask.shape == (B, 300)
    assert idx.dtype == torch.long and mask.dtype == torch.bool
    # quota = round(300 * 0.25) = 75 reserved tiny slots per image.
    assert mask.sum(-1).tolist() == [75, 75]
    assert mask[:, :75].all() and not mask[:, 75:].any()
    for b in range(B):
        row = idx[b]
        assert torch.unique(row).numel() == 300
        assert valid[row].all()  # 336 valid tokens >= 300: no fallback
        # Reserved slots are level-0 (shallow) tokens, selected in score order.
        assert (row[:75] < num_tiny_tokens).all()
        assert tiny_valid[row[:75]].all()
        token_scores = scores[b].amax(dim=-1)
        order = torch.argsort(token_scores, descending=True, stable=True)
        tiny_order = order[order < num_tiny_tokens]
        assert torch.equal(row[:75], tiny_order[:75])
        # Remainder = next 225 by global score, excluding the reserved picks.
        reserved = set(tiny_order[:75].tolist())
        rest = [i for i in order.tolist() if i not in reserved]
        assert row[75:].tolist() == rest[:225]
        # The mask marks only the reserved slots: many tiny-prior tokens are
        # expected to reappear in the global remainder (mask False).
        assert int((~mask[b] & tiny_valid[row]).sum()) > 0
    # 2D anchors with B=1 selects identically to the broadcast path.
    idx_2d, mask_2d = allocate_tiny_quota_indices(
        scores[:1], anchors_obb[0], topk, tiny_ratio=0.25
    )
    assert torch.equal(idx_2d, idx[:1]) and torch.equal(mask_2d, mask[:1])

    # tiny_ratio=0 degenerates to the baseline global top-k by max logit.
    idx0, mask0 = allocate_tiny_quota_indices(
        scores, anchors_obb, topk, tiny_ratio=0.0
    )
    assert not mask0.any()
    baseline = torch.topk(scores.amax(dim=-1), topk, dim=-1).indices
    for b in range(B):
        assert set(idx0[b].tolist()) == set(baseline[b].tolist())
        assert torch.unique(idx0[b]).numel() == 300
        assert valid[idx0[b]].all()


# ---------------------------------------------------------------------------
# Validation, empty budget, and module facade
# ---------------------------------------------------------------------------


def test_validation_and_empty_budget():
    torch.manual_seed(11)
    B, L = 2, 10
    scores = torch.randn(B, L, 3)
    anchors = _make_anchors(3, 7, dim=4)  # [L, 4]

    # topk bounds (D=4 HBB anchors also work for these checks)
    _assert_value_error(lambda: allocate_tiny_quota_indices(scores, anchors, L + 1))
    _assert_value_error(lambda: allocate_tiny_quota_indices(scores, anchors, -1))
    _assert_type_error(lambda: allocate_tiny_quota_indices(scores, anchors, 5.0))
    # rank / shape incompatibilities
    _assert_value_error(lambda: allocate_tiny_quota_indices(scores[0], anchors, 5))
    _assert_value_error(lambda: allocate_tiny_quota_indices(scores, anchors[:9], 5))
    _assert_value_error(lambda: allocate_tiny_quota_indices(scores, torch.zeros(B, L, 3), 5))
    _assert_value_error(lambda: allocate_tiny_quota_indices(scores, torch.zeros(3, L, 4), 5))
    _assert_value_error(lambda: allocate_tiny_quota_indices(scores.long(), anchors, 5))
    _assert_value_error(lambda: allocate_tiny_quota_indices(scores, torch.zeros(L, 4).to(torch.int64), 5))
    # non-finite scalar configuration
    _assert_value_error(
        lambda: allocate_tiny_quota_indices(scores, anchors, 5, tiny_ratio=float("nan"))
    )
    _assert_value_error(
        lambda: allocate_tiny_quota_indices(scores, anchors, 5, tiny_ratio=float("inf"))
    )
    _assert_value_error(
        lambda: allocate_tiny_quota_indices(scores, anchors, 5, size_threshold=float("inf"))
    )
    _assert_value_error(
        lambda: allocate_tiny_quota_indices(scores, anchors, 5, eps=float("nan"))
    )

    # topk == 0: valid empty outputs, same batch/device/dtypes.
    idx_empty, mask_empty = allocate_tiny_quota_indices(scores, anchors, 0)
    assert idx_empty.shape == (B, 0) and mask_empty.shape == (B, 0)
    assert idx_empty.dtype == torch.long and mask_empty.dtype == torch.bool
    assert idx_empty.device == scores.device and mask_empty.device == scores.device

    # topk == L returns every token exactly once, even when some anchors are
    # invalid (valid tokens first, fallback invalid tokens after).
    anchors_bad = anchors.clone()
    anchors_bad[[0, 4, 9]] = float("inf")
    scores2 = torch.randn(B, L, 3)
    idx_all, mask_all = allocate_tiny_quota_indices(
        scores2, anchors_bad, L, tiny_ratio=0.25
    )
    assert sorted(idx_all[0].tolist()) == list(range(L))
    assert sorted(idx_all[1].tolist()) == list(range(L))
    # Valid tiny-prior rows are 1 and 2 (row 0 is invalid) -> 2 tiny slots.
    assert mask_all.sum(-1).tolist() == [2, 2]
    exp_all, exp_mask_all = _expected_selection(scores2, anchors_bad, L)
    assert torch.equal(idx_all, exp_all) and torch.equal(mask_all, exp_mask_all)

    # Float64 scores / anchors are accepted and preserve the same selection.
    idx64, mask64 = allocate_tiny_quota_indices(
        scores2.double(), anchors_bad.double(), 5, tiny_ratio=0.25
    )
    exp64, exp_mask64 = _expected_selection(scores2, anchors_bad, 5)
    assert torch.equal(idx64, exp64) and torch.equal(mask64, exp_mask64)


def test_selector_module_wrapper_and_registration():
    from engine.core import GLOBAL_CONFIG, create

    assert GLOBAL_CONFIG["TinyQueryQuotaSelector"]["_name"] == "TinyQueryQuotaSelector"
    assert (
        GLOBAL_CONFIG["TinyQueryQuotaSelector"]["_pymodule"].__name__
        == "engine.deim.tiny_query_quota"
    )

    selector = TinyQueryQuotaSelector(
        topk=8, tiny_ratio=0.25, size_threshold=0.08, eps=1e-6
    )
    assert isinstance(selector, nn.Module)
    assert selector.topk == 8
    assert selector.tiny_ratio == 0.25
    assert selector.size_threshold == 0.08
    assert selector.eps == 1e-6
    # Parameter-free and buffer-free: no new learned state.
    assert list(selector.parameters()) == []
    assert list(selector.buffers()) == []
    assert selector.state_dict() == {}

    torch.manual_seed(13)
    scores = torch.randn(2, 30, 5)
    anchors = _make_anchors(12, 18, dim=5).unsqueeze(0).expand(2, -1, -1).contiguous()
    expected = allocate_tiny_quota_indices(
        scores, anchors, 8, tiny_ratio=0.25, size_threshold=0.08, eps=1e-6
    )
    for out in (selector(scores, anchors), selector.select(scores, anchors)):
        assert torch.equal(out[0], expected[0]) and torch.equal(out[1], expected[1])
    assert expected[0].shape == (2, 8) and expected[1].sum(-1).tolist() == [2, 2]

    # Call-level topk overrides the configured one.
    exp4 = allocate_tiny_quota_indices(scores, anchors, 4, tiny_ratio=0.25)
    out4 = selector(scores, anchors, topk=4)
    assert out4[0].shape == (2, 4) and out4[1].sum(-1).tolist() == [1, 1]
    assert torch.equal(out4[0], exp4[0]) and torch.equal(out4[1], exp4[1])

    # topk may be deferred to each call when omitted at construction.
    deferred = TinyQueryQuotaSelector(tiny_ratio=0.5, size_threshold=0.2)
    assert deferred.topk is None
    _assert_value_error(lambda: deferred.select(scores, anchors))
    idx_d, mask_d = deferred(scores, anchors, topk=6)
    exp_d = allocate_tiny_quota_indices(
        scores, anchors, 6, tiny_ratio=0.5, size_threshold=0.2
    )
    assert torch.equal(idx_d, exp_d[0]) and torch.equal(mask_d, exp_d[1])
    # Threshold 0.2 includes both 0.05 and 0.1 priors; quota = 3 per image.
    assert mask_d.sum(-1).tolist() == [3, 3]

    # Registry-based construction through engine.core.create (what
    # YAMLConfig resolves `type: TinyQueryQuotaSelector` to).
    created = create(
        "TinyQueryQuotaSelector",
        topk=8,
        tiny_ratio=0.25,
        size_threshold=0.08,
    )
    assert isinstance(created, TinyQueryQuotaSelector)
    assert created.topk == 8
    idx_c, mask_c = created(scores, anchors)
    assert torch.equal(idx_c, expected[0]) and torch.equal(mask_c, expected[1])
