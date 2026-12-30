#!/usr/bin/env python3
"""Regression test for d3_scale interpolation with inf reference logits.

The d3 refiner sees anchor-invalid reference boxes whose logits are +/-inf.
The base decoder tolerates them (sigmoid only); the counterfactual wrapper
must not turn inf-inf into NaN at any dose s in [0,1].
"""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from counterfactual_eval import interpolate_d3_residual  # noqa: E402

c0 = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
r0 = torch.tensor([[float("inf"), 0.5], [-float("inf"), 2.0]])
c1 = c0 + 0.5
r1 = torch.tensor([[float("inf"), 0.7], [-float("inf"), 2.4]])

for s in (0.0, 0.25, 0.5, 0.75, 1.0):
    oc, orr = interpolate_d3_residual(c0, r0, c1, r1, s)
    assert torch.isfinite(oc).all(), (s, oc)
    assert torch.isfinite(orr[0, 1]) and torch.isfinite(orr[1, 1]), (s, orr)
    assert torch.isinf(orr[0, 0]) and orr[0, 0] > 0, (s, orr)
    assert torch.isinf(orr[1, 0]) and orr[1, 0] < 0, (s, orr)
    assert not torch.isnan(orr).any(), (s, orr)
    if s == 0.0:
        assert torch.equal(oc, c0) and torch.equal(orr[1:, 1], r0[1:, 1])
    if s == 1.0:
        assert torch.equal(oc, c1)
        assert torch.equal(orr[0, 1], r1[0, 1]) and torch.equal(orr[1, 1], r1[1, 1])
    if s == 0.5:
        assert torch.allclose(oc, c0 + 0.25)
        assert torch.allclose(orr[0, 1], torch.tensor(0.6))
        assert torch.allclose(orr[1, 1], torch.tensor(2.2))
print("D3_INF_GUARD_OK")
