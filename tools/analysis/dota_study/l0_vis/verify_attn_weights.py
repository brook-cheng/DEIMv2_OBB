"""Verify the L0 cross-attention tensor invariants of the unified val NPZ.

Review 20261120_0929 section 3 ("runner 与校验可信度"): the old ad-hoc
``verify_attn.py`` printed a check but did not assert; also each head has its own
softmax over 12 points, so the per-head weights sum to 1 and the per-row total
across 8 heads sums to 8 (not 1).  This versioned script asserts the invariants
and writes a JSON record.

Outputs: verify_attn_weights.json
Exit code: 0 if all checks pass, 1 otherwise.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from common import load_val_unified, make_sets, save_json, OUT_DIR


def main() -> int:
    z = load_val_unified()
    meta = json.loads((OUT_DIR / "l0_vis_val_full.npz.meta.json").read_text(encoding="utf-8"))
    H = int(meta["attn_geometry"]["n_heads"])
    P = int(sum(meta["attn_geometry"]["num_points_list"]))
    n_rows = len(z["patch"])
    s_w = z["s_w"].reshape(n_rows, H, P).astype(np.float64)

    row_head_sum = s_w.sum(axis=2)          # [N, H] should be ~1
    row_sum = s_w.sum(axis=(1, 2))          # [N] should be ~H
    entropy = -np.sum(s_w * np.log(s_w + 1e-12), axis=2).sum(axis=1)

    checks = {
        "per_head_sum_max_abs_err": float(np.max(np.abs(row_head_sum - 1.0))),
        "per_row_total_max_abs_err_vs_n_heads": float(np.max(np.abs(row_sum - H))),
        "min_weight": float(np.min(s_w)),
        "max_weight": float(np.max(s_w)),
        "all_finite": bool(np.isfinite(s_w).all()),
        "entropy_min_nats": float(np.min(entropy)),
        "entropy_max_nats": float(np.max(entropy)),
        "n_rows": int(n_rows),
        "n_heads": H,
        "n_points": P,
    }
    tol_head = 2e-5
    checks["tolerance_per_head_sum"] = tol_head
    checks["pass"] = bool(
        checks["per_head_sum_max_abs_err"] <= tol_head
        and checks["per_row_total_max_abs_err_vs_n_heads"] <= tol_head * H
        and checks["all_finite"]
        and checks["min_weight"] >= 0.0
    )

    # Consistency with make_sets / row count (sanity for downstream joins).
    sets = make_sets(z)
    checks["pre_covered_rows"] = int(sets["pre"].sum())
    checks["lost_rows"] = int(sets["lost"].sum())
    checks["kept_rows"] = int(sets["kept"].sum())

    save_json(checks, "verify_attn_weights.json")
    print(json.dumps(checks, indent=1))
    if not checks["pass"]:
        print("FAIL: attention-weight invariants violated", file=sys.stderr)
        return 1
    print("PASS: per-(row,head) softmax sums to 1; per-row total sums to n_heads")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
