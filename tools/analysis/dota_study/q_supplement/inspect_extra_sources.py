"""Read-only inspection of the two extra sources needed by Q1/Q2.

- out/dota_study/fdr_components/fdr_comp_val_shard*.npz  (encoder coverage, all rows)
- out/dota_study/smallobj_infer/baseline/                (per-patch 300 predictions, Q2)
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
COMP = REPO / "out/dota_study/fdr_components"
BASE = REPO / "out/dota_study/smallobj_infer/baseline"


def main() -> None:
    files = sorted(COMP.glob("fdr_comp_val_shard*.npz"))
    print("=== fdr_comp_val shards ===")
    zs = [np.load(p, allow_pickle=True) for p in files]
    for p, z in zip(files, zs):
        print(f"{p.name}: rows={len(z[z.files[0]])}")
    print("keys:", zs[0].files)
    out = {}
    for k in zs[0].files:
        if k == "_files":
            continue
        out[k] = np.concatenate([z[k] for z in zs], 0)
    n = len(out[zs[0].files[0]])
    print("total rows", n)
    for k, v in out.items():
        a = np.asarray(v)
        if a.dtype.kind in "fiu":
            print(f"  {k:14s} {str(a.shape):16s} {a.dtype} min={a.min():.4f} max={a.max():.4f}")
        else:
            print(f"  {k:14s} {str(a.shape):16s} {a.dtype}")
    if "ie" in out:
        for k in ("ie", "ip", "il"):
            v = np.asarray(out[k], dtype=np.float64)
            print(f"  {k}: frac>=0.5 = {(v >= 0.5).mean():.4f}")
    if "short" in out:
        s = np.asarray(out["short"], dtype=np.float64)
        print("  short pct", np.round(np.percentile(s, [0, 5, 50, 95, 100]), 3))

    print("\n=== smallobj_infer/baseline ===")
    if not BASE.exists():
        print("MISSING", BASE)
        return
    for p in sorted(BASE.iterdir())[:8]:
        print(f"  {p.name:40s} {p.stat().st_size:>10d}")
    n_files = len(list(BASE.rglob("*")))
    print(f"  total entries under baseline/: {n_files}")

    npzs = sorted(BASE.glob("*.npz"))
    jsons = sorted(BASE.glob("*.json"))
    if jsons:
        j = json.loads(jsons[0].read_text(encoding="utf-8"))
        print(f"\n  sample json {jsons[0].name} top-level keys:", list(j)[:12])
        print("  sample:", json.dumps(j, ensure_ascii=False)[:600])
    if npzs:
        z = np.load(npzs[0], allow_pickle=True)
        print(f"\n  sample npz {npzs[0].name} keys:", z.files)
        for k in z.files:
            a = z[k]
            print(f"    {k:14s} {str(a.shape):16s} {a.dtype}")


if __name__ == "__main__":
    main()
