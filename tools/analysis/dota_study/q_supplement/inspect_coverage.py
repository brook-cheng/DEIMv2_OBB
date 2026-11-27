"""Read-only inspection of probe_full/coverage.npz (encoder top-k coverage universe)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
P = REPO / "out/dota_study/probe_full"


def main() -> None:
    for f in sorted(P.iterdir()):
        print(f"{f.name:24s} {f.stat().st_size:>10d}")
    z = np.load(P / "coverage.npz", allow_pickle=True)
    print("\nkeys:", z.files)
    for k in z.files:
        a = z[k]
        if a.dtype.kind in "fiu" and a.size:
            print(f"  {k:16s} {str(a.shape):14s} {a.dtype} min={a.min():.4f} max={a.max():.4f}")
        else:
            print(f"  {k:16s} {str(a.shape):14s} {a.dtype}")
    j = json.loads((P / "eval_report.json").read_text(encoding="utf-8"))
    print("\neval_report keys:", list(j)[:20])


if __name__ == "__main__":
    main()
