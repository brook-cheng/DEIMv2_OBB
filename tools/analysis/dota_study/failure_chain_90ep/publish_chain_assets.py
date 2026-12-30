#!/usr/bin/env python3
"""Copy final 90-epoch failure-chain figures and small summary JSONs into docs assets."""
from __future__ import annotations
import shutil
from pathlib import Path

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
OUT = REPO / "out/dota_study/90ep_chain"
ASSETS = REPO / "docs/engineering/assets/20261230_90ep_chain"


def main():
    ASSETS.mkdir(parents=True, exist_ok=True)
    copied = []
    mapping = {
        OUT / "aggregates/summary.json": "summary.json",
        OUT / "aggregates/bootstrap_meta.json": "bootstrap_meta.json",
        OUT / "aggregates/bh_fdr.json": "bh_fdr.json",
        OUT / "aggregates/ap_bootstrap.json": "ap_bootstrap.json",
        OUT / "aggregates/conditional.json": "conditional.json",
        OUT / "aggregates/query_traj_summary.json": "query_traj_summary.json",
        OUT / "cf_table.json": "cf_table.json",
        OUT / "cf_table.md": "cf_table.md",
        OUT / "final_tables.md": "final_tables.md",
        OUT / "probes/d5_rescue.json": "d5_rescue.json",
        OUT / "probes/d1_sch2_density.json": "d1_sch2_density.json",
        OUT / "probes/d1_sch1_hf.json": "d1_sch1_hf.json",
        OUT / "probes_summary.md": "probes_summary.md",
        OUT / "baseline_anchor.json": "baseline_anchor.json",
        OUT / "parity_p1.json": "parity_p1.json",
        OUT / "p3_checks.json": "p3_checks.json",
        REPO / "tools/analysis/dota_study/failure_chain_90ep/registry_90ep.json": "registry.json",
    }
    for src, dst_name in mapping.items():
        if not src.exists():
            print("MISSING", src)
            continue
        dst = ASSETS / dst_name
        shutil.copy2(src, dst)
        copied.append((dst_name, dst.stat().st_size))
    for src in sorted((OUT / "probes").glob("vis_*.png")):
        dst = ASSETS / src.name
        shutil.copy2(src, dst)
        copied.append((dst.name, dst.stat().st_size))
    figs = sorted(ASSETS.glob("fig*.png"))
    print(f"ASSETS {len(figs)} figures, {len(copied)} copied files")
    for name, size in copied:
        print(f"  {name}: {size} B")
    if len(figs) != 12:
        raise SystemExit(f"expected 12 figures, got {len(figs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
