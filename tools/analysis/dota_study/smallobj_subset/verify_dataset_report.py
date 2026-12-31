#!/usr/bin/env python3
"""Validate the small_cls6 dataset report, its source tables, and linked figures."""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
DOCS = REPO / "docs/engineering"
REPORT = DOCS / "20261231_1330_small_cls6训练数据集类别结构分析.md"
ASSET = DOCS / "assets/20261231_1330_small_cls6_dataset"
LOG = REPO / "out/dota_study/90ep_chain/logs/dataset_report_check.json"


def main():
    checks = []
    stats = json.loads((ASSET / "dataset_stats.json").read_text(encoding="utf-8"))
    meta = stats["meta"]
    checks.append({"name": "dataset_checks_all_ok", "ok": bool(meta["all_checks_ok"]),
                   "value": len(meta["checks"])})
    checks.append({"name": "dataset_checks_count_38",
                   "ok": len(meta["checks"]) == 38 and all(c["ok"] for c in meta["checks"])})
    tr = stats["splits"]["train_1024"]["totals"]
    va = stats["splits"]["val_1024"]["totals"]
    expected = {
        "train_patches": (tr["n_patches"], 8343),
        "val_patches": (va["n_patches"], 2525),
        "train_raw_gt": (tr["n_boxes_all"], 348636),
        "val_raw_gt": (va["n_boxes_all"], 109741),
        "train_nondiff_gt": (tr["n_boxes_nondiff"], 174731),
        "val_nondiff_gt": (va["n_boxes_nondiff"], 49376),
        "val_nondiff_lt8": (va["bin_counts_nondiff"]["<8"], 2927),
        "source_overlap_zero": (len(meta["source_image_overlap"]), 0),
    }
    for name, (actual, want) in expected.items():
        checks.append({"name": name, "ok": actual == want, "actual": actual, "expected": want})

    figs = ["fig01_class_support.png", "fig02_size_composition.png",
            "fig03_short_side_ecdf.png", "fig04_val_bin_composition.png",
            "fig05_class_ap50.png"]
    for fn in figs:
        p = ASSET / fn
        checks.append({"name": f"figure_{fn}", "ok": p.exists() and p.stat().st_size > 10_000,
                       "bytes": p.stat().st_size if p.exists() else 0})
    tables = ASSET / "dataset_tables.md"
    csv = ASSET / "dataset_class_stats.csv"
    checks.append({"name": "tables_md_exists", "ok": tables.exists() and tables.stat().st_size > 5000})
    checks.append({"name": "csv_exists", "ok": csv.exists() and len(csv.read_text(encoding="utf-8-sig").splitlines()) == 25})

    text = REPORT.read_text(encoding="utf-8")
    checks.append({"name": "report_exists_and_nonempty", "ok": len(text) > 15000, "chars": len(text)})
    for bad in ("待完成", "待补", "TODO", "TBD"):
        checks.append({"name": f"no_placeholder_{bad}", "ok": bad not in text})
    links = re.findall(r"\]\(<([^>]+)>\)", text)
    missing = []
    for rel in links:
        p = (DOCS / rel).resolve()
        if not p.exists():
            missing.append(rel)
    checks.append({"name": "all_report_links_exist", "ok": not missing,
                   "n_links": len(links), "missing": missing})

    # Table colon consistency: every row of a table must have the same number of cells.
    table_mismatches = []
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        if lines[i].startswith("|"):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            widths = [len([c for c in row.strip().strip("|").split("|")]) for row in block]
            if len(block) < 2 or len(set(widths)) != 1 or "---" not in block[1]:
                table_mismatches.append({"start_line": i - len(block) + 1, "widths": widths})
        else:
            i += 1
    checks.append({"name": "markdown_tables_consistent", "ok": not table_mismatches,
                   "mismatches": table_mismatches})

    required_tokens = [
        "38/38", "773", "660", "49.88%", "55.01%", "5.93%", "32.49%",
        "72.5%", "64.7%", "50.3%", "71.9%", "0.31%", "56.8%", "7.96pp",
        "14.86pp", "0.56%", "2,525", "49,376", "348,636", "109,741",
    ]
    absent = [t for t in required_tokens if t not in text]
    checks.append({"name": "required_key_tokens", "ok": not absent, "absent": absent})

    ok = all(c["ok"] for c in checks)
    result = {"ok": ok, "report": str(REPORT), "n_checks": len(checks), "checks": checks}
    LOG.parent.mkdir(parents=True, exist_ok=True)
    LOG.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    failed = [c for c in checks if not c["ok"]]
    print("DATASET_REPORT_CHECK_OK" if ok else "DATASET_REPORT_CHECK_FAIL",
          f"n_checks={len(checks)} failed={len(failed)}")
    if failed:
        print(json.dumps(failed, ensure_ascii=False, indent=1))
        sys.exit(1)


if __name__ == "__main__":
    main()
