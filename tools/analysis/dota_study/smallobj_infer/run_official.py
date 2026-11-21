"""Run the official DOTA-v1.5 chain (Task1 export -> devkit merge -> 16-class mAP50)
for a saved prediction file, and write a JSON summary.

The official chain is inference-only; the devkit merge uses polyiou NMS at 0.1,
official evaluation is VOC07 11-point AP at IoU 0.5 on the original val images.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

from common import (
    OUT_ROOT, VAL_ORIG_GT, load_classes, read_jsonl, save_json,
)
from make_task1 import export_task1


def parse_report(report: Path) -> dict:
    text = report.read_text(encoding="utf-8")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    m = re.search(r"mAP50\s*=\s*([0-9.]+)", lines[0])
    summary = {"mAP50": float(m.group(1)) if m else None, "per_class": {}}
    for ln in lines[1:]:
        parts = ln.split()
        if len(parts) == 2:
            try:
                summary["per_class"][parts[0]] = float(parts[1])
            except ValueError:
                pass
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--out-dir", default=str(OUT_ROOT))
    ap.add_argument("--score-thr", type=float, default=0.05)
    args = ap.parse_args()

    out_root = Path(args.out_dir)
    task1_dir = out_root / f"task1_{args.name}"
    work_dir = out_root / f"official_{args.name}"
    work_dir.mkdir(parents=True, exist_ok=True)

    preds = read_jsonl(Path(args.preds))
    counts = export_task1(preds, task1_dir, load_classes(), args.score_thr)
    print(f"Task1: {sum(counts.values())} dets -> {task1_dir}", flush=True)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parents[4] / "tools" / "inference" / "dota15_eval_official.py"),
        "--task1-dir", str(task1_dir),
        "--gt-dir", str(VAL_ORIG_GT),
        "--work-dir", str(work_dir),
    ]
    subprocess.run(cmd, check=True)
    summary = parse_report(work_dir / "eval_report.txt")
    summary.update({
        "method": args.name,
        "preds_file": str(args.preds),
        "task1_dir": str(task1_dir),
        "work_dir": str(work_dir),
        "score_thr": args.score_thr,
        "gt_dir": str(VAL_ORIG_GT),
        "chain": "dota15_task1 format -> DOTA_devkit ResultMerge (polyiou NMS 0.1) -> official VOC07 11-point AP@0.5 (16 classes)",
        "note": "inference-only; official merged-image metric, not patch-level",
    })
    save_json(summary, out_root / f"official_{args.name}.json")
    print(f"official {args.name}: mAP50={summary['mAP50']}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
