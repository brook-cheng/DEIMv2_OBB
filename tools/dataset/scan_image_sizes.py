#!/usr/bin/env python3
"""Scan dataset images and write an image-size metadata JSON file.

This tool is intentionally standalone: it only depends on the Python standard
library and Pillow, and does not import the training engine.  Run it before a
training job, then reference the generated file from the ``OBBResize``
transform via ``size_metadata``.

Schema v1 (``target_size`` is ``[height, width]``, matching ``OBBResize.size``)::

    {
      "schema_version": 1,
      "created_at": "2026-12-22T06:00:00Z",
      "inputs": ["/abs/path/to/images", ...],
      "recursive": false,
      "extensions": [".jpg", ".png", ...],
      "image_count": 1234,
      "failed_count": 0,
      "failed": [],
      "width":  {"min": ..., "max": ..., "mean": ..., "p50": ..., "p95": ..., "p99": ...},
      "height": {"min": ..., "max": ..., "mean": ..., "p50": ..., "p95": ..., "p99": ...},
      "max_width": 1024,
      "max_height": 1024,
      "target_size": [1024, 1024],
      "target_size_order": "HW"
    }

By default ``target_size`` is ``[max_height, max_width]`` (the smallest canvas
that is at least as large as every scanned image in both dimensions).
Pass ``--square`` to use ``[max(max_height, max_width)] * 2`` instead.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image

SCHEMA_VERSION = 1
DEFAULT_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def _parse_extensions(raw: str) -> tuple[str, ...]:
    exts = []
    for item in raw.split(","):
        item = item.strip().lower()
        if not item:
            continue
        exts.append(item if item.startswith(".") else "." + item)
    if not exts:
        raise ValueError("--extensions produced an empty list")
    return tuple(dict.fromkeys(exts))


def _iter_image_files(inputs: Sequence[str], recursive: bool, extensions: Sequence[str]) -> list[Path]:
    files: list[Path] = []
    seen: set[Path] = set()

    def add(path: Path) -> None:
        try:
            key = path.resolve()
        except OSError:
            key = path.absolute()
        if key in seen:
            return
        seen.add(key)
        files.append(path)

    for raw in inputs:
        path = Path(raw)
        if path.is_file():
            if path.suffix.lower() in extensions:
                add(path)
            continue
        if path.is_dir():
            iterable = path.rglob("*") if recursive else path.iterdir()
            for child in iterable:
                if child.is_file() and child.suffix.lower() in extensions:
                    add(child)
            continue
        raise FileNotFoundError(f"input path not found: {path}")
    return files


def _percentile(sorted_values: Sequence[int], q: float) -> float | None:
    """Linear-interpolated percentile on already-sorted values."""
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    pos = (len(sorted_values) - 1) * (q / 100.0)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * frac)


def _summarize(values: Sequence[int]) -> dict[str, float | int | None]:
    if not values:
        return {k: None for k in ("min", "max", "mean", "p50", "p95", "p99")}
    sorted_values = sorted(values)
    return {
        "min": int(sorted_values[0]),
        "max": int(sorted_values[-1]),
        "mean": round(float(statistics.fmean(sorted_values)), 3),
        "p50": round(_percentile(sorted_values, 50), 3),
        "p95": round(_percentile(sorted_values, 95), 3),
        "p99": round(_percentile(sorted_values, 99), 3),
    }


def scan_image_sizes(
    inputs: Sequence[str],
    *,
    recursive: bool = False,
    extensions: Sequence[str] = DEFAULT_EXTENSIONS,
    square: bool = False,
    max_failed_entries: int = 100,
) -> dict:
    """Scan images under ``inputs`` and return the metadata dictionary.

    Unreadable/corrupt files are recorded in ``failed`` and skipped.  The
    caller must handle the zero-image case (``target_size`` is then ``None``).
    """
    files = _iter_image_files(inputs, recursive=recursive, extensions=extensions)
    widths: list[int] = []
    heights: list[int] = []
    failed: list[dict[str, str]] = []
    failed_count = 0

    for file in files:
        try:
            with Image.open(file) as img:
                w, h = img.size
            if w <= 0 or h <= 0:
                raise ValueError(f"invalid image size {w}x{h}")
            widths.append(int(w))
            heights.append(int(h))
        except Exception as exc:  # corrupt/truncated/unsupported files
            failed_count += 1
            if len(failed) < max_failed_entries:
                failed.append({"path": str(file), "error": str(exc)})

    image_count = len(widths)
    max_width = max(widths) if widths else None
    max_height = max(heights) if heights else None
    target_size = None
    if image_count > 0:
        assert max_width is not None and max_height is not None
        if square:
            side = max(max_width, max_height)
            target_size = [int(side), int(side)]
        else:
            target_size = [int(max_height), int(max_width)]

    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "inputs": [str(Path(p)) for p in inputs],
        "recursive": bool(recursive),
        "extensions": list(extensions),
        "image_count": int(image_count),
        "failed_count": int(failed_count),
        "failed": failed,
        "width": _summarize(widths),
        "height": _summarize(heights),
        "max_width": int(max_width) if max_width is not None else None,
        "max_height": int(max_height) if max_height is not None else None,
        "target_size": target_size,
        "target_size_order": "HW",
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Scan image dimensions and write resize target metadata JSON (schema v1)."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        help="Image files or directories to scan (e.g. train images, val images, test images).",
    )
    parser.add_argument(
        "--output", "-o", required=True, help="Path of the JSON metadata file to write."
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recurse into subdirectories of directory inputs.",
    )
    parser.add_argument(
        "--extensions",
        default=",".join(DEFAULT_EXTENSIONS),
        help="Comma-separated image extensions to scan (default: %(default)s).",
    )
    parser.add_argument(
        "--square",
        action="store_true",
        help="Write target_size=[max(max_width,max_height)]*2 instead of [max_height,max_width].",
    )
    return parser


def main(argv: Iterable[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        extensions = _parse_extensions(args.extensions)
        meta = scan_image_sizes(
            args.inputs,
            recursive=args.recursive,
            extensions=extensions,
            square=args.square,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if meta["image_count"] == 0:
        print(
            f"error: no readable images found under {args.inputs!r} "
            f"(failed={meta['failed_count']})",
            file=sys.stderr,
        )
        return 2

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(
        f"scanned {meta['image_count']} images "
        f"(failed={meta['failed_count']}); "
        f"max_width={meta['max_width']} max_height={meta['max_height']} "
        f"target_size={meta['target_size']} -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
