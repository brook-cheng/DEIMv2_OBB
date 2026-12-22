"""Read image-size metadata written by ``tools/dataset/scan_image_sizes.py``.

This is a small, dataset-agnostic reader with no torch/DOTA dependency.  The
JSON schema is documented in the scanner; only ``schema_version`` and
``target_size`` are required here.

Example metadata usage in a transform config::

    - {type: OBBResize, size_metadata: ./data_meta/my_dataset_size_stats.json}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

SUPPORTED_SCHEMA_VERSIONS = (1,)


def load_image_size_metadata(path: str | Path, require_square: bool = False) -> dict[str, Any]:
    """Load and minimally validate an image-size metadata JSON file.

    With ``require_square=True``, also require ``target_size`` to be square
    (``height == width``); used by the square-aug resize pipeline.
    """
    metadata_path = Path(path)
    if not metadata_path.is_file():
        raise FileNotFoundError(f"image-size metadata file not found: {metadata_path}")
    with metadata_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"invalid image-size metadata (expected JSON object): {metadata_path}")

    version = data.get("schema_version")
    if version not in SUPPORTED_SCHEMA_VERSIONS:
        raise ValueError(
            f"unsupported image-size metadata schema_version={version!r} in {metadata_path}; "
            f"supported: {SUPPORTED_SCHEMA_VERSIONS}"
        )

    target = data.get("target_size")
    if not isinstance(target, (list, tuple)) or len(target) != 2:
        raise ValueError(
            f"image-size metadata must contain target_size=[height, width]; got {target!r} "
            f"in {metadata_path}"
        )
    if not all(isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0 for v in target):
        raise ValueError(f"invalid target_size values {target!r} in {metadata_path}")

    order = data.get("target_size_order", "HW")
    if order != "HW":
        raise ValueError(
            f"unsupported target_size_order={order!r} in {metadata_path}; expected 'HW'"
        )
    if require_square and int(target[0]) != int(target[1]):
        raise ValueError(
            f"image-size metadata target_size must be square ([S, S]); got {target!r} "
            f"in {metadata_path}. Re-run scan_image_sizes.py with --square."
        )
    return data


def target_size_from_metadata(path: str | Path, require_square: bool = False) -> tuple[int, int]:
    """Return ``(height, width)`` from a metadata JSON file."""
    data = load_image_size_metadata(path, require_square=require_square)
    h, w = data["target_size"]
    return int(round(h)), int(round(w))
