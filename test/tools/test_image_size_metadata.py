"""Tests for the standalone image-size scanner and metadata reader.

Run (in the training/test environment with Pillow + torch/torchvision):
    pytest test/tools/test_image_size_metadata.py -v
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from engine.data.size_metadata import (  # noqa: E402
    load_image_size_metadata,
    target_size_from_metadata,
)
from tools.dataset.scan_image_sizes import main as scan_main  # noqa: E402
from tools.dataset.scan_image_sizes import scan_image_sizes  # noqa: E402


def _make_images(root: Path):
    (root / "train").mkdir(parents=True, exist_ok=True)
    (root / "sub").mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (64, 48)).save(root / "train" / "a.png")
    Image.new("RGB", (120, 90)).save(root / "train" / "b.jpg")
    Image.new("RGB", (30, 70)).save(root / "sub" / "nested.png")


def test_scan_image_sizes_and_percentiles(tmp_path):
    _make_images(tmp_path)
    meta = scan_image_sizes(
        [str(tmp_path / "train")], recursive=False, extensions=(".png", ".jpg")
    )
    assert meta["schema_version"] == 1
    assert meta["image_count"] == 2
    assert meta["failed_count"] == 0
    assert meta["max_width"] == 120
    assert meta["max_height"] == 90
    assert meta["target_size"] == [90, 120]
    assert meta["target_size_order"] == "HW"
    assert meta["width"]["min"] == 64 and meta["width"]["max"] == 120
    assert meta["height"]["min"] == 48 and meta["height"]["max"] == 90

    meta_sq = scan_image_sizes([str(tmp_path / "train")], square=True)
    assert meta_sq["target_size"] == [120, 120]

    meta_rec = scan_image_sizes([str(tmp_path)], recursive=True)
    assert meta_rec["image_count"] == 3
    assert meta_rec["target_size"] == [90, 120]

    # First non-recursive scan must not have seen the nested image.
    assert meta["image_count"] == 2


def test_scan_square_cli_and_require_square_loader(tmp_path):
    _make_images(tmp_path)
    out = tmp_path / "square_stats.json"
    rc = scan_main([str(tmp_path / "train"), "--square", "--output", str(out)])
    assert rc == 0
    meta = json.loads(out.read_text(encoding="utf-8"))
    assert meta["target_size"] == [120, 120]
    assert meta["max_width"] == 120 and meta["max_height"] == 90
    assert target_size_from_metadata(out, require_square=True) == (120, 120)

    nonsquare = {
        "schema_version": 1,
        "target_size": [90, 120],
        "target_size_order": "HW",
    }
    bad = tmp_path / "nonsquare.json"
    bad.write_text(json.dumps(nonsquare), encoding="utf-8")
    with pytest.raises(ValueError, match="square"):
        target_size_from_metadata(bad, require_square=True)


def test_scan_skips_corrupt_and_writes_json(tmp_path, capsys):
    _make_images(tmp_path)
    corrupt = tmp_path / "train" / "broken.png"
    corrupt.write_bytes(b"not an image")
    out = tmp_path / "meta" / "stats.json"

    rc = scan_main([str(tmp_path / "train"), "--output", str(out)])
    assert rc == 0
    meta = json.loads(out.read_text(encoding="utf-8"))
    assert meta["image_count"] == 2
    assert meta["failed_count"] == 1
    assert meta["failed"][0]["path"].endswith("broken.png")
    assert meta["target_size"] == [90, 120]
    assert "target_size=[90, 120]" in capsys.readouterr().out


def test_scan_empty_dir_returns_error(tmp_path, capsys):
    empty = tmp_path / "empty"
    empty.mkdir()
    out = tmp_path / "stats.json"
    rc = scan_main([str(empty), "--output", str(out)])
    assert rc == 2
    assert not out.exists()
    assert "no readable images" in capsys.readouterr().err


def test_size_metadata_reader(tmp_path):
    path = tmp_path / "stats.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "target_size": [90, 120],
                "target_size_order": "HW",
            }
        ),
        encoding="utf-8",
    )
    assert target_size_from_metadata(path) == (90, 120)
    assert load_image_size_metadata(path)["target_size"] == [90, 120]

    with pytest.raises(FileNotFoundError):
        load_image_size_metadata(tmp_path / "missing.json")

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": 1, "target_size": [0, 10]}))
    with pytest.raises(ValueError):
        target_size_from_metadata(bad)

    bad2 = tmp_path / "bad2.json"
    bad2.write_text(json.dumps({"schema_version": 2, "target_size": [10, 10]}))
    with pytest.raises(ValueError):
        target_size_from_metadata(bad2)


def test_obb_resize_accepts_size_metadata(tmp_path):
    from engine.data.transforms.obb_transforms import OBBResize

    path = tmp_path / "stats.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "target_size": [90, 120],
                "target_size_order": "HW",
            }
        ),
        encoding="utf-8",
    )
    resize = OBBResize(size_metadata=str(path))
    assert resize.size == [90, 120]

    # Explicit size remains the original/back-compatible path.
    assert OBBResize(size=[1024, 1024]).size == [1024, 1024]
    with pytest.raises(ValueError):
        OBBResize()
    with pytest.raises(ValueError):
        OBBResize(size=[10, 20], size_metadata=str(path))

    # require_square rejects both non-square metadata and non-square literal.
    with pytest.raises(ValueError, match="square"):
        OBBResize(size_metadata=str(path), require_square=True)
    with pytest.raises(ValueError, match="square"):
        OBBResize(size=[10, 20], require_square=True)

    square = tmp_path / "square_stats.json"
    square.write_text(
        json.dumps({"schema_version": 1, "target_size": [90, 90], "target_size_order": "HW"}),
        encoding="utf-8",
    )
    assert OBBResize(size_metadata=str(square), require_square=True).size == [90, 90]
    assert OBBResize(size=[90, 90], require_square=True).size == [90, 90]
