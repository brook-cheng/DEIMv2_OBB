"""Coordinate/size contract tests for OBB augmentation transforms.

Run in the training/test environment (torch + torchvision + Pillow):
    pytest test/engine/test_obb_coordinate_pipeline.py -v

Covers: orig_size stays original; work_size follows the current canvas;
pixel-space box transforms; normalized boxes use the final square aug image.
"""

from __future__ import annotations

import math

import torch
from PIL import Image

from engine.data.transforms import obb_transforms as ot
from engine.deim.obb_geometry import affine_obb
from engine.deim.obb_ops import probiou
from engine.deim.postprocessor import PostProcessor


def _target(boxes, w, h):
    if torch.is_tensor(boxes):
        boxes = boxes.detach().to(dtype=torch.float32).clone().reshape(-1, 5)
    else:
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 5)
    return {
        "boxes": boxes,
        "labels": torch.arange(boxes.shape[0], dtype=torch.long),
        "orig_size": torch.tensor([w, h]),
        "work_size": torch.tensor([w, h]),
    }


def test_zoomout_updates_work_size_and_translates_boxes(monkeypatch):
    img = Image.new("RGB", (100, 80), color=(20, 30, 40))
    tgt = _target([[40.0, 30.0, 20.0, 10.0, 0.4]], 100, 80)

    # Order in OBBZoomOut: pad_top, pad_bot, pad_left, pad_right.
    vals = iter([5, 7, 11, 13])
    monkeypatch.setattr(ot.random, "randint", lambda a, b: next(vals))

    out_img, out_tgt, _ = ot.OBBZoomOut(fill=0, pad_level=0.5)((img, tgt, None))
    assert out_img.size == (124, 92)
    assert out_tgt["orig_size"].tolist() == [100, 80]
    assert out_tgt["work_size"].tolist() == [124, 92]
    expected = torch.tensor([40.0 + 11, 30.0 + 5, 20.0, 10.0, 0.4])
    assert torch.allclose(out_tgt["boxes"][0], expected, atol=1e-5)
    assert out_tgt["labels"].tolist() == [0]


def test_obbiou_crop_updates_work_size_not_orig_size(monkeypatch):
    img = Image.new("RGB", (100, 100), color=(10, 10, 10))
    tgt = _target([[40.0, 50.0, 20.0, 10.0, 0.3]], 100, 100)

    # uniform -> 0.5: crop_w=int(0.5*100)=50; crop_h=int(50/0.5)=100.
    # randint -> x1=10 (upper bound 50), y1=0 (upper bound 0).
    monkeypatch.setattr(ot.random, "uniform", lambda a, b: 0.5)
    monkeypatch.setattr(ot.random, "randint", lambda a, b: 10 if b >= 10 else 0)

    crop = ot.OBBIoUCrop(p=1.0, scale=(0.3, 1.0), ratio=(0.5, 2.0), trials=1)
    out_img, out_tgt, _ = crop((img, tgt, None))
    assert out_img.size == (50, 100)
    assert out_tgt["orig_size"].tolist() == [100, 100]
    assert out_tgt["work_size"].tolist() == [50, 100]
    expected = torch.tensor([30.0, 50.0, 20.0, 10.0, 0.3])
    assert torch.allclose(out_tgt["boxes"][0], expected, atol=1e-5)


def test_flip_updates_boxes_but_not_sizes(monkeypatch):
    img = Image.new("RGB", (100, 80), color=(0, 0, 0))
    tgt = _target([[30.0, 20.0, 24.0, 12.0, 0.7]], 100, 80)
    monkeypatch.setattr(ot.random, "random", lambda: 0.0)  # force flip with p=0.5

    out_img, out_tgt, _ = ot.OBBFlip(p=0.5)((img, tgt, None))
    assert out_img.size == (100, 80)
    assert out_tgt["orig_size"].tolist() == [100, 80]
    assert out_tgt["work_size"].tolist() == [100, 80]
    exp_theta = (math.pi - 0.7) % math.pi
    exp = torch.tensor([70.0, 20.0, 24.0, 12.0, exp_theta])
    assert torch.allclose(out_tgt["boxes"][0], exp, atol=1e-5)


def test_square_resize_uses_pixel_space_affine_and_keeps_orig_size():
    img = Image.new("RGB", (100, 80), color=(0, 0, 0))
    orig = torch.tensor([[60.0, 40.0, 20.0, 10.0, math.radians(30.0)]])
    tgt = _target(orig.clone(), 100, 80)

    resize = ot.OBBResize(size=[64, 64], require_square=True)
    out_img, out_tgt, _ = resize((img, tgt, None))

    assert out_img.size == (64, 64)
    assert out_tgt["orig_size"].tolist() == [100, 80]
    assert out_tgt["work_size"].tolist() == [64, 64]
    expected_px = affine_obb(orig, sx=64 / 100, sy=64 / 80)
    assert torch.allclose(out_tgt["boxes"], expected_px, atol=1e-5)

    # Normalization divides by the square aug canvas S=64 (not orig_size).
    _, out_tgt, _ = ot.OBBConvertBoxes(normalize=True)((out_img, out_tgt, None))
    expected_norm = expected_px / torch.tensor([64.0, 64.0, 64.0, 64.0, 1.0])
    assert torch.allclose(out_tgt["boxes"], expected_norm, atol=1e-5)
    assert out_tgt["orig_size"].tolist() == [100, 80]
    assert out_tgt["work_size"].tolist() == [64, 64]
    assert torch.isclose(out_tgt["boxes"][0, 4], expected_px[0, 4])

    # Eval inverse in pixel space (affine_obb / proper_rect_fit) is intended.
    back_px = affine_obb(
        out_tgt["boxes"] * torch.tensor([64.0, 64.0, 64.0, 64.0, 1.0]),
        sx=100 / 64,
        sy=80 / 64,
    )
    assert probiou(back_px, orig).max().item() > 0.9


def test_rectangular_original_to_square_aug_requires_pixel_inverse():
    """A rotated box stretched to square aug cannot be mapped by simply
    multiplying normalized w/h by original W/H; the angle changes under
    anisotropic scaling."""
    orig = torch.tensor([[200.0, 150.0, 120.0, 40.0, math.radians(35.0)]])
    sx, sy = 640.0 / 400.0, 640.0 / 300.0
    aug_px = affine_obb(orig, sx=sx, sy=sy)
    # Naive inverse used by the legacy PostProcessor (multiply normalized box).
    naive = (aug_px / 640.0) * torch.tensor([400.0, 300.0, 400.0, 300.0, 1.0])
    assert not torch.allclose(naive, orig, atol=1e-2)
    # Pixel-space inverse is closer to the original than the naive formula.
    back = affine_obb(aug_px, sx=1.0 / sx, sy=1.0 / sy)
    assert probiou(back, orig).max().item() > probiou(naive, orig).max().item()
    assert probiou(back, orig).max().item() > 0.9


def test_postprocessor_with_square_aug_size_inverts_pixel_resize():
    orig = torch.tensor([[200.0, 150.0, 120.0, 40.0, math.radians(35.0)]])
    s = 640.0
    aug_px = affine_obb(orig, sx=s / 400.0, sy=s / 300.0)
    aug_norm = aug_px / torch.tensor([s, s, s, s, 1.0])
    pred_logits = torch.tensor([[[0.0, 1.0]]], dtype=torch.float32)
    outputs = {"pred_logits": pred_logits, "pred_boxes": aug_norm.unsqueeze(0)}
    orig_sizes = torch.tensor([[400.0, 300.0]])

    pp = PostProcessor(
        num_classes=2,
        use_focal_loss=False,
        num_top_queries=1,
        remap_mscoco_category=False,
        box_mode="obb",
        aug_size=640,
    )
    res = pp(outputs, orig_sizes)[0]
    assert res["boxes"].shape == orig.shape
    assert probiou(res["boxes"], orig).max().item() > 0.9

    legacy = PostProcessor(
        num_classes=2, use_focal_loss=False, num_top_queries=1, box_mode="obb"
    )
    res_legacy = legacy(outputs, orig_sizes)[0]
    assert not torch.allclose(res["boxes"], res_legacy["boxes"], atol=1e-2)
