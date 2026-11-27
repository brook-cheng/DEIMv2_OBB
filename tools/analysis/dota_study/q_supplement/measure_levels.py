"""Measure the actual feature-map strides fed to the DEIM decoder.

Q1 talks about "tokens"; the ViT-S/16plus patch grid is 64x64 (stride 16), but the
STA adapter + HybridEncoder may produce a finer level (stride 8) that the decoder
actually consumes.  This script forwards one dummy 1024x1024 image and prints the
encoder input/output feature shapes, so the write-up states the correct level.

Inference only, no weights updated.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/l0_vis"))
from common import load_model_heads  # noqa: E402


def main() -> None:
    from engine.core import YAMLConfig

    cfg = YAMLConfig(str(REPO / "configs/custom_obb/dota15/sp_ft_rep3.yml"), resume=None)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ck = torch.load(str(REPO / "outputs/dota15_sp_ft_rep3/best_stg2.pth"), map_location="cpu")
    state = ck["ema"]["module"] if "ema" in ck else ck["model"]
    cfg.model.load_state_dict(state)
    model = cfg.model.eval().cuda()

    captured: dict = {}

    def hook_enc(_m, _inp, out):
        feats = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(feats):
            feats = [feats]
        captured["encoder_out"] = [(tuple(f.shape), int(f.shape[-1])) for f in feats]

    def hook_bb(_m, _inp, out):
        feats = out[0] if isinstance(out, tuple) else out
        if torch.is_tensor(feats):
            feats = [feats]
        captured["backbone_out"] = [(tuple(f.shape), int(f.shape[-1])) for f in feats]

    enc = getattr(model, "encoder", None)
    if enc is None:
        cands = [(n, m) for n, m in model.named_children() if "Encoder" in type(m).__name__]
        if not cands:
            print("children:", [(n, type(m).__name__) for n, m in model.named_children()])
            raise SystemExit("cannot locate HybridEncoder")
        enc = cands[0][1]
        print("encoder module:", cands[0][0], type(enc).__name__)
    else:
        print("encoder module: model.encoder", type(enc).__name__)
    enc.register_forward_hook(hook_enc)
    model.backbone.register_forward_hook(hook_bb)

    x = torch.zeros(1, 3, 1024, 1024, device="cuda")
    with torch.no_grad():
        _ = model(x)

    print("backbone outputs (shape, channels):")
    for s in captured.get("backbone_out", []):
        print("  ", s)
    print("encoder outputs (shape, channels):")
    for s in captured.get("encoder_out", []):
        print("  ", s)

    info = {
        "input_hw": [1024, 1024],
        "backbone_out": captured.get("backbone_out", []),
        "encoder_out": captured.get("encoder_out", []),
        "note": "Conv2d weight shape K=out_channels, Q=in_channels represent this layer. "
                "Forward-only measurement; no weights changed.",
    }
    out = REPO / "out/dota_study/q_supplement/q1_feature_levels.json"
    out.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print("wrote", out)


if __name__ == "__main__":
    main()
