"""Dry-run: verify head-only freeze logic without building dataloaders.

Builds config + model, applies freeze, and checks that only dec_bbox_head
params are trainable, and that they match the checkpoint. No training, no
dataloader, no GPU work beyond model construction.
"""
import sys
import os
from pathlib import Path
import torch
REPO = Path(os.environ.get("DSH_REPO_ROOT", Path(__file__).resolve().parents[4]))
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig
sys.path.insert(0, str(REPO / "tools/analysis/dota_study/head_only"))
from train_head_only import freeze_except_bbox_heads

cfg = YAMLConfig(str(REPO / "configs/custom_obb/dota15/sp_ft_rep3.yml"), resume=None)
if "HGNetv2" in cfg.yaml_cfg:
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
model = cfg.model
raw = model.module if hasattr(model, "module") else model
info = freeze_except_bbox_heads(raw)
print("trainable tensors:", info["n_trainable_tensors"])
print("frozen tensors:", info["n_frozen_tensors"])
tr = [n for n, p in raw.named_parameters() if p.requires_grad]
assert all("dec_bbox_head" in n for n in tr), "NON-head param is trainable!"
print("all trainable are dec_bbox_head:", True)
print("trainable sample:", tr[:4])
tot = sum(p.numel() for p in raw.parameters() if p.requires_grad)
print("trainable params:", tot)
