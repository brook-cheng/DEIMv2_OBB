"""Temporary freeze verification executed via stdin on the remote host.
Uses cwd (repo root) instead of hardcoded local path."""
import sys
from pathlib import Path
import torch
REPO = Path.cwd()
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
tr = [n for n, p in raw.named_parameters() if p.requires_grad]
assert all("dec_bbox_head" in n for n in tr), "NON-head param is trainable!"
tot = sum(p.numel() for p in raw.parameters() if p.requires_grad)
print("REMOTE_VERIFY_OK trainable_tensors=%d frozen=%d trainable_params=%d" % (
    info["n_trainable_tensors"], info["n_frozen_tensors"], tot))
print("sample:", tr[:3])
