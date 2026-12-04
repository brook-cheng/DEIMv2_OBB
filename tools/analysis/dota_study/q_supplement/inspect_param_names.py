"""Inspect model parameter names to design the head-only freeze rule (no training)."""
import sys
from pathlib import Path
import torch
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

cfg = YAMLConfig(str(REPO / "configs/custom_obb/dota15/sp_ft_rep3.yml"), resume=None)
if "HGNetv2" in cfg.yaml_cfg:
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
model = cfg.model
names = [n for n, _ in model.named_parameters()]
print("total params:", len(names))
print("=== dec_bbox_head matches ===")
for n in names:
    if "dec_bbox_head" in n:
        print(" ", n)
print("=== dec_angle_head count ===", sum("dec_angle_head" in n for n in names))
print("=== dec_score_head count ===", sum("dec_score_head" in n for n in names))
print("=== backbone/sta/encoder/decoder counts ===")
for key in ("dinov3", "sta", "encoder", "decoder"):
    print(f"  {key}: {sum(key in n for n in names)}")
