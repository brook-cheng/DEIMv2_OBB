"""Dry-run check of the user's edited config: build model, count params, forward.

Read-only: does not train, does not write checkpoints.
"""
import sys
from pathlib import Path
import torch

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

cfg = YAMLConfig(str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml"), resume=None)
y = cfg.yaml_cfg
print("hidden_dim:", y["DINOv3STAsResAtten"]["hidden_dim"],
      y["HybridEncoder"]["hidden_dim"], y["DEIMTransformer"]["hidden_dim"])
print("feat_channels:", y["DEIMTransformer"]["feat_channels"],
      "in_channels:", y["HybridEncoder"]["in_channels"])
print("finetune:", y["DINOv3STAsResAtten"]["finetune"],
      "name:", y["DINOv3STAsResAtten"]["name"])
print("epoches:", y["epoches"], "warmup:", y["warmup_iter"], "flat:", y["flat_epoch"],
      "bs:", y["train_dataloader"]["total_batch_size"], "stop_epoch:", y["train_dataloader"]["collate_fn"]["stop_epoch"])

model = cfg.model.cuda().eval()
n_all = sum(p.numel() for p in model.parameters())
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_bb = sum(p.numel() for p in model.backbone.parameters())
n_bb_train = sum(p.numel() for p in model.backbone.parameters() if p.requires_grad)
print(f"params total={n_all/1e6:.2f}M trainable={n_train/1e6:.2f}M backbone={n_bb/1e6:.2f}M backbone_trainable={n_bb_train/1e6:.2f}M")

with torch.no_grad():
    x = torch.randn(2, 3, 1024, 1024, device="cuda")
    out = model(x)
print("forward OK; output type:", type(out).__name__)
if isinstance(out, dict):
    for k, v in out.items():
        if torch.is_tensor(v):
            print("  ", k, tuple(v.shape))
        elif isinstance(v, (list, tuple)):
            print("  ", k, "list len", len(v), "first", tuple(v[0].shape) if torch.is_tensor(v[0]) else type(v[0]).__name__)

# check nhead divides dims
import torch.nn as nn
for name, m in model.named_modules():
    if isinstance(m, nn.MultiheadAttention):
        print("MHA", name, "embed_dim", m.embed_dim, "num_heads", m.num_heads)
        break
