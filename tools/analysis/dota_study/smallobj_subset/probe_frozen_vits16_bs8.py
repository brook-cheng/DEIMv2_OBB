"""Probe FROZEN ViT-S/16 backbone: is bs=8 possible on 16GB?

Freeze backbone (dinov3 + STA), train the rest (encoder+decoder+heads).
Uses real DEIMCriterion + AdamW on trainable params only.
"""
import sys, time
from pathlib import Path
import torch
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

CFG = str(REPO / "configs/custom_obb/dota15/sp_ft_rep3.yml")
NAME = "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"

cfg = YAMLConfig(CFG, resume=None)
if "HGNetv2" in cfg.yaml_cfg:
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
cfg.yaml_cfg["DINOv3STAsResAtten"]["name"] = "dinov3_vits16"
cfg.yaml_cfg["DINOv3STAsResAtten"]["weights_path"] = "./ckpts/" + NAME
cfg.yaml_cfg["DINOv3STAsResAtten"]["finetune"] = False   # freeze backbone
model = cfg.model.cuda().train()

# freeze backbone + STA explicitly (mirrors head-only/ fz semantics)
n_frozen = n_train = 0
for name, p in model.named_parameters():
    if name.startswith("backbone."):
        p.requires_grad_(False); n_frozen += p.numel()
    else:
        n_train += p.numel()
print(f"frozen(backbone)={n_frozen/1e6:.2f}M trainable={n_train/1e6:.2f}M", flush=True)

crit = cfg.criterion
if hasattr(crit, "cuda"): crit = crit.cuda()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

for bs in (2, 4, 8):
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = torch.randn(bs, 3, 1024, 1024, device="cuda")
        targets = []
        for b in range(bs):
            ng = 5
            boxes = torch.rand(ng, 5, device="cuda")
            boxes[:, 2:4] *= 0.1
            targets.append({"boxes": boxes, "labels": torch.randint(0, 16, (ng,), device="cuda")})
        t0 = time.perf_counter()
        out = model(x, targets)
        loss_dict = crit(out, targets)
        loss = sum(v.mean() for v in loss_dict.values() if torch.is_tensor(v))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated()/1024**2
        print(f"bs={bs}: OK {dt:.2f}s/step peak={peak:.0f}MiB", flush=True)
    except torch.cuda.OutOfMemoryError as e:
        print(f"bs={bs}: OOM {str(e)[:100]}", flush=True)
        break
    except Exception as e:
        print(f"bs={bs}: ERR {type(e).__name__} {str(e)[:150]}", flush=True)
        break
