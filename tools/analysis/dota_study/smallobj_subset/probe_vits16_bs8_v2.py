"""Probe bs 1..8 memory/speed for ViT-S/16 (08c60483) on 16GB GPU.

Uses random inputs (no dataloader), full-parameter AdamW, 1024x1024.
Reports which batch sizes fit and step time. No checkpoint saved.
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
model = cfg.model.cuda().train()
n = sum(p.numel() for p in model.parameters())
print("model params: %.2fM" % (n / 1e6), flush=True)

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)

def make_targets(bs):
    # minimal fake target compatible with DEIMCriterion is complex; use scalar loss
    # on the decoder outputs instead (memory profile of fwd/bwd is the same).
    return None

for bs in (1, 2, 4, 8):
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        x = torch.randn(bs, 3, 1024, 1024, device="cuda")
        t0 = time.perf_counter()
        out = model(x)
        # robust scalar loss over whatever output structure
        if isinstance(out, dict):
            loss = sum(v.float().mean() for v in out.values() if torch.is_tensor(v))
        elif isinstance(out, (list, tuple)):
            loss = sum(v.float().mean() for v in out if torch.is_tensor(v))
        else:
            loss = out.float().mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        peak = torch.cuda.max_memory_allocated() / 1024**2
        print(f"bs={bs}: OK  {dt:.2f}s/step  peak_alloc={peak:.0f}MiB  per_img={dt/bs:.2f}s", flush=True)
    except torch.cuda.OutOfMemoryError as e:
        print(f"bs={bs}: OOM  {str(e)[:120]}", flush=True)
        break
    except Exception as e:
        print(f"bs={bs}: ERR {type(e).__name__} {str(e)[:150]}", flush=True)
        break
