"""Confirm bs=6 for frozen ViT-S/16 on 16GB, with realistic variable GT counts."""
import sys, time
from pathlib import Path
import torch
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

CFG = str(REPO / "configs/custom_obb/dota15/sp_ft_rep3.yml")
cfg = YAMLConfig(CFG, resume=None)
if "HGNetv2" in cfg.yaml_cfg:
    cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
cfg.yaml_cfg["DINOv3STAsResAtten"]["name"] = "dinov3_vits16"
cfg.yaml_cfg["DINOv3STAsResAtten"]["weights_path"] = "./ckpts/dinov3_vits16_pretrain_lvd1689m-08c60483.pth"
cfg.yaml_cfg["DINOv3STAsResAtten"]["finetune"] = False
model = cfg.model.cuda().train()
for name, p in model.named_parameters():
    if name.startswith("backbone."):
        p.requires_grad_(False)
crit = cfg.criterion
if hasattr(crit, "cuda"): crit = crit.cuda()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

# 3 consecutive steps with varying GT counts (5/40/120 per image) to mimic real batches
for step, ng_per in enumerate((5, 40, 120)):
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        bs = 6
        x = torch.randn(bs, 3, 1024, 1024, device="cuda")
        targets = []
        for b in range(bs):
            ng = ng_per
            boxes = torch.rand(ng, 5, device="cuda")
            boxes[:, 2:4] *= 0.1
            targets.append({"boxes": boxes, "labels": torch.randint(0, 16, (ng,), device="cuda")})
        t0 = time.perf_counter()
        out = model(x, targets)
        loss_dict = crit(out, targets)
        loss = sum(v.mean() for v in loss_dict.values() if torch.is_tensor(v))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated()/1024**2
        free = 16380 - torch.cuda.max_memory_reserved()/1024**2
        print(f"bs=6 step{step} GT/img={ng_per}: OK {time.perf_counter()-t0:.2f}s peak={peak:.0f}MiB", flush=True)
    except torch.cuda.OutOfMemoryError as e:
        print(f"bs=6 step{step} GT/img={ng_per}: OOM {str(e)[:110]}", flush=True)
        break
    except Exception as e:
        print(f"bs=6 step{step}: ERR {type(e).__name__} {str(e)[:120]}", flush=True)
        break
