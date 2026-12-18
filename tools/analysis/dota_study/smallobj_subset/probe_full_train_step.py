"""Full train step memory/speed probe: model + criterion + optimizer.

targets = list of dicts with normalized OBB boxes [cx,cy,w,h,theta] and labels.
Uses the real DEIMCriterion so the backward graph matches actual training.
"""
import sys, time
from pathlib import Path
import torch
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

CFG = str(REPO / "configs/custom_obb/dota15/sp_ft_rep3.yml")

def run(ckpt_name, model_name):
    cfg = YAMLConfig(CFG, resume=None)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    cfg.yaml_cfg["DINOv3STAsResAtten"]["name"] = model_name
    cfg.yaml_cfg["DINOv3STAsResAtten"]["weights_path"] = "./ckpts/" + ckpt_name
    model = cfg.model.cuda().train()
    crit = cfg.criterion
    crit = crit.cuda() if hasattr(crit, "to") else crit
    n = sum(p.numel() for p in model.parameters())
    print(f"{ckpt_name}: params={n/1e6:.2f}M", flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    for bs in (1, 2, 4, 8):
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
            print(f"  bs={bs}: OK {dt:.2f}s/step peak={peak:.0f}MiB per_img={dt/bs:.2f}s", flush=True)
        except torch.cuda.OutOfMemoryError as e:
            print(f"  bs={bs}: OOM {str(e)[:100]}", flush=True)
            break
        except Exception as e:
            print(f"  bs={bs}: ERR {type(e).__name__} {str(e)[:150]}", flush=True)
            break
    del model, crit, opt
    torch.cuda.empty_cache()

run("dinov3_vits16_pretrain_lvd1689m-08c60483.pth", "dinov3_vits16")
run("dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth", "dinov3_vits16plus")
