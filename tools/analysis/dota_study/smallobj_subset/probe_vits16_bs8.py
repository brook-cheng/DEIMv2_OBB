"""Probe ViT-S/16 (08c60483) vs ViT-S/16plus (4057cbaa): model build + train step.

Read-only weights; runs a few forward/backward steps at bs=8 on the local
RTX 4060Ti 16G to measure peak memory and step time. No checkpoint saved.
"""
import sys, time
from pathlib import Path
import torch
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

CFG = str(REPO / "configs/custom_obb/dota15/sp_ft_rep3.yml")
for name in ("dinov3_vits16plus_pretrain_lvd1689m-4057cbaa.pth",
             "dinov3_vits16_pretrain_lvd1689m-08c60483.pth"):
    print("\n=====", name, "=====")
    cfg = YAMLConfig(CFG, resume=None)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    cfg.yaml_cfg["DINOv3STAsResAtten"]["name"] = (
        "dinov3_vits16" if "vits16_" in name else "dinov3_vits16plus")
    cfg.yaml_cfg["DINOv3STAsResAtten"]["weights_path"] = "./ckpts/" + name
    try:
        model = cfg.model.cuda().train()
        print("model built OK; embed_dim:", getattr(model.backbone.dinov3, "embed_dim", "?"))
        n = sum(p.numel() for p in model.parameters())
        print("params: %.2fM" % (n / 1e6))
    except Exception as e:
        print("BUILD FAILED:", str(e)[:300])
        continue
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    ok = True
    for i in range(3):
        x = torch.randn(8, 3, 1024, 1024, device="cuda")
        try:
            out = model(x)
            loss = sum(v.mean() for v in out.values() if isinstance(v, torch.Tensor)) if isinstance(out, dict) else out.mean()
            opt.zero_grad(); loss.backward(); opt.step()
        except Exception as e:
            print("STEP FAILED at", i, str(e)[:300]); ok = False; break
        torch.cuda.synchronize()
    if ok:
        dt = (time.perf_counter() - t0) / 3
        peak = torch.cuda.max_memory_allocated() / 1024**2
        reserved = torch.cuda.max_memory_reserved() / 1024**2
        print("bs=8 3 steps OK: %.2fs/step  peak_alloc=%.0fMiB  peak_reserved=%.0fMiB" % (dt, peak, reserved))
    del model, opt
    torch.cuda.empty_cache()
