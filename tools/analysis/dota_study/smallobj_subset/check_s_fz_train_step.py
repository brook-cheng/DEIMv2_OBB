"""Train-step dry run for the edited config (hidden_dim=192, frozen ViT-S/16).

Loads config, builds model+criterion, runs a few dummy fwd/bwd/step to verify
the whole training path works and to measure peak GPU memory at bs=8 on local
16GB GPU. No checkpoint written, no data read.
"""
import sys, time
from pathlib import Path
import torch

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

CFG = str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml")
cfg = YAMLConfig(CFG, resume=None)
model = cfg.model.cuda().train()
crit = cfg.criterion
if hasattr(crit, "cuda"):
    crit = crit.cuda()

n_all = sum(p.numel() for p in model.parameters())
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_bb = sum(p.numel() for p in model.backbone.dinov3.parameters())
n_bb_tr = sum(p.numel() for p in model.backbone.dinov3.parameters() if p.requires_grad)
print(f"params all={n_all/1e6:.2f}M trainable={n_tr/1e6:.2f}M "
      f"dinov3={n_bb/1e6:.2f}M dinov3_trainable={n_bb_tr/1e6:.2f}M", flush=True)

opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

def one_step(bs, ng, tag):
    x = torch.randn(bs, 3, 1024, 1024, device="cuda")
    targets = []
    for b in range(bs):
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
    print(f"[{tag}] bs={bs} ng={ng}: {dt:.2f}s/step "
          f"peak_alloc={torch.cuda.max_memory_allocated()/1024**2:.0f}MiB "
          f"peak_reserved={torch.cuda.max_memory_reserved()/1024**2:.0f}MiB loss={float(loss):.3f}", flush=True)

torch.cuda.empty_cache()
for bs, ng in ((8, 20),):
    torch.cuda.reset_peak_memory_stats()
    try:
        one_step(bs, ng, "bs8")
    except torch.cuda.OutOfMemoryError as e:
        print("OOM:", str(e)[:200])
print("free after:", f"{(16380 - torch.cuda.memory_reserved()/1024**2):.0f}MiB reserved left")
