"""Measure peak GPU memory of the edited config for bs=2/4/6/8 at realistic GT counts."""
import sys, time
from pathlib import Path
import torch

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

cfg = YAMLConfig(str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml"), resume=None)
model = cfg.model.cuda().train()
crit = cfg.criterion
if hasattr(crit, "cuda"):
    crit = crit.cuda()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

def step(bs, ng):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    x = torch.randn(bs, 3, 1024, 1024, device="cuda")
    targets = []
    for b in range(bs):
        boxes = torch.rand(ng, 5, device="cuda"); boxes[:, 2:4] *= 0.1
        targets.append({"boxes": boxes, "labels": torch.randint(0, 16, (ng,), device="cuda")})
    t0 = time.perf_counter()
    out = model(x, targets)
    ld = crit(out, targets)
    loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    torch.cuda.synchronize()
    return time.perf_counter() - t0, torch.cuda.max_memory_allocated()/1024**2, torch.cuda.max_memory_reserved()/1024**2

for bs in (2, 4, 6):
    try:
        dt, pa, pr = step(bs, 20)
        print(f"bs={bs} ng=20: {dt:.2f}s/step alloc={pa:.0f}MiB reserved={pr:.0f}MiB", flush=True)
    except torch.cuda.OutOfMemoryError as e:
        print(f"bs={bs} ng=20: OOM {str(e)[:120]}")
        break
# also test bs=8 ng=5 and ng=20 after empty cache
for ng in (5, 20):
    try:
        dt, pa, pr = step(8, ng)
        print(f"bs=8 ng={ng}: {dt:.2f}s/step alloc={pa:.0f}MiB reserved={pr:.0f}MiB", flush=True)
    except torch.cuda.OutOfMemoryError as e:
        print(f"bs=8 ng={ng}: OOM {str(e)[:120]}")
