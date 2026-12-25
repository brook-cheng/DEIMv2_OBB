"""Memory scaling probe for ReDHF full config (synthetic train step) on 168.
Usage: BS_LIST="2,4,6" python memprobe_d2_redhf_168.py
"""
import os, sys, time
from pathlib import Path
import torch
REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

BS_LIST = [int(x) for x in os.environ.get("BS_LIST", "1,2,4,6").split(",")]
CFG = str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_redhf.yml")
cfg = YAMLConfig(CFG, resume=None)
model = cfg.model.cuda().train()
crit = cfg.criterion
if hasattr(crit, "cuda"):
    crit = crit.cuda()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)


def step(bs, ng=20):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    x = torch.randn(bs, 3, 1024, 1024, device="cuda")
    targets = []
    for b in range(bs):
        boxes = torch.rand(ng, 5, device="cuda"); boxes[:, 2:4] *= 0.1
        targets.append({"boxes": boxes, "labels": torch.randint(0, 16, (ng,), device="cuda")})
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    out = model(x, targets=targets)
    loss_targets = out.pop("_loss_targets", targets)
    ld = crit(out, loss_targets)
    loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    return time.perf_counter() - t0, torch.cuda.max_memory_allocated() / 1024**2, torch.cuda.max_memory_reserved() / 1024**2, float(loss)


for bs in BS_LIST:
    try:
        dt, pa, pr, l = step(bs)
        print(f"bs={bs}: {dt:.2f}s/step peak_alloc={pa:.0f}MiB peak_reserved={pr:.0f}MiB loss={l:.1f}", flush=True)
    except torch.cuda.OutOfMemoryError as e:
        print(f"bs={bs}: OOM {str(e)[:140]}", flush=True)
        break
print("REDHF_MEMPROBE_DONE")
