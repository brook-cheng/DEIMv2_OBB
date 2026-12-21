"""Compare peak memory of the edited config: freeze only dinov3 vs freeze all backbone."""
import sys, time
from pathlib import Path
import torch

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

def run(freeze_all):
    cfg = YAMLConfig(str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml"), resume=None)
    model = cfg.model.cuda().train()
    if freeze_all:
        for n, p in model.named_parameters():
            if n.startswith("backbone."):
                p.requires_grad_(False)
    crit = cfg.criterion
    if hasattr(crit, "cuda"):
        crit = crit.cuda()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)
    n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    bs = 8; ng = 20
    x = torch.randn(bs, 3, 1024, 1024, device="cuda")
    targets = []
    for b in range(bs):
        boxes = torch.rand(ng, 5, device="cuda"); boxes[:, 2:4] *= 0.1
        targets.append({"boxes": boxes, "labels": torch.randint(0, 16, (ng,), device="cuda")})
    t0 = time.perf_counter()
    out = model(x, targets); ld = crit(out, targets)
    loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    torch.cuda.synchronize()
    print(f"freeze_all={freeze_all} trainable={n_tr/1e6:.2f}M: {time.perf_counter()-t0:.2f}s/step "
          f"peak_alloc={torch.cuda.max_memory_allocated()/1024**2:.0f}MiB", flush=True)
    del model, crit, opt
    torch.cuda.empty_cache()

run(False)
run(True)
