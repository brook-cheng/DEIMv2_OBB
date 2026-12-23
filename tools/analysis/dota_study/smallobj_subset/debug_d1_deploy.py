"""Debug deploy() equivalence for ResizerNet/RepVGG after training steps."""
import sys, time
from pathlib import Path
import torch
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

cfg = YAMLConfig(str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch1.yml"), resume=None)
model = cfg.model.cuda().train()
crit = cfg.criterion
if hasattr(crit, "cuda"): crit = crit.cuda()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

def step(bs=2, ng=20):
    x = torch.randn(bs, 3, 1024, 1024, device="cuda")
    targets = []
    for b in range(bs):
        boxes = torch.rand(ng, 5, device="cuda"); boxes[:, 2:4] *= 0.1
        targets.append({"boxes": boxes, "labels": torch.randint(0, 16, (ng,), device="cuda")})
    out = model(x, targets=targets)
    ld = crit(out, targets)
    loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
    opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    torch.cuda.synchronize()
    print("step loss", float(loss), flush=True)

step()
x = torch.randn(1, 3, 1024, 1024, device="cuda")
model.eval()
with torch.no_grad():
    r_before = model.resampler(x)
    b_before = model(x)
print("resampler out stats before:", r_before.mean().item(), r_before.std().item(), r_before.abs().max().item())
# check repvgg block output before/after directly
blk = model.resampler.repvgg_blocks[0]
z = torch.randn(1, 16, 1024, 1024, device="cuda")
with torch.no_grad():
    rb_before = blk(z)
print("repvgg block out before:", rb_before.mean().item(), rb_before.std().item())

model.deploy()
with torch.no_grad():
    r_after = model.resampler(x)
    b_after = model(x)
print("resampler out stats after :", r_after.mean().item(), r_after.std().item(), r_after.abs().max().item())
print("resampler max diff:", float((r_before - r_after).abs().max()))
print("logits max diff:", float((b_before["pred_logits"] - b_after["pred_logits"]).abs().max()))
print("boxes max diff:", float((b_before["pred_boxes"] - b_after["pred_boxes"]).abs().max()))

# also test fusion equivalence on the block with same input, reconstruct mathematically
print("deploy:", blk.deploy)
print("params resampler:", sum(p.numel() for p in model.resampler.parameters()))
