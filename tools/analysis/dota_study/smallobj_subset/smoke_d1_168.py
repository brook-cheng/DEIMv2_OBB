"""Smoke test for direction-1 scheme-1 (LtR ResizerNet) on 168 deimv2 env.

Builds the real config/model/criterion, runs forward/backward/AdamW step on
synthetic data (bs=2), checks ResizerNet gradients, pulls one real training
batch from the dataloader, and checks deploy() fusion. No files written.
"""
import sys, time
from pathlib import Path
import torch

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

CFG = str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch1.yml")
cfg = YAMLConfig(CFG, resume=None)
model = cfg.model.cuda().train()
print("model:", type(model).__name__, "resampler:", type(getattr(model, "resampler", None)).__name__)

n_all = sum(p.numel() for p in model.parameters())
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_rs = sum(p.numel() for p in model.resampler.parameters())
print(f"params all={n_all/1e6:.3f}M trainable={n_tr/1e6:.3f}M resampler={n_rs} ({n_rs/1e6:.4f}M)")

crit = cfg.criterion
if hasattr(crit, "cuda"):
    crit = crit.cuda()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

# ---- synthetic forward/backward/step ----
def run_step(bs, ng):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    x = torch.randn(bs, 3, 1024, 1024, device="cuda")
    targets = []
    for b in range(bs):
        boxes = torch.rand(ng, 5, device="cuda"); boxes[:, 2:4] *= 0.1
        targets.append({"boxes": boxes, "labels": torch.randint(0, 16, (ng,), device="cuda")})
    t0 = time.perf_counter()
    out = model(x, targets=targets)
    ld = crit(out, targets)
    loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    # check resampler grads
    gs = [p.grad for p in model.resampler.parameters() if p.requires_grad]
    none_g = sum(1 for g in gs if g is None)
    nonfinite = sum(1 for g in gs if g is not None and not torch.isfinite(g).all())
    opt.step()
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    pk = torch.cuda.max_memory_allocated()/1024**2
    print(f"[synth bs={bs} ng={ng}] {dt:.2f}s loss={float(loss):.3f} peak_alloc={pk:.0f}MiB "
          f"resampler_grads={len(gs)} none={none_g} nonfinite={nonfinite}", flush=True)

for bs, ng in ((2, 20), (6, 20)):
    try:
        run_step(bs, ng)
    except torch.OutOfMemoryError as e:
        print("OOM", bs, str(e)[:150])

# ---- real dataloader batch ----
print("building train_dataloader ...", flush=True)
dl = cfg.train_dataloader
print("len(train_dl):", len(dl), flush=True)
for samples, targets in dl:
    print("real batch: samples", tuple(samples.shape), "n_targets", len(targets),
          "target keys", sorted(targets[0].keys()), flush=True)
    samples = samples.cuda(); targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
    with torch.no_grad():
        out = model(samples, targets=targets)
        ld = crit(out, targets)
        loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
    print(f"real-batch forward OK: loss={float(loss):.3f} logits={tuple(out['pred_logits'].shape)} boxes={tuple(out['pred_boxes'].shape)}", flush=True)
    break

# ---- deploy fusion path (eval) ----
model.eval()
with torch.no_grad():
    x = torch.randn(1, 3, 1024, 1024, device="cuda")
    before = model(x)
model.deploy()
with torch.no_grad():
    after = model(x)
print("deploy OK; pred_logits diff:", float((before["pred_logits"] - after["pred_logits"]).abs().max()),
      "pred_boxes diff:", float((before["pred_boxes"] - after["pred_boxes"]).abs().max()), flush=True)
print("SMOKE_OK")
