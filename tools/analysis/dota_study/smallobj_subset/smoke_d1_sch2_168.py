"""GPU smoke for direction-1 scheme-2 (LtD ResamplerNet) on 168 GPU (use free GPU0).

Builds real config/model/criterion, runs synthetic train step, real dataloader
batch step, eval + postprocess + deploy path. No training checkpoint written.
"""
import sys, time
from pathlib import Path
import torch

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

CFG = str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch2.yml")
cfg = YAMLConfig(CFG, resume=None, train_dataloader={"total_batch_size": 2})
print("cfg built; PostProcessor:", cfg.yaml_cfg.get("PostProcessor"), flush=True)
model = cfg.model.cuda().train()
print("model:", type(model).__name__, "resampler:", type(getattr(model, "resampler", None)).__name__, flush=True)
print("resampler cfg:", {k: getattr(model.resampler, k) for k in ("out_size", "density_size", "filters", "sigma_k", "prior", "prior_beta", "box_iters")}, flush=True)

n_all = sum(p.numel() for p in model.parameters())
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_rs = sum(p.numel() for p in model.resampler.parameters())
n_dn = sum(p.numel() for p in model.resampler.density_net.parameters())
print(f"params all={n_all/1e6:.3f}M trainable={n_tr/1e6:.3f}M resampler={n_rs} density_net={n_dn}", flush=True)

crit = cfg.criterion
if hasattr(crit, "cuda"):
    crit = crit.cuda()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)


def check_targets(outputs, targets):
    lt = outputs.get("_loss_targets", None)
    assert lt is not None, "missing _loss_targets"
    boxes = torch.cat([t["boxes"].float().reshape(-1, 5) for t in lt], dim=0)
    print(f"    warped boxes: n={boxes.shape[0]} x[{boxes[:,0].min():.3f},{boxes[:,0].max():.3f}] "
          f"y[{boxes[:,1].min():.3f},{boxes[:,1].max():.3f}] w_min={boxes[:,2].min():.4f} finite={torch.isfinite(boxes).all().item()}", flush=True)
    dp, dt, dv = outputs["density_pred"], outputs["density_target"], outputs["density_valid"]
    print(f"    density_pred sum per-sample: {dp.sum(dim=(1,2,3)).tolist()} | target sum: {dt.sum(dim=(1,2,3)).tolist()} | valid: {dv.tolist()}", flush=True)


# ---------------- synthetic step ----------------
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
x = torch.randn(2, 3, 1024, 1024, device="cuda")
targets = []
for b in range(2):
    boxes = torch.rand(20, 5, device="cuda"); boxes[:, 2:4] *= 0.1
    targets.append({"boxes": boxes, "labels": torch.randint(0, 16, (20,), device="cuda")})
t0 = time.perf_counter()
out = model(x, targets=targets)
check_targets(out, None)
loss_targets = out.pop("_loss_targets", targets)
ld = crit(out, loss_targets)
loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
opt.zero_grad(set_to_none=True)
loss.backward()
gs = {n: p.grad for n, p in model.resampler.named_parameters() if p.requires_grad}
none_g = sum(1 for g in gs.values() if g is None)
nonfinite = sum(1 for g in gs.values() if g is not None and not torch.isfinite(g).all())
gnorm = sum(float(g.float().pow(2).sum()) for g in gs.values() if g is not None) ** 0.5
opt.step()
torch.cuda.synchronize()
dt_s = time.perf_counter() - t0
print(f"[synth bs=2] {dt_s:.2f}s total peak_alloc={torch.cuda.max_memory_allocated()/1024**2:.0f}MiB", flush=True)
print("loss keys:", {k: round(float(v), 4) for k, v in ld.items()}, flush=True)
print(f"total loss={float(loss):.3f} | resampler grads: {len(gs)} none={none_g} nonfinite={nonfinite} gnorm={gnorm:.4g}", flush=True)

# ---------------- real dataloader batch ----------------
dl = cfg.train_dataloader
print("len(train_dl):", len(dl), flush=True)
for samples, targets in dl:
    print("real batch:", tuple(samples.shape), "target keys", sorted(targets[0].keys()), flush=True)
    samples = samples.cuda(); targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    out = model(samples, targets=targets)
    check_targets(out, None)
    loss_targets = out.pop("_loss_targets", targets)
    ld = crit(out, loss_targets)
    loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    gs = [p.grad for p in model.resampler.parameters() if p.requires_grad]
    print(f"[real bs=2] {time.perf_counter()-t0:.2f}s loss={float(loss):.3f} finite={torch.isfinite(loss).item()} "
          f"density_grads_none={sum(g is None for g in gs)}", flush=True)
    print("real loss keys:", {k: round(float(v), 4) for k, v in ld.items()}, flush=True)
    # density checks on real batch (out was consumed? still in scope; pop only _loss_targets)
    dp, dt, dv = out["density_pred"], out["density_target"], out["density_valid"]
    print(f"    density_pred sum: {[round(float(v),6) for v in dp.sum(dim=(1,2,3))]} | target sum: {[round(float(v),6) for v in dt.sum(dim=(1,2,3))]} | valid: {dv.tolist()}", flush=True)
    real_outputs = out
    break

# ---------------- eval path ----------------
model.eval()
with torch.no_grad():
    py = model(samples)
    print("eval output keys:", sorted(py.keys()), "pred_boxes shape:", tuple(py["pred_boxes"].shape), flush=True)
    pb = py["pred_boxes"]
    print(f"eval pred_boxes finite={torch.isfinite(pb).all().item()} range=[{pb[...,:4].min():.3f},{pb[...,:4].max():.3f}]", flush=True)
    post = cfg.postprocessor.deploy()
    orig_sizes = torch.stack([t["orig_size"] for t in targets], dim=0).cuda()
    res = post(py, orig_sizes)
    print("postprocess deploy result types:", type(res).__name__, len(res), [tuple(x.shape) if torch.is_tensor(x) else type(x).__name__ for x in res], flush=True)
    labels, boxes, scores = res
    print(f"post boxes finite={torch.isfinite(boxes).all().item()} range=[{boxes[...,:4].min():.2f},{boxes[...,:4].max():.2f}]", flush=True)
    model.deploy()
    py2 = model(samples[:1])
    print("after model.deploy(): forward finite=", bool(torch.isfinite(py2["pred_boxes"]).all()), flush=True)

print("SMOKE_SCH2_OK")
