"""GPU smoke for direction3 QueryContextRefiner on 168 GPU0 (bs=1 then bs=6)."""
import sys, time
from pathlib import Path
import torch

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

CFG = str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d3_qrefiner.yml")
cfg = YAMLConfig(CFG, resume=None)
model = cfg.model.cuda().train()
qr = getattr(model.decoder, "query_refiner", None)
print("model:", type(model).__name__, "decoder query_refiner_enabled:", getattr(model.decoder, "query_refiner_enabled", None),
      "query_refiner:", type(qr).__name__ if qr is not None else None,
      "resampler:", getattr(model, "resampler", None), "redhf:", getattr(model, "redhf", None), flush=True)
n_all = sum(p.numel() for p in model.parameters())
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_qr = sum(p.numel() for p in qr.parameters()) if qr is not None else 0
print(f"params all={n_all/1e6:.3f}M trainable={n_tr/1e6:.3f}M query_refiner={n_qr} ({n_qr/1e6:.4f}M) decoder={sum(p.numel() for p in model.decoder.parameters())/1e6:.3f}M", flush=True)

crit = cfg.criterion
if hasattr(crit, "cuda"):
    crit = crit.cuda()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)


def step(bs, ng=20, real=None):
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    if real is None:
        x = torch.randn(bs, 3, 1024, 1024, device="cuda")
        targets = []
        for b in range(bs):
            boxes = torch.rand(ng, 5, device="cuda"); boxes[:, 2:4] *= 0.1
            targets.append({"boxes": boxes, "labels": torch.randint(0, 16, (ng,), device="cuda")})
    else:
        x, targets = real
    t0 = time.perf_counter()
    opt.zero_grad(set_to_none=True)
    out = model(x, targets=targets)
    ld = crit(out, targets)
    loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
    loss.backward()
    if real is None:
        gs = [p.grad for p in qr.parameters()]
        nz = sum(1 for g in gs if g is not None and g.abs().sum() > 0)
        nn = sum(1 for g in gs if g is not None and torch.isfinite(g).all())
        print(f"[synth bs={bs}] grads: total={len(gs)} finite={nn} nonzero={nz}", flush=True)
    opt.step(); torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return dt, torch.cuda.max_memory_allocated()/1024**2, torch.cuda.max_memory_reserved()/1024**2, float(loss), ld, out


dt, pa, pr, loss, ld, out = step(1)
print(f"[synth bs=1] {dt:.2f}s loss={loss:.3f} peak_alloc={pa:.0f}MiB peak_reserved={pr:.0f}MiB", flush=True)
print("  keys/mal/bbox/probiou/egss:", {k: round(float(ld[k]), 4) for k in ("loss_mal", "loss_bbox", "loss_probiou", "loss_density") if k in ld}, flush=True)
print("  pred_logits:", tuple(out["pred_logits"].shape), "pred_boxes:", tuple(out["pred_boxes"].shape), flush=True)

# synthetic bs=6 (config default) to check memory fits 32GB card
try:
    dt, pa, pr, loss, ld, out = step(6)
    print(f"[synth bs=6] {dt:.2f}s loss={loss:.3f} peak_alloc={pa:.0f}MiB peak_reserved={pr:.0f}MiB", flush=True)
except torch.cuda.OutOfMemoryError as e:
    print("SYNTH bs=6 OOM:", str(e)[:200], flush=True)
    torch.cuda.empty_cache()

# real dataloader bs=6 default
dl = cfg.train_dataloader
print("len(train_dl):", len(dl), flush=True)
for samples, targets in dl:
    print("real batch:", tuple(samples.shape), "keys:", sorted(targets[0].keys()), flush=True)
    samples = samples.cuda(); targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
    try:
        dt, pa, pr, loss, ld, out = step(6, real=(samples, targets))
        print(f"[real bs=6] {dt:.2f}s loss={loss:.3f} finite={torch.isfinite(torch.tensor(loss)).item()} peak_alloc={pa:.0f}MiB peak_reserved={pr:.0f}MiB", flush=True)
    except torch.cuda.OutOfMemoryError as e:
        print("REAL bs=6 OOM:", str(e)[:200], flush=True)
    # check grads on qrefiner after real step
    qr_grads = [p.grad for p in qr.parameters() if p.grad is not None]
    print(f"  after real step: qrefiner params with grad={len(qr_grads)}/{len(list(qr.parameters()))}",
          "finite=", all(torch.isfinite(g).all() for g in qr_grads), flush=True)
    model.eval()
    with torch.no_grad():
        y = model(samples)
        print("eval keys:", sorted(y.keys()), "pred_boxes:", tuple(y["pred_boxes"].shape),
              "finite:", bool(torch.isfinite(y["pred_boxes"]).all()),
              "range:", float(y["pred_boxes"][..., :4].min()), float(y["pred_boxes"][..., :4].max()), flush=True)
        post = cfg.postprocessor.deploy()
        orig_sizes = torch.stack([t["orig_size"] for t in targets], dim=0).cuda()
        res = post(y, orig_sizes)
        print("post deploy:", type(res).__name__, len(res), [tuple(x.shape) for x in res], "finite:", bool(torch.isfinite(res[1]).all()), flush=True)
        model.deploy()
        y2 = model(samples[:1])
        print("after model.deploy(): finite=", bool(torch.isfinite(y2["pred_boxes"]).all()), flush=True)
    break
print("SMOKE_D3_OK")
