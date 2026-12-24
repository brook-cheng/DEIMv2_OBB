"""GPU smoke for direction2-T (TinyFormer PBM, 4-scale backbone -> 3-level decoder).

Use 168 GPU2 (4090D 49G, ~26GB free, 0% util) with batch=1 to keep footprint small.
Checks: model build, encoder output shapes, forward/backward/AdamW, grads to F2 path,
real dataloader batch, eval + postprocess + deploy. No checkpoint written.
"""
import sys, time
from pathlib import Path
import torch

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

CFG = str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_tinyformer.yml")
cfg = YAMLConfig(CFG, resume=None, train_dataloader={"total_batch_size": 1})
print("DEIM cfg:", cfg.yaml_cfg["DEIM"], flush=True)
print("PBM cfg keys:", {k: cfg.yaml_cfg["PBMHybridEncoder"].get(k) for k in
      ("in_channels", "feat_strides", "out_indices", "hidden_dim", "dim_feedforward", "use_encoder_idx", "depth_mult", "expansion", "fuse_op")}, flush=True)
model = cfg.model.cuda().train()
print("model:", type(model).__name__, "encoder:", type(model.encoder).__name__,
      "backbone return_4scale:", getattr(model.backbone, "return_4scale", None),
      "resampler:", getattr(model, "resampler", "NOATTR"), flush=True)
n_all = sum(p.numel() for p in model.parameters())
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_enc = sum(p.numel() for p in model.encoder.parameters())
n_bb = sum(p.numel() for p in model.backbone.parameters())
print(f"params all={n_all/1e6:.3f}M trainable={n_tr/1e6:.3f}M encoder={n_enc/1e6:.3f}M backbone={n_bb/1e6:.3f}M", flush=True)
print("encoder out_strides:", model.encoder.out_strides, "out_channels:", model.encoder.out_channels,
      "len(fpn_blocks):", len(model.encoder.fpn_blocks), "len(pan_blocks):", len(model.encoder.pan_blocks), flush=True)
print("encoder pos_embed3 shape:", tuple(getattr(model.encoder, "pos_embed3").shape), flush=True)

enc_shapes = {}
h = model.encoder.register_forward_hook(lambda m, inp, out: enc_shapes.update(out=[tuple(t.shape) for t in out]))

crit = cfg.criterion
if hasattr(crit, "cuda"):
    crit = crit.cuda()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)


def grads_of(module):
    return [p.grad for p in module.parameters() if p.requires_grad]


# ---------------- synthetic bs=1 ----------------
torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
x = torch.randn(1, 3, 1024, 1024, device="cuda")
boxes = torch.rand(20, 5, device="cuda"); boxes[:, 2:4] *= 0.1
targets = [{"boxes": boxes, "labels": torch.randint(0, 16, (20,), device="cuda")}]
t0 = time.perf_counter()
out = model(x, targets=targets)
ld = crit(out, targets)
loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
opt.zero_grad(set_to_none=True)
loss.backward()
gs = grads_of(model)
none_g = sum(g is None for g in gs)
nonfinite = sum(g is not None and not torch.isfinite(g).all() for g in gs)
# check key gradient paths
def grad_for(substr):
    for n, p in model.named_parameters():
        if substr in n and p.requires_grad:
            return n, p.grad
    return None, None
for sub in ("sta.stem.0.weight", "encoder.input_proj.0.0.weight", "encoder.fpn_blocks.0.cv1.conv.weight",
            "encoder.fpn_blocks.1.cv2.0.conv1.conv.weight", "decoder.enc_score_head.weight"):
    n, g = grad_for(sub)
    print("  grad", sub, "->", None if g is None else f"norm={float(g.float().pow(2).sum())**.5:.4g}", flush=True)
opt.step()
torch.cuda.synchronize()
print(f"[synth bs=1] {time.perf_counter()-t0:.2f}s  peak_alloc={torch.cuda.max_memory_allocated()/1024**2:.0f}MiB", flush=True)
print("encoder out shapes:", enc_shapes.get("out"), flush=True)
print("loss keys:", {k: round(float(v), 4) for k, v in ld.items() if not ("aux" in k or "dn" in k)}, flush=True)
print(f"total loss={float(loss):.3f} finite={torch.isfinite(loss).item()} | trainable grads none={none_g} nonfinite={nonfinite}", flush=True)
print("pred_logits:", tuple(out["pred_logits"].shape), "pred_boxes:", tuple(out["pred_boxes"].shape), flush=True)

# ---------------- real dataloader batch bs=1 ----------------
dl = cfg.train_dataloader
print("len(train_dl):", len(dl), flush=True)
for samples, targets in dl:
    print("real batch:", tuple(samples.shape), "targets keys:", sorted(targets[0].keys()), flush=True)
    samples = samples.cuda(); targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
    opt.zero_grad(set_to_none=True)
    t0 = time.perf_counter()
    out = model(samples, targets=targets)
    ld = crit(out, targets)
    loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    print(f"[real bs=1] {time.perf_counter()-t0:.2f}s loss={float(loss):.3f} finite={torch.isfinite(loss).item()} peak_alloc={torch.cuda.max_memory_allocated()/1024**2:.0f}MiB", flush=True)
    break

# ---------------- eval + postprocess + deploy ----------------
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
    y2 = model(samples)
    print("after model.deploy(): forward finite=", bool(torch.isfinite(y2["pred_boxes"]).all()), flush=True)

print("SMOKE_D2_OK")
