"""GPU smoke for direction2-R ReDHF full config on 168 (bs=1, synthetic + real batch).

Checks model build, redhf outputs (query 3-level / mem 4-level), forward/backward/AdamW,
gradients into CSDF/EGSS/etc, eval + postprocess + deploy. No checkpoint written.
"""
import sys, time
from pathlib import Path
import torch

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

CFG = str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_redhf.yml")
cfg = YAMLConfig(CFG, resume=None, train_dataloader={"total_batch_size": 1})
print("DEIM cfg:", cfg.yaml_cfg["DEIM"], flush=True)
print("ReDHF cfg keys:", {k: cfg.yaml_cfg["ReDHF"].get(k) for k in
      ("hidden_dim", "c1_channels", "num_heads", "num_points", "p1_expansion", "p1_depth_mult",
       "residual", "egss_enabled", "fsqi_enabled", "egss_num_convs")}, flush=True)
print("decoder mem cfg:", {k: cfg.yaml_cfg["DEIMTransformer"].get(k) for k in
      ("feat_channels", "feat_strides", "mem_num_levels", "mem_num_points")}, flush=True)

model = cfg.model.cuda().train()
print("model:", type(model).__name__, "backbone:", type(model.backbone).__name__,
      "encoder:", type(model.encoder).__name__, "decoder:", type(model.decoder).__name__,
      "redhf:", type(model.redhf).__name__, "resampler:", getattr(model, "resampler", "NOATTR"), flush=True)
n_all = sum(p.numel() for p in model.parameters())
n_tr = sum(p.numel() for p in model.parameters() if p.requires_grad)
n_rh = sum(p.numel() for p in model.redhf.parameters())
n_csdf = sum(p.numel() for p in model.redhf.csdf.parameters())
n_egss = sum(p.numel() for p in model.redhf.egss.parameters()) if model.redhf.egss is not None else 0
n_dec = sum(p.numel() for p in model.decoder.parameters())
n_enc = sum(p.numel() for p in model.encoder.parameters())
print(f"params all={n_all/1e6:.3f}M trainable={n_tr/1e6:.3f}M | redhf={n_rh/1e6:.3f}M (csdf={n_csdf/1e6:.3f}M egss={n_egss/1e6:.3f}M) decoder={n_dec/1e6:.3f}M encoder={n_enc/1e6:.3f}M", flush=True)

rh_out = {}
h = model.redhf.register_forward_hook(lambda m, inp, out: rh_out.update(out=out))

crit = cfg.criterion
if hasattr(crit, "cuda"):
    crit = crit.cuda()
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)


def grad_norm(module):
    ss = 0.0
    ng = 0
    for p in module.parameters():
        if p.requires_grad and p.grad is not None:
            ss += float(p.grad.float().pow(2).sum()); ng += 1
    return ss ** 0.5, ng


def grads_for(substr):
    gs = [(n, p.grad) for n, p in model.named_parameters() if substr in n and p.grad is not None]
    ss = sum(float(g.float().pow(2).sum()) for _, g in gs) ** 0.5 if gs else 0.0
    return len(gs), ss


torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
torch.manual_seed(0)
x = torch.randn(1, 3, 1024, 1024, device="cuda")
boxes = torch.rand(20, 5, device="cuda"); boxes[:, 2:4] *= 0.1
targets = [{"boxes": boxes, "labels": torch.randint(0, 16, (20,), device="cuda")}]
t0 = time.perf_counter()
out = model(x, targets=targets)
loss_targets = out.pop("_loss_targets", targets)
ld = crit(out, loss_targets)
loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
opt.zero_grad(set_to_none=True)
loss.backward()
torch.cuda.synchronize()
dt = time.perf_counter() - t0
peak_alloc = torch.cuda.max_memory_allocated() / 1024**2
peak_res = torch.cuda.max_memory_reserved() / 1024**2
print(f"[synth bs=1] {dt:.2f}s peak_alloc={peak_alloc:.0f}MiB peak_reserved={peak_res:.0f}MiB total_loss={float(loss):.3f} finite={torch.isfinite(loss).item()}", flush=True)
print("out keys:", sorted(out.keys()), flush=True)
print("  egss_cls:", tuple(out["egss_cls"].shape) if "egss_cls" in out else None,
      " egss_reg:", tuple(out["egss_reg"].shape) if "egss_reg" in out else None, flush=True)
print("  pred_logits:", tuple(out["pred_logits"].shape), "pred_boxes:", tuple(out["pred_boxes"].shape), flush=True)
if "out" in rh_out:
    ro = rh_out["out"]
    print("  redhf: p_hi", tuple(ro["p_hi"].shape), "p3_prime", tuple(ro["p3_prime"].shape),
          "query_feats", [tuple(t.shape) for t in ro["query_feats"]],
          "mem_feats", [tuple(t.shape) for t in ro["mem_feats"]] if ro["mem_feats"] is not None else None, flush=True)

print("loss terms:", {k: round(float(v), 4) for k, v in ld.items() if any(s in k for s in ("egss",)) or k in ("loss_mal", "loss_bbox", "loss_probiou", "loss_angle")}, flush=True)

gs = [p.grad for p in model.parameters() if p.requires_grad]
print(f"trainable params: {len(gs)} grads none={sum(g is None for g in gs)} nonfinite={sum(g is not None and not torch.isfinite(g).all() for g in gs)}", flush=True)
for grp, module in (("redhf.csdf", model.redhf.csdf), ("redhf.egss", model.redhf.egss)):
    if module is not None:
        gn, ng = grad_norm(module)
        print(f"  grad_norm[{grp}]={gn:.4g} (n={ng})", flush=True)
for sub in ("redhf.csdf.phi.conv.weight", "redhf.csdf.p1", "redhf.csdf.attn.sampling_offsets.weight", "redhf.csdf.fuse_conv.weight",
            "redhf.egss.cls_tower.0.weight", "redhf.egss.reg_tower.0.weight", "decoder.enc_score_head.weight"):
    cnt, gn = grads_for(sub)
    print(f"  grads_for[{sub}]: n={cnt} norm={gn:.4g}", flush=True)
opt.step()

# ---------------- real dataloader bs=1 ----------------
dl = cfg.train_dataloader
print("len(train_dl):", len(dl), flush=True)
for samples, targets in dl:
    print("real batch:", tuple(samples.shape), "target keys:", sorted(targets[0].keys()), flush=True)
    samples = samples.cuda(); targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
    opt.zero_grad(set_to_none=True)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    out = model(samples, targets=targets)
    loss_targets = out.pop("_loss_targets", targets)
    ld = crit(out, loss_targets)
    loss = sum(v.mean() for v in ld.values() if torch.is_tensor(v))
    loss.backward()
    opt.step()
    torch.cuda.synchronize()
    print(f"[real bs=1] {time.perf_counter()-t0:.2f}s loss={float(loss):.3f} finite={torch.isfinite(loss).item()} peak_alloc={torch.cuda.max_memory_allocated()/1024**2:.0f}MiB", flush=True)
    print("real loss terms (egss/det):", {k: round(float(v), 4) for k, v in ld.items() if "egss" in k or k in ("loss_mal", "loss_bbox", "loss_probiou", "loss_angle")}, flush=True)
    break

# ---------------- eval path ----------------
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
    print("after model.deploy(): finite=", bool(torch.isfinite(y2["pred_boxes"]).all()), flush=True)

print("SMOKE_REDHF_OK")
