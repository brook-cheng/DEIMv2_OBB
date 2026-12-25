"""Measure EGSS loss with default bias vs RetinaNet-style cls bias init (π=0.01) on one real batch."""
import math, sys
from pathlib import Path
import torch
REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig
from engine.deim.redhf import compute_egss_loss

CFG = str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_redhf.yml")
cfg = YAMLConfig(CFG, resume=None, train_dataloader={"total_batch_size": 1})
model = cfg.model.cuda().train()
crit = cfg.criterion
if hasattr(crit, "cuda"):
    crit = crit.cuda()
dl = cfg.train_dataloader
for samples, targets in dl:
    samples = samples.cuda(); targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
    # ---- default ----
    out = model(samples, targets=targets)
    ld = crit(out, targets)
    det = sum(v for k, v in ld.items() if k != "loss_egss" and torch.is_tensor(v))
    print(f"DEFAULT bias: loss_egss={float(ld['loss_egss']):.2f} det_total={float(det):.2f} ratio={float(ld['loss_egss'])/float(det):.1f}", flush=True)
    # ---- bias init π=0.01 on last cls conv (bias exists, default init 0) ----
    last = model.redhf.egss.cls_tower[-1]
    print("cls head last conv:", last, "has bias:", last.bias is not None, flush=True)
    pi = 0.01
    with torch.no_grad():
        last.bias.fill_(-math.log((1 - pi) / pi))
    out2 = model(samples, targets=targets)
    ld2 = crit(out2, targets)
    det2 = sum(v for k, v in ld2.items() if k != "loss_egss" and torch.is_tensor(v))
    print(f"BIAS_INIT pi=0.01: loss_egss={float(ld2['loss_egss']):.2f} det_total={float(det2):.2f} ratio={float(ld2['loss_egss'])/float(det2):.2f}", flush=True)
    # gradient share with bias init
    gs_e = torch.autograd.grad(ld2["loss_egss"], list(model.redhf.egss.parameters()) + list(model.redhf.csdf.parameters()), retain_graph=True, allow_unused=True)
    gd = torch.autograd.grad(det2, list(model.redhf.csdf.parameters()), retain_graph=True, allow_unused=True)
    ne = sum(float(g.float().pow(2).sum()) for g in gs_e if g is not None) ** 0.5
    nd = sum(float(g.float().pow(2).sum()) for g in gd if g is not None) ** 0.5
    print(f"BIAS_INIT: grad_norm(egss_loss -> egss+csdf)={ne:.4g}, grad_norm(det -> csdf)={nd:.4g}", flush=True)
    break
print("BIASFIX_DIAG_DONE")
