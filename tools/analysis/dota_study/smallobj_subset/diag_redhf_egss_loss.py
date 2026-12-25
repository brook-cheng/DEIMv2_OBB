"""Diagnose ReDHF EGSS loss magnitude/components/gradient share on a real batch (bs=1)."""
import sys
from pathlib import Path
import torch
REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig
from engine.deim.redhf import compute_egss_loss

CFG = str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_redhf.yml")
CFG = str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_redhf.yml")
cfg = YAMLConfig(CFG, resume=None, train_dataloader={"total_batch_size": 1})
model = cfg.model.cuda().train()
crit = cfg.criterion
if hasattr(crit, "cuda"):
    crit = crit.cuda()
dl = cfg.train_dataloader
for samples, targets in dl:
    samples = samples.cuda(); targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
    out = model(samples, targets=targets)
    loss_targets = out.pop("_loss_targets", targets)
    ld = crit(out, loss_targets)
    logits = out["egss_cls"].detach().float()
    reg = out["egss_reg"].detach().float()
    eg = compute_egss_loss(logits, reg, loss_targets, img_size=1024, num_classes=16, stride=8,
                           r_min=0.0, r_max=8.0, cls_weight=1.0, reg_weight=0.10, cls_alpha=0.25, cls_gamma=2.0)
    pos = int(eg["positive_mask"].sum())
    print("n_positive_cells:", pos, "positive_per_image:", pos / logits.shape[0], flush=True)
    print("loss_egss (criterion, weight=1):", float(ld["loss_egss"]), flush=True)
    print("  loss_egss_cls:", float(eg["loss_egss_cls"]), " loss_egss_reg:", float(eg["loss_egss_reg"]), flush=True)
    print("  cls logits stats: mean=%.4f std=%.4f min=%.3f max=%.3f" % (logits.mean(), logits.std(), logits.min(), logits.max()), flush=True)
    det = sum(v for k, v in ld.items() if k != "loss_egss" and torch.is_tensor(v))
    print("detection loss total (all aux/dn included):", float(det), flush=True)
    print("loss_egss / det ratio:", float(ld["loss_egss"]) / float(det), flush=True)

    # gradient share for key modules
    egss_params = list(model.redhf.egss.parameters())
    csdf_params = list(model.redhf.csdf.parameters())
    def grad_norm(loss, params, retain=True):
        gs = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
        return sum(float(g.float().pow(2).sum()) for g in gs if g is not None) ** 0.5
    for name, params in (("egss", egss_params), ("csdf", csdf_params)):
        g_e = grad_norm(ld["loss_egss"], params, True)
        g_d = grad_norm(det, params, True)
        print(f"grad_norm -> {name}: from EGSS loss={g_e:.4g}, from detection loss={g_d:.4g}, ratio={g_e/max(g_d,1e-12):.3g}", flush=True)
    break
print("DIAG_REDHF_DONE")
