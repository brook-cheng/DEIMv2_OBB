"""Measure loss_density magnitude and gradient share on a real batch (168 GPU0)."""
import sys
from pathlib import Path
import torch

REPO = Path("/home/cx/cx_dir/projects/model_research/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

CFG = str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch2.yml")
cfg = YAMLConfig(CFG, resume=None, train_dataloader={"total_batch_size": 2})
model = cfg.model.cuda().train()
crit = cfg.criterion
if hasattr(crit, "cuda"): crit = crit.cuda()
dl = cfg.train_dataloader
for samples, targets in dl:
    samples = samples.cuda(); targets = [{k: v.cuda() for k, v in t.items()} for t in targets]
    out = model(samples, targets=targets)
    lt = out.pop("_loss_targets", targets)
    ld = crit(out, lt)
    den = ld["loss_density"]
    det = sum(v for k, v in ld.items() if k != "loss_density" and torch.is_tensor(v))
    print("loss_density(weighted) =", float(den), "| detection total =", float(det), "| share =", float(den) / float(det), flush=True)
    print("raw density_valid:", out["density_valid"].tolist(), flush=True)
    params = [p for p in model.resampler.density_net.parameters() if p.requires_grad]
    g_den = torch.autograd.grad(den, params, retain_graph=True, allow_unused=True)
    g_det = torch.autograd.grad(det, params, retain_graph=True, allow_unused=True)
    def norm(gs):
        ss = 0.0
        for g in gs:
            if g is not None:
                ss += float(g.float().pow(2).sum())
        return ss ** 0.5
    print("grad_norm density-loss -> DensityNet:", norm(g_den), "| detection-loss -> DensityNet:", norm(g_det), flush=True)
    # also density loss gradient wrt pred density (per element magnitude)
    gp = torch.autograd.grad(den, out["density_pred"], retain_graph=False, allow_unused=True)[0]
    print("density_pred grad: max_abs=%.4g mean_abs=%.4g" % (float(gp.abs().max()), float(gp.abs().mean())), flush=True)
    break
print("DIAG_DONE")
