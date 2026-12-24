from pathlib import Path
import sys
import torch
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

cfg = YAMLConfig(str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d1_sch2.yml"), resume=None)
post = cfg.postprocessor  # non-deploy mode (as used by training validation)
print("deploy_mode:", post.deploy_mode, "aug_size:", post.aug_size)
torch.manual_seed(0)
out = {"pred_logits": torch.randn(2, 300, 16), "pred_boxes": torch.rand(2, 300, 5) * 0.9 + 0.05}
orig = torch.tensor([[1024, 1024], [1024, 1024]])
res = post(out, orig)
print("non-deploy result:", type(res).__name__, len(res), sorted(res[0].keys()))
print("boxes shape:", tuple(res[0]["boxes"].shape), "finite:", bool(torch.isfinite(res[0]["boxes"]).all()))
# also non-square orig to exercise affine path
orig2 = torch.tensor([[800, 600], [800, 600]])
res2 = post(out, orig2)
print("non-square orig result boxes range:", float(res2[0]["boxes"][..., :4].min()), float(res2[0]["boxes"][..., :4].max()))
print("POST_CPU_OK")
