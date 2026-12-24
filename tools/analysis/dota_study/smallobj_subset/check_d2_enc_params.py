from pathlib import Path
import sys
import torch
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

for name, cfg_name in [
    ("baseline_sfz", "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml"),
    ("d2_tinyformer", "configs/custom_obb/dota15/s_fz_rep3_cls6_168_d2_tinyformer.yml"),
]:
    cfg = YAMLConfig(str(REPO / cfg_name), resume=None)
    m = cfg.model
    enc = m.encoder
    print(name, "total=%.3fM trainable=%.3fM encoder=%.3fM decoder=%.3fM" % (
        sum(p.numel() for p in m.parameters()) / 1e6,
        sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6,
        sum(p.numel() for p in enc.parameters()) / 1e6,
        sum(p.numel() for p in m.decoder.parameters()) / 1e6,
    ))
    if name == "d2_tinyformer":
        names = [n for n, _ in enc.named_parameters() if "input_proj" in n]
        print("  input_proj param names:", names[:12])
        # quick gradient check on small synthetic features (CPU, tiny spatial) for input_proj conv
        enc.train()
        feats = [torch.randn(1, 64, 16, 16), torch.randn(1, 192, 8, 8),
                 torch.randn(1, 192, 4, 4), torch.randn(1, 192, 2, 2)]
        # use eval_spatial_size=1024 attr; build pos_embed3 for 32x32 is stored; training path builds dynamically from h,w
        outs = enc(feats)
        sum(o.square().mean() for o in outs).backward()
        for n in names:
            p = dict(enc.named_parameters())[n]
            print("   grad", n, "None" if p.grad is None else float(p.grad.abs().max()))
