"""Validate that the generated small32 config's dataloaders load correctly."""
import sys
from pathlib import Path
REPO = Path("/mnt/disk8t/cx_dir/projects/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig

cfg = YAMLConfig(str(REPO / "configs/custom_obb/dota15/sp_ft_rep3_small32.yml"), resume=None)
for name in ("train_dataloader", "val_dataloader"):
    dl = getattr(cfg, name)
    ds = dl.dataset
    print(f"{name}: n={len(ds)}")
    batch = next(iter(dl))
    # batch structure varies; print shapes of tensors
    def walk(o, prefix=""):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, prefix + k + ".")
        elif hasattr(o, "shape"):
            print(f"  {prefix}tensor shape={tuple(o.shape)} dtype={o.dtype}")
    walk(batch)
    break
print("dataloader OK")
