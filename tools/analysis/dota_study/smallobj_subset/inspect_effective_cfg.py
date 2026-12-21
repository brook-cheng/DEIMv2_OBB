"""Inspect effective merged config values for comment cleanup (read-only)."""
import sys
from pathlib import Path
REPO = Path("/mnt/d/cx/thired/deimv2_daod")
sys.path.insert(0, str(REPO))
from engine.core import YAMLConfig
cfg = YAMLConfig(str(REPO / "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml"), resume=None)
y = cfg.yaml_cfg
tr = y["train_dataloader"]["dataset"]["transforms"]
print("transforms keys:", list(tr.keys()))
print("mosaic_prob:", tr.get("mosaic_prob"))
print("num ops:", len(tr.get("ops", [])))
print("op types:", [o.get("type") for o in tr.get("ops", [])])
print("policy:", tr.get("policy"))
print("collate:", {k: y["train_dataloader"]["collate_fn"].get(k) for k in ("mixup_epochs","copyblend_epochs","stop_epoch","base_size_repeat","base_size")})
print("epoches:", y["epoches"], "warmup_iter:", y["warmup_iter"], "flat_epoch:", y["flat_epoch"], "no_aug_epoch:", y["no_aug_epoch"])
print("bs:", y["train_dataloader"]["total_batch_size"], "val_bs:", y["val_dataloader"]["total_batch_size"])
print("hidden:", y["DINOv3STAsResAtten"]["hidden_dim"], y["HybridEncoder"]["hidden_dim"], y["DEIMTransformer"]["hidden_dim"])
print("dd:", y["HybridEncoder"]["dim_feedforward"], y["DEIMTransformer"]["dim_feedforward"])
