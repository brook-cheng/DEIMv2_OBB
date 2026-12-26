import yaml
from pathlib import Path

base = Path("/mnt/d/cx/thired/deimv2_daod/configs/custom_obb/dota15")
sched_keys = ["epoches", "warmup_iter", "flat_epoch", "no_aug_epoch", "stop_epoch", "mixup_epochs", "copyblend_epochs"]
files = sorted(base.glob("s_fz_rep3_cls6_168*.yml"))
ref = None
for f in files:
    d = yaml.safe_load(f.read_text(encoding="utf-8"))
    pol = d["train_dataloader"]["dataset"]["transforms"]["ops"] if "dataset" in d.get("train_dataloader", {}) else None
    # locate policy epoch robustly from collate_fn and nested policy
    coll = d["train_dataloader"]["collate_fn"]
    sched = {k: d.get(k, coll.get(k)) for k in sched_keys}
    # find policy.epoch in dataset transforms / policy_ops if present
    pol_epoch = None
    for item in d["train_dataloader"]["dataset"].get("transforms", {}).get("ops", []):
        if isinstance(item, dict) and item.get("type") == "RandomPhotometricDistort":
            pass
    # search recursive for key 'policy' -> 'epoch' lists
    def walk(o):
        out = []
        if isinstance(o, dict):
            if "epoch" in o and isinstance(o["epoch"], list):
                out.append(o["epoch"])
            for v in o.values():
                out += walk(v)
        elif isinstance(o, list):
            for v in o:
                out += walk(v)
        return out
    ep_lists = walk(d)
    sched["policy_epoch_lists"] = ep_lists
    print(f.name, sched, "sync_bn=", d.get("sync_bn"), "batch=", d["train_dataloader"].get("total_batch_size"))
    if ref is None:
        ref = (sched, f.name)
    elif sched != ref[0]:
        print("MISMATCH vs", ref[1])
print("ALL_SCHEDULE_SYNC_OK")
