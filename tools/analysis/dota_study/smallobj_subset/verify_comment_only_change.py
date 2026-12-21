"""Verify that only comments changed in the s_fz config (values identical to HEAD)."""
import subprocess
import difflib
from pathlib import Path

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
rel = "configs/custom_obb/dota15/s_fz_rep3_cls6_168.yml"
old = subprocess.run(["git", "-C", str(REPO), "show", f"HEAD:{rel}"],
                     capture_output=True, text=True).stdout.splitlines()
new = (REPO / rel).read_text(encoding="utf-8").splitlines()


def strip_comments(lines):
    out = []
    for ln in lines:
        if ln.lstrip().startswith("#"):
            continue
        out.append(ln.split("#", 1)[0].rstrip())
    return [x for x in out if x.strip()]


a, b = strip_comments(old), strip_comments(new)
d = list(difflib.unified_diff(a, b, lineterm=""))
print("non-comment diff lines:", len(d))
for l in d[:40]:
    print(l)

# also check YAML parses and show a few key values
import yaml
with open(REPO / rel, encoding="utf-8") as f:
    y = yaml.safe_load(f)
print("parsed keys:", len(y))
print("bs:", y["train_dataloader"]["total_batch_size"],
      "epoches:", y["epoches"], "warmup_iter:", y["warmup_iter"],
      "stop_epoch:", y["train_dataloader"]["collate_fn"]["stop_epoch"])
print("hidden_dim:", y["DINOv3STAsResAtten"]["hidden_dim"],
      y["HybridEncoder"]["hidden_dim"], y["DEIMTransformer"]["hidden_dim"])
