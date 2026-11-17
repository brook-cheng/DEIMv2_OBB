"""Target bin occupancy for L0 component data (E3.3)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, "/mnt/d/cx/thired/deimv2_daod")
from engine.deim.dfine_utils import weighting_function  # noqa: E402

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/fdr_components")
OUT = ROOT / "summary_fdr_target_bins.json"


def match_gt(ref, gt):
    t1 = (gt[:, 4] + np.pi / 2) % np.pi
    e0 = np.abs(((gt[:, 4] - ref[:, 4] + np.pi / 2) % np.pi) - np.pi / 2)
    e1 = np.abs(((t1 - ref[:, 4] + np.pi / 2) % np.pi) - np.pi / 2)
    sw = e1 < e0
    out = gt.copy()
    out[sw, 2] = gt[sw, 3]; out[sw, 3] = gt[sw, 2]; out[sw, 4] = t1[sw]
    return out


def target_distance(ref, gt, S=4.0):
    wf = gt[:, 2] / ref[:, 2] - 1; hf = gt[:, 3] / ref[:, 3] - 1
    dx = gt[:, 0] - ref[:, 0]; dy = gt[:, 1] - ref[:, 1]
    d0 = S / 2 * (wf - 2 * dx / ref[:, 2]); d2 = S / 2 * (wf + 2 * dx / ref[:, 2])
    d1 = S / 2 * (hf - 2 * dy / ref[:, 3]); d3 = S / 2 * (hf + 2 * dy / ref[:, 3])
    dth = S * (((gt[:, 4] - ref[:, 4] + np.pi / 2) % np.pi) - np.pi / 2)
    return np.stack([d0, d1, d2, d3, dth], 1)


def analyze(tag, pattern):
    zs = [np.load(ROOT / f"{pattern.format(i=i)}", allow_pickle=True) for i in (0, 1)]
    ref = np.concatenate([z["pre_box"] for z in zs], 0)
    gt = np.concatenate([z["gt_box"] for z in zs], 0)
    short = np.concatenate([z["short"] for z in zs], 0)
    ip = np.concatenate([z["ip"] for z in zs], 0)
    gt = match_gt(ref, gt)
    tgt = target_distance(ref, gt)
    project = weighting_function(32, torch.tensor([0.5]), torch.tensor([4.0])).detach().numpy()
    pre = ip >= 0.5
    res = {"rows": int(len(ref)), "pre": int(pre.sum()), "groups": {}}
    for name, m in [("<16", (short < 16) & pre), ("16-32", (short >= 16) & (short < 32) & pre),
                    (">=32", (short >= 32) & pre)]:
        d = tgt[m]
        counts = []
        for k in range(5):
            bins = np.clip(np.searchsorted(project, d[:, k], side="right") - 1, 0, 31)
            c = np.bincount(bins, minlength=33)
            counts.append((c.astype(float) / max(c.sum(), 1)).tolist())
        res["groups"][name] = {
            "n": int(m.sum()),
            "bin_prob": counts,
            "endpoint_low": [float(np.mean(np.searchsorted(project, d[:, k], side="right") - 1 <= 0)) for k in range(5)],
            "endpoint_high": [float(np.mean(np.searchsorted(project, d[:, k], side="right") - 1 >= 31)) for k in range(5)],
            "d_median": np.median(d, axis=0).round(4).tolist(),
            "d_p10": np.percentile(d, 10, axis=0).round(4).tolist(),
            "d_p90": np.percentile(d, 90, axis=0).round(4).tolist(),
        }
        print(tag, name, "n", m.sum(), "endpoint_low", np.round(res["groups"][name]["endpoint_low"], 3),
              "endpoint_high", np.round(res["groups"][name]["endpoint_high"], 3))
    return res


def main():
    out = {"val": analyze("val", "fdr_comp_val_shard{i}.npz"),
           "train": analyze("train", "fdr_comp_train_shard{i}.npz")}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
