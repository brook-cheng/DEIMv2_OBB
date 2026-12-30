#!/usr/bin/env python3
"""D1_sch2 ResamplerNet density probe on a deterministic orig_id sample
(first sorted patch per original DOTA image, ~377 patches).

Measures rank correlation between predicted density d (256x256) and the warped
GT target density built by the same frozen density_target_from_boxes, plus
density concentration and local zoom, and renders one representative patch.
No training; ResamplerNet only (frozen weights).
"""
from __future__ import annotations
import argparse, json, math, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
HERE = Path(__file__).resolve().parent
EVAL_DIR = REPO / "out/dota_study/q_supplement/eval168_stage"
for p in (str(REPO), str(HERE), str(EVAL_DIR), str(REPO / "tools/analysis/dota_study/smallobj_infer")):
    if p not in sys.path:
        sys.path.insert(0, p)
import common as cm  # noqa: E402
from shadow_forward import ShadowModel  # noqa: E402
from geometry import corners_ccw  # noqa: E402

IMG_DIR = Path("/mnt/d/cx/thired/out/yolo_teacher/dataset/small_cls6_16cls/val/images")
GT_DIR = Path("/mnt/d/cx/thired/small_cls6_handoff/labels/val_1024/labelTxt")
OUT = REPO / "out/dota_study/90ep_chain"
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_rgb(x):
    a = x.detach().float().cpu().numpy().transpose(1, 2, 0)
    return np.clip((a * STD + MEAN) * 255.0, 0, 255).astype(np.uint8)


def rank(t):
    order = torch.argsort(t)
    r = torch.empty_like(order, dtype=torch.float32)
    r[order] = torch.arange(t.numel(), device=t.device, dtype=torch.float32)
    return r


def pearson(a, b):
    a = a - a.mean(); b = b - b.mean()
    return float((a * b).sum() / (a.norm() * b.norm() + 1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="d1_sch2")
    ap.add_argument("--ckpt", default="last")
    ap.add_argument("--out", default=str(OUT / "probes"))
    args = ap.parse_args()
    cm.REPO = REPO
    cm.CLASSES_FILE = REPO / "configs/custom_obb/dota15/classes.txt"
    cm.VAL_IMG_DIR = IMG_DIR
    cm.VAL_PATCH_GT = GT_DIR
    reg = json.loads((HERE / "registry_90ep.json").read_text(encoding="utf-8"))
    item = reg["models"][args.model]
    w = item["weights"]
    ckpt_path = w[args.ckpt] if isinstance(w, dict) else w
    sm = ShadowModel(item["config"], ckpt_path, device="cuda:0")
    rs = sm.model.resampler
    base = np.load(OUT / "gt_base.npz")
    stems = [str(x) for x in base["patches"]]
    offsets = base["gt_offsets"]
    g_bin6 = np.asarray(base["g_bin6"], np.int16)
    g_box_norm = np.asarray(base["g_box_norm"], np.float32)
    # sample = first sorted patch per orig_id + first bin0 patch
    seen = set(); sample = []
    for p, s in enumerate(stems):
        oid = s.split("__")[0]
        if oid not in seen:
            seen.add(oid); sample.append(p)
    first_bin0 = None
    for p in range(len(stems)):
        lo, hi = int(offsets[p]), int(offsets[p + 1])
        if (g_bin6[lo:hi] == 0).any():
            first_bin0 = p; break
    if first_bin0 is not None and first_bin0 not in sample:
        sample.append(first_bin0)
    print("sample patches", len(sample), "first_bin0", first_bin0, flush=True)
    rows = {k: [] for k in ("patch", "n_gt", "spearman", "top5_overlap", "center_ratio_mean",
                            "center_ratio_bin0_mean", "density_entropy_norm",
                            "peak_uniform_ratio", "mean_zoom", "frac_zoom_gt1", "warp_gain_mean")}
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    vis_done = False
    with torch.inference_mode():
        for k, gp in enumerate(sample):
            stem = stems[gp]
            p = IMG_DIR / f"{stem}.png"
            if not p.exists():
                p = sorted(IMG_DIR.glob(stem + ".*"))[0]
            r = cm.preprocess_path(p, sm.size_hw)
            x = r[0].unsqueeze(0).to(sm.device)
            df = rs(x)
            grid = df["grid"].float()
            dens = df["density"].float()
            lo, hi = int(offsets[gp]), int(offsets[gp + 1])
            if hi <= lo:
                continue
            gt_norm = torch.tensor(g_box_norm[lo:hi], dtype=torch.float32, device=sm.device)
            wbox = rs.boxes_to_warped(gt_norm, grid[0])
            dt = rs.density_target_from_boxes(wbox)  # [1,Dh,Dw]
            d = dens[0, 0]
            da = d.flatten(); ta = dt[0].flatten()
            sp = pearson(rank(da), rank(ta))
            q5 = max(1, int(0.05 * da.numel()))
            top_d = torch.topk(da, q5).indices
            top_t = torch.topk(ta, q5).indices
            overlap = len(set(top_d.tolist()) & set(top_t.tolist())) / q5
            # density at warped GT centers (normalized N_mod -> density grid cell)
            dh, dw = rs.density_size
            cx = (wbox[:, 0] * dw - 0.5).long().clamp(0, dw - 1)
            cy = (wbox[:, 1] * dh - 0.5).long().clamp(0, dh - 1)
            vals = d[cy, cx]
            ratio = vals / (d.mean() + 1e-12)
            bins_p = g_bin6[lo:hi]
            b0ratio = float(ratio[bins_p == 0].mean()) if (bins_p == 0).any() else float("nan")
            # grid Jacobian/zoom (same formula as shadow)
            H, W = grid.shape[-2:]
            sx = (grid[0, 0] + 1.0) * 0.5 * W; sy = (grid[0, 1] + 1.0) * 0.5 * H
            gx_x = (sx[:, 2:] - sx[:, :-2]) * 0.5; gx_y = (sy[:, 2:] - sy[:, :-2]) * 0.5
            gy_x = (sx[2:, :] - sx[:-2, :]) * 0.5; gy_y = (sy[2:, :] - sy[:-2, :]) * 0.5
            detj = gx_x[1:-1, :] * gy_y[:, 1:-1] - gx_y[1:-1, :] * gy_x[:, 1:-1]
            zoom = 1.0 / detj.clamp(min=0.05, max=20.0)
            p_ = dens.flatten(2).clamp_min(1e-12)
            D = p_.shape[-1]
            ent = float((-(p_ * p_.log()).sum(-1) / math.log(D)).mean().item())
            peak = float((p_.amax(-1) * D).mean().item())
            rows["patch"].append(stem); rows["n_gt"].append(int(hi - lo))
            rows["spearman"].append(sp)
            rows["top5_overlap"].append(float(overlap))
            rows["center_ratio_mean"].append(float(ratio.mean().item()))
            rows["center_ratio_bin0_mean"].append(float(b0ratio))
            rows["density_entropy_norm"].append(ent)
            rows["peak_uniform_ratio"].append(peak)
            rows["mean_zoom"].append(float(zoom.mean().item()))
            rows["frac_zoom_gt1"].append(float((zoom > 1.01).float().mean().item()))
            rows["warp_gain_mean"].append(float((wbox[:, 2] * wbox[:, 3] /
                                                 (gt_norm[:, 2] * gt_norm[:, 3] + 1e-12)).mean().item()))
            if (not vis_done) and (first_bin0 is not None) and gp == first_bin0:
                # render representative patch
                try:
                    import matplotlib
                    matplotlib.use("Agg")
                    import matplotlib.pyplot as plt
                    xw = df["x"][0].float()
                    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
                    axes[0].imshow(to_rgb(xw))
                    qw = corners_ccw(wbox * 1024.0)  # [N,4,2] CCW px in warped space
                    qw = qw.cpu().numpy()
                    for q in qw:
                        axes[0].add_patch(plt.Polygon(q, fill=False, edgecolor="lime", linewidth=0.8))
                    axes[0].set_title("warped input + warped GT"); axes[0].axis("off")
                    im = axes[1].imshow(dens[0, 0].cpu(), cmap="viridis"); axes[1].set_title("predicted density d (256)")
                    axes[1].axis("off"); plt.colorbar(im, ax=axes[1], fraction=0.046, pad=0.04)
                    im = axes[2].imshow(dt[0].cpu(), cmap="viridis"); axes[2].set_title("warped-GT target density d_t")
                    axes[2].axis("off"); plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
                    im = axes[3].imshow(zoom.cpu(), cmap="magma", vmin=0.95, vmax=max(1.1, float(torch.quantile(zoom, 0.99))))
                    axes[3].set_title("local zoom 1/|detJ|"); axes[3].axis("off")
                    plt.colorbar(im, ax=axes[3], fraction=0.046, pad=0.04)
                    fig.suptitle(f"{stem}  spearman={sp:.3f}  top5%-overlap={overlap:.3f}  meanGT-center-ratio={ratio.mean().item():.3f}  bins={np.bincount(g_bin6[lo:hi], minlength=6).tolist()}", fontsize=10)
                    fig.tight_layout()
                    fig.savefig(out_dir / "vis_d1_sch2_density.png", dpi=160)
                    plt.close(fig)
                    vis_done = True
                except Exception as e:
                    print("VIS_WARN", repr(e), flush=True)
            if (k + 1) % 50 == 0:
                print(f"[sch2density] {k+1}/{len(sample)} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    arrs = {"patch": np.asarray(rows["patch"], dtype="<U64")}
    for k, v in rows.items():
        if k != "patch":
            arrs[k] = np.asarray(v, np.float32)
    np.savez_compressed(out_dir / "d1_sch2_density.npz", **arrs)
    def agg(k):
        a = np.asarray(rows[k], np.float64); a = a[np.isfinite(a)]
        return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
                "p25": float(np.percentile(a, 25)), "p75": float(np.percentile(a, 75))}
    summary = {
        "model": args.model, "ckpt": args.ckpt, "n_patches": len(rows["patch"]),
        "sample": "first sorted patch per orig_id + first bin0 patch",
        "elapsed_s": time.perf_counter() - t0,
        "stats": {k: agg(k) for k in rows if k != "patch"},
        "visual_written": vis_done,
    }
    (out_dir / "d1_sch2_density.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print("SCH2_DENSITY_DONE", json.dumps(summary["stats"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
