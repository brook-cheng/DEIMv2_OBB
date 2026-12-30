#!/usr/bin/env python3
"""D1_sch1 ResizerNet probe: input/output local high-frequency and contrast
signature on all val patches (ResizerNet only, frozen weights, GPU inference).

Also saves deterministic visual crops: first sorted patch containing a GT in
<8, [8,12), [16,24) bins (one each), showing input / resizer output / abs diff.
"""
from __future__ import annotations
import argparse, json, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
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

IMG_DIR = Path("/mnt/d/cx/thired/out/yolo_teacher/dataset/small_cls6_16cls/val/images")
GT_DIR = Path("/mnt/d/cx/thired/small_cls6_handoff/labels/val_1024/labelTxt")
OUT = REPO / "out/dota_study/90ep_chain"
LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def to_rgb(x):
    # x [3,H,W] normalized tensor -> uint8 RGB HWC
    a = x.detach().float().cpu().numpy().transpose(1, 2, 0)
    a = a * STD + MEAN
    return np.clip(a * 255.0, 0, 255).astype(np.uint8)


def lap_energy(gray, ks=3):
    k = torch.tensor([[0., 1., 0.], [1., -4., 1.], [0., 1., 0.]], dtype=torch.float32,
                     device=gray.device).view(1, 1, 3, 3)
    if gray.ndim == 2:
        g = gray[None, None]
    elif gray.ndim == 3:
        g = gray.unsqueeze(1)
    else:
        g = gray
    return F.conv2d(g, k, padding=1).pow(2)


def make_masks(quads, short_px, shape=(1024, 1024)):
    """quads [G,4,2] px; returns small(<16) dilated mask, all-GT dilated mask."""
    ms = np.zeros(shape, np.uint8)
    ma = np.zeros(shape, np.uint8)
    for q, s in zip(quads, short_px):
        pts = np.round(np.asarray(q, np.float32)).astype(np.int32)
        cv2.fillPoly(ma, [pts], 1)
        if float(s) < 16.0:
            cv2.fillPoly(ms, [pts], 1)
    ker = np.ones((5, 5), np.uint8)
    ms = cv2.dilate(ms, ker)
    ma = cv2.dilate(ma, ker)
    return ms.astype(bool), ma.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="d1_sch1")
    ap.add_argument("--ckpt", default="last")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--workers", type=int, default=4)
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
    nP = len(stems) if not args.limit else min(len(stems), args.limit)
    stems = stems[:nP]
    g_short = np.asarray(base["g_short_px"], np.float32)
    g_bin6 = np.asarray(base["g_bin6"], np.int16)
    g_quads = np.asarray(base["g_quads_px"], np.float32)
    files = []
    for s in stems:
        p = IMG_DIR / f"{s}.png"
        if not p.exists():
            p = sorted(IMG_DIR.glob(s + ".*"))[0]
        files.append(p)
    rows = {k: [] for k in ("patch", "n_small_gt", "n_gt", "rel_resid", "mean_abs_resid",
                            "hf_small_in", "hf_small_out", "ratio_small",
                            "hf_bg_in", "hf_bg_out", "ratio_bg",
                            "contrast_in", "contrast_out", "contrast_ratio",
                            "resid_small", "resid_bg")}
    vis_picked = {}
    t0 = time.perf_counter()
    with torch.inference_mode():
        for b0 in range(0, nP, args.batch_size):
            bfiles = files[b0:b0 + args.batch_size]
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                res = list(ex.map(lambda p: cm.preprocess_path(p, sm.size_hw), bfiles))
            x = torch.stack([r[0] for r in res]).to(sm.device)
            x_out = rs(x)
            B = len(bfiles)
            for i in range(B):
                gp = b0 + i
                lo, hi = int(offsets[gp]), int(offsets[gp + 1])
                if hi <= lo:
                    continue
                quads = g_quads[lo:hi]
                sh = g_short[lo:hi]
                bins = g_bin6[lo:hi]
                ms_np, ma_np = make_masks(quads, sh)
                ms = torch.tensor(ms_np, device=sm.device)
                bg = torch.tensor(~ma_np, device=sm.device)
                xi, xo = x[i], x_out[i]
                resid = xo - xi
                rms = lambda t: t.pow(2).mean().sqrt().item()
                gi = (xi * torch.tensor([0.299, 0.587, 0.114], device=sm.device).view(3, 1, 1)).sum(0)
                go = (xo * torch.tensor([0.299, 0.587, 0.114], device=sm.device).view(3, 1, 1)).sum(0)
                li = lap_energy(gi)
                lo_ = lap_energy(go)
                eps = 1e-12
                row = {
                    "patch": stems[gp], "n_small_gt": int((sh < 16).sum()), "n_gt": int(hi - lo),
                    "rel_resid": rms(resid) / (rms(xi) + eps),
                    "mean_abs_resid": float(resid.abs().mean().item()),
                    "resid_small": float(resid[:, ms].abs().mean().item()) if ms.any() else float("nan"),
                    "resid_bg": float(resid[:, bg].abs().mean().item()) if bg.any() else float("nan"),
                }
                if ms.any() and bg.any():
                    v_si = float(li[0, 0][ms].mean().item()); v_so = float(lo_[0, 0][ms].mean().item())
                    v_bi = float(li[0, 0][bg].mean().item()); v_bo = float(lo_[0, 0][bg].mean().item())
                    row.update({
                        "hf_small_in": v_si, "hf_small_out": v_so,
                        "ratio_small": v_so / (v_si + eps),
                        "hf_bg_in": v_bi, "hf_bg_out": v_bo,
                        "ratio_bg": v_bo / (v_bi + eps),
                        "contrast_in": v_si / (v_bi + eps),
                        "contrast_out": v_so / (v_bo + eps),
                        "contrast_ratio": (v_so / (v_bo + eps)) / (v_si / (v_bi + eps) + eps),
                    })
                else:
                    for k in ("hf_small_in", "hf_small_out", "ratio_small", "hf_bg_in",
                              "hf_bg_out", "ratio_bg", "contrast_in", "contrast_out", "contrast_ratio"):
                        row[k] = float("nan")
                for k in rows:
                    rows[k].append(row[k])
                # visual picks: first sorted patch with any GT in target bins
                for target, name in ((0, "bin0"), (1, "bin1"), (3, "bin3")):
                    if name in vis_picked:
                        continue
                    idx = np.nonzero(bins == target)[0]
                    if len(idx) == 0:
                        continue
                    vis_picked[name] = {
                        "patch": stems[gp], "stem": stems[gp], "gp": gp,
                        "gt_idx": int(idx[0]), "quad": quads[idx[0]].tolist(),
                        "short": float(sh[idx[0]]),
                        "x_in": xi.detach().cpu().clone(),
                        "x_out": xo.detach().cpu().clone(),
                    }
                if (b0 // args.batch_size + 1) % 50 == 0:
                    print(f"[d1sch1] {b0 + B}/{nP} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    elapsed = time.perf_counter() - t0
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    arrs = {"patch": np.asarray(rows["patch"], dtype="<U64")}
    for k, v in rows.items():
        if k == "patch":
            continue
        arrs[k] = np.asarray(v, np.float32)
    np.savez_compressed(out_dir / "d1_sch1_hf.npz", **arrs)
    def agg(k):
        a = np.asarray(rows[k], np.float64)
        a = a[np.isfinite(a)]
        if not len(a):
            return None
        return {"n": int(len(a)), "mean": float(a.mean()), "median": float(np.median(a)),
                "p25": float(np.percentile(a, 25)), "p75": float(np.percentile(a, 75))}
    summary = {
        "model": args.model, "ckpt": args.ckpt, "n_patches": nP, "elapsed_s": elapsed,
        "note": "ResizerNet only; x_out=resampler(x_in); small=GT short<16 dilated 5x5; bg=outside all GT dilated 5x5; Laplacian 3x3 energy in normalized grayscale input space",
        "stats": {k: agg(k) for k in rows if k not in ("patch", "n_small_gt", "n_gt")},
        "n_patches_with_small_gt": int(sum(1 for v in rows["n_small_gt"] if v > 0)),
    }
    (out_dir / "d1_sch1_hf.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    # visual crops (3 rows x 3 cols)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        for name, pick in vis_picked.items():
            xin = pick["x_in"]; xout = pick["x_out"]
            q = np.asarray(pick["quad"], np.float32)
            cx, cy = q.mean(0)
            half = 48.0
            x0 = int(max(0, min(1024 - 2 * half, cx - half)))
            y0 = int(max(0, min(1024 - 2 * half, cy - half)))
            x1, y1 = int(x0 + 2 * half), int(y0 + 2 * half)
            ri = to_rgb(xin)[y0:y1, x0:x1]
            ro = to_rgb(xout)[y0:y1, x0:x1]
            resid = (xin - xout).abs().mean(0).numpy()[y0:y1, x0:x1]
            fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
            for ax, img, title in ((axes[0], ri, "input crop"),
                                   (axes[1], ro, "ResizerNet output crop")):
                ax.imshow(img)
                # GT contour in original crop coordinates
                qq = np.round(q - np.array([x0, y0])).astype(np.int32)
                ax.add_patch(plt.Polygon(qq, fill=False, edgecolor="red", linewidth=1.2))
                ax.set_title(title); ax.axis("off")
            im = axes[2].imshow(resid, cmap="inferno", vmin=0, vmax=max(1e-6, float(np.percentile(resid, 99))))
            axes[2].set_title("|input - output| mean channel"); axes[2].axis("off")
            plt.colorbar(im, ax=axes[2], fraction=0.046, pad=0.04)
            fig.suptitle(f"{pick['patch']}  GT short={pick['short']:.2f}px  bin={LABELS[[int(b) for b in [0,1,3]][['bin0','bin1','bin3'].index(name)]]}", fontsize=11)
            fig.tight_layout()
            fig.savefig(out_dir / f"vis_d1_sch1_{name}.png", dpi=160)
            plt.close(fig)
        summary["visual_picks"] = {k: {"patch": v["patch"], "short": v["short"]} for k, v in vis_picked.items()}
        (out_dir / "d1_sch1_hf.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    except Exception as e:
        print("VIS_WARN", repr(e), flush=True)
    print("D1SCH1_HF_DONE", json.dumps({k: summary["stats"][k] for k in ("ratio_small", "ratio_bg", "rel_resid", "contrast_ratio")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
