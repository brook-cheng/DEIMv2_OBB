#!/usr/bin/env python3
"""D5 (DPGS) rescue/harmed probe: run the no-quota path (r=0, flag disabled)
with frozen weights and compare its E-stage coverage and selection with the
official r=0.25 trajectories already collected in shards/d5_dpgs/last.

This adds the counterfactual E boxes (not stored in collector shards) needed
for GT-level rescued/harmed cross-tables.  GPU forward only; no training.
"""
from __future__ import annotations
import argparse, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import torch

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
HERE = Path(__file__).resolve().parent
EVAL_DIR = REPO / "out/dota_study/q_supplement/eval168_stage"
for p in (str(REPO), str(HERE), str(EVAL_DIR), str(REPO / "tools/analysis/dota_study/smallobj_infer")):
    if p not in sys.path:
        sys.path.insert(0, p)
import common as cm  # noqa: E402
from geometry import corners_ccw, quad_iou_matrix  # noqa: E402
from shadow_forward import ShadowModel  # noqa: E402
from counterfactual_eval import apply_cf  # noqa: E402

IMG_DIR = Path("/mnt/d/cx/thired/out/yolo_teacher/dataset/small_cls6_16cls/val/images")
GT_DIR = Path("/mnt/d/cx/thired/small_cls6_handoff/labels/val_1024/labelTxt")
OUT = REPO / "out/dota_study/90ep_chain"
LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]


def points_in_quads(quads, pts):
    G, L = quads.shape[0], pts.shape[0]
    out = torch.ones((G, L), device=quads.device, dtype=torch.bool)
    for k in range(4):
        p1, p2 = quads[:, k], quads[:, (k + 1) % 4]
        cross = ((p2[:, 0:1] - p1[:, 0:1]) * (pts[None, :, 1] - p1[:, 1:2])
                 - (p2[:, 1:2] - p1[:, 1:2]) * (pts[None, :, 0] - p1[:, 0:1]))
        out &= cross >= -1e-6
    return out


def selected_centers_px(tr, b):
    sel = tr["selection"]
    ind = sel["sel_ind"][b]
    lev = sel["sel_level"][b]
    dev = ind.device
    Q = ind.shape[0]
    px = torch.zeros((Q, 2), device=dev, dtype=torch.float32)
    for li, (Hl, Wl) in enumerate(tr["spatial_shapes"]):
        m = lev == li
        if not m.any():
            continue
        idx = ind[m]
        qx = ((idx % Wl).float() + 0.5) / Wl
        qy = ((idx // Wl).float() + 0.5) / Hl
        qi = torch.nonzero(m, as_tuple=False).squeeze(-1)
        px[qi, 0] = qx * 1024.0
        px[qi, 1] = qy * 1024.0
    return px


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="d5_dpgs")
    ap.add_argument("--ckpt", default="last")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch-size", type=int, default=4)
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
    info = apply_cf(sm, "d5_ratio", 0.0)  # explicit no-quota path
    print("CF", info, flush=True)

    base = np.load(os.environ.get("CHAIN_GT_BASE", str(OUT / "gt_base.npz")))
    stems = [str(x) for x in base["patches"]]
    offsets = base["gt_offsets"]
    nP = len(stems)
    if args.limit:
        stems = stems[: args.limit]
        nP = len(stems)
    files = []
    for s in stems:
        p = IMG_DIR / f"{s}.png"
        if not p.exists():
            cand = sorted(IMG_DIR.glob(s + ".*"))
            if not cand:
                raise FileNotFoundError(s)
            p = cand[0]
        files.append(p)
    Gtot = int(offsets[nP])
    g_bin6 = np.asarray(base["g_bin6"][:Gtot], dtype=np.int16)
    g_quads = torch.tensor(base["g_quads_px"][:Gtot], dtype=torch.float32)
    g_quads_all = g_quads.to(sm.device)

    # official trajectory arrays, aligned by global id/patch
    off_iou_E = np.full(Gtot, np.nan, dtype=np.float32)
    off_final = np.full(Gtot, -1, dtype=np.int8)
    off_sel = np.zeros((nP, 300), dtype=np.int32)
    off_sel_level = np.zeros((nP, 300), dtype=np.int8)
    shard_dir = Path(os.environ.get(
        "CHAIN_SHARD_ROOT", str(OUT / "shards"))) / args.model / args.ckpt
    for fn in sorted(shard_dir.glob("shard_*.npz")):
        z = np.load(fn)
        gid = z["g_global_gt_id"]
        m = gid < Gtot
        off_iou_E[gid[m]] = z["g_iou_E"][m]
        off_final[gid[m]] = z["g_final_outcome"][m]
        gp = z["q_gpatch"].astype(np.int64)
        qid = z["q_qid"].astype(np.int64)
        q_tok_idx = z["q_token_index"]
        q_lvl = z["q_source_level"]
        for k in range(len(gp)):
            p = int(gp[k])
            if p < nP and qid[k] < 300:
                off_sel[p, qid[k]] = int(q_tok_idx[k])
                off_sel_level[p, qid[k]] = int(q_lvl[k])

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    base_iou_E = np.full(Gtot, np.nan, dtype=np.float32)
    base_selected_centers = np.zeros(Gtot, dtype=np.int16)
    base_sel_ind = np.zeros((nP, 300), dtype=np.int32)
    base_sel_level = np.zeros((nP, 300), dtype=np.int8)
    base_tiny = np.zeros((nP, 300), dtype=np.uint8)
    t0 = time.perf_counter()
    _inf_ctx = torch.inference_mode()
    _inf_ctx.__enter__()
    for b0 in range(0, nP, args.batch_size):
        bfiles = files[b0:b0 + args.batch_size]
        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            res = list(ex.map(lambda p: cm.preprocess_path(p, sm.size_hw), bfiles))
        x = torch.stack([r[0] for r in res])
        sizes = torch.tensor([r[1] for r in res], dtype=torch.float32)
        labels, boxes, scores, tr = sm.forward_batch(x, sizes)
        B = len(bfiles)
        e = tr["e_boxes"].float().clone()
        e[..., :4] *= 1024.0
        sel = tr["selection"]
        for i in range(B):
            gp = b0 + i
            lo, hi = int(offsets[gp]), int(offsets[gp + 1])
            e_q = corners_ccw(e[i].to(sm.device))
            if hi > lo:
                gt_q = g_quads_all[lo:hi]
                iou = quad_iou_matrix(gt_q, e_q).max(dim=1).values.cpu().numpy()
                base_iou_E[lo:hi] = iou.astype(np.float32)
                centers = selected_centers_px(tr, i)
                cnt = points_in_quads(gt_q, centers).sum(1).cpu().numpy()
                base_selected_centers[lo:hi] = cnt.astype(np.int16)
            ind = sel["sel_ind"][i].cpu().numpy()
            lev = sel["sel_level"][i].cpu().numpy()
            base_sel_ind[gp] = ind.astype(np.int32)
            base_sel_level[gp] = lev.astype(np.int8)
            aw = sel["sel_anchor_wh"][i].cpu().numpy()
            base_tiny[gp] = (aw.max(1) <= 0.08 + 1e-6).astype(np.uint8)
        if (b0 // args.batch_size + 1) % 50 == 0:
            print(f"[d5probe] {b0+B}/{nP} elapsed={time.perf_counter()-t0:.1f}s", flush=True)
    _inf_ctx.__exit__(None, None, None)
    elapsed = time.perf_counter() - t0

    off_cov = off_iou_E >= 0.5
    base_cov = base_iou_E >= 0.5
    rescued = (~base_cov) & off_cov
    harmed = base_cov & (~off_cov)
    both = base_cov & off_cov
    neither = (~base_cov) & (~off_cov)
    tp = off_final == 0
    # per-bin summary + cluster bootstrap CI for coverage delta
    patch_of_gt = np.zeros(Gtot, dtype=np.int64)
    for p in range(nP):
        patch_of_gt[int(offsets[p]):int(offsets[p + 1])] = p
    orig_ids = [s.split("__")[0] for s in stems]
    uniq = sorted(set(orig_ids))
    cid = {x: i for i, x in enumerate(uniq)}
    cluster = np.asarray([cid[x] for x in orig_ids], dtype=np.int64)
    C = len(uniq)
    cluster_gt = cluster[patch_of_gt]
    rng = np.random.default_rng(20261230)
    samp = rng.integers(0, C, size=(2000, C))
    def cluster_sum(a):
        return np.bincount(cluster, weights=np.asarray(a, np.float64), minlength=C)
    def cluster_sum_gt(a):
        return np.bincount(cluster_gt, weights=np.asarray(a, np.float64), minlength=C)
    stats = {}
    for b, lab in enumerate(LABELS + ["all"]):
        m = np.ones(Gtot, bool) if lab == "all" else g_bin6 == b
        n = int(m.sum())
        off_n = int((off_cov & m).sum())
        base_n = int((base_cov & m).sum())
        rec = int((rescued & m).sum())
        harm = int((harmed & m).sum())
        tab = {}
        for name, mm in (("rescued", rescued & m), ("harmed", harmed & m),
                         ("both", both & m), ("neither", neither & m), ("not_rescued", (~rescued) & m)):
            k = int(mm.sum())
            tab[name] = {"n": k, "final_TP": int((tp & mm).sum()),
                         "final_TP_rate": float((tp & mm).sum() / k) if k else None}
        dnum = off_n - base_n
        # cluster bootstrap of delta coverage = (off_n-base_n)/n
        cn = cluster_sum_gt((off_cov & m).astype(np.float64)) - cluster_sum_gt((base_cov & m).astype(np.float64))
        cden = cluster_sum_gt(m.astype(np.float64))
        ratio = cn[samp].sum(1) / np.maximum(cden[samp].sum(1), 1e-12)
        lo, hi = np.percentile(ratio, [2.5, 97.5])
        stats[lab] = {
            "n_gt": n,
            "base_cov": base_n, "base_cov_rate": base_n / n if n else None,
            "official_cov": off_n, "official_cov_rate": off_n / n if n else None,
            "delta_cov": dnum / n if n else None, "delta_cov_ci95": [float(lo), float(hi)],
            "rescued": rec, "rescued_rate": rec / n if n else None,
            "harmed": harm, "harmed_rate": harm / n if n else None,
            "net_rescue": rec - harm,
            "outcomes": tab,
        }
    # selection comparison
    jacc = np.zeros(nP, np.float32)
    delta_sel = np.zeros(nP, np.float32)
    rescue_tok = np.zeros(nP, np.int32)
    base_tiny_n = np.zeros(nP, np.int32)
    off_tiny_n = np.zeros(nP, np.int32)
    off_p3 = np.zeros(nP, np.int32)
    base_p3 = np.zeros(nP, np.int32)
    for p in range(nP):
        a = set(base_sel_ind[p].tolist())
        b = set(off_sel[p].tolist())
        inter = len(a & b)
        jacc[p] = inter / max(1, len(a | b))
        delta_sel[p] = 1.0 - inter / 300.0
        rescue_tok[p] = len(b - a)
        base_tiny_n[p] = int(base_tiny[p].sum())
        off_p3[p] = int((off_sel_level[p] == 0).sum())
        base_p3[p] = int((base_sel_level[p] == 0).sum())
    # official tiny prior count per patch: from collector selection q_is_tiny_prior in shards
    off_tiny_shard = np.zeros(nP, np.int32)
    off_quota_shard = np.zeros(nP, np.int32)
    off_base_overlap = np.zeros(nP, np.int32)
    for fn in sorted(shard_dir.glob("shard_*.npz")):
        z = np.load(fn)
        gp = z["q_gpatch"].astype(np.int64)
        q_tiny = z["q_is_tiny_prior"]
        q_grp = z["q_group"]
        q_base = z["q_base_selected"]
        m = gp < nP
        pm = gp[m]
        np.add.at(off_tiny_shard, pm, q_tiny[m].astype(np.int32))
        np.add.at(off_quota_shard, pm, (q_grp[m] == 1).astype(np.int32))
        np.add.at(off_base_overlap, pm, q_base[m].astype(np.int32))
    sel_stats = {
        "n_patches": nP,
        "jaccard_mean": float(jacc.mean()), "jaccard_median": float(np.median(jacc)),
        "delta_fraction_mean": float(delta_sel.mean()),
        "rescue_tokens_mean": float(rescue_tok.mean()),
        "rescue_tokens_per_patch_unique_mean": float(rescue_tok.mean()),
        "base_tiny_prior_per_patch_mean": float(base_tiny_n.mean()),
        "official_tiny_prior_per_patch_mean": float(off_tiny_shard.mean()),
        "official_quota_group1_per_patch_mean": float(off_quota_shard.mean()),
        "base_P3_per_patch_mean": float(base_p3.mean()),
        "official_P3_per_patch_mean": float(off_p3.mean()),
    }
    res = {
        "model": args.model, "ckpt": args.ckpt, "limit": args.limit,
        "n_patches": nP, "n_gt": Gtot, "elapsed_s": elapsed,
        "cf_info": info,
        "gt_e_coverage": stats,
        "selection": sel_stats,
        "base_selected_centers_in_gt_mean": float(base_selected_centers.mean()),
        "base_selected_centers_zero_frac": float((base_selected_centers == 0).mean()),
        "base_selected_centers_zero_frac_b0": float((base_selected_centers[g_bin6 == 0] == 0).mean()),
        "base_selected_centers_mean_b0": float(base_selected_centers[g_bin6 == 0].mean()),
    }
    (out_dir / "d5_rescue.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    np.savez_compressed(
        out_dir / "d5_r0_E.npz",
        patches=np.asarray(stems, dtype="<U64"),
        base_iou_E=base_iou_E, off_iou_E=off_iou_E, g_bin6=g_bin6,
        g_final_outcome=off_final,
        base_selected_centers=base_selected_centers,
        base_sel_ind=base_sel_ind, base_sel_level=base_sel_level, base_tiny=base_tiny,
    )
    print("D5_RESCUE_DONE", json.dumps({k: res[k] for k in ("n_patches", "n_gt", "elapsed_s")}), flush=True)
    print(json.dumps(res["gt_e_coverage"], ensure_ascii=False, indent=1), flush=True)
    print(json.dumps(sel_stats, ensure_ascii=False, indent=1), flush=True)


if __name__ == "__main__":
    main()
