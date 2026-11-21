"""ViCrop: training-free attention-guided crop inference for small objects (OBB).

Frozen protocol: docs/engineering/20261121_1055_小目标非训练推理增强实验设计.md §2.
Inference only: same frozen checkpoint/config as the P0 baseline, deploy mode,
no training, no weight/structure change, no re-collection of features.

Method (ViCrop):
  pass 1  full 1024 patch -> deploy model; hook EVERY decoder-layer cross-attn
          (`model.decoder.decoder.layers[i].cross_attn`): raw attention-weight
          logits (`attention_weights` Linear, [B,Q,H*P]) are reshaped to
          [B,Q,H,P] and softmaxed over the P level-major points; sampling
          locations are recomputed as
              loc = ref[:2] + off * num_points_scale * ref[2:4] * offset_scale
          (same formula as engine.deim.dfine_decoder.MSDeformableAttention,
          4-D reference branch). Every (query, head, point) weight is scattered
          into a 32x32 image grid; summed over queries/heads/points/layers.
  select  3x3 candidate grid (centres 0.25/0.50/0.75 x 0.25/0.50/0.75,
          window 640x640 = 0.625 image side, origin clamped into the image);
          rank candidates by total saliency inside the window, take top-2.
  pass 2  each 640x640 crop -> resize to 1024 -> same deploy model; boxes mapped
          back to patch pixels (uniform zoom, theta unchanged).
  fuse    V0 + the two method windows: same class + ProbIoU>=0.3 matching,
          greedy by score; per trajectory score-weighted mean of (cx,cy,w,h),
          circular mean of theta (period pi), score = mean(score),
          rel = matched views / 3; keep rel>=2/3 or (V0-only and score>=0.5);
          OBB NMS at 0.1 (ProbIoU, per class).
  control C2  same 3-view budget but fixed windows (0.25,0.25) and (0.75,0.75),
          same fusion. Method and control windows are united (deduplicated) and
          every view is inferred exactly once per image; both variants fuse
          from the same per-view predictions.

The word "entropy" in the design note is the conceptual framing; the frozen
operational rule (§2) is scatter-and-sum attention *mass*, which is what is
implemented here (see meta["saliency"]).
"""
from __future__ import annotations

import argparse
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from common import (
    OUT_ROOT, append_jsonl, git_commit, infer_batch, list_patches,
    load_deploy_model, preprocess_pil, save_json,
)

# ---- frozen parameters (design doc §2; written verbatim into meta.json) ----
GRID = 32                 # saliency grid 32x32 over the 1024 patch
WIN_FRAC = 0.625          # 640 / 1024 window side (normalised)
GRID_CENTERS = (0.25, 0.50, 0.75)
CONTROL_CENTERS = ((0.25, 0.25), (0.75, 0.75))
MATCH_PROBIOU = 0.3       # trajectory matching threshold (same class)
NMS_PROBIOU = 0.1         # final OBB NMS threshold (official merge uses 0.1)
KEEP_MIN_VIEWS = 2        # rel >= 2/3
V0_ONLY_KEEP_SCORE = 0.5  # keep V0-only trajectories with mean score >= 0.5
N_METHOD_WINDOWS = 2      # top-2 saliency windows


def _window_origin_norm(center: float, win_frac: float = WIN_FRAC) -> float:
    """Normalised window origin for a window whose *centre* is `center`,
    clamped so the window stays inside the image."""
    o = center - win_frac / 2.0
    return float(min(max(o, 0.0), 1.0 - win_frac))


# candidate order: (cy, cx) rows of the 3x3 grid -> deterministic tie-break
CANDIDATE_WINDOWS = [
    (_window_origin_norm(cx), _window_origin_norm(cy))
    for cy in GRID_CENTERS for cx in GRID_CENTERS
]
CONTROL_WINDOWS = [
    (_window_origin_norm(cx), _window_origin_norm(cy))
    for cy, cx in CONTROL_CENTERS
]


def _win_key(win) -> tuple[float, float]:
    return (round(float(win[0]), 9), round(float(win[1]), 9))


def _grid_cell_range(origin: float, grid: int = GRID, win_frac: float = WIN_FRAC):
    lo = int(np.ceil(origin * grid - 1e-9))
    hi = int(np.floor((origin + win_frac) * grid + 1e-9))
    return lo, hi


def saliency_window_sums(sal: np.ndarray, windows) -> list[float]:
    sums = []
    for ox, oy in windows:
        x0, x1 = _grid_cell_range(ox)
        y0, y1 = _grid_cell_range(oy)
        sums.append(float(sal[y0:y1, x0:x1].sum()))
    return sums


# ---------------------------------------------------------------------------
# attention hooks
# ---------------------------------------------------------------------------
def register_attn_hooks(inner):
    """Hook every decoder layer's cross-attn in the deploy model.

    Returns (caps, handles, geom):
      caps[i] = {"ref": [B,Q,1,4], "off": [B,Q,H*P*2], "w": [B,Q,H*P]}
      geom    = {"H","P","num_points_list","offset_scale","nps","n_layers",
                 "layer_names"}
    Only the main decoder layers are hooked; the decoupled-angle stream
    (`inner.decouple_angle_layers[i].cross_attn`) has its own copies and is
    intentionally not used (design §2 fixes `layers[i].cross_attn`).
    """
    layers = inner.layers
    caps = [dict() for _ in layers]

    def make_pre(i):
        def hook(module, args):
            caps[i]["ref"] = args[1].detach()
        return hook

    def make_out(i, key):
        def hook(module, inputs, output):
            caps[i][key] = output.detach()
        return hook

    handles = []
    layer_names = []
    for i, layer in enumerate(layers):
        ca = layer.cross_attn
        handles.append(ca.register_forward_pre_hook(make_pre(i)))
        handles.append(ca.attention_weights.register_forward_hook(make_out(i, "w")))
        handles.append(ca.sampling_offsets.register_forward_hook(make_out(i, "off")))
        layer_names.append(
            f"model.decoder.decoder.layers[{i}].cross_attn")

    ca0 = layers[0].cross_attn
    geom = {
        "H": int(ca0.num_heads),
        "P": int(sum(ca0.num_points_list)),
        "num_points_list": [int(v) for v in ca0.num_points_list],
        "offset_scale": float(ca0.offset_scale),
        "points_per_level": [int(v) for v in ca0.num_points_list],
        "n_layers": len(layers),
        "layer_names": layer_names,
    }
    return caps, handles, geom


def compute_saliency(caps, geom, device, grid: int = GRID):
    """Scatter cross-attn weights into a [B, grid, grid] saliency map.

    Formula (per layer, per query q, head h, level-major point p):
        loc = ref[q,:2] + off[q,h,p,:] * num_points_scale[p] * ref[q,2:4] * offset_scale
        cell = clip(floor(loc * grid), 0, grid-1)
        saliency[cell] += softmax(attn_logits[q,h,:], over all P points)[p]
    summed over q, h, p and all hooked layers.
    """
    H, P = geom["H"], geom["P"]
    nps = torch.as_tensor(geom["num_points_scale"], dtype=torch.float32,
                          device=device).reshape(1, 1, 1, P, 1)
    off_scale = geom["offset_scale"]
    batch = None
    acc = None
    for i in range(geom["n_layers"]):
        c = caps[i]
        if not {"ref", "off", "w"} <= c.keys():
            continue
        B, Q = c["w"].shape[:2]
        if batch is None:
            batch = B
            acc = torch.zeros(B, grid * grid, device=device, dtype=torch.float32)
        ref = c["ref"].reshape(B, Q, 4)
        off = c["off"].reshape(B, Q, H, P, 2)
        w = torch.softmax(c["w"].reshape(B, Q, H, P), dim=-1)
        loc = (ref[:, :, None, None, :2]
               + off * nps * ref[:, :, None, None, 2:] * off_scale)
        xi = (loc[..., 0] * grid).floor().clamp_(0, grid - 1).long()
        yi = (loc[..., 1] * grid).floor().clamp_(0, grid - 1).long()
        idx = (yi * grid + xi).reshape(B, -1)
        acc.scatter_add_(1, idx, w.reshape(B, -1))
    if acc is None:
        return np.zeros((1, grid, grid), np.float32)
    return acc.reshape(acc.shape[0], grid, grid).float().cpu().numpy()


def forward_full_with_saliency(model, post, images, orig_sizes, device, caps, geom):
    """Deploy forward of the full view + saliency from the hooked decoder."""
    with torch.inference_mode():
        imgs = images.to(device)
        out = model(imgs)
        sal = compute_saliency(caps, geom, imgs.device)
        labels, boxes, scores = post(out, orig_sizes.to(device))
    return (labels.cpu().numpy(), boxes.cpu().numpy(), scores.cpu().numpy(), sal)


# ---------------------------------------------------------------------------
# fusion
# ---------------------------------------------------------------------------
def probiou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise ProbIoU (engine.deim.obb_ops.batch_probiou)."""
    from engine.deim.obb_ops import batch_probiou
    a = torch.as_tensor(np.asarray(boxes_a, np.float32).reshape(-1, 5))
    b = torch.as_tensor(np.asarray(boxes_b, np.float32).reshape(-1, 5))
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float64)
    with torch.no_grad():
        return batch_probiou(a, b).numpy().astype(np.float64)


def _empty_preds():
    return {"labels": np.zeros(0, np.int64), "boxes": np.zeros((0, 5), np.float64),
            "scores": np.zeros(0, np.float64)}


def fuse_views(view_preds, n_views: int, match_iou: float = MATCH_PROBIOU,
               nms_iou: float = NMS_PROBIOU,
               v0_only_score: float = V0_ONLY_KEEP_SCORE):
    """Fuse per-view predictions into one patch-level prediction set.

    view_preds: list (index = view id, view 0 = full image) of
                (labels[N], boxes[N,5] patch px, scores[N]).
    Fixed rule (design §2):
      * trajectories: greedy by descending score; a prediction joins a
        trajectory of the same class whose *anchor* (highest-score member) it
        matches with ProbIoU >= match_iou and that has not used this view yet;
        otherwise it starts a new trajectory;
      * merged box: score-weighted mean of cx,cy,w,h; theta = circular mean
        with period pi; merged score = mean(member scores);
      * rel = #distinct matched views / n_views;
      * keep if rel >= 2/3, or (only V0 and score >= 0.5);
      * per-class greedy OBB NMS: suppress ProbIoU >= nms_iou.
    """
    counts = [len(v[0]) for v in view_preds]
    total = int(sum(counts))
    if total == 0:
        return _empty_preds()
    labs = np.concatenate([np.asarray(v[0], np.int64) for v in view_preds])
    boxes = np.concatenate([np.asarray(v[1], np.float64).reshape(-1, 5)
                            for v in view_preds])
    scs = np.concatenate([np.asarray(v[2], np.float64) for v in view_preds])
    vids = np.repeat(np.arange(n_views, dtype=np.int64), counts)

    pairs = probiou_matrix(boxes, boxes)          # [N, N]
    order = np.argsort(-scs, kind="stable")

    t_cls = np.empty(total, np.int64)
    t_anchor = np.empty(total, np.int64)
    t_vmask = np.empty(total, np.int64)
    members: list[list[int]] = []
    n_traj = 0
    for i in order:
        i = int(i)
        cls = int(labs[i])
        bit = 1 << int(vids[i])
        cand = np.flatnonzero((t_cls[:n_traj] == cls)
                              & ((t_vmask[:n_traj] & bit) == 0))
        best_t = -1
        if cand.size:
            ious = pairs[i, t_anchor[cand]]
            j = int(np.argmax(ious))
            if ious[j] >= match_iou:
                best_t = int(cand[j])
        if best_t < 0:
            t_cls[n_traj] = cls
            t_anchor[n_traj] = i
            t_vmask[n_traj] = bit
            members.append([i])
            n_traj += 1
        else:
            members[best_t].append(i)
            t_vmask[best_t] |= bit
            if scs[i] > scs[t_anchor[best_t]]:
                t_anchor[best_t] = i

    m_boxes = np.zeros((n_traj, 5), np.float64)
    m_scores = np.zeros(n_traj, np.float64)
    m_labs = np.zeros(n_traj, np.int64)
    n_hits = np.zeros(n_traj, np.int64)
    for t in range(n_traj):
        mem = np.asarray(members[t], np.int64)
        b = boxes[mem]
        s = scs[mem]
        w = s / max(float(s.sum()), 1e-12)
        m_boxes[t, :4] = (b[:, :4] * w[:, None]).sum(axis=0)
        two = 2.0 * b[:, 4]
        c = float((w * np.cos(two)).sum())
        sn = float((w * np.sin(two)).sum())
        m_boxes[t, 4] = float((0.5 * np.arctan2(sn, c)) % np.pi)
        m_scores[t] = float(s.mean())
        m_labs[t] = int(labs[mem[0]])
        n_hits[t] = bin(int(t_vmask[t])).count("1")

    keep = n_hits >= KEEP_MIN_VIEWS
    v0_only = (n_hits == 1) & (t_vmask[:n_traj] == 1)
    keep |= v0_only & (m_scores >= v0_only_score)

    idx = np.flatnonzero(keep)
    if idx.size == 0:
        return _empty_preds()
    kb, ks, kl = m_boxes[idx], m_scores[idx], m_labs[idx]

    # per-class greedy OBB NMS (ProbIoU >= nms_iou suppresses)
    P = probiou_matrix(kb, kb)
    order2 = np.argsort(-ks, kind="stable")
    suppressed = np.zeros(len(idx), bool)
    selected: list[int] = []
    for i in order2:
        i = int(i)
        if suppressed[i]:
            continue
        selected.append(i)
        suppressed |= (P[i] >= nms_iou) & (kl == kl[i])

    sel = np.asarray(selected, np.int64)
    return {
        "labels": kl[sel].astype(np.int64),
        "boxes": kb[sel].astype(np.float64),
        "scores": ks[sel].astype(np.float64),
    }


# ---------------------------------------------------------------------------
# I/O helpers (thread-pool preprocessing, same protocol as run_baseline.py)
# ---------------------------------------------------------------------------
def load_full_patch(path: Path, size_hw):
    with Image.open(path) as im:
        im = im.convert("RGB")
        w, h = im.size
        arr = np.asarray(im, dtype=np.uint8)
        x = preprocess_pil(im, size_hw)
    return {"stem": path.stem, "path": path, "w": int(w), "h": int(h),
            "arr": arr, "x": x}


def preprocess_crop(arr: np.ndarray, size_hw):
    return preprocess_pil(Image.fromarray(arr, mode="RGB"), size_hw)


def _rec(stem: str, w: int, h: int, pred: dict) -> dict:
    return {
        "image": stem,
        "src_w": int(w),
        "src_h": int(h),
        "labels": [int(v) for v in pred["labels"]],
        "boxes": np.asarray(pred["boxes"], np.float64).reshape(-1, 5).tolist(),
        "scores": [float(v) for v in pred["scores"]],
    }


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", type=str, default="cuda:0")
    ap.add_argument("--out", type=str, default=str(OUT_ROOT / "vicrop"))
    ap.add_argument("--score-thr", type=float, default=0.01)
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_method = out_dir / "preds.jsonl"
    pred_control = out_dir / "preds_control.jsonl"
    for p in (pred_method, pred_control):
        if p.exists():
            p.unlink()

    files = list_patches(args.limit)
    model, post, size_hw, model_meta = load_deploy_model(args.device)
    inner = model.decoder.decoder
    caps, handles, geom = register_attn_hooks(inner)
    geom["num_points_scale"] = inner.layers[0].cross_attn.num_points_scale.tolist()

    first = CANDIDATE_WINDOWS[0]
    print(f"vicrop: {len(files)} patches | input {tuple(size_hw)} | bs={args.batch_size} "
          f"| score_thr={args.score_thr} | device={args.device}", flush=True)
    print(f"  deploy decoder cross-attn layers = {geom['n_layers']} "
          f"(design doc §2 said 3; deploy keeps eval_idx+1 = {inner.eval_idx + 1} "
          f"and all of them run in eval)", flush=True)
    print(f"  attn geometry: H={geom['H']} P={geom['P']} "
          f"num_points_list={geom['num_points_list']} offset_scale={geom['offset_scale']}",
          flush=True)
    print(f"  candidate windows (normalised origin, pixel origin): "
          f"{[(_win_key(wn), (round(wn[0] * 1024), round(wn[1] * 1024))) for wn in CANDIDATE_WINDOWS]}",
          flush=True)
    print(f"  control windows: "
          f"{[(_win_key(wn), (round(wn[0] * 1024), round(wn[1] * 1024))) for wn in CONTROL_WINDOWS]}",
          flush=True)

    t_start = time.perf_counter()
    t_full = t_crops = t_win = t_fuse = 0.0
    n_saved_m = n_saved_c = 0
    n_views_inferred = 0
    union_hist: dict[int, int] = {}
    win_sel_counts = np.zeros(len(CANDIDATE_WINDOWS), np.int64)
    top2_hits = np.zeros(len(CANDIDATE_WINDOWS), np.int64)
    method_eq_control = 0
    sal_sums: list[float] = []
    sal_stats: list[dict] = []
    hook_shapes = None
    v0_count = 0

    with torch.inference_mode(), ThreadPoolExecutor(args.num_workers) as pool:
        for start in range(0, len(files), args.batch_size):
            chunk = files[start:start + args.batch_size]
            loaded = list(pool.map(lambda p: load_full_patch(p, size_hw), chunk))

            t0 = time.perf_counter()
            images = torch.stack([d["x"] for d in loaded])
            orig_sizes = torch.tensor([[d["w"], d["h"]] for d in loaded],
                                      dtype=torch.float32)
            lab0, box0, sco0, sal = forward_full_with_saliency(
                model, post, images, orig_sizes, args.device, caps, geom)
            t_full += time.perf_counter() - t0
            if hook_shapes is None:
                i0 = 0
                hook_shapes = {
                    "attention_weights_raw": list(caps[i0]["w"].shape),
                    "sampling_offsets_raw": list(caps[i0]["off"].shape),
                    "reference_points_input": list(caps[i0]["ref"].shape),
                    "per_layer": [
                        {"layer": i,
                         "attention_weights_raw": list(caps[i]["w"].shape),
                         "sampling_offsets_raw": list(caps[i]["off"].shape)}
                        for i in range(geom["n_layers"])
                        if "w" in caps[i] and "off" in caps[i]],
                }
                sal_sums.append(float(sal[0].sum()))

            per_image = []
            for bi, d in enumerate(loaded):
                keep0 = sco0[bi] > args.score_thr
                v0 = (lab0[bi][keep0].astype(np.int64),
                      box0[bi][keep0].reshape(-1, 5).astype(np.float64),
                      sco0[bi][keep0].astype(np.float64))
                v0_count += len(v0[0])

                sums = saliency_window_sums(sal[bi], CANDIDATE_WINDOWS)
                top2 = np.argsort(-np.asarray(sums), kind="stable")[:N_METHOD_WINDOWS]
                method_wins = [CANDIDATE_WINDOWS[int(j)] for j in top2]
                control_wins = list(CONTROL_WINDOWS)

                union, seen = [], set()
                for wn in method_wins + control_wins:
                    k = _win_key(wn)
                    if k in seen:
                        continue
                    seen.add(k)
                    union.append(wn)
                method_keys = [_win_key(w) for w in method_wins]
                control_keys = [_win_key(w) for w in control_wins]
                union_keys = [_win_key(w) for w in union]

                for j in top2:
                    win_sel_counts[int(j)] += 1
                top2_hits[list(top2)] += 1
                if set(method_keys) == set(control_keys):
                    method_eq_control += 1
                union_hist[len(union)] = union_hist.get(len(union), 0) + 1

                bounds = {}
                for wn in union:
                    x0 = int(round(wn[0] * d["w"]))
                    x1 = int(round((wn[0] + WIN_FRAC) * d["w"]))
                    y0 = int(round(wn[1] * d["h"]))
                    y1 = int(round((wn[1] + WIN_FRAC) * d["h"]))
                    bounds[_win_key(wn)] = (x0, x1, y0, y1)
                per_image.append({
                    "d": d, "v0": v0, "sal": sal[bi], "sums": sums,
                    "top2": top2, "method_keys": method_keys,
                    "control_keys": control_keys, "union_keys": union_keys,
                    "bounds": bounds, "wins": {},
                })

            # ---- pass 2: every union window, inferred exactly once ----
            view_tasks = []
            for ii, pm in enumerate(per_image):
                d = pm["d"]
                for key in pm["union_keys"]:
                    x0, x1, y0, y1 = pm["bounds"][key]
                    view_tasks.append((ii, key, d["arr"][y0:y1, x0:x1]))

            t1 = time.perf_counter()
            crop_tensors = list(pool.map(
                lambda t: preprocess_crop(t[2], size_hw), view_tasks))
            t_crops += time.perf_counter() - t1

            t2 = time.perf_counter()
            for vstart in range(0, len(view_tasks), args.batch_size):
                sub = view_tasks[vstart:vstart + args.batch_size]
                sub_x = torch.stack(crop_tensors[vstart:vstart + args.batch_size])
                sub_sizes = torch.tensor(
                    [[view_tasks[vstart + k][2].shape[1],
                      view_tasks[vstart + k][2].shape[0]]
                     for k in range(len(sub))], dtype=torch.float32)
                vlab, vbox, vsco = infer_batch(
                    model, post, sub_x, sub_sizes, args.device)
                n_views_inferred += len(sub)
                for k, (ii, key, _) in enumerate(sub):
                    keepv = vsco[k] > args.score_thr
                    bt = vbox[k][keepv].reshape(-1, 5).astype(np.float64).copy()
                    x0, _, y0, _ = per_image[ii]["bounds"][key]
                    bt[:, 0] += x0
                    bt[:, 1] += y0
                    per_image[ii]["wins"][key] = (
                        vlab[k][keepv].astype(np.int64), bt,
                        vsco[k][keepv].astype(np.float64))
            t_win += time.perf_counter() - t2

            # ---- fuse method / control from the shared per-view predictions ----
            t3 = time.perf_counter()
            for pm in per_image:
                d = pm["d"]
                method_views = [pm["v0"]] + [pm["wins"][k] for k in pm["method_keys"]]
                control_views = [pm["v0"]] + [pm["wins"][k] for k in pm["control_keys"]]
                res_m = fuse_views(method_views, 3)
                res_c = fuse_views(control_views, 3)
                append_jsonl(pred_method, _rec(d["stem"], d["w"], d["h"], res_m))
                append_jsonl(pred_control, _rec(d["stem"], d["w"], d["h"], res_c))
                n_saved_m += len(res_m["labels"])
                n_saved_c += len(res_c["labels"])

                if args.limit:
                    px = lambda k: (round(k[0] * d["w"]), round(k[1] * d["h"]))
                    sal_stats.append({
                        "image": d["stem"],
                        "saliency": {
                            "sum": float(pm["sal"].sum()),
                            "min": float(pm["sal"].min()),
                            "max": float(pm["sal"].max()),
                            "mean": float(pm["sal"].mean()),
                        },
                        "windows_px": [px(k) for k in pm["method_keys"]],
                        "window_saliency_sums": [round(float(v), 1) for v in pm["sums"]],
                        "union_size": len(pm["union_keys"]),
                        "v0_preds": int(len(pm["v0"][0])),
                        "fused_vicrop": int(len(res_m["labels"])),
                        "fused_control": int(len(res_c["labels"])),
                    })
            t_fuse += time.perf_counter() - t3

            done = min(start + args.batch_size, len(files))
            if (not args.limit and done % (args.batch_size * 20) < args.batch_size) \
                    or done == len(files) or args.limit:
                rate = done / max(time.perf_counter() - t_start, 1e-9)
                print(f"[{done}/{len(files)}] {rate:.2f} img/s "
                      f"elapsed={(time.perf_counter() - t_start) / 60:.1f}min "
                      f"views/img={n_views_inferred / done:.2f}", flush=True)

    for h in handles:
        h.remove()

    elapsed = time.perf_counter() - t_start
    n = len(files)
    total_views = n + n_views_inferred
    projected = {}
    if args.limit:
        projected = {
            "based_on_images": n,
            "projected_full_images": 5297,
            "projected_full_elapsed_s": round(elapsed / max(n, 1) * 5297, 1),
            "projected_full_elapsed_min": round(elapsed / max(n, 1) * 5297 / 60, 1),
        }

    def win_px(win):
        return [int(round(win[0] * size_hw[1])), int(round(win[1] * size_hw[0]))]

    meta = {
        "stage": "vicrop_attention_guided_crop",
        "method": "vicrop",
        "control": "vicrop_control",
        "control_desc": "C2 fixed grid windows (0.25,0.25) and (0.75,0.75), same fusion",
        "model": model_meta,
        "checkpoint_sha256": model_meta["checkpoint_sha256"],
        "git_commit": git_commit(),
        "images": n,
        "no_training": True,
        "no_weight_change": True,
        "no_structure_change": True,
        "val_tuning": "none (all parameters frozen in design doc §2 before running val)",
        "input": "stretch resize to eval_spatial_size (1024x1024); ImageNet normalize; "
                 "deploy postprocessor (<=300 queries/patch, score>%.2f saved)"
                 % args.score_thr,
        "output_space": "patch pixel coordinates (cx,cy,w,h,theta)",
        "score_thr_saved": args.score_thr,
        "batch_size": args.batch_size,
        "device": args.device,
        "params_frozen": {
            "saliency_grid": f"{GRID}x{GRID} over the 1024 patch",
            "saliency_aggregation": "sum over all queries, heads, points and all "
                                    "deploy decoder layers",
            "candidate_windows": [
                {"center": [GRID_CENTERS[k % 3], GRID_CENTERS[k // 3]],
                 "window_px": [640, 640],
                 "origin_norm": list(_win_key(w)), "origin_px": win_px(w)}
                for k, w in enumerate(CANDIDATE_WINDOWS)
            ],
            "n_method_windows": N_METHOD_WINDOWS,
            "selection_metric": "sum of saliency over the 20x20 grid cells inside the window",
            "selection_tie_break": "candidate index ascending",
            "control_windows": [
                {"center": list(c), "origin_norm": list(_win_key(w)),
                 "origin_px": win_px(w)}
                for c, w in zip(CONTROL_CENTERS, CONTROL_WINDOWS)],
            "view_budget": "1 full + 2 windows = 3 views per image per variant; "
                           "method and control window unions inferred once",
            "match": "same class + ProbIoU >= %.2f, greedy by descending score, "
                     "compared against the trajectory anchor (highest-score member)" % MATCH_PROBIOU,
            "box_merge": "score-weighted mean of (cx,cy,w,h)",
            "theta_merge": "circular mean with period pi: theta=0.5*atan2(sum w*sin2t, "
                           "sum w*cos2t) mod pi",
            "score_merge": "mean(member scores)",
            "reliability": "rel = matched distinct views / 3",
            "keep_rule": "rel >= 2/3, or (only V0 and mean score >= %.1f)" % V0_ONLY_KEEP_SCORE,
            "nms": "per-class greedy OBB NMS, ProbIoU >= %.2f suppressed" % NMS_PROBIOU,
            "theta_period": "pi",
        },
        "hook": {
            "mode": "deploy model (model.deploy())",
            "layer_module": "model.decoder.decoder.layers[i].cross_attn",
            "tensor_names": {
                "attention_weight_logits": "...cross_attn.attention_weights (nn.Linear out [B,Q,H*P])",
                "sampling_offsets": "...cross_attn.sampling_offsets (nn.Linear out [B,Q,H*P*2])",
                "reference_points": "...cross_attn forward_pre_hook arg[1] "
                                    "([B,Q,1,4], the 4-D reference branch input)",
            },
            "hooked_layers": list(range(geom["n_layers"])),
            "layer_names": geom["layer_names"],
            "attn_geometry": {"n_heads": geom["H"], "n_levels": 3,
                              "num_points_list": geom["num_points_list"],
                              "total_points": geom["P"],
                              "offset_scale": geom["offset_scale"],
                              "point_order": "level-major (num_points_list)"},
            "captured_shapes_first_batch": hook_shapes,
            "design_doc_spec": "design §2 says 'hook 3 decoder layers'; the deploy "
                               "decoder keeps eval_idx+1 = 6 layers and all 6 run "
                               "in eval mode",
            "implemented": "all 6 deploy decoder cross-attn layers are hooked and "
                           "their saliency maps summed",
            "semantics_change": "aggregation over 6 layers instead of the 3 layers "
                                "named in the design note; marked exploratory, not "
                                "tuned on val",
            "decoupled_angle_stream": "inner.decouple_angle_layers[i].cross_attn is a "
                                      "separate copy and is NOT hooked (design fixes "
                                      "layers[i].cross_attn)",
        },
        "saliency": {
            "definition": "cross-attention **mass** scattered into a 32x32 grid "
                          "(the design note's 'entropy' wording is conceptual; §2 "
                          "freezes scatter-and-sum attention mass, no per-cell "
                          "entropy transform is applied)",
            "formula": "loc[q,h,p] = ref[q,:2] + off[q,h,p] * num_points_scale[p] * "
                       "ref[q,2:4] * offset_scale; cell = clip(floor(loc*32),0,31); "
                       "saliency[cell] += softmax(attn_logits, dim=-1 over the 12 "
                       "level-major points)[q,h,p]; summed over q,h,p and 6 layers",
            "softmax_dim": "over the P=12 level-major points of each query/head",
            "total_mass_per_image": "300 queries * 8 heads * 6 layers = 14400",
            "observed_total_mass": [round(v, 1) for v in sal_sums],
            "out_of_image_points": "sampling locations outside [0,1) are clamped to "
                                   "the border cells (not dropped)",
        },
        "window_selection": {
            "rule": "top-2 candidate windows by saliency mass (frozen, no val tuning)",
            "grid_cells_per_window": "20x20 (=640/32)",
            "method_top2_selection_counts": {
                str(i): int(v) for i, v in enumerate(win_sel_counts)},
            "method_top2_hits": {str(i): int(v) for i, v in enumerate(top2_hits)},
            "method_windows_equal_control": int(method_eq_control),
            "union_size_histogram": {str(k): int(v) for k, v in sorted(union_hist.items())},
        },
        "fusion": {
            "method_views": "V0 + 2 saliency windows",
            "control_views": "V0 + fixed (0.25,0.25) + (0.75,0.75) windows",
            "shared_per_view_predictions": True,
            "match_probiou": MATCH_PROBIOU,
            "nms_probiou": NMS_PROBIOU,
            "keep_min_views": KEEP_MIN_VIEWS,
            "v0_only_keep_score": V0_ONLY_KEEP_SCORE,
            "note": "NMS implemented with ProbIoU (the harness matching metric) per "
                    "class; the DOTA_devkit merge used by the official mAP50 path "
                    "applies its own polygon NMS 0.1 afterwards",
        },
        "prediction_stats": {
            "v0_preds_total": int(v0_count),
            "views_inferred_total": int(total_views),
            "views_per_image": round(total_views / max(n, 1), 3),
            "saved_vicrop": int(n_saved_m),
            "saved_control": int(n_saved_c),
        },
        "timing": {
            "elapsed_s": round(elapsed, 1),
            "sec_per_image": round(elapsed / max(n, 1), 4),
            "full_view_forward_s": round(t_full, 1),
            "window_preprocess_s": round(t_crops, 1),
            "window_forward_s": round(t_win, 1),
            "fusion_s": round(t_fuse, 1),
            "forward_views": int(total_views),
            "sec_per_forward_view": round(elapsed / max(total_views, 1), 4),
        },
        "projected_full_run": projected,
        "smoke": bool(args.limit),
        "smoke_limit": args.limit,
        "smoke_images_detail": sal_stats,
        "risks": [
            "design note says 'hook 3 decoder layers' but the deploy decoder has 6 "
            "layers (eval_idx=5); all 6 are aggregated -> exploratory semantics",
            "design note calls the probe 'spatial attention entropy', but the frozen "
            "rule is scatter-and-sum attention mass; no entropy normalisation used",
            "attention weights are per-query-head softmax over 12 points only; the "
            "map is an aggregate of the 300 queries with no score weighting",
            "window origins for corners are clamped to the image (0/0.375), so the "
            "3x3 grid is not perfectly symmetric in pixel space",
            "OBB fusion: greedy anchor matching + ProbIoU thresholds; theta circular "
            "mean can be unstable when members disagree strongly",
            "fused score = mean(score) (per design) is diluted by low-score window "
            "predictions, which can reorder detections compared with V0",
            "NMS uses ProbIoU 0.1 (no polygon IoU); official merge applies polygon "
            "NMS 0.1 afterwards",
        ],
    }
    save_json(meta, out_dir / "meta.json")
    print(f"DONE vicrop: {n} images, {n_saved_m} method / {n_saved_c} control preds, "
          f"{total_views} forward views, {elapsed / 60:.1f} min -> {out_dir}", flush=True)
    if projected:
        print(f"  projected full val (5297 images): "
              f"{projected['projected_full_elapsed_min']:.1f} min", flush=True)
    if args.limit:
        for r in sal_stats:
            print("  " + str(r), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
