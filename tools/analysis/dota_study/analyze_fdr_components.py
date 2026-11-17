"""Analyze L0 line343-345 component probe: feature / head / target / geometry."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torchvision.transforms.functional import normalize

sys.path.insert(0, "/mnt/d/cx/thired/deimv2_daod")
from engine.core import YAMLConfig  # noqa: E402
from engine.deim.dfine_utils import weighting_function, distance2bbox_obb  # noqa: E402
from engine.deim.obb_geometry import xywhr_to_xyxyxyxy  # noqa: E402

ROOT = Path("/mnt/d/cx/thired/deimv2_daod/out/dota_study/fdr_components")
PATTERN = os.environ.get("FDR_COMP_PATTERN", "fdr_comp_val_shard*.npz")
OUT = ROOT / os.environ.get("FDR_COMP_OUT", "summary_fdr_components_val.json")
CKPT = "/mnt/d/cx/thired/deimv2_daod/outputs/dota15_sp_ft_rep3/best_stg2.pth"
CFG = "/mnt/d/cx/thired/deimv2_daod/configs/custom_obb/dota15/sp_ft_rep3.yml"


def load():
    zs = []
    for p in sorted(ROOT.glob(PATTERN)):
        z = np.load(p, allow_pickle=True)
        print("loaded", p.name, len(z["ie"]))
        zs.append(z)
    keys = zs[0].files
    out = {}
    for k in keys:
        if k in ("patch", "cls"):
            out[k] = np.concatenate([z[k] for z in zs], 0)
        else:
            out[k] = np.concatenate([z[k] for z in zs], 0)
    return out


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


def to_quads(boxes):
    b = torch.tensor(boxes, dtype=torch.float32).clone()
    b[:, :2] *= 1024; b[:, 2:4] *= 1024
    return xywhr_to_xyxyxyxy(b).numpy()


def poly_iou(a, b):
    aa = abs(cv2.contourArea(a)); bb = abs(cv2.contourArea(b))
    if aa <= 0 or bb <= 0:
        return 0.0
    inter, _ = cv2.intersectConvexConvex(a, b)
    return max(float(inter), 0.0) / (aa + bb - max(float(inter), 0.0) + 1e-9)


def load_model():
    cfg = YAMLConfig(CFG, resume=None)
    if "HGNetv2" in cfg.yaml_cfg:
        cfg.yaml_cfg["HGNetv2"]["pretrained"] = False
    ck = torch.load(CKPT, map_location="cpu")
    cfg.model.load_state_dict(ck["ema"]["module"])
    return cfg.model.eval()


def modes_from_4(d4):
    return (d4[:, 0] + d4[:, 2], d4[:, 1] + d4[:, 3])


def main():
    z = load()
    ref = z["pre_box"]; gt_raw = z["gt_box"]; gt = match_gt(ref, gt_raw)
    tgt = target_distance(ref, gt)
    ip = z["ip"]; il = z["il"]; short = z["short"]
    pre = ip >= 0.5; lost = pre & (il < 0.5); kept = pre & (il >= 0.5)
    N = len(ip)
    print("rows", N, "pre", pre.sum(), "lost", lost.sum(), "kept", kept.sum())
    S = 4.0
    project = weighting_function(32, torch.tensor([0.5]), torch.tensor([4.0])).detach().numpy()

    # validation
    head_out = z["head_out"].reshape(N, 4, 33)
    pc = z["pred_corners"]
    hd_err = float(np.abs(head_out - pc[:, :4]).max())
    proj_t = torch.tensor(project, dtype=torch.float32)
    d_recon = (torch.softmax(torch.tensor(pc, dtype=torch.float32), -1) @ proj_t).numpy()
    dist_err = float(np.abs(d_recon - z["distance"]).max())

    def stats(mask):
        h = z["head_in"][mask]
        d = {
            "n": int(mask.sum()),
            "norm_mean": float(np.linalg.norm(h, axis=1).mean()),
            "norm_std": float(np.linalg.norm(h, axis=1).std()),
        }
        if "self_out" in z:
            d["self_cos"] = float(np.mean(np.sum(h * z["self_out"][mask], 1) /
                                          (np.linalg.norm(h, axis=1) * np.linalg.norm(z["self_out"][mask], axis=1) + 1e-9)))
            d["cross_cos"] = float(np.mean(np.sum(h * z["cross_out"][mask], 1) /
                                           (np.linalg.norm(h, axis=1) * np.linalg.norm(z["cross_out"][mask], axis=1) + 1e-9)))
        return d

    out = {"rows": N, "pre": int(pre.sum()), "lost": int(lost.sum()), "kept": int(kept.sum()),
           "head_out_vs_pred_max": hd_err, "dist_recon_max": dist_err,
           "feature": {"lost": stats(lost), "kept": stats(kept)}}

    pred_modew, pred_modeh = modes_from_4(z["distance"][:, :4])
    tgt_modew, tgt_modeh = modes_from_4(tgt[:, :4])
    out["mode_error"] = {
        "w_lost": float(np.median(pred_modew[lost] - tgt_modew[lost])),
        "h_lost": float(np.median(pred_modeh[lost] - tgt_modeh[lost])),
        "w_kept": float(np.median(pred_modew[kept] - tgt_modew[kept])),
        "h_kept": float(np.median(pred_modeh[kept] - tgt_modeh[kept])),
    }

    # target bin occupancy
    def bin_idx(d):
        return np.clip(np.searchsorted(project, d, side="right") - 1, 0, 31)
    out["target_bins"] = {
        "lost": {str(i): int((bin_idx(tgt[lost, i]) == 0).sum()) for i in range(5)},
    }
    # target mode by size
    out["target_mode"] = {}
    for name, m in [("<16", short < 16), ("16-32", (short >= 16) & (short < 32)), (">=32", short >= 32)]:
        out["target_mode"][name] = {
            "n": int((m & pre).sum()),
            "w_median": float(np.median(tgt_mode_w := tgt_modew[m & pre])) if (m & pre).any() else None,
            "h_median": float(np.median(tgt_mode_h := tgt_modeh[m & pre])) if (m & pre).any() else None,
        }

    # E3.4 target decode back to GT
    dec_t = distance2bbox_obb(torch.tensor(ref, dtype=torch.float32),
                              torch.tensor(tgt, dtype=torch.float32), 4.0).numpy()
    gtq = to_quads(gt_raw)
    qd = to_quads(dec_t)
    tiou = np.array([poly_iou(a, b) for a, b in zip(qd, gtq)])
    out["target_decode"] = {
        "iou_mean": float(tiou.mean()),
        "cov50": float((tiou >= 0.5).mean()),
        "bad": int((tiou < 0.5).sum()),
    }

    # head swap
    model = load_model()
    heads = model.decoder.dec_bbox_head
    hfeat = torch.tensor(z["head_in"], dtype=torch.float32)
    head_modes = {}
    for j in range(len(heads)):
        with torch.no_grad():
            lo = heads[j](hfeat)
            lp = torch.softmax(lo.reshape(N, 4, 33), -1) @ proj_t
        d4 = lp.numpy()
        mw, mh = modes_from_4(d4)
        head_modes[str(j)] = {
            "w_err_lost": float(np.median(mw[lost] - tgt_modew[lost])),
            "h_err_lost": float(np.median(mh[lost] - tgt_modeh[lost])),
            "w_err_kept": float(np.median(mw[kept] - tgt_modew[kept])),
            "h_err_kept": float(np.median(mh[kept] - tgt_modeh[kept])),
        }
    out["head_swap"] = head_modes

    # head readout common-mode direction (last layer weights)
    W = heads[0].layers[-1].weight.detach().numpy().reshape(4, 33, -1)  # [dim, bin, hidden]
    read_w = W[0].mean(0) + W[2].mean(0)   # d0 + d2 -> width common mode
    read_h = W[1].mean(0) + W[3].mean(0)   # d1 + d3 -> height common mode
    feat = z["head_in"]
    out["head_readout"] = {
        "w_proj_lost": float(np.median(feat[lost] @ read_w)),
        "w_proj_kept": float(np.median(feat[kept] @ read_w)),
        "h_proj_lost": float(np.median(feat[lost] @ read_h)),
        "h_proj_kept": float(np.median(feat[kept] @ read_h)),
    }

    # feature norm vs common-mode error
    fnorm = np.linalg.norm(feat, axis=1)
    out["feature_norm_corr"] = {
        "w_lost": float(np.corrcoef(fnorm[lost], pred_modew[lost] - tgt_modew[lost])[0, 1]),
        "h_lost": float(np.corrcoef(fnorm[lost], pred_modeh[lost] - tgt_modeh[lost])[0, 1]),
    }

    # E4.3 query / pre-box observational condition
    pre_short = np.minimum(z["pre_box"][:, 2], z["pre_box"][:, 3])
    pre_aspect = np.maximum(z["pre_box"][:, 2], z["pre_box"][:, 3]) / np.maximum(pre_short, 1e-9)
    out["query_condition"] = {
        "corr_pre_short_w_err": float(np.corrcoef(pre_short[pre], pred_modew[pre] - tgt_modew[pre])[0, 1]),
        "corr_pre_short_h_err": float(np.corrcoef(pre_short[pre], pred_modeh[pre] - tgt_modeh[pre])[0, 1]),
        "corr_pre_aspect_w_err": float(np.corrcoef(pre_aspect[pre], pred_modew[pre] - tgt_modew[pre])[0, 1]),
        "corr_pre_aspect_h_err": float(np.corrcoef(pre_aspect[pre], pred_modeh[pre] - tgt_modeh[pre])[0, 1]),
    }

    # gradient of mode_w+mode_h w.r.t. head input
    hgrad = torch.tensor(z["head_in"], dtype=torch.float32, requires_grad=True)
    logits = heads[0](hgrad).reshape(N, 4, 33)
    probs = torch.softmax(logits, -1)
    d4 = probs @ proj_t
    mode = d4[:, 0] + d4[:, 1] + d4[:, 2] + d4[:, 3]
    grads = torch.autograd.grad(mode.sum(), hgrad)[0].numpy()
    out["gradient"] = {
        "lost_cos_to_kept_mean": float(np.mean(np.sum(grads[lost] * grads[kept].mean(0), 1) /
                                                (np.linalg.norm(grads[lost], axis=1) *
                                                 np.linalg.norm(grads[kept].mean(0)) + 1e-9))),
        "lost_grad_norm": float(np.linalg.norm(grads[lost], axis=1).mean()),
        "kept_grad_norm": float(np.linalg.norm(grads[kept], axis=1).mean()),
        "top_channels": np.argsort(np.abs(grads[lost]).mean(0))[::-1][:16].tolist(),
    }

    # feature ablation / scale on top channels
    top = np.array(out["gradient"]["top_channels"])
    with torch.no_grad():
        base = heads[0](hfeat).reshape(N, 4, 33)
        base_d = (torch.softmax(base, -1) @ proj_t).numpy()
        base_mw, base_mh = modes_from_4(base_d)
        abl = hfeat.clone(); abl[:, top] = 0
        abl_d = (torch.softmax(heads[0](abl).reshape(N, 4, 33), -1) @ proj_t).numpy()
        abl_mw, abl_mh = modes_from_4(abl_d)
        scaled = hfeat * 2.0
        sc_d = (torch.softmax(heads[0](scaled).reshape(N, 4, 33), -1) @ proj_t).numpy()
        sc_mw, sc_mh = modes_from_4(sc_d)
    out["intervention"] = {
        "ablate_top16": {"dw_lost": float(np.median(abl_mw[lost] - base_mw[lost])),
                          "dh_lost": float(np.median(abl_mh[lost] - base_mh[lost]))},
        "scale2": {"dw_lost": float(np.median(sc_mw[lost] - base_mw[lost])),
                   "dh_lost": float(np.median(sc_mh[lost] - base_mh[lost]))},
    }

    # E2.4 controlled readout-direction removal
    u_w = read_w / (np.linalg.norm(read_w) + 1e-9)
    u_h = read_h / (np.linalg.norm(read_h) + 1e-9)

    def run_without(u):
        with torch.no_grad():
            h = hfeat.clone()
            pr = (h @ torch.tensor(u, dtype=torch.float32)).unsqueeze(1)
            h = h - pr * torch.tensor(u, dtype=torch.float32).unsqueeze(0)
            d = (torch.softmax(heads[0](h).reshape(N, 4, 33), -1) @ proj_t).numpy()
        return modes_from_4(d)

    nw_mw, nw_mh = run_without(u_w)
    nh_mw, nh_mh = run_without(u_h)
    out["readout_ablation"] = {
        "remove_width_dir": {"dw_lost": float(np.median(nw_mw[lost] - base_mw[lost])),
                             "dh_lost": float(np.median(nw_mh[lost] - base_mh[lost]))},
        "remove_height_dir": {"dw_lost": float(np.median(nh_mw[lost] - base_mw[lost])),
                              "dh_lost": float(np.median(nh_mh[lost] - base_mh[lost]))},
    }

    # E2.5 input normalization
    with torch.no_grad():
        ln = hfeat / (hfeat.norm(dim=1, keepdim=True) + 1e-9)
        ln_d = (torch.softmax(heads[0](ln).reshape(N, 4, 33), -1) @ proj_t).numpy()
        ln_mw, ln_mh = modes_from_4(ln_d)
    out["normalization"] = {
        "w_err_lost": float(np.median(ln_mw[lost] - tgt_modew[lost])),
        "h_err_lost": float(np.median(ln_mh[lost] - tgt_modeh[lost])),
        "w_err_kept": float(np.median(ln_mw[kept] - tgt_modew[kept])),
        "h_err_kept": float(np.median(ln_mh[kept] - tgt_modeh[kept])),
    }

    # E2 controlled feature controls: shuffle and random features
    rng = np.random.default_rng(0)
    with torch.no_grad():
        perm = rng.permutation(N)
        hs = hfeat[perm]
        sh_d = (torch.softmax(heads[0](hs).reshape(N, 4, 33), -1) @ proj_t).numpy()
        sh_mw, sh_mh = modes_from_4(sh_d)
        rand = torch.randn_like(hfeat) * hfeat.std(0, keepdim=True) + hfeat.mean(0, keepdim=True)
        rd_d = (torch.softmax(heads[0](rand).reshape(N, 4, 33), -1) @ proj_t).numpy()
        rd_mw, rd_mh = modes_from_4(rd_d)
    out["feature_controls"] = {
        "real_lost_med": [float(np.median(pred_modew[lost])), float(np.median(pred_modeh[lost]))],
        "shuffle_lost_med": [float(np.median(sh_mw[lost])), float(np.median(sh_mh[lost]))],
        "random_lost_med": [float(np.median(rd_mw[lost])), float(np.median(rd_mh[lost]))],
        "shuffle_all_mean": [float(sh_mw.mean()), float(sh_mh.mean())],
        "random_all_mean": [float(rd_mw.mean()), float(rd_mh.mean())],
    }

    # geometry groups
    out["geometry"] = {}
    for name, m in [("<16", short < 16), ("16-32", (short >= 16) & (short < 32)),
                    (">=32", short >= 32)]:
        mm = m & pre
        out["geometry"][name] = {
            "n": int(mm.sum()),
            "lost_rate": float(np.mean(il[mm] < 0.5)) if mm.any() else None,
            "w_err": float(np.median(pred_modew[mm] - tgt_modew[mm])) if mm.any() else None,
            "h_err": float(np.median(pred_modeh[mm] - tgt_modeh[mm])) if mm.any() else None,
        }
    # pre IoU bins
    out["pre_iou"] = {}
    for name, m in [("0.5-0.6", (ip >= 0.5) & (ip < 0.6)), ("0.6-0.7", (ip >= 0.6) & (ip < 0.7)),
                    (">=0.7", ip >= 0.7)]:
        out["pre_iou"][name] = {
            "n": int(m.sum()), "lost_rate": float(np.mean(il[m] < 0.5)) if m.any() else None,
            "w_err": float(np.median(pred_modew[m] - tgt_modew[m])) if m.any() else None,
            "h_err": float(np.median(pred_modeh[m] - tgt_modeh[m])) if m.any() else None,
        }

    # aspect / angle groups
    aspect = np.maximum(gt[:, 2], gt[:, 3]) / np.maximum(np.minimum(gt[:, 2], gt[:, 3]), 1e-9)
    angle = gt[:, 4]
    out["aspect"] = {}
    for name, m in [("<1.5", aspect < 1.5), ("1.5-3", (aspect >= 1.5) & (aspect < 3)), (">=3", aspect >= 3)]:
        mm = m & pre
        out["aspect"][name] = {
            "n": int(mm.sum()),
            "lost_rate": float(np.mean(il[mm] < 0.5)) if mm.any() else None,
            "w_err": float(np.median(pred_modew[mm] - tgt_modew[mm])) if mm.any() else None,
            "h_err": float(np.median(pred_modeh[mm] - tgt_modeh[mm])) if mm.any() else None,
        }
    out["angle"] = {}
    for name, m in [("0-30deg", angle < np.pi / 6), ("30-60deg", (angle >= np.pi / 6) & (angle < np.pi / 3)),
                    ("60-90deg", angle >= np.pi / 3)]:
        mm = m & pre
        out["angle"][name] = {
            "n": int(mm.sum()),
            "lost_rate": float(np.mean(il[mm] < 0.5)) if mm.any() else None,
            "w_err": float(np.median(pred_modew[mm] - tgt_modew[mm])) if mm.any() else None,
            "h_err": float(np.median(pred_modeh[mm] - tgt_modeh[mm])) if mm.any() else None,
        }

    # class stratification
    out["class"] = {}
    for c in sorted(set(z["cls"])):
        m = pre & (z["cls"] == c)
        if m.sum() < 20:
            continue
        out["class"][c] = {
            "n": int(m.sum()),
            "lost_rate": float(np.mean(il[m] < 0.5)),
            "w_err": float(np.median(pred_modew[m] - tgt_modew[m])),
            "h_err": float(np.median(pred_modeh[m] - tgt_modeh[m])),
        }

    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False, indent=2)[:4000])
    print("wrote", OUT)


if __name__ == "__main__":
    main()
