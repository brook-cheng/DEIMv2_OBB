#!/usr/bin/env python3
"""M0 P3 invariance checks on 4 patches (local RTX 4060 Ti, no training)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import torch

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
HERE = Path(__file__).resolve().parent
EVAL_DIR = REPO / "out/dota_study/q_supplement/eval168_stage"
for p in (str(REPO), str(EVAL_DIR), str(HERE), str(REPO / "tools/analysis/dota_study/smallobj_infer")):
    if p not in sys.path:
        sys.path.insert(0, p)
import common as cm
from shadow_forward import load_shadow
from counterfactual_eval import apply_cf

OUT = REPO / "out/dota_study/90ep_chain"
IMG_DIR = Path("/mnt/d/cx/thired/out/yolo_teacher/dataset/small_cls6_16cls/val/images")
GT_DIR = Path("/mnt/d/cx/thired/small_cls6_handoff/labels/val_1024/labelTxt")
cm.REPO = REPO
cm.VAL_IMG_DIR = IMG_DIR
cm.VAL_PATCH_GT = GT_DIR
cm.CLASSES_FILE = REPO / "configs/dota15/classes.txt"
cm.CLASSES_FILE = REPO / "configs/custom_obb/dota15/classes.txt"

def sample_files(n=4):
    stems = sorted(p.stem for p in GT_DIR.glob("*.txt"))[:n]
    return [next(IMG_DIR.glob(s + ".*")) for s in stems]

def run(sm, files, bs=4):
    x, sizes = [], []
    for f in files:
        r = cm.preprocess_path(f, sm.size_hw)
        x.append(r[0]); sizes.append(r[1])
    xt = torch.stack(x); st = torch.tensor(sizes, dtype=torch.float32)
    labels, boxes, scores, tr = sm.forward_batch(xt, st)
    return labels, boxes, scores, tr

reg = json.loads((HERE / "registry_90ep.json").read_text())
models = reg.get("models", reg)
files = sample_files(4)
res = {"patches": [f.stem for f in files], "checks": {}}

# --- d3: s=0 must leave E selection and E boxes bit-identical to official ---
sm3 = load_shadow(models["d3_qrefiner"], "last")
l0, b0, s0, t0 = run(sm3, files)
info = apply_cf(sm3, "d3_scale", 0.0)
l1, b1, s1, t1 = run(sm3, files)
e0 = t0["e_boxes"]; e1 = t1["e_boxes"]
sel_same = all(torch.equal(t0["selection"]["sel_ind"][i], t1["selection"]["sel_ind"][i]) for i in range(e0.shape[0]))
dcc = {
    "mode": "d3_scale=0", "cf_info": info,
    "E_boxes_max_abs_diff": float((e0 - e1).abs().max()) if e0 is not None and e1 is not None else None,
    "selection_sel_ind_equal": bool(sel_same),
    "decoder_output_boxes_max_abs_diff": float((b0.float() - b1.float()).abs().max()),
    "decoder_output_scores_max_abs_diff": float((s0.float() - s1.float()).abs().max()),
    "pass_E_unchanged": bool(e0 is not None and e1 is not None and float((e0-e1).abs().max()) == 0.0),
}
res["checks"]["d3"] = dcc
print("P3 d3", {k: dcc[k] for k in ("E_boxes_max_abs_diff", "selection_sel_ind_equal", "decoder_output_boxes_max_abs_diff", "pass_E_unchanged")}, flush=True)
del sm3; torch.cuda.empty_cache()

# --- d5: official r=.25; off vs r=0 selection sets equal; official quota group exists ---
sm5 = load_shadow(models["d5_dpgs"], "last")
lo, bo, so, to = run(sm5, files)
selo = to["selection"]
grp = selo["sel_group"]
official = {
    "tiny_group_count_per_patch": grp.eq(1).sum(1).tolist(),
    "remainder_group_count_per_patch": grp.eq(2).sum(1).tolist(),
    "quota_tiny_count": selo["quota_tiny_count"].tolist() if "quota_tiny_count" in selo else None,
    "tiny_mask_total": float(selo["tiny_mask"].sum()) if "tiny_mask" in selo else None,
}
apply_cf(sm5, "d5_off", None)
_, boff, soff, toff = run(sm5, files)
# Raw allocator branch with enabled=True, ratio=0: still excludes
# anchor-invalid tokens and therefore differs from the true no-quota path.
sm5.model.decoder.tiny_query_quota_enabled = True
sm5.model.decoder.tiny_query_ratio = 0.0
_, braw, sraw, traw = run(sm5, files)
raw_sets_equal = True
raw_diff_total = 0
for i in range(len(files)):
    sa = set(toff["selection"]["sel_ind"][i].tolist())
    sb = set(traw["selection"]["sel_ind"][i].tolist())
    raw_sets_equal &= (sa == sb)
    raw_diff_total += len(sa - sb)
# Clean r=0 arm: explicitly disabled quota (counterfactual_eval handles it).
apply_cf(sm5, "d5_ratio", 0.0)
_, br0, sr0, tr0 = run(sm5, files)
sets_equal = True
exact_equal = True
for i in range(len(files)):
    a = torch.sort(toff["selection"]["sel_ind"][i]).values
    b = torch.sort(tr0["selection"]["sel_ind"][i]).values
    sets_equal &= bool(torch.equal(a, b))
    exact_equal &= bool(torch.equal(toff["selection"]["sel_ind"][i], tr0["selection"]["sel_ind"][i]))
grp0 = tr0["selection"]["sel_group"]
d5c = {
    "official_r025": official,
    "off_sel_group_unique": torch.unique(toff["selection"]["sel_group"]).tolist(),
    "r0_sel_group_unique": torch.unique(grp0).tolist(),
    "raw_allocator_r0_vs_off_sets_equal": bool(raw_sets_equal),
    "raw_allocator_r0_vs_off_diff_tokens_total": int(raw_diff_total),
    "raw_allocator_r0_note": "enabled=True & ratio=0 uses allocator.valid (excludes anchor-invalid tokens); differs from baseline _select_topk no-quota path; M4 r=0 arm uses enabled=False",
    "off_vs_r0_selection_sets_equal": bool(sets_equal),
    "off_vs_r0_selection_order_equal": bool(exact_equal),
    "off_vs_r0_output_boxes_max_abs_diff": float((boff.float() - br0.float()).abs().max()),
    "pass": bool(sets_equal and official["tiny_group_count_per_patch"] == [75, 75, 75, 75]),
}
res["checks"]["d5"] = d5c
print("P3 d5", {k: d5c[k] for k in ("official_r025", "off_vs_r0_selection_sets_equal", "off_vs_r0_selection_order_equal", "off_vs_r0_output_boxes_max_abs_diff", "pass")}, flush=True)
del sm5; torch.cuda.empty_cache()

# --- d1_sch2: grid shape, bounds, finiteness ---
sm2 = load_shadow(models["d1_sch2"], "last")
l2, b2, s2, t2 = run(sm2, files)
g = t2["sch2_batch"]["grid"]
dens = t2["sch2_batch"]["density"]
detj = t2["sch2_batch"]["detj"]
sch2c = {
    "grid_shape": list(g.shape),
    "density_shape": list(dens.shape),
    "grid_gx_minmax": [float(g[:, 0].min()), float(g[:, 0].max())],
    "grid_gy_minmax": [float(g[:, 1].min()), float(g[:, 1].max())],
    "grid_finite": bool(torch.isfinite(g).all()),
    "density_finite_nonneg": bool(torch.isfinite(dens).all() and float(dens.min()) >= 0.0),
    "detj_finite": bool(torch.isfinite(detj).all()),
    "detj_min": float(detj.min()),
    "frac_fold": float(t2["sch2"]["frac_fold"].mean()),
    "pass_shape": bool(g.shape[0] == 4 and g.shape[1] == 2 and g.shape[2] == 1024 and g.shape[3] == 1024),
    "pass_bounds": bool(float(g[:, 0].min()) >= -1.0 and float(g[:, 0].max()) <= 1.0 and float(g[:, 1].min()) >= -1.0 and float(g[:, 1].max()) <= 1.0),
    "pass_finite": bool(torch.isfinite(g).all() and torch.isfinite(dens).all() and torch.isfinite(detj).all()),
}
sch2c["pass"] = bool(sch2c["pass_shape"] and sch2c["pass_bounds"] and sch2c["pass_finite"])
res["checks"]["d1_sch2"] = sch2c
print("P3 d1_sch2", {k: sch2c[k] for k in ("grid_shape", "grid_gx_minmax", "grid_gy_minmax", "pass_shape", "pass_bounds", "pass_finite", "pass")}, flush=True)
res["P3_ALL_OK"] = bool(dcc["pass_E_unchanged"] and d5c["pass"] and sch2c["pass"])
(OUT / "p3_checks.json").write_text(json.dumps(res, ensure_ascii=False, indent=2, default=float))
print("P3_ALL_OK", res["P3_ALL_OK"], flush=True)
