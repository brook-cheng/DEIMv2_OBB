#!/usr/bin/env python3
"""Assemble the frozen-checkpoint failure-chain tables (JSON + Markdown).

Reads only artifacts under out/dota_study/90ep_chain and the existing 90-epoch
official AP JSONs; no inference and no training.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
OUT = REPO / "out/dota_study/90ep_chain"
Q = REPO / "out/dota_study/q_supplement"
LABELS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
MODELS = ["sfz", "d1_sch1", "d1_sch2", "d2_tinyformer", "d3_qrefiner", "d5_dpgs"]
CKPTS = ["last", "best2"]
STAGES = ["E", "R", "pre", "L0", "L1", "L2", "L3", "L4", "L5", "final"]
FUNNEL_STAGES = ["E", "R", "pre", "L0", "L1", "L2", "L3", "L4", "L5", "final"]


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def pct(x):
    return "–" if x is None else f"{100.0 * float(x):.2f}"


def fp(x, nd=2):
    return "–" if x is None else f"{float(x):+.{nd}f}"


def ci(lo, hi, scale=100.0, nd=2):
    if lo is None or hi is None:
        return "–"
    return f"[{scale * float(lo):+.{nd}f}, {scale * float(hi):+.{nd}f}]"


def md_table(headers, rows):
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "| " + " | ".join("---" for _ in headers) + " |"]
    for r in rows:
        out.append("| " + " | ".join(str(x) for x in r) + " |")
    return "\n".join(out)


def main():
    summary = load(OUT / "aggregates/summary.json")
    boot = load(OUT / "aggregates/bootstrap.json")
    apboot = load(OUT / "aggregates/ap_bootstrap.json")
    apmeta = load(OUT / "aggregates/ap_bootstrap_meta.json")
    bmeta = load(OUT / "aggregates/bootstrap_meta.json")
    cond = load(OUT / "aggregates/conditional.json")
    base = load(OUT / "baseline_anchor.json")
    parity_p1 = load(OUT / "parity_p1.json")
    parity_p2 = load(OUT / "parity_p2_sfz_last/result.json")
    p3 = load(OUT / "p3_checks.json")

    # ---- official 90-epoch AP JSONs (existing evidence; do not recompute)
    official = {}
    for m in MODELS + ["yolo11x_obb"]:
        tags = ["best", "last"] if m == "yolo11x_obb" else ["best2", "last"]
        for tag in tags:
            p = Q / f"ap_ap_cls6_90ep_{m}_{tag}_sixbins.json"
            if not p.exists():
                continue
            j = load(p)
            official[f"{m}__{tag}"] = {
                "overall": j["overall"],
                "by_size": j["by_size"],
                "n_pred_by_size": {l: j["by_size"][l].get("n_pred") for l in LABELS},
            }

    # ---- tables
    ap_ci_rows = []
    for m in MODELS[1:]:
        for ck in CKPTS:
            key = f"{m}__{ck}__vs__sfz"
            if key not in apboot:
                continue
            for metric in ("overall_AP50", "overall_AP75", "overall_mAP50_95"):
                e = apboot[key][metric]
                ap_ci_rows.append({
                    "model": m, "ckpt": ck, "metric": metric,
                    "point_model": e["point_model"], "point_base": e["point_base"],
                    "point_diff": e["point_diff"], "ci95_diff": e["ci95_diff"],
                    "boot_diff_mean": e.get("boot_diff_mean"),
                    "excludes_zero": bool(e["ci95_diff"][0] > 0 or e["ci95_diff"][1] < 0),
                })
    six_ci_rows = []
    for m in MODELS[1:]:
        for ck in CKPTS:
            key = f"{m}__{ck}__vs__sfz"
            if key not in apboot:
                continue
            for lab in LABELS:
                e = apboot[key][f"size_AP50_{lab}"]
                six_ci_rows.append({
                    "model": m, "ckpt": ck, "bin": lab,
                    "point_model": e["point_model"], "point_base": e["point_base"],
                    "point_diff": e["point_diff"], "ci95_diff": e["ci95_diff"],
                    "boot_diff_mean": e.get("boot_diff_mean"),
                    "excludes_zero": bool(e["ci95_diff"][0] > 0 or e["ci95_diff"][1] < 0),
                })

    # funnel by model/ckpt (summary already has all stages; keep by_bin)
    funnel = {}
    for m in MODELS:
        for ck in CKPTS:
            if ck not in summary.get(m, {}):
                continue
            funnel[f"{m}__{ck}"] = summary[m][ck]["funnel"]

    # funnel deltas with CI from bootstrap.json
    funnel_delta = []
    scopes = ["all", "<8", "[8,16)", "b0", "b1", "b2", "b3", "b4", "b5"]
    for m in MODELS[1:]:
        for ck in CKPTS:
            key = f"{m}__{ck}__vs__sfz"
            if key not in boot:
                continue
            for st in FUNNEL_STAGES:
                for sc in scopes:
                    k = f"cov_{st}_{sc}"
                    if k not in boot[key]:
                        continue
                    e = boot[key][k]
                    funnel_delta.append({
                        "model": m, "ckpt": ck, "stage": st, "scope": sc,
                        "point_model": e["point_model"], "point_base": e["point_base"],
                        "point_diff": e["point_diff"], "ci95_diff": e["ci95_diff"],
                        "excludes_zero": bool(e["ci95_diff"][0] > 0 or e["ci95_diff"][1] < 0),
                    })

    # mechanism scalar comparison (summary) and bootstrap CI if available
    mechanism = {}
    for m in MODELS:
        for ck in CKPTS:
            if ck not in summary.get(m, {}):
                continue
            run = summary[m][ck]
            ent = {"scalars": run.get("mechanism_scalars", {})}
            for extra in ("d1_sch2_gt_mechanism", "d1_sch2_nmod"):
                if extra in run:
                    ent[extra] = run[extra]
            mechanism[f"{m}__{ck}"] = ent
    mech_boot = {}
    for m in MODELS[1:]:
        for ck in CKPTS:
            key = f"{m}__{ck}__vs__sfz"
            if key in boot:
                mech_boot[f"{m}__{ck}"] = {k: v for k, v in boot[key].items()
                                           if k.startswith("m_") or k.startswith("q_") or k.startswith("g_")}

    # GT / pred / query outcomes
    outcomes = {}
    for m in MODELS:
        for ck in CKPTS:
            if ck in summary.get(m, {}):
                r = summary[m][ck]
                outcomes[f"{m}__{ck}"] = {
                    "gt_final_outcomes": r.get("gt_final_outcomes"),
                    "pred_outcomes": r.get("pred_outcomes"),
                    "query_final_outcomes": r.get("query_final_outcomes"),
                }
    token_support = {}
    selection = {}
    for m in MODELS:
        for ck in CKPTS:
            if ck in summary.get(m, {}):
                token_support[f"{m}__{ck}"] = summary[m][ck].get("token_support")
                selection[f"{m}__{ck}"] = summary[m][ck].get("selection")

    # conditional
    cond_table = {}
    cond_keys = ["enc_fail", "R_drop_given_E", "pre_drop_given_R", "L0_drop_given_pre",
                 "final_lost_given_L0", "final_lost_given_E", "final_fail", "final_TP",
                 "TP_given_final_cov", "TP_given_E_cov", "recovery_pre_after_Efail",
                 "recovery_L0_after_prefail", "recovery_final_after_L0fail",
                 "recovery_TP_after_Efail", "pre_cov_given_Efail"]
    for key, d in cond.items():
        cond_table[key] = {ck: {sc: {"num": d[ck][sc]["num"], "den": d[ck][sc]["den"],
                                     "rate": d[ck][sc]["rate"], "ci95": d[ck][sc]["ci95"]}
                                for sc in ["all", "<8", "[8,16)", "[16,32)", "[8,12)", "[12,16)"]
                                if sc in d[ck]}
                           for ck in cond_keys if ck in d and isinstance(d[ck], dict)}

    # counterfactual arms
    cf = {}
    for p in sorted((OUT / "cf").glob("cf_*.json")):
        j = load(p)
        cf[p.stem] = {
            "name": j.get("name"), "model": j.get("model"), "ckpt": j.get("ckpt"),
            "mode": j.get("mode"), "value": j.get("value"),
            "n_patches": j.get("n_patches"), "overall": j.get("overall"),
            "by_size": j.get("by_size"), "e_coverage": j.get("e_coverage"),
        }
    # lone smoke files (for early reading; mark smoke)
    cf_smoke = {}
    for p in sorted((OUT / "cf_smoke").glob("cf_*.json")):
        j = load(p)
        if j.get("n_patches", 0) <= 8:
            cf_smoke[p.stem] = {"n_patches": j.get("n_patches"), "overall": j.get("overall")}

    # probes
    probes = {}
    for name in ("d5_rescue", "d1_sch1_hf", "d1_sch2_density"):
        p = OUT / "probes" / f"{name}.json"
        if p.exists():
            probes[name] = load(p)

    tables = {
        "meta": {
            "n_patches": int(base["n_patches"]),
            "n_gt": int(base["n_gt"]),
            "bin_counts": base["bin_counts"],
            "clusters": int(bmeta["n_clusters"]),
            "n_boot": int(bmeta["n_boot"]),
            "rng_seed": int(bmeta["rng_seed"]),
            "ap_bootstrap_meta": apmeta,
            "chain_bootstrap_meta": bmeta,
            "protocol": {
                "official_overall": "engine.eval.dota_eval: ProbIoU matching, COCO 101-point AP, all GT incl. difficult",
                "official_six_bin": "eval_patch.eval_stratified: ProbIoU, GT short-side bins, out-of-range GT ignore",
                "funnel": "extraction shadow_forward; exact convex-polygon IoU; >0.5 same/any-class coverage at GT level; non-difficult GT; box stage independent coverage (not a strict exclusive cascade)",
                "qc": "P1/P2/P3 results; P2 shadow batch8 vs reference batch4 numeric note",
            },
            "parity": {
                "p1_all_ok": all(bool(r.get("ok")) for r in parity_p1) if isinstance(parity_p1, list) else parity_p1.get("all_ok"),
                "p1_n": len(parity_p1) if isinstance(parity_p1, list) else len(parity_p1.get("results", parity_p1.get("runs", []))),
                "p2_overall": parity_p2.get("overall"),
                "p3": p3,
            },
        },
        "official_ap": official,
        "ap_bootstrap_ci": ap_ci_rows,
        "ap_bootstrap_six_bin_ci": six_ci_rows,
        "funnel_by_model": funnel,
        "funnel_delta_ci": funnel_delta,
        "conditional": cond_table,
        "gt_pred_query_outcomes": outcomes,
        "token_support": token_support,
        "selection": selection,
        "mechanism": mechanism,
        "mechanism_bootstrap": mech_boot,
        "counterfactual": cf,
        "probes": probes,
        "baseline_anchor": base,
    }
    (OUT / "final_tables.json").write_text(json.dumps(tables, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---------- Markdown summary tables
    L = []
    L.append("# 90-epoch 已完成方案失效链与机制签名：数据表（自动生成）\n")
    L.append(f"- 数据：small_cls6 val 2,525 patches；非 difficult GT {tables['meta']['n_gt']}；"
             f"bins {tables['meta']['bin_counts']}；cluster(orig_id)={tables['meta']['clusters']}，"
             f"B={tables['meta']['n_boot']}，seed={tables['meta']['rng_seed']}。\n")
    L.append("- 口径：overall 与六档为官方 ProbIoU 评测（复用 90ep JSON；AP bootstrap 用 shard 预测重算）；"
             "漏斗覆盖率/final outcome 为精确凸多边形 IoU 口径，二者不可混算。\n")
    L.append("## 表1 官方 90-epoch overall / 六档 AP50（%）\n")
    rows = []
    for m in MODELS + ["yolo11x_obb"]:
        tags = ["best", "last"] if m == "yolo11x_obb" else ["best2", "last"]
        for tag in tags:
            o = official.get(f"{m}__{tag}")
            if not o:
                continue
            ov = o["overall"]
            rows.append([m, tag, pct(ov["AP50"]), pct(ov["AP75"]), pct(ov["mAP50_95"]),
                         pct(ov.get("precision")), pct(ov.get("recall"))] +
                        [pct(o["by_size"][l]["mAP50"]) for l in LABELS])
    L.append(md_table(["model", "ckpt", "AP50", "AP75", "mAP50-95", "P", "R"] +
                      [f"AP50 {l}" for l in LABELS], rows))
    L.append("\nYOLO11x-OBB 仅作外部参照，不参与 DEIM 配对差或漏斗。\n")
    L.append("## 表2 overall 配对差（model − baseline，同一 ckpt；cluster bootstrap 95% CI，pp）\n")
    rows = []
    for r in ap_ci_rows:
        rows.append([r["model"], r["ckpt"], r["metric"].replace("overall_", ""),
                     pct(r["point_model"]), pct(r["point_base"]), fp(100 * r["point_diff"]),
                     ci(*r["ci95_diff"]), "是" if r["excludes_zero"] else "否"])
    L.append(md_table(["model", "ckpt", "metric", "model %", "base %", "diff pp", "95% CI pp", "CI≠0"], rows))
    L.append("\n## 表3 六档 AP50 配对差（model − baseline，pp；CI 为 cluster bootstrap）\n")
    rows = []
    for r in six_ci_rows:
        rows.append([r["model"], r["ckpt"], r["bin"], pct(r["point_model"]), pct(r["point_base"]),
                     fp(100 * r["point_diff"]), ci(*r["ci95_diff"]), "是" if r["excludes_zero"] else "否"])
    L.append(md_table(["model", "ckpt", "bin", "model", "base", "diff pp", "95% CI pp", "CI≠0"], rows))
    L.append("\n## 表4 逐级覆盖率（精确多边形 IoU≥0.5；GT 级；%）— last\n")
    rows = []
    for m in MODELS:
        f = funnel.get(f"{m}__last", {})
        for st in FUNNEL_STAGES:
            if st not in f:
                continue
            e = f[st]
            rows.append([m, st, pct(e.get("covered_rate_all")), pct(e.get("mean_iou_all")),
                         pct(e.get("covered_rate_<8")), pct(e.get("covered_rate_[8,16)")),
                         pct(e["by_bin"]["[16,24)"]["covered_rate"]) + " / " +
                         pct(e["by_bin"]["[24,32)"]["covered_rate"]),
                         pct(e["by_bin"][">=32"]["covered_rate"])])
    L.append(md_table(["model", "stage", "cov all", "mIoU all", "cov <8", "cov [8,16)",
                       "cov [16,24)/[24,32)", "cov >=32"], rows))
    L.append("\n## 表5 逐级覆盖率配对差（model − baseline，last；pp；95% CI）\n")
    rows = []
    for r in funnel_delta:
        if r["ckpt"] != "last" or r["scope"] not in ("all", "b0", "b1"):
            continue
        if r["stage"] not in ("E", "R", "pre", "L0", "L5", "final"):
            continue
        rows.append([r["model"], r["stage"], r["scope"], pct(r["point_model"]), pct(r["point_base"]),
                     fp(100 * r["point_diff"]), ci(*r["ci95_diff"]), "是" if r["excludes_zero"] else "否"])
    L.append(md_table(["model", "stage", "scope", "model", "base", "diff pp", "95% CI pp", "CI≠0"], rows))
    L.append("\n## 表6 条件失效链（last；rate %，95% CI）\n")
    rows = []
    for key in [f"{m}__last" for m in MODELS]:
        if key not in cond:
            continue
        d = cond[key]
        for ck in ["enc_fail", "R_drop_given_E", "pre_drop_given_R", "L0_drop_given_pre",
                   "final_lost_given_L0", "final_lost_given_E", "recovery_TP_after_Efail"]:
            if ck not in d:
                continue
            for sc in ("all", "<8", "[8,16)", "[16,32)"):
                if sc not in d[ck]:
                    continue
                e = d[ck][sc]
                rows.append([key.replace("__last", ""), ck, sc, pct(e["rate"]),
                             f"{e['num']}/{e['den']}",
                             f"[{100*e['ci95'][0]:.2f}, {100*e['ci95'][1]:.2f}]"])
    L.append(md_table(["model", "conditional", "scope", "rate %", "num/den", "95% CI %"], rows))
    L.append("\n## 表7 GT 最终结局（last，%；TP/CLASS/LOC/MISS 为 GT 级精确多边形口径）\n")
    rows = []
    for m in MODELS:
        g = outcomes.get(f"{m}__last", {}).get("gt_final_outcomes")
        if not g:
            continue
        for sc in ["all"] + LABELS:
            if sc == "all":
                rows.append([m, sc, pct(g["TP"]["rate"]), pct(g["CLASS"]["rate"]),
                             pct(g["LOC"]["rate"]), pct(g["MISS"]["rate"])])
            else:
                b = g["TP"]["by_bin"][sc]
                c = g["CLASS"]["by_bin"][sc]
                l = g["LOC"]["by_bin"][sc]
                mi = g["MISS"]["by_bin"][sc]
                rows.append([m, sc, pct(b["rate"]), pct(c["rate"]), pct(l["rate"]), pct(mi["rate"])])
    L.append(md_table(["model", "scope", "TP %", "CLASS %", "LOC %", "MISS %"], rows))
    L.append("\n## 表8 选择与 token 支撑（last）\n")
    rows = []
    for m in MODELS:
        sel = selection.get(f"{m}__last", {})
        ts = token_support.get(f"{m}__last", {})
        t = ts.get("by_bin", {}).get("<8", {})
        rows.append([m,
                     pct(sel.get("level_fraction", {}).get("0")),
                     pct(sel.get("level_fraction", {}).get("1")),
                     pct(sel.get("level_fraction", {}).get("2")),
                     f"{sel.get('tiny_prior_fraction', float('nan')):.3f}",
                     f"{sel.get('tiny_mask_count_per_patch', 0):.1f}",
                     pct(ts.get("vit_centers_zero_frac")),
                     pct(t.get("vit_centers_zero_frac")),
                     f"{ts.get('vit_centers_in_gt_mean', float('nan')):.3f}",
                     f"{t.get('vit_centers_in_gt_mean', float('nan')):.3f}",
                     f"{ts.get('selected_centers_in_gt_mean', float('nan')):.3f}",
                     f"{t.get('selected_centers_in_gt_mean', float('nan')):.3f}"])
    L.append(md_table(["model", "P3", "P4", "P5", "tiny prior frac", "tiny mask/patch",
                       "zero-center all", "zero-center <8", "centers/GT all", "centers/GT <8",
                       "sel-centers/GT all", "sel-centers/GT <8"], rows))
    L.append("\n## 表9 预测端错误构成（last；官方 top-300，per patch）\n")
    rows = []
    for m in MODELS:
        p = outcomes.get(f"{m}__last", {}).get("pred_outcomes")
        if not p:
            continue
        rows.append([m, f"{p['TP']['per_patch']:.2f}", f"{p['CLASS']['per_patch']:.2f}",
                     f"{p['LOC']['per_patch']:.2f}", f"{p['DUP']['per_patch']:.2f}",
                     f"{p['BG']['per_patch']:.2f}", f"{p['high_bg']['per_patch']:.2f}",
                     f"{p['eligible_per_patch']:.2f}", f"{p['score_mean']:.3f}"])
    L.append(md_table(["model", "TP", "CLASS", "LOC", "DUP", "BG", "high-BG≥0.5", "eligible≥0.01", "eligible score mean"], rows))
    L.append("\n## 表10 机制标量（summary；last 与 best2 的 mean）\n")
    rows = []
    for k in sorted(mech_boot):
        for name, e in mech_boot[k].items():
            if name == "q_delta_c_rel":
                continue
            pm = e.get("point_model")
            ci_m = e.get("ci95_model")
            rows.append([k, name, "–" if pm is None else f"{pm:.4f}", "–" if not ci_m else f"[{ci_m[0]:.4f}, {ci_m[1]:.4f}]"])
    L.append(md_table(["model__ckpt", "metric", "mean (model)", "cluster-boot 95% CI (model)"], rows))
    L.append("\n## 表11 同权重反事实臂（全量 2,525 patches；官方 ProbIoU 口径）\n")
    if cf:
        rows = []
        for k, c in cf.items():
            o = c["overall"]
            rows.append([k, c.get("model"), c.get("mode"), c.get("value"),
                         pct(o.get("AP50")), pct(o.get("AP75")), pct(o.get("mAP50_95")),
                         pct(c["e_coverage"].get("coverage")) if c.get("e_coverage") else "–"])
        L.append(md_table(["arm", "model", "mode", "value", "AP50", "AP75", "mAP50-95", "E cov"], rows))
    else:
        L.append("_CF 尚未完成_\n")
    L.append("\n## 表12 探针摘要\n")
    if probes:
        L.append("```json")
        L.append(json.dumps(probes, ensure_ascii=False, indent=1)[:12000])
        L.append("```")
    else:
        L.append("_探针尚未完成_\n")
    (OUT / "final_tables.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("wrote", OUT / "final_tables.json", "and", OUT / "final_tables.md", flush=True)


if __name__ == "__main__":
    main()
