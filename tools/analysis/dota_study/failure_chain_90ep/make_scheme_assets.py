#!/usr/bin/env python3
"""Build per-scheme figures and fact tables for the five scheme reports.

Reads only already-produced aggregate JSON/NPZ and probe outputs; no inference.
Writes docs/engineering/assets/20261231_scheme_reports/.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO = Path("/mnt/d/cx/thired/deimv2_daod")
R = REPO / "out/dota_study/90ep_chain"
OLD = REPO / "docs/engineering/assets/20261230_90ep_chain"
OUT = REPO / "docs/engineering/assets/20261231_scheme_reports"
Q = REPO / "out/dota_study/q_supplement"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = [
    ("d1_sch1", "d1_sch1 LtR（ResizerNet 输入重采样）"),
    ("d1_sch2", "d1_sch2 LtD（ResamplerNet 可变形采样）"),
    ("d2_tinyformer", "d2_tinyformer PBM（4 尺度 F2 + PBM 编码器）"),
    ("d3_qrefiner", "d3_qrefiner QCR（QueryContextRefiner）"),
    ("d5_dpgs", "d5_dpgs DPGS（Dynamic Tiny Query Quota）"),
]
KEY_TO_MODEL = {m: m for m, _ in MODELS}
BINS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]
STAGES = ["E", "R", "pre", "L0", "L1", "L2", "L3", "L4", "L5", "final"]
AP_METRICS = [
    ("overall_AP50", "AP50"),
    ("overall_AP75", "AP75"),
    ("overall_mAP50_95", "mAP50-95"),
] + [(f"size_AP50_{b}", f"AP50 {b}") for b in BINS]

S = json.loads((R / "aggregates/summary.json").read_text())
BOOT = json.loads((R / "aggregates/bootstrap.json").read_text())
APBOOT = json.loads((OLD / "ap_bootstrap.json").read_text())
BH = json.loads((OLD / "bh_fdr.json").read_text())
COND = json.loads((OLD / "conditional.json").read_text())
QT = json.loads((OLD / "query_traj_summary.json").read_text())

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "figure.dpi": 150,
    "savefig.bbox": "tight",
})

COL_BASE = "#4C566A"
COL_MODEL = "#2F855A"
COL_ALT = "#C05621"


def pct(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{100.0 * x:.{nd}f}"


def pp(x, nd=2):
    if x is None or (isinstance(x, float) and not np.isfinite(x)):
        return "—"
    return f"{100.0 * x:+.{nd}f}"


def ci_str(ci, nd=2):
    if not ci:
        return "—"
    return f"[{100.0 * ci[0]:+.{nd}f}, {100.0 * ci[1]:+.{nd}f}]"


def get_ap(model, tag):
    return json.loads((Q / f"ap_ap_cls6_90ep_{model}_{tag}_sixbins.json").read_text())


def apboot_entry(model, tag):
    return APBOOT[f"{model}__{tag}__vs__sfz"]


def bh_ap(model, tag, metric):
    return BH["ap"][f"{model}__{tag}__vs__sfz::{metric}"]


def bh_fun(model, tag, metric):
    return BH["funnel"][f"{model}__{tag}__vs__sfz::{metric}"]


def boot_entry(model, tag):
    return BOOT[f"{model}__{tag}__vs__sfz"]


def fmt_ci_cell(e):
    return f"{pp(e['point_diff'])} {ci_str(e.get('ci95_diff'))}"


def table_ap(model):
    lines = ["| 模型（ckpt） | AP50 | AP75 | mAP50-95 | Precision | Recall | <8 AP50 | [8,12) | [12,16) | [16,24) | [24,32) | >=32 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    rows = [("baseline s_fz", "sfz", "last"), ("baseline s_fz", "sfz", "best2"),
            (model, model, "last"), (model, model, "best2"),
            ("YOLO11x-OBB（100ep 外部参照）", "yolo11x_obb", "best"),
            ("YOLO11x-OBB（100ep 外部参照）", "yolo11x_obb", "last")]
    for name, key, tag in rows:
        if key == "yolo11x_obb":
            p = Q / f"ap_ap_cls6_90ep_{key}_{tag}_sixbins.json"
            if not p.exists():
                continue
            j = json.loads(p.read_text())
        else:
            j = get_ap(key, tag)
        o, bs = j["overall"], j["by_size"]
        lines.append(f"| {name} {tag} | {pct(o['AP50'])} | {pct(o['AP75'])} | "
                     f"{pct(o['mAP50_95'])} | {pct(o['precision'])} | {pct(o['recall'])} | "
                     + " | ".join(pct(bs[b]["mAP50"]) for b in BINS) + " |")
    return "\n".join(lines)


def table_ap_boot(model):
    lines = ["| 指标（模型 − baseline，同 ckpt） | last Δ pp [95% CI] | last q | best2 Δ pp [95% CI] | best2 q |",
             "|---|---:|---:|---:|---:|"]
    for metric, label in AP_METRICS:
        cells = []
        for tag in ("last", "best2"):
            e = apboot_entry(model, tag)[metric]
            q = bh_ap(model, tag, metric)["q"]
            cells.append(f"{pp(e['point_diff'])} {ci_str(e['ci95_diff'])}")
            cells.append(f"{q:.3f}")
        lines.append(f"| {label} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    return "\n".join(lines)


def table_funnel(model):
    lines = ["| 阶段 | baseline last all | 方案 last all | Δ pp | baseline last <8 | 方案 last <8 | Δ pp | 方案 best2 all | 方案 best2 <8 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    fb = S["sfz"]["last"]["funnel"]
    fm = S[model]["last"]["funnel"]
    fm2 = S[model]["best2"]["funnel"]
    for st in STAGES:
        a, b = fb[st]["covered_rate_all"], fm[st]["covered_rate_all"]
        a0, b0 = fb[st]["covered_rate_<8"], fm[st]["covered_rate_<8"]
        lines.append(f"| {st} | {pct(a)} | {pct(b)} | {pp(b - a)} | {pct(a0)} | {pct(b0)} | "
                     f"{pp(b0 - a0)} | {pct(fm2[st]['covered_rate_all'])} | {pct(fm2[st]['covered_rate_<8'])} |")
    return "\n".join(lines)


COND_METRICS = [
    ("enc_fail", "E 未覆盖（E 失败率）"),
    ("pre_drop_given_R", "pre 相对 R 的丢失率"),
    ("L0_drop_given_pre", "L0 相对 pre 的丢失率"),
    ("final_lost_given_L0", "final 相对 L0 的丢失率"),
    ("recovery_TP_after_Efail", "E 失败 GT 的最终 TP 恢复率"),
    ("final_TP", "GT 最终 TP 率"),
]


def cond_cell(e):
    if e is None:
        return "—"
    return f"{pct(e['rate'])} {ci_str(e.get('ci95'))}"


def table_cond(model):
    lines = ["| 条件指标 | 子集 | last（% [95% CI]） | best2（% [95% CI]） |",
             "|---|---|---:|---:|"]
    c_last, c_best = COND[f"{model}__last"], COND[f"{model}__best2"]
    for key, label in COND_METRICS:
        for scope in ("all", "<8", "[8,16)"):
            e1 = c_last.get(key, {}).get(scope) if isinstance(c_last.get(key), dict) else None
            e2 = c_best.get(key, {}).get(scope) if isinstance(c_best.get(key), dict) else None
            lines.append(f"| {label} | {scope} | {cond_cell(e1)} | {cond_cell(e2)} |")
    return "\n".join(lines)


def table_errors(model):
    lines = ["| ckpt | GT TP all/<8 | GT CLASS all/<8 | GT LOC all/<8 | GT MISS all/<8 | pred TP/patch | pred CLASS/patch | pred LOC/patch | pred DUP/patch | pred BG/patch | 高置信 BG/patch |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag in ("last", "best2"):
        r = S[model][tag]
        go = r["gt_final_outcomes"]
        po = r["pred_outcomes"]
        def gob(name):
            return f"{pct(go[name]['rate'])}/{pct(go[name]['by_bin']['<8']['rate'])}"
        lines.append(
            f"| {tag} | {gob('TP')} | {gob('CLASS')} | {gob('LOC')} | {gob('MISS')} | "
            f"{po['TP']['per_patch']:.2f} | {po['CLASS']['per_patch']:.2f} | {po['LOC']['per_patch']:.2f} | "
            f"{po['DUP']['per_patch']:.2f} | {po['BG']['per_patch']:.2f} | {po['high_bg']['per_patch']:.2f} |")
    return "\n".join(lines)


def table_token(model):
    ts = S[model]["last"]["token_support"]
    lines = ["| 尺寸桶 | GT 数 | ViT 中心/GT | 无 ViT 中心占比 % | 选中 token 中心/GT | quota token/GT |",
             "|---|---:|---:|---:|---:|---:|"]
    for b in BINS:
        v = ts["by_bin"][b]
        lines.append(f"| {b} | {v['n']} | {v['vit_centers_in_gt_mean']:.2f} | {100.0 * v['vit_centers_zero_frac']:.2f} | "
                     f"{v['selected_centers_in_gt_mean']:.2f} | {v['quota_tokens_in_gt_mean']:.2f} |")
    lines.append(f"| all | {sum(v['n'] for v in ts['by_bin'].values())} | {ts['vit_centers_in_gt_mean']:.2f} | "
                 f"{100.0 * ts['vit_centers_zero_frac']:.2f} | {ts['selected_centers_in_gt_mean_per_gt']:.2f} | "
                 f"{ts['quota_tokens_in_gt_mean_per_gt']:.2f} |")
    return "\n".join(lines)


def table_selection(model):
    lines = ["| ckpt | P3 占比 % | P4 占比 % | P5 占比 % | tiny-prior 占比 % | tiny-prior/ patch | tiny_mask/ patch | 与 top-300 重叠/ patch | enc_score 均值 | enc max prob 均值 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for tag in ("last", "best2"):
        sel = S[model][tag]["selection"]
        lf = sel["level_fraction"]
        lines.append(f"| {tag} | {pct(lf['0'])} | {pct(lf['1'])} | {pct(lf['2'])} | {pct(sel['tiny_prior_fraction'])} | "
                     f"{sel['tiny_prior_count_per_patch']:.2f} | {sel['tiny_mask_count_per_patch']:.2f} | "
                     f"{sel['base_selected_count_per_patch']:.2f} | {sel['enc_score_mean']:.3f} | {sel['enc_max_prob_mean']:.4f} |")
    return "\n".join(lines)


def table_query(model):
    lines = ["| ckpt / level | 查询数 | E 覆盖查询占比 % | final 覆盖查询占比 % | final TP 查询占比 % | final 得分均值 | 查询结局 TP/CLASS/LOC/DUP/BG/none（%） |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for tag in ("last", "best2"):
        q = QT[model][tag]
        fo = q["final_outcomes"]
        tot = q["n_queries"]
        den = lambda k: (fo[k]["count"] / tot * 100.0) if k != "none" else (fo["none"]["count"] / tot * 100.0)
        if tag == "last":
            for lev in ("P3", "P4", "P5"):
                v = q["by_level"].get(lev)
                if not v:
                    continue
                lines.append(f"| {tag} / {lev} | {v['n']} | {pct(v['E_cov_rate'])} | {pct(v['final_cov_rate'])} | "
                             f"{pct(v['final_TP_rate'])} | {v.get('mean_score_final', float('nan')):.4f} | — |")
            if "by_group" in q and q["by_group"]:
                for g, v in q["by_group"].items():
                    lines.append(f"| {tag} / group {g} | {v['n']} | {pct(v['E_cov_rate'])} | {pct(v['final_cov_rate'])} | "
                                 f"{pct(v['final_TP_rate'])} | {v.get('mean_score_final', float('nan')):.4f} | — |")
        lines.append(f"| {tag} / all | {tot} | {pct(q['stages']['E']['covered_rate'])} | {pct(q['stages']['final']['covered_rate'])} | "
                     f"— | — | {den('TP'):.2f}/{den('CLASS'):.2f}/{den('LOC'):.2f}/{den('DUP'):.2f}/{den('BG'):.2f}/{den('none'):.2f} |")
    e = QT[model]["last"]["E_to_final"]
    lines.append("")
    lines.append(f"last 查询级 E→final：E 覆盖且 final 覆盖 {e['E_cov_final_cov']}；E 覆盖但 final 失败 {e['E_cov_final_fail']}；"
                 f"E 失败但 final 覆盖 {e['E_fail_final_cov']}；均失败 {e['E_fail_final_fail']}；"
                 f"E 失败后 final 恢复覆盖率 {pct(e['final_recovery_rate_given_E_fail'])}%，E 覆盖存活率 {pct(e['final_survival_rate_given_E_cov'])}%。")
    return "\n".join(lines)


def table_mechanism(model):
    lines = ["| 机制标量 | last 均值 | last 中位 | last P95 | best2 均值 | best2 中位 | best2 P95 |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    last = S[model]["last"]["mechanism_scalars"]
    best = S[model]["best2"]["mechanism_scalars"]
    for k in sorted(set(last) | set(best)):
        if k == "m_resid_ratio":
            continue
        a, b = last.get(k), best.get(k)
        def tri(v):
            if v is None:
                return "—|—|—"
            return f"{v['mean']:.4f} | {v['median']:.4f} | {v['p95']:.4f}"
        lines.append(f"| {k} | {tri(a)} | {tri(b)} |")
    return "\n".join(lines)


def cf_dose(j):
    ci = j.get("cf_info", {})
    for k in ("alpha", "value", "scale", "ratio"):
        if k in ci:
            return ci[k]
    return "—"


def table_cf(model):
    names = {
        "d1_sch1": ["cf_d1_sch1_bypass.json"],
        "d1_sch2": ["cf_d1_sch2_alpha0.json", "cf_d1_sch2_alpha050.json", "cf_d1_sch2_alpha1.json"],
        "d2_tinyformer": ["cf_d2_zero_f2.json"],
        "d3_qrefiner": ["cf_d3_s0.json", "cf_d3_s050.json", "cf_d3_s1.json"],
        "d5_dpgs": ["cf_d5_r0.json", "cf_d5_r0125.json", "cf_d5_r025.json", "cf_d5_r050.json"],
    }[model]
    names = [R / "cf" / x for x in names if (R / "cf" / x).exists()]
    ref_ap = get_ap(model, "last")["overall"]
    ref_E = S[model]["last"]["funnel"]["E"]
    lines = ["| 反事实臂 | 剂量 | AP50 | ΔAP50 vs 原模型 | AP75 | mAP50-95 | ΔmAP vs 原模型 | E 覆盖 % | E <8 覆盖 % | <8 AP50 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for p in names:
        j = json.loads(p.read_text())
        o, r = j["overall"], ref_ap
        ec, eb0 = j["e_coverage"], j["e_coverage"]["by_bin"]["<8"]
        lines.append(f"| {j['name']} | {cf_dose(j)} | {pct(o['AP50'])} | "
                     f"{pp(o['AP50'] - r['AP50'])} | {pct(o['AP75'])} | {pct(o['mAP50_95'])} | "
                     f"{pp(o['mAP50_95'] - r['mAP50_95'])} | {pct(ec['coverage'])} | {pct(eb0['coverage'])} | "
                     f"{pct(j['by_size']['<8']['mAP50'])} |")
    lines.append("")
    lines.append(f"原模型（官方 JSON，last）参照：AP50 {pct(ref_ap['AP50'])}、AP75 {pct(ref_ap['AP75'])}、"
                 f"mAP50-95 {pct(ref_ap['mAP50_95'])}；E 覆盖 all {pct(ref_E['covered_rate_all'])}%、"
                 f"<8 {pct(ref_E['covered_rate_<8'])}%；<8 AP50 {pct(get_ap(model,'last')['by_size']['<8']['mAP50'])}%。")
    return "\n".join(lines)


def table_probe_d1_sch1():
    j = json.loads((OLD / "d1_sch1_hf.json").read_text())
    st = j["stats"]
    labels = {
        "rel_resid": "相对残差 RMS / 输入", "mean_abs_resid": "平均绝对残差",
        "ratio_small": "小目标区域 Laplacian 能量比（out/in）", "ratio_bg": "背景区域 Laplacian 能量比（out/in）",
        "ratio_bg": "背景 Laplacian 能量比", "contrast_ratio": "小目标区域对比度比（out/in）",
        "resid_small": "小目标区域残差绝对值", "resid_bg": "背景区域残差绝对值",
        "hf_small_in": "小目标区域输入 Laplacian 能量", "hf_small_out": "小目标区域输出 Laplacian 能量",
        "hf_bg_in": "背景输入 Laplacian 能量", "hf_bg_out": "背景输出 Laplacian 能量",
        "contrast_in": "小目标区域输入对比度", "contrast_out": "小目标区域输出对比度",
    }
    lines = ["| 高频/残差统计量（ResizerNet 单独前向） | 样本数 | 均值 | 中位 | P25 | P75 |",
             "|---|---:|---:|---:|---:|---:|"]
    for k, v in st.items():
        lines.append(f"| {labels.get(k, k)} | {v['n']} | {v['mean']:.4f} | {v['median']:.4f} | {v['p25']:.4f} | {v['p75']:.4f} |")
    return "\n".join(lines)


def table_probe_d1_sch2():
    j = json.loads((OLD / "d1_sch2_density.json").read_text())
    st = j["stats"]
    labels = {
        "spearman": "预测密度与 warped-GT 目标密度 Spearman", "top5_overlap": "密度 top-5% 与目标 top-5% 重叠率",
        "center_ratio_mean": "GT 中心平均密度/全图密度（全部 GT）", "center_ratio_bin0_mean": "同上（<8 桶 GT）",
        "density_entropy_norm": "归一化密度熵（1=均匀）", "peak_uniform_ratio": "峰值/均匀值",
        "mean_zoom": "平均局部放大倍率（去 1px 边界）", "frac_zoom_gt1": "局部放大 >1 的网格占比",
        "warp_gain_mean": "GT 面积变形增益（warped/原图）",
    }
    lines = ["| 密度/采样探针统计量（377 源图确定性抽样，328 含 GT patch） | 样本数 | 均值 | 中位 | P25 | P75 |",
             "|---|---:|---:|---:|---:|---:|"]
    for k, v in st.items():
        lines.append(f"| {labels.get(k, k)} | {v['n']} | {v['mean']:.4f} | {v['median']:.4f} | {v['p25']:.4f} | {v['p75']:.4f} |")
    return "\n".join(lines)


def table_probe_d5():
    j = json.loads((OLD / "d5_rescue.json").read_text())
    lines = ["| 尺寸桶 | GT 数 | r=0 覆盖 % | 官方 r=.25 覆盖 % | Δ覆盖 pp [95% CI] | rescued | harmed | rescued 最终 TP | both-covered 最终 TP 率 % |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for b in BINS:
        v = j["gt_e_coverage"][b]
        oc = v["outcomes"]
        both_n, both_tp = oc["both"]["n"], oc["both"]["final_TP"]
        both_rate = 100.0 * both_tp / both_n if both_n else float("nan")
        lines.append(f"| {b} | {v['n_gt']} | {pct(v['base_cov_rate'])} | {pct(v['official_cov_rate'])} | "
                     f"{pp(v['delta_cov'])} {ci_str(v['delta_cov_ci95'])} | {v['rescued']} | {v['harmed']} | "
                     f"{oc['rescued']['final_TP']} | {both_rate:.1f} |")
    a = j["gt_e_coverage"]["all"]
    oc = a["outcomes"]
    both_rate = 100.0 * oc["both"]["final_TP"] / oc["both"]["n"] if oc["both"]["n"] else float("nan")
    lines.append(f"| all | {a['n_gt']} | {pct(a['base_cov_rate'])} | {pct(a['official_cov_rate'])} | "
                 f"{pp(a['delta_cov'])} {ci_str(a['delta_cov_ci95'])} | {a['rescued']} | {a['harmed']} | "
                 f"{oc['rescued']['final_TP']} | {both_rate:.1f} |")
    return "\n".join(lines)


def build_tables(model):
    return {
        "ap": table_ap(model),
        "ap_boot": table_ap_boot(model),
        "funnel": table_funnel(model),
        "cond": table_cond(model),
        "errors": table_errors(model),
        "token": table_token(model),
        "selection": table_selection(model),
        "query": table_query(model),
        "mech": table_mechanism(model),
        "cf": table_cf(model),
    }


def save_md(model, tables):
    probe = ""
    if model == "d1_sch1":
        probe = "\n## 高频/残差探针\n\n" + table_probe_d1_sch1() + "\n"
    elif model == "d1_sch2":
        probe = "\n## 密度/采样探针\n\n" + table_probe_d1_sch2() + "\n"
    elif model == "d5_dpgs":
        probe = "\n## quota rescue 探针\n\n" + table_probe_d5() + "\n"
    md = f"""# {model} 数据附表

由 `tools/analysis/dota_study/failure_chain_90ep/make_scheme_assets.py` 从聚合 JSON/NPZ 与探针 JSON 生成；口径见正文。

## 1. 官方 overall 与六档 AP（%）

{tables['ap']}

## 2. 官方 AP 配对 cluster-bootstrap 差（模型 − baseline，同 ckpt）

{tables['ap_boot']}

## 3. 逐级失效链覆盖率（精确凸多边形 IoU@0.5，非 difficult GT，%）

{tables['funnel']}

## 4. 条件失效链与恢复率

{tables['cond']}

## 5. 最终错误构成

{tables['errors']}

## 6. Token 支撑（last）

{tables['token']}

## 7. 选择分布（编码器 top-300 query）

{tables['selection']}

## 8. 查询级轨迹

{tables['query']}

## 9. 机制标量

{tables['mech']}

## 10. 同权重反事实臂

{tables['cf']}
{probe}
"""
    (OUT / f"tables_{model}.md").write_text(md, encoding="utf-8")


def plot_overview(model):
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 4.6), gridspec_kw={"width_ratios": [1, 1.6]})
    overall = AP_METRICS[:3]
    for tag, color, marker in (("last", COL_MODEL, "o"), ("best2", "#805AD5", "s")):
        e = apboot_entry(model, tag)
        y = np.arange(len(overall)) + (0.12 if tag == "best2" else -0.12)
        vals = [100 * e[m]["point_diff"] for m, _ in overall]
        lo = [vals[i] - 100 * e[m]["ci95_diff"][0] for i, (m, _) in enumerate(overall)]
        hi = [100 * e[m]["ci95_diff"][1] - vals[i] for i, (m, _) in enumerate(overall)]
        axes[0].errorbar(vals, y, xerr=[lo, hi], fmt=marker, color=color, capsize=3, label=tag)
    axes[0].axvline(0, color="black", lw=0.8, ls="--")
    axes[0].set_yticks(np.arange(len(overall)))
    axes[0].set_yticklabels([l for _, l in overall])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("Δ vs baseline s_fz, same ckpt (pp); 95% CI")
    axes[0].set_title("(a) Overall AP: paired cluster-bootstrap")
    axes[0].legend(frameon=False, loc="lower right")
    axes[0].grid(axis="x", alpha=0.25)
    size_metrics = [(f"size_AP50_{b}", b) for b in BINS]
    for tag, color, marker in (("last", COL_MODEL, "o"), ("best2", "#805AD5", "s")):
        e = apboot_entry(model, tag)
        y = np.arange(len(BINS)) + (0.12 if tag == "best2" else -0.12)
        vals = [100 * e[m]["point_diff"] for m, _ in size_metrics]
        lo = [vals[i] - 100 * e[m]["ci95_diff"][0] for i, (m, _) in enumerate(size_metrics)]
        hi = [100 * e[m]["ci95_diff"][1] - vals[i] for i, (m, _) in enumerate(size_metrics)]
        axes[1].errorbar(vals, y, xerr=[lo, hi], fmt=marker, color=color, capsize=3, label=tag)
    axes[1].axvline(0, color="black", lw=0.8, ls="--")
    axes[1].set_yticks(np.arange(len(BINS)))
    axes[1].set_yticklabels(BINS)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("Δ AP50 vs baseline s_fz, same ckpt (pp); 95% CI")
    axes[1].set_title("(b) Size-stratified AP50 (ProbIoU, six bins)")
    axes[1].grid(axis="x", alpha=0.25)
    fig.suptitle(f"{model} vs baseline s_fz: paired cluster-bootstrap (B=2000, 377 source images)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_{model}_overview_ci.png")
    plt.close(fig)


def plot_funnel(model):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2), gridspec_kw={"width_ratios": [1.15, 1.15, 1.4]})
    fb, fm = S["sfz"]["last"]["funnel"], S[model]["last"]["funnel"]
    x = np.arange(len(STAGES))
    for ax, key, title in ((axes[0], "covered_rate_all", "(a) GT coverage, all sizes"),
                           (axes[1], "covered_rate_<8", "(b) GT coverage, <8 px")):
        ax.plot(x, [100 * fb[s][key] for s in STAGES], "-o", color=COL_BASE, label="baseline s_fz last", ms=4)
        ax.plot(x, [100 * fm[s][key] for s in STAGES], "-s", color=COL_MODEL, label=f"{model} last", ms=4)
        ax.axhline(100 * S["sfz"]["last"]["gt_final_outcomes"]["TP"]["rate"] if key == "covered_rate_all"
                   else 100 * S["sfz"]["last"]["gt_final_outcomes"]["TP"]["by_bin"]["<8"]["rate"],
                   color=COL_BASE, ls=":", lw=1.0, label="baseline GT final TP")
        ax.axhline(100 * S[model]["last"]["gt_final_outcomes"]["TP"]["rate"] if key == "covered_rate_all"
                   else 100 * S[model]["last"]["gt_final_outcomes"]["TP"]["by_bin"]["<8"]["rate"],
                   color=COL_MODEL, ls=":", lw=1.0, label="scheme GT final TP")
        ax.set_xticks(x)
        ax.set_xticklabels(STAGES, rotation=45, ha="right")
        ax.set_ylabel("coverage (%)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(frameon=False, fontsize=7.2, loc="lower right")
    xb = np.arange(len(BINS))
    w = 0.38
    axes[2].bar(xb - w / 2, [100 * fb["final"]["by_bin"][b]["covered_rate"] for b in BINS], w,
                color=COL_BASE, label="baseline final")
    axes[2].bar(xb + w / 2, [100 * fm["final"]["by_bin"][b]["covered_rate"] for b in BINS], w,
                color=COL_MODEL, label=f"{model} final")
    axes[2].set_xticks(xb)
    axes[2].set_xticklabels(BINS, rotation=20)
    axes[2].set_ylim(0, 100)
    axes[2].set_ylabel("final GT coverage (%)")
    axes[2].set_title("(c) Final coverage by GT short side (last)")
    axes[2].grid(axis="y", alpha=0.25)
    axes[2].legend(frameon=False, fontsize=7.5)
    fig.suptitle(f"{model} last: per-GT failure chain (exact convex polygon IoU@0.5; non-difficult GT)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_{model}_funnel.png")
    plt.close(fig)


def plot_mechanism_d1_sch1():
    pi = np.load(R / "aggregates/d1_sch1_last_per_image.npz")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    ax = axes[0, 0]
    for k, lab, col in (("m_mean_abs_resid", "mean abs residual", COL_MODEL),
                        ("m_rms_resid", "RMS residual", COL_ALT)):
        ax.hist(pi[k], bins=35, color=col, alpha=0.55, label=lab)
    ax.set_xlabel("normalized input space")
    ax.set_ylabel("patches")
    ax.set_title("(a) Per-patch ResizerNet residual (last)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax = axes[0, 1]
    hf = json.loads((OLD / "d1_sch1_hf.json").read_text())["stats"]
    labels = ["small HF ratio", "bg HF ratio", "contrast ratio"]
    means = [hf["ratio_small"]["mean"], hf["ratio_bg"]["mean"], hf["contrast_ratio"]["mean"]]
    meds = [hf["ratio_small"]["median"], hf["ratio_bg"]["median"], hf["contrast_ratio"]["median"]]
    xx = np.arange(3)
    ax.bar(xx - 0.18, means, 0.36, color=COL_MODEL, label="mean")
    ax.bar(xx + 0.18, meds, 0.36, color=COL_ALT, label="median")
    ax.axhline(1.0, color="black", ls="--", lw=0.8)
    ax.set_xticks(xx)
    ax.set_xticklabels(labels)
    ax.set_ylabel("out / in ratio")
    ax.set_title("(b) High-frequency/contrast probe (ResizerNet only, n=1420)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    cf = json.loads((R / "cf/cf_d1_sch1_bypass.json").read_text())
    ref_ap = get_ap("d1_sch1", "last")["overall"]
    ref_E = S["d1_sch1"]["last"]["funnel"]["E"]
    ax = axes[1, 0]
    keys = ["AP50", "AP75", "mAP50_95"]
    xx = np.arange(3)
    ax.bar(xx - 0.18, [100 * ref_ap[k] for k in keys], 0.36, color=COL_BASE, label="official (last)")
    ax.bar(xx + 0.18, [100 * cf["overall"][k] for k in keys], 0.36, color=COL_MODEL, label="bypass ResizerNet")
    ax.set_xticks(xx)
    ax.set_xticklabels(keys)
    ax.set_ylabel("AP / mAP (%)")
    ax.set_title("(c) Same-weight bypass: overall AP")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax = axes[1, 1]
    vals_ref = [100 * ref_E["covered_rate_all"], 100 * ref_E["covered_rate_<8"]]
    vals_cf = [100 * cf["e_coverage"]["coverage"], 100 * cf["e_coverage"]["by_bin"]["<8"]["coverage"]]
    xx = np.arange(2)
    ax.bar(xx - 0.18, vals_ref, 0.36, color=COL_BASE, label="official")
    ax.bar(xx + 0.18, vals_cf, 0.36, color=COL_ALT, label="bypass")
    for i, (a, b) in enumerate(zip(vals_ref, vals_cf)):
        ax.text(i - 0.18, a + 0.25, f"{a:.2f}", ha="center", fontsize=7)
        ax.text(i + 0.18, b + 0.25, f"{b:.2f}", ha="center", fontsize=7)
    ax.set_xticks(xx)
    ax.set_xticklabels(["all", "<8"])
    ax.set_ylim(80, 95)
    ax.set_ylabel("E coverage (%)")
    ax.set_title("(d) Same-weight bypass: E coverage")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.suptitle("d1_sch1 ResizerNet mechanism signature and same-weight counterfactual (last)", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_d1_sch1_mechanism.png")
    plt.close(fig)


def plot_mechanism_d2():
    pi = np.load(R / "aggregates/d2_tinyformer_last_per_image.npz")
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    ax = axes[0, 0]
    ax.hist(100 * pi["m_pbm_f2_share"], bins=35, color=COL_MODEL, alpha=0.75)
    ax.axvline(100 * float(np.mean(pi["m_pbm_f2_share"])), color=COL_ALT, ls="--", lw=1.2,
               label=f"mean={100 * np.mean(pi['m_pbm_f2_share']):.2f}%")
    ax.set_xlabel("F2 branch share of P3 fusion input RMS (%)")
    ax.set_ylabel("patches")
    ax.set_title("(a) F2-to-P3 branch contribution (last)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax = axes[0, 1]
    lf_b = S["sfz"]["last"]["selection"]["level_fraction"]
    lf_m = S["d2_tinyformer"]["last"]["selection"]["level_fraction"]
    xx = np.arange(3)
    ax.bar(xx - 0.18, [100 * lf_b[str(i)] for i in range(3)], 0.36, color=COL_BASE, label="baseline s_fz")
    ax.bar(xx + 0.18, [100 * lf_m[str(i)] for i in range(3)], 0.36, color=COL_MODEL, label="d2 PBM")
    ax.set_xticks(xx)
    ax.set_xticklabels(["P3", "P4", "P5"])
    ax.set_ylabel("share of selected queries (%)")
    ax.set_title("(b) Selected encoder levels (last)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    cf = json.loads((R / "cf/cf_d2_zero_f2.json").read_text())
    ref_ap = get_ap("d2_tinyformer", "last")["overall"]
    ref_E = S["d2_tinyformer"]["last"]["funnel"]["E"]
    ax = axes[1, 0]
    keys = ["AP50", "AP75", "mAP50_95"]
    xx = np.arange(3)
    ax.bar(xx - 0.18, [100 * ref_ap[k] for k in keys], 0.36, color=COL_BASE, label="official (last)")
    ax.bar(xx + 0.18, [100 * cf["overall"][k] for k in keys], 0.36, color=COL_ALT, label="zero-F2 input")
    ax.set_xticks(xx)
    ax.set_xticklabels(keys)
    ax.set_ylabel("AP / mAP (%)")
    ax.set_title("(c) Same-weight zero-F2 counterfactual: overall AP")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    ax = axes[1, 1]
    vals_ref = [100 * ref_E["covered_rate_all"], 100 * ref_E["covered_rate_<8"]]
    vals_cf = [100 * cf["e_coverage"]["coverage"], 100 * cf["e_coverage"]["by_bin"]["<8"]["coverage"]]
    xx = np.arange(2)
    ax.bar(xx - 0.18, vals_ref, 0.36, color=COL_BASE, label="official")
    ax.bar(xx + 0.18, vals_cf, 0.36, color=COL_ALT, label="zero-F2")
    for i, (a, b) in enumerate(zip(vals_ref, vals_cf)):
        ax.text(i - 0.18, a + 0.8, f"{a:.2f}", ha="center", fontsize=7)
        ax.text(i + 0.18, b + 0.8, f"{b:.2f}", ha="center", fontsize=7)
    ax.set_xticks(xx)
    ax.set_xticklabels(["all", "<8"])
    ax.set_ylim(0, 100)
    ax.set_ylabel("E coverage (%)")
    ax.set_title("(d) Zero-F2 counterfactual: E coverage")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    fig.suptitle("d2_tinyformer PBM mechanism signature and same-weight counterfactual (last)", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_d2_tinyformer_mechanism.png")
    plt.close(fig)


def plot_cf_dose(model, doses, keys, xlabel, title, bins=None):
    rows = []
    for d in doses:
        p = R / f"cf/cf_{model}_{d}.json"
        if p.exists():
            rows.append((d, json.loads(p.read_text())))
    if not rows:
        return
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    for key, lab, col, marker in (("AP50", "AP50", "#2B6CB0", "o"), ("AP75", "AP75", COL_ALT, "s"),
                                  ("mAP50_95", "mAP50-95", COL_MODEL, "^")):
        ax.plot([r[1]["cf_info"].get("dose", d) if False else d for d, r in rows],
                [100 * r[1]["overall"][key] for d, r in rows], marker=marker, color=col, label=lab)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("AP / mAP (%)")
    ax.set_title(f"(a) {title}: overall AP")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    ax = axes[1]
    ax.plot([d for d, _ in rows], [100 * r[1]["e_coverage"]["coverage"] for _, r in rows],
            marker="o", color=COL_BASE, label="E coverage all")
    ax.plot([d for d, _ in rows], [100 * r[1]["e_coverage"]["by_bin"]["<8"]["coverage"] for _, r in rows],
            marker="s", color=COL_ALT, label="E coverage <8")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("E coverage (%)")
    ax.set_title("(b) GT coverage at E stage")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.suptitle(f"{model} same-weight counterfactual dose-response ({title})", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / f"fig_{model}_cf_dose.png")
    plt.close(fig)


def plot_cf_d1_sch2():
    rows = []
    for d in ("alpha0", "alpha050", "alpha1"):
        rows.append((float(d.replace("alpha", "")) / (100 if d == "alpha050" else 10) if d != "alpha050" else 0.5,
                     json.loads((R / f"cf/cf_d1_sch2_{d}.json").read_text())))
    # explicit doses from cf_info if available
    doses = []
    for d in ("alpha0", "alpha050", "alpha1"):
        j = json.loads((R / f"cf/cf_d1_sch2_{d}.json").read_text())
        val = j.get("cf_info", {}).get("value", {"alpha0": 0.0, "alpha050": 0.5, "alpha1": 1.0}[d])
        doses.append((float(val), j))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    for key, lab, col, marker in (("AP50", "AP50", "#2B6CB0", "o"), ("AP75", "AP75", COL_ALT, "s"),
                                  ("mAP50_95", "mAP50-95", COL_MODEL, "^")):
        ax.plot([d for d, _ in doses], [100 * j["overall"][key] for _, j in doses], marker=marker,
                color=col, label=lab)
    ax.set_xlabel("grid blend alpha (0=identity grid, 1=predicted grid)")
    ax.set_ylabel("AP / mAP (%)")
    ax.set_title("(a) Overall AP under grid blending")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    ax = axes[1]
    ax.plot([d for d, _ in doses], [100 * j["e_coverage"]["coverage"] for _, j in doses],
            marker="o", color=COL_BASE, label="E coverage all")
    ax.plot([d for d, _ in doses], [100 * j["e_coverage"]["by_bin"]["<8"]["coverage"] for _, j in doses],
            marker="s", color=COL_ALT, label="E coverage <8")
    ax.set_xlabel("grid blend alpha")
    ax.set_ylabel("E coverage (%)")
    ax.set_title("(b) GT coverage at E stage")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.suptitle("d1_sch2 ResamplerNet: same-weight grid-blending counterfactual (last)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig_d1_sch2_cf_alpha.png")
    plt.close(fig)


def plot_d5_mechanism():
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    ax = axes[0, 0]
    lf_b = S["sfz"]["last"]["selection"]["level_fraction"]
    lf_m = S["d5_dpgs"]["last"]["selection"]["level_fraction"]
    xx = np.arange(3)
    ax.bar(xx - 0.18, [100 * lf_b[str(i)] for i in range(3)], 0.36, color=COL_BASE, label="baseline s_fz")
    ax.bar(xx + 0.18, [100 * lf_m[str(i)] for i in range(3)], 0.36, color=COL_MODEL, label="d5 DPGS")
    for i, (a, b) in enumerate(zip([100 * lf_b[str(i)] for i in range(3)], [100 * lf_m[str(i)] for i in range(3)])):
        ax.text(i - 0.18, a + 0.7, f"{a:.1f}", ha="center", fontsize=7)
        ax.text(i + 0.18, b + 0.7, f"{b:.1f}", ha="center", fontsize=7)
    ax.set_xticks(xx)
    ax.set_xticklabels(["P3", "P4", "P5"])
    ax.set_ylim(0, 105)
    ax.set_ylabel("share of selected queries (%)")
    ax.set_title("(a) Selected encoder levels (last)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)
    names = ["d5_r0", "d5_r0125", "d5_r025", "d5_r050"]
    doses = [0.0, 0.125, 0.25, 0.5]
    rows = [json.loads((R / f"cf/cf_{n}.json").read_text()) for n in names]
    ax = axes[0, 1]
    for key, lab, col, marker in (("AP50", "AP50", "#2B6CB0", "o"), ("AP75", "AP75", COL_ALT, "s"),
                                  ("mAP50_95", "mAP50-95", COL_MODEL, "^")):
        ax.plot(doses, [100 * j["overall"][key] for j in rows], marker=marker, color=col, label=lab)
    ax.set_xlabel("tiny quota ratio r")
    ax.set_ylabel("AP / mAP (%)")
    ax.set_title("(b) Overall AP under quota ratio")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    ax = axes[1, 0]
    ax.plot(doses, [100 * j["e_coverage"]["coverage"] for j in rows], marker="o", color=COL_BASE, label="E coverage all")
    ax.plot(doses, [100 * j["e_coverage"]["by_bin"]["<8"]["coverage"] for j in rows], marker="s", color=COL_ALT,
            label="E coverage <8")
    ax.set_xlabel("tiny quota ratio r")
    ax.set_ylabel("E coverage (%)")
    ax.set_title("(c) GT coverage at E stage")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    ax = axes[1, 1]
    ax.plot(doses, [100 * j["by_size"]["<8"]["mAP50"] for j in rows], marker="o", color=COL_MODEL, label="<8 AP50")
    base_b0 = 100 * get_ap("sfz", "last")["by_size"]["<8"]["mAP50"]
    ax.axhline(base_b0, color=COL_BASE, ls="--", lw=1, label=f"baseline <8 AP50 ({base_b0:.2f})")
    ax.set_ylim(15.0, 21.5)
    ax.set_xlabel("tiny quota ratio r")
    ax.set_ylabel("<8 AP50 (%)")
    ax.set_title("(d) <8 px AP50 under quota ratio")
    ax.legend(frameon=False, fontsize=8, loc="lower right")
    ax.grid(alpha=0.25)
    fig.suptitle("d5_dpgs DPGS: selection, quota dose-response and E coverage (last)", y=1.0)
    fig.tight_layout()
    fig.savefig(OUT / "fig_d5_dpgs_mechanism.png")
    plt.close(fig)


def main():
    for src, dst in (("fig08_d3_refiner.png", "fig_d3_qrefiner_mechanism.png"),
                     ("fig09_sch2_mechanism.png", "fig_d1_sch2_mechanism.png"),
                     ("fig11_d5_rescue.png", "fig_d5_dpgs_rescue.png")):
        shutil.copyfile(OLD / src, OUT / dst)
    for model, _ in MODELS:
        tables = build_tables(model)
        save_md(model, tables)
        plot_overview(model)
        plot_funnel(model)
        print("tables+plots", model, flush=True)
    plot_mechanism_d1_sch1()
    plot_mechanism_d2()
    plot_cf_d1_sch2()
    plot_d5_mechanism()
    # d3 dose
    doses = [0.0, 0.5, 1.0]
    rows = []
    for name in ("d3_s0", "d3_s050", "d3_s1"):
        j = json.loads((R / f"cf/cf_{name}.json").read_text())
        val = j.get("cf_info", {}).get("value", {"d3_s0": 0.0, "d3_s050": 0.5, "d3_s1": 1.0}[name])
        rows.append((float(val), j))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    ax = axes[0]
    for key, lab, col, marker in (("AP50", "AP50", "#2B6CB0", "o"), ("AP75", "AP75", COL_ALT, "s"),
                                  ("mAP50_95", "mAP50-95", COL_MODEL, "^")):
        ax.plot([d for d, _ in rows], [100 * j["overall"][key] for _, j in rows], marker=marker, color=col, label=lab)
    ax.set_xlabel("QCR residual scale s")
    ax.set_ylabel("AP / mAP (%)")
    ax.set_title("(a) Overall AP under residual scaling")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    ax = axes[1]
    ax.plot([d for d, _ in rows], [100 * j["e_coverage"]["coverage"] for _, j in rows], marker="o", color=COL_BASE,
            label="E coverage all")
    ax.plot([d for d, _ in rows], [100 * j["e_coverage"]["by_bin"]["<8"]["coverage"] for _, j in rows],
            marker="s", color=COL_ALT, label="E coverage <8")
    ax.set_xlabel("QCR residual scale s")
    ax.set_ylabel("E coverage (%)")
    ax.set_title("(b) GT coverage at E stage (QCR acts after E)")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)
    fig.suptitle("d3_qrefiner QCR: same-weight residual scaling counterfactual (last)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "fig_d3_qrefiner_cf_dose.png")
    plt.close(fig)
    # combined facts
    print("DONE", OUT)


if __name__ == "__main__":
    main()
