"""Compare 90-epoch six-bin AP ablations (six DEIM variants + YOLO11x-OBB teacher).

Reads the JSONs written by eval_checkpoint_ap_local.py / eval_yolo_teacher_sixbins.py
in out/dota_study/q_supplement and writes a consolidated summary JSON alongside
the 90ep_eval outputs.  Run inside WSL (deimv2 env) from the repo root.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
DATA = REPO / "out/dota_study/q_supplement"
OUT = REPO / "out/dota_study/90ep_eval/ablation90_summary.json"
BINS = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]

# key, display label, internal-val best epoch, last epoch, file pattern
MODELS = [
    ("sfz", "baseline s_fz", 87, 89,
     "ap_ap_cls6_90ep_sfz_{tag}_sixbins.json"),
    ("d1_sch1", "d1_sch1 LtR", 88, 89,
     "ap_ap_cls6_90ep_d1_sch1_{tag}_sixbins.json"),
    ("d1_sch2", "d1_sch2 LtD", 87, 89,
     "ap_ap_cls6_90ep_d1_sch2_{tag}_sixbins.json"),
    ("d2_tinyformer", "d2_tinyformer PBM", 71, 89,
     "ap_ap_cls6_90ep_d2_tinyformer_{tag}_sixbins.json"),
    ("d3_qrefiner", "d3_qrefiner QCR", 86, 89,
     "ap_ap_cls6_90ep_d3_qrefiner_{tag}_sixbins.json"),
    ("d5_dpgs", "d5_dpgs DPGS", 65, 89,
     "ap_ap_cls6_90ep_d5_dpgs_{tag}_sixbins.json"),
    ("yolo11x_obb", "YOLO11x-OBB teacher", 55, 100,
     "ap_ap_cls6_90ep_yolo11x_obb_{tag}_sixbins.json"),
]


def tag_for(pattern: str, rule: str) -> str:
    if pattern.startswith("ap_ap_cls6_90ep_yolo"):
        return "best" if rule == "best2" else "last"
    return "best2" if rule == "best2" else "last"


def load(rule: str):
    out = {}
    for key, *_ in MODELS:
        pattern = MODELS[[m[0] for m in MODELS].index(key)][4]
        p = DATA / pattern.format(tag=tag_for(pattern, rule))
        if p.exists():
            out[key] = json.loads(p.read_text(encoding="utf-8"))
    return out


def main():
    res = {"bins": BINS, "models": []}
    for rule in ("best2", "last"):
        data = load(rule)
        rule_models = {}
        for key, label, epb, epl, pattern in MODELS:
            d = data.get(key)
            if d is None:
                continue
            ep = epb if rule == "best2" else epl
            rule_models[key] = {
                "label": label, "epoch": ep,
                "overall": {k: d["overall"][k] for k in
                            ("AP50", "AP75", "mAP50_95", "precision", "recall", "f1")},
                "by_size": {b: {k: d["by_size"][b][k] for k in
                                ("mAP50", "mAP75", "mAP50_95", "n_gt", "n_pred", "n_classes")}
                            for b in BINS},
                "per_class_AP50": {c: v["AP50"] for c, v in d["overall"]["per_class"].items()},
                "meta": d.get("extra", {}),
            }
        res[rule] = rule_models

    # Convenience delta tables vs baseline (percentage points).
    for rule in ("best2", "last"):
        base = res[rule].get("sfz")
        if base is None:
            continue
        for key, m in res[rule].items():
            if key == "sfz":
                continue
            m["delta_overall_pp"] = {
                k: (m["overall"][k] - base["overall"][k]) * 100
                for k in ("AP50", "AP75", "mAP50_95")}
            m["delta_by_size_ap50_pp"] = {
                b: (m["by_size"][b]["mAP50"] - base["by_size"][b]["mAP50"]) * 100
                for b in BINS}
            m["delta_by_size_map_pp"] = {
                b: (m["by_size"][b]["mAP50_95"] - base["by_size"][b]["mAP50_95"]) * 100
                for b in BINS}

    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")

    def fmt(x):
        return f"{x * 100:.2f}"

    for rule, title in (("best2", "best_stg2 / YOLO best.pt"), ("last", "last")):
        print(f"\n=== OVERALL {title} ===")
        print("model | ep | AP50 | AP75 | mAP50-95 | P | R | F1")
        for key, label, *_ in MODELS:
            m = res[rule].get(key)
            if m is None:
                print(f"{label} | MISSING")
                continue
            o = m["overall"]
            print(f"{label} | {m['epoch']} | {fmt(o['AP50'])} | {fmt(o['AP75'])} | {fmt(o['mAP50_95'])} | "
                  f"{fmt(o['precision'])} | {fmt(o['recall'])} | {fmt(o['f1'])}")

    for rule, title in (("best2", "best_stg2 / YOLO best.pt"), ("last", "last")):
        for metric in ("mAP50", "mAP75", "mAP50_95"):
            print(f"\n=== SIX-BIN {metric} ({title}) ===")
            print("bin | " + " | ".join(label for _, label, *_ in MODELS))
            for b in BINS:
                vals = []
                for key, *_ in MODELS:
                    m = res[rule].get(key)
                    vals.append(fmt(m["by_size"][b][metric]) if m is not None else "NA")
                print(f"{b} | " + " | ".join(vals))

    base = res["best2"].get("sfz")
    if base is not None:
        print("\n=== DELTA vs baseline s_fz best_stg2 (pp) ===")
        for key, label, *_ in MODELS[1:]:
            m = res["best2"].get(key)
            if m is None:
                continue
            d = m["delta_overall_pp"]
            bins50 = " ".join(f"{b}:{m['delta_by_size_ap50_pp'][b]:+.2f}" for b in BINS)
            binsm = " ".join(f"{b}:{m['delta_by_size_map_pp'][b]:+.2f}" for b in BINS)
            print(f"{label}: AP50 {d['AP50']:+.2f} AP75 {d['AP75']:+.2f} mAP {d['mAP50_95']:+.2f}")
            print("  six-bin AP50 delta:", bins50)
            print("  six-bin mAP50-95 delta:", binsm)

    print("\n=== PER-CLASS AP50 (best2 / YOLO best) ===")
    classes = list(base["per_class_AP50"].keys()) if base is not None else []
    print("class | " + " | ".join(label for _, label, *_ in MODELS))
    for c in classes:
        vals = []
        for key, *_ in MODELS:
            m = res["best2"].get(key)
            vals.append(fmt(m["per_class_AP50"][c]) if m is not None and c in m["per_class_AP50"] else "NA")
        print(c + " | " + " | ".join(vals))
    print("\nwrote", OUT)


if __name__ == "__main__":
    main()
