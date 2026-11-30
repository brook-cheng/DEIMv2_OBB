"""Integrate the three-head size-bin results into one compact summary table."""
import json
from pathlib import Path

OUT = Path("out/dota_study/q_supplement")
bins = ["<8", "[8,12)", "[12,16)", "[16,24)", "[24,32)", ">=32"]

# failure rates (all GT, no filter)
f = json.loads((OUT / "enc_failure_by_size.json").read_text())
# size-bin stats (ie>=0.5 survivors, no ip filter)
b = json.loads((OUT / "enc_pre_l0_size_bins.json").read_text())

print("=" * 118)
print("THREE-HEAD SIZE-BIN SUMMARY")
print("=" * 118)
print(f"{'bin':10s} {'GT n':>7s} | {'enc fail%':>9s} {'medIoU':>7s} | "
      f"{'pre<0.5%':>9s} {'l0<0.5%':>8s} | "
      f"{'enc w/h':>12s} {'pre w/h':>12s} {'l0 w/h':>12s} | {'enc area':>8s} {'pre area':>8s} {'l0 area':>8s}")
print("-" * 118)
for bn in bins:
    fd = f["by_size"][bn]
    bd = b["by_size"][bn]
    enc, pre, l0 = bd["enc_bbox_head"], bd["pre_bbox_head"], bd["l0_bbox_head"]
    print(f"{bn:10s} {fd['n']:7d} | {fd['ie_fail_rate']*100:8.1f}% {fd['median_ie']:7.3f} | "
          f"{enc['frac_iou_lt_0.5']*100:8.1f}%* {pre['frac_iou_lt_0.5']*100:8.1f}% "
          f"{l0['frac_iou_lt_0.5']*100:8.1f}% | "
          f"{enc['median_mode_w_signed']:+5.2f}/{enc['median_mode_h_signed']:+5.2f} "
          f"{pre['median_mode_w_signed']:+5.2f}/{pre['median_mode_h_signed']:+5.2f} "
          f"{l0['median_mode_w_signed']:+5.2f}/{l0['median_mode_h_signed']:+5.2f} | "
          f"{enc['median_area_ratio']:8.3f} {pre['median_area_ratio']:8.3f} {l0['median_area_ratio']:8.3f}")
print("-" * 118)
print("* enc<0.5% in the size-bin table is 0 by construction (ie>=0.5 filter); use the 'enc fail%' column from the no-filter collection.")
print(f"\noverall enc fail: {f['overall']['n_ie_lt_0.5']}/{f['overall']['n']} = {f['overall']['ie_fail_rate']*100:.1f}%")
print("first-drop counts:", json.dumps(b["first_drop_below_0.5"], ensure_ascii=False))
