import numpy as np
p = "out/dota_study/q_supplement/enc_pre_box_smoke.npz"
z = np.load(p, allow_pickle=True)
for k in ("enc_box", "pre_box", "l0_box", "gt_box", "short", "ie", "ip", "il"):
    a = z[k]
    print(k, a.shape, "min", np.round(a.min(0)[:5], 3), "med", np.round(np.median(a, 0)[:5], 3), "max", np.round(a.max(0)[:5], 3))
