import numpy as np
z = np.load("out/dota_study/q_supplement/enc_all_smoke.npz", allow_pickle=True)
ie = z["ie"]
print("rows", len(ie), "ie<0.5", int((ie < 0.5).sum()),
      "frac", round((ie < 0.5).mean(), 3),
      "ie min/med/max", round(float(ie.min()), 3),
      round(float(np.median(ie)), 3), round(float(ie.max()), 3))
