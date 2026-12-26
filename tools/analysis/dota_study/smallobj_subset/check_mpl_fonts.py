import matplotlib
from matplotlib import font_manager
print("matplotlib", matplotlib.__version__)
names = sorted({f.name for f in font_manager.fontManager.ttflist})
print("n_fonts", len(names))
print([n for n in names if any(k in n for k in ("Noto", "WenQuanYi", "SimHei", "YaHei", "CJK", "Droid", "DejaVu"))][:30])
for cand in ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Noto Sans CJK JP", "WenQuanYi Micro Hei", "DejaVu Sans"]:
    try:
        p = font_manager.findfont(cand, fallback_to_default=False)
        print("found", cand, p)
    except Exception as e:
        print("missing", cand)
